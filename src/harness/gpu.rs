//! GPU identification, gates and telemetry via `nvidia-smi` (no NVML binding
//! needed; nvidia-smi ships with every driver).

use serde::Serialize;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Serialize)]
pub struct GpuInfo {
    pub index: u32,
    pub uuid: String,
    pub name: String,
    pub driver_version: String,
    pub memory_total_mib: String,
    pub power_limit_w: f64,
    pub power_default_limit_w: f64,
    pub clocks_max_sm_mhz: f64,
    pub compute_cap: String,
    pub persistence_mode: String,
    pub pci_bus_id: String,
    pub device_minor: Option<u32>,
}

fn smi(args: &[&str]) -> Result<String, String> {
    let out = Command::new("nvidia-smi")
        .args(args)
        .output()
        .map_err(|e| format!("nvidia-smi: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "nvidia-smi {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn num(s: &str) -> f64 {
    s.trim()
        .trim_end_matches(" W")
        .trim_end_matches(" MHz")
        .parse()
        .unwrap_or(f64::NAN)
}

/// Candidate directory names under `/proc/driver/nvidia/gpus/` for a PCI bus ID
/// reported by `nvidia-smi` (typically `00000000:bb:dd.f`).
///
/// Only leading zeros in the domain are trimmed to 4 hex digits (`dddd:bb:dd.f`);
/// non-zero high domain digits (multi-segment cloud PCIe topologies) are never
/// stripped, avoiding misidentifying another GPU's device minor.
pub fn pci_bus_candidates(pci_bus_id: &str) -> Vec<String> {
    let bus = pci_bus_id.trim().to_ascii_lowercase();
    if bus.is_empty() {
        return Vec::new();
    }
    let mut out = vec![bus.clone()];
    if let Some((domain, rest)) = bus.split_once(':') {
        if domain.len() > 4 {
            let split = domain.len() - 4;
            if domain[..split].bytes().all(|b| b == b'0') {
                out.push(format!("{}:{rest}", &domain[split..]));
            }
        }
    }
    out
}

/// Extract `Device Minor` from `/proc/driver/nvidia/gpus/<bus>/information`.
pub fn parse_device_minor(info: &str) -> Option<u32> {
    info.lines()
        .find(|l| l.starts_with("Device Minor"))
        .and_then(|l| l.split(':').nth(1))
        .and_then(|v| v.trim().parse().ok())
}

fn lookup_device_minor(pci_bus_id: &str) -> Option<u32> {
    for cand in pci_bus_candidates(pci_bus_id) {
        if let Ok(info) =
            std::fs::read_to_string(format!("/proc/driver/nvidia/gpus/{cand}/information"))
        {
            if let Some(m) = parse_device_minor(&info) {
                return Some(m);
            }
        }
    }
    None
}

pub fn parse_gpu_query(
    line: &str,
    requested_index: u32,
    device_minor: Option<u32>,
) -> Result<GpuInfo, String> {
    let f: Vec<String> = line.split(',').map(|s| s.trim().to_string()).collect();
    if f.len() < 11 {
        return Err(format!("unexpected nvidia-smi output: {line}"));
    }
    Ok(GpuInfo {
        index: f[0].parse().unwrap_or(requested_index),
        uuid: f[1].clone(),
        name: f[2].clone(),
        driver_version: f[3].clone(),
        memory_total_mib: f[4].clone(),
        power_limit_w: num(&f[5]),
        power_default_limit_w: num(&f[6]),
        clocks_max_sm_mhz: num(&f[7]),
        compute_cap: f[8].clone(),
        persistence_mode: f[9].clone(),
        pci_bus_id: f[10].clone(),
        device_minor,
    })
}

pub fn query(index: u32) -> Result<GpuInfo, String> {
    let fields = "index,uuid,name,driver_version,memory.total,power.limit,power.default_limit,clocks.max.sm,compute_cap,persistence_mode,pci.bus_id";
    let out = smi(&[
        &format!("--query-gpu={fields}"),
        "--format=csv,noheader,nounits",
        &format!("--id={index}"),
    ])?;
    let line = out.lines().next().ok_or("nvidia-smi returned no GPU")?;
    let mut info = parse_gpu_query(line, index, None)?;
    info.device_minor = lookup_device_minor(&info.pci_bus_id);
    Ok(info)
}

pub fn temperature_c(index: u32) -> Option<f64> {
    smi(&[
        "--query-gpu=temperature.gpu",
        "--format=csv,noheader,nounits",
        &format!("--id={index}"),
    ])
    .ok()
    .map(|s| num(s.lines().next().unwrap_or("")))
    .filter(|v| v.is_finite())
}

/// Parse numeric PIDs from `nvidia-smi --query-compute-apps=pid --format=csv,noheader`.
/// Non-numeric sentinel lines such as `"No running processes found"` are ignored.
pub fn parse_compute_pids(csv: &str) -> Vec<i32> {
    csv.lines()
        .filter_map(|l| l.trim().parse::<i32>().ok())
        .collect()
}

/// PIDs of compute processes currently holding a context on the GPU.
pub fn compute_pids(index: u32) -> Result<Vec<i32>, String> {
    let out = smi(&[
        "--query-compute-apps=pid",
        "--format=csv,noheader",
        &format!("--id={index}"),
    ])?;
    Ok(parse_compute_pids(&out))
}

pub fn utilization_pct(index: u32) -> Result<f64, String> {
    let out = smi(&[
        "--query-gpu=utilization.gpu",
        "--format=csv,noheader,nounits",
        &format!("--id={index}"),
    ])?;
    let v = num(out.lines().next().unwrap_or(""));
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!(
            "non-numeric GPU utilization from nvidia-smi: {:?}",
            out.trim()
        ))
    }
}

/// Parse `nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader`
/// and return `pid on uuid` for every process in `pids` with a context on a GPU
/// other than `selected_uuid`.
pub fn parse_foreign_contexts(
    csv: &str,
    pids: &std::collections::HashSet<i32>,
    selected_uuid: &str,
) -> Vec<String> {
    csv.lines()
        .filter_map(|l| {
            let (pid, uuid) = l.split_once(',')?;
            let pid: i32 = pid.trim().parse().ok()?;
            let uuid = uuid.trim();
            (pids.contains(&pid) && uuid != selected_uuid).then(|| format!("pid {pid} on {uuid}"))
        })
        .collect()
}

/// Contexts held by `pids` on GPUs other than `selected_uuid`, across ALL GPUs
/// of the host (defence in depth behind the device-node isolation, H5).
pub fn foreign_contexts(
    pids: &std::collections::HashSet<i32>,
    selected_uuid: &str,
) -> Result<Vec<String>, String> {
    let out = smi(&["--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"])?;
    Ok(parse_foreign_contexts(&out, pids, selected_uuid))
}

/// Wait until no foreign compute process is on the GPU and utilisation is low.
/// Fails closed if `nvidia-smi` cannot be queried.
pub fn wait_quiescent(index: u32, max_wait: Duration) -> Result<(), String> {
    let t = Instant::now();
    loop {
        let status = match (compute_pids(index), utilization_pct(index)) {
            (Ok(pids), Ok(util)) if pids.is_empty() && util < 5.0 => return Ok(()),
            (Ok(pids), Ok(util)) => format!("compute pids {pids:?}, utilization {util}%"),
            (Err(e), _) | (_, Err(e)) => e,
        };
        if t.elapsed() > max_wait {
            return Err(format!("GPU {index} not quiescent: {status}"));
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// Wait until temperature <= gate (returns waited seconds, final temperature, and whether reached).
pub fn thermal_gate(index: u32, gate_c: f64, max_wait: Duration) -> (f64, Option<f64>, bool) {
    let t = Instant::now();
    loop {
        let temp = temperature_c(index);
        match temp {
            Some(c) if c <= gate_c => return (t.elapsed().as_secs_f64(), temp, true),
            None => return (t.elapsed().as_secs_f64(), None, false),
            _ => {}
        }
        if t.elapsed() > max_wait {
            return (t.elapsed().as_secs_f64(), temp, false);
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// Prefer `clocks_event_reasons.active` (R535+/CUDA 12.2+) and fall back to
/// `clocks_throttle_reasons.active` on older drivers.
fn throttle_reasons_field(index: u32) -> &'static str {
    static FIELD: OnceLock<&'static str> = OnceLock::new();
    FIELD.get_or_init(|| {
        if smi(&[
            "--query-gpu=clocks_event_reasons.active",
            "--format=csv,noheader,nounits",
            &format!("--id={index}"),
        ])
        .is_ok()
        {
            "clocks_event_reasons.active"
        } else {
            "clocks_throttle_reasons.active"
        }
    })
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TelemetrySummary {
    pub samples: usize,
    pub sm_clock_mhz_mean: f64,
    pub sm_clock_mhz_min: f64,
    pub mem_clock_mhz_mean: f64,
    pub power_w_mean: f64,
    pub power_w_max: f64,
    pub temp_c_max: f64,
    pub utilization_pct_mean: f64,
    /// Bitwise OR of clocks_event_reasons over the window (see nvidia-smi -q -d PERFORMANCE).
    pub throttle_reasons_or: String,
}

/// Background `nvidia-smi -lms` sampler covering one timed window, plus
/// optional periodic polling for foreign GPU contexts during the trial.
pub struct Sampler {
    child: Child,
    rows: Arc<Mutex<Vec<Vec<String>>>>,
    reader: Option<std::thread::JoinHandle<()>>,
    stop_flag: Arc<AtomicBool>,
    foreign: Arc<Mutex<Vec<String>>>,
    foreign_watcher: Option<std::thread::JoinHandle<()>>,
    stopped: bool,
}

impl Sampler {
    pub fn start(index: u32, period_ms: u32) -> Option<Sampler> {
        Self::start_inner(index, period_ms, None)
    }

    /// Start GPU telemetry sampling and periodically poll all host GPUs for
    /// contexts held by `worker_root_pid`'s process tree on any GPU other than
    /// `selected_uuid` (closes the one-shot post-RUN `cudaDeviceReset` window).
    pub fn start_monitored(
        index: u32,
        period_ms: u32,
        worker_root_pid: i32,
        selected_uuid: &str,
    ) -> Option<Sampler> {
        Self::start_inner(
            index,
            period_ms,
            Some((worker_root_pid, selected_uuid.to_string())),
        )
    }

    fn start_inner(index: u32, period_ms: u32, watch: Option<(i32, String)>) -> Option<Sampler> {
        let reason_field = throttle_reasons_field(index);
        let query_arg = format!(
            "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,{reason_field}"
        );
        let mut child = Command::new("nvidia-smi")
            .args([
                query_arg.as_str(),
                "--format=csv,noheader,nounits",
                &format!("--id={index}"),
                &format!("--loop-ms={period_ms}"),
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let stdout = child.stdout.take()?;
        let rows = Arc::new(Mutex::new(Vec::new()));
        let rows2 = rows.clone();
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let f: Vec<String> = line.split(',').map(|s| s.trim().to_string()).collect();
                if f.len() >= 6 {
                    rows2.lock().unwrap().push(f);
                }
            }
        });
        let stop_flag = Arc::new(AtomicBool::new(false));
        let foreign = Arc::new(Mutex::new(Vec::new()));
        let foreign_watcher = watch.map(|(root_pid, selected_uuid)| {
            let stop2 = stop_flag.clone();
            let foreign2 = foreign.clone();
            std::thread::spawn(move || {
                while !stop2.load(Ordering::Relaxed) {
                    if let Ok(pids) = super::procstat::tree_pids(root_pid) {
                        if let Ok(found) = foreign_contexts(&pids, &selected_uuid) {
                            if !found.is_empty() {
                                let mut guard = foreign2.lock().unwrap();
                                for entry in found {
                                    if !guard.contains(&entry) {
                                        guard.push(entry);
                                    }
                                }
                            }
                        }
                    }
                    // Sleep ~250 ms in short steps so shutdown joins promptly.
                    for _ in 0..10 {
                        if stop2.load(Ordering::Relaxed) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(25));
                    }
                }
            })
        });
        Some(Sampler {
            child,
            rows,
            reader: Some(reader),
            stop_flag,
            foreign,
            foreign_watcher,
            stopped: false,
        })
    }

    fn shutdown(&mut self) {
        if !self.stopped {
            self.stopped = true;
            self.stop_flag.store(true, Ordering::Relaxed);
            let _ = self.child.kill();
            let _ = self.child.wait();
            if let Some(r) = self.reader.take() {
                let _ = r.join();
            }
            if let Some(w) = self.foreign_watcher.take() {
                let _ = w.join();
            }
        }
    }

    pub fn stop(self) -> TelemetrySummary {
        self.stop_with_foreign().0
    }

    /// Stop sampling and return `(telemetry, foreign_contexts_seen_during_run)`.
    pub fn stop_with_foreign(mut self) -> (TelemetrySummary, Vec<String>) {
        self.shutdown();
        let rows = self.rows.lock().unwrap();
        let col = |i: usize| -> Vec<f64> {
            rows.iter()
                .map(|r| num(&r[i]))
                .filter(|v| v.is_finite())
                .collect()
        };
        let (sm, mem, pw, tc, ut) = (col(0), col(1), col(2), col(3), col(4));
        let mut reasons = 0u64;
        for r in rows.iter() {
            if let Ok(v) = u64::from_str_radix(r[5].trim_start_matches("0x"), 16) {
                reasons |= v;
            }
        }
        let fmax = |v: &[f64]| v.iter().cloned().fold(f64::NAN, f64::max);
        let fmin = |v: &[f64]| v.iter().cloned().fold(f64::NAN, f64::min);
        let tel = TelemetrySummary {
            samples: rows.len(),
            sm_clock_mhz_mean: super::stats::mean(&sm),
            sm_clock_mhz_min: fmin(&sm),
            mem_clock_mhz_mean: super::stats::mean(&mem),
            power_w_mean: super::stats::mean(&pw),
            power_w_max: fmax(&pw),
            temp_c_max: fmax(&tc),
            utilization_pct_mean: super::stats::mean(&ut),
            throttle_reasons_or: format!("{reasons:#018x}"),
        };
        let foreign = self.foreign.lock().unwrap().clone();
        (tel, foreign)
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreign_context_parsing() {
        let csv = "1234, GPU-aaaa\n1234, GPU-bbbb\n999, GPU-cccc\nNo running processes found\n";
        let pids: std::collections::HashSet<i32> = [1234].into_iter().collect();
        assert_eq!(
            parse_foreign_contexts(csv, &pids, "GPU-aaaa"),
            vec!["pid 1234 on GPU-bbbb".to_string()]
        );
        assert_eq!(parse_foreign_contexts(csv, &pids, "GPU-bbbb").len(), 1);
        assert!(parse_foreign_contexts("", &pids, "GPU-aaaa").is_empty());
    }

    #[test]
    fn pci_bus_candidates_preserves_nonzero_high_domain() {
        assert_eq!(
            pci_bus_candidates("00000000:1B:00.0"),
            vec!["00000000:1b:00.0", "0000:1b:00.0"]
        );
        // Non-zero high domain bits must never be truncated to 0000:.
        assert_eq!(
            pci_bus_candidates("00010000:1B:00.0"),
            vec!["00010000:1b:00.0"]
        );
        assert_eq!(pci_bus_candidates("0000:01:00.0"), vec!["0000:01:00.0"]);
    }

    #[test]
    fn device_minor_and_compute_pid_parsing() {
        let info = "Model: \t\t NVIDIA H100 80GB HBM3\nBus Location: \t 0000:1b:00.0\nDevice Minor: \t 3\n";
        assert_eq!(parse_device_minor(info), Some(3));
        assert_eq!(parse_device_minor("Model: H100\n"), None);

        assert!(parse_compute_pids("").is_empty());
        assert!(parse_compute_pids("No running processes found\n").is_empty());
        assert_eq!(parse_compute_pids(" 1234 \n5678\n"), vec![1234, 5678]);
    }

    #[test]
    fn gpu_query_parsing_handles_na_as_nan() {
        let line = "0, GPU-123, NVIDIA H100 80GB HBM3, 550.90.07, 81559, [N/A], 700.00, 1980, 9.0, Enabled, 00000000:1B:00.0";
        let g = parse_gpu_query(line, 0, Some(0)).unwrap();
        assert_eq!(g.name, "NVIDIA H100 80GB HBM3");
        assert!(g.power_limit_w.is_nan());
        assert_eq!(g.power_default_limit_w, 700.0);
        assert_eq!(g.clocks_max_sm_mhz, 1980.0);
        assert!(parse_gpu_query("short,line", 0, None).is_err());
    }
}
