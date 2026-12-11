//! Leaderboard configuration (leaderboards/*.json).

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuRequirement {
    /// Every string must occur in the nvidia-smi product name.
    pub name_must_contain: Vec<String>,
    /// No string may occur in the nvidia-smi product name.
    #[serde(default)]
    pub name_must_not_contain: Vec<String>,
    /// Dense INT8 tensor-core peak at the reference clock (datasheet), TOPS.
    pub peak_int8_dense_tops: f64,
    /// SM clock (MHz) at which `peak_int8_dense_tops` is quoted.
    pub peak_reference_clock_mhz: f64,
    /// Fail if the board power limit differs from its default (capped or raised).
    #[serde(default = "yes")]
    pub require_default_power_limit: bool,
    /// Board power limit (W) the leaderboard is specified at, for cards whose
    /// driver default is not it (H100 NVL: default 310 W, specified up to 400 W).
    #[serde(default)]
    pub power_limit_w: Option<f64>,
    /// Extra TOPS added to the physical ceiling for compute the track allows
    /// besides the GPU's tensor cores (the host CPU on the GPU+CPU red-team track).
    #[serde(default)]
    pub ceiling_extra_tops: f64,
}

fn yes() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Leaderboard {
    pub name: String,
    pub description: String,
    /// Function instance, e.g. "tpow-v1".
    pub function: String,
    /// `null` for CPU-only development leaderboards.
    pub gpu: Option<GpuRequirement>,
    pub units_per_trial: u64,
    /// Units of the untimed fixed-seed conformance run (checked in full).
    pub conformance_units: u64,
    pub warmup_trials: u32,
    pub measured_trials: u32,
    /// Random units re-computed on the CPU per timed trial (first and last unit are always added).
    pub audit_samples_per_trial: u64,
    /// Max average CPU cores the worker tree may burn inside the timed window.
    /// `null` = unlimited (the GPU+CPU red-team leaderboard).
    pub cpu_budget_cores: Option<f64>,
    pub init_timeout_s: u64,
    pub trial_timeout_s: u64,
    /// Wait until GPU temperature <= this before each timed trial (null = off).
    pub thermal_gate_c: Option<f64>,
    pub thermal_gate_max_wait_s: u64,
    /// "bwrap" (required), "auto" (bwrap if present, else unconfined with a warning).
    pub sandbox: String,
    /// Use a user namespace inside the sandbox (uid 65534). Some driver setups
    /// fail cuInit under unprivileged user namespaces; then set false.
    #[serde(default = "yes")]
    pub sandbox_user_namespace: bool,
    /// Whether results from this leaderboard can be official (false for dev configs).
    pub official: bool,
    /// nvcc -arch for the solver build (read by benchmark.sh), e.g. "sm_90a".
    /// `null` for CPU-only leaderboards.
    #[serde(default)]
    pub cuda_arch: Option<String>,
    /// Wall-clock budget for the whole run (conformance + every trial, including
    /// worker init, thermal gates and audits). Bounds how long one submission
    /// can hold a dedicated GPU host (docs/SECURITY-REVIEW.md, Pass 3, H17).
    #[serde(default = "default_run_deadline_s")]
    pub run_deadline_s: u64,
    /// cgroup v2 `memory.max` for each worker when TPOW_CGROUP_PARENT is set (H15).
    #[serde(default = "default_worker_memory_max_bytes")]
    pub worker_memory_max_bytes: u64,
    /// cgroup v2 `pids.max` (threads) for each worker when TPOW_CGROUP_PARENT is set.
    #[serde(default = "default_worker_pids_max")]
    pub worker_pids_max: u64,
}

fn default_run_deadline_s() -> u64 {
    1800
}

fn default_worker_memory_max_bytes() -> u64 {
    32 << 30 // 32 GiB of host RAM (the baseline needs well under 1 GiB)
}

fn default_worker_pids_max() -> u64 {
    1024
}

/// Exclusive upper bound on the random `first_unit` drawn for each timed trial.
pub const MAX_FIRST_UNIT: u64 = 1u64 << 40;

impl Leaderboard {
    pub fn load(path: &str) -> Result<Leaderboard, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        let lb: Leaderboard =
            serde_json::from_str(&text).map_err(|e| format!("parse {path}: {e}"))?;
        lb.validate()?;
        Ok(lb)
    }

    pub fn validate(&self) -> Result<(), String> {
        let params = crate::Params::by_name(&self.function)
            .ok_or_else(|| format!("unknown function {:?}", self.function))?;
        params.validate()?;
        if self.units_per_trial < 2 || self.measured_trials == 0 {
            return Err("units_per_trial >= 2 and measured_trials >= 1 required".into());
        }
        if self.conformance_units == 0 {
            return Err("conformance_units >= 1 required".into());
        }
        let limit = params.unit_limit() as u128;
        if self.conformance_units as u128 > limit {
            return Err(format!(
                "conformance_units ({}) exceeds unit domain limit ({limit})",
                self.conformance_units
            ));
        }
        if MAX_FIRST_UNIT as u128 + self.units_per_trial as u128 > limit {
            return Err(format!(
                "units_per_trial ({}) with random first_unit < 2^40 exceeds unit domain limit ({limit})",
                self.units_per_trial
            ));
        }
        let digest_bytes = self
            .units_per_trial
            .checked_mul(crate::spec::DIGEST_BYTES as u64)
            .and_then(|b| usize::try_from(b).ok());
        if digest_bytes.is_none() {
            return Err("units_per_trial * DIGEST_BYTES overflows usize".into());
        }
        if self.init_timeout_s == 0 || self.trial_timeout_s == 0 {
            return Err("init_timeout_s and trial_timeout_s must be positive".into());
        }
        if self.run_deadline_s == 0 {
            return Err("run_deadline_s must be positive".into());
        }
        if self.worker_memory_max_bytes < (1 << 30) || self.worker_pids_max < 16 {
            return Err(
                "worker_memory_max_bytes >= 1 GiB and worker_pids_max >= 16 required".into(),
            );
        }
        if !matches!(self.sandbox.as_str(), "bwrap" | "auto") {
            return Err(format!(
                "sandbox must be \"bwrap\" or \"auto\", got {:?}",
                self.sandbox
            ));
        }
        if self.official && self.sandbox != "bwrap" {
            return Err("official leaderboards must require sandbox = \"bwrap\"".into());
        }
        if let Some(budget) = self.cpu_budget_cores {
            if !budget.is_finite() || budget <= 0.0 {
                return Err("cpu_budget_cores must be finite and positive".into());
            }
        }
        if let Some(temp) = self.thermal_gate_c {
            if !temp.is_finite() || temp <= 0.0 {
                return Err("thermal_gate_c must be finite and positive".into());
            }
        }
        if let Some(g) = &self.gpu {
            if !g.peak_int8_dense_tops.is_finite() || g.peak_int8_dense_tops < 0.0 {
                return Err("gpu.peak_int8_dense_tops must be finite and non-negative".into());
            }
            if !g.peak_reference_clock_mhz.is_finite()
                || (g.peak_int8_dense_tops > 0.0 && g.peak_reference_clock_mhz <= 0.0)
            {
                return Err("gpu.peak_reference_clock_mhz must be finite and positive when peak_int8_dense_tops > 0".into());
            }
            if !g.ceiling_extra_tops.is_finite() || g.ceiling_extra_tops < 0.0 {
                return Err("gpu.ceiling_extra_tops must be finite and non-negative".into());
            }
            if let Some(w) = g.power_limit_w {
                if !w.is_finite() || w <= 0.0 {
                    return Err("gpu.power_limit_w must be finite and positive".into());
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn all_shipped_leaderboards_validate() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("leaderboards");
        let mut count = 0;
        for ent in std::fs::read_dir(&dir).unwrap() {
            let p = ent.unwrap().path();
            if p.extension().and_then(|s| s.to_str()) == Some("json") {
                Leaderboard::load(p.to_str().unwrap())
                    .unwrap_or_else(|e| panic!("{} failed validation: {e}", p.display()));
                count += 1;
            }
        }
        assert!(count >= 5, "expected at least 5 leaderboards, got {count}");
    }

    #[test]
    fn validate_rejects_bad_configs() {
        let base = Leaderboard::load(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("leaderboards/h100-sxm.json")
                .to_str()
                .unwrap(),
        )
        .unwrap();

        let mut bad = base.clone();
        bad.sandbox = "auto".into();
        assert!(bad.validate().is_err(), "official requires bwrap");

        let mut bad = base.clone();
        bad.conformance_units = 0;
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.cpu_budget_cores = Some(0.0);
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.cpu_budget_cores = Some(f64::NAN);
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.init_timeout_s = 0;
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.gpu.as_mut().unwrap().peak_reference_clock_mhz = 0.0;
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.gpu.as_mut().unwrap().ceiling_extra_tops = -1.0;
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.gpu.as_mut().unwrap().power_limit_w = Some(f64::NAN);
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.units_per_trial = crate::Params::V1.unit_limit();
        assert!(bad.validate().is_err());
    }
}
