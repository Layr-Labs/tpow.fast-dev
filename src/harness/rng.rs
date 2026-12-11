//! Harness-private randomness, read straight from the OS (`getrandom(2)` on
//! Linux to avoid FD dependence and guarantee CRNG init; `/dev/urandom` on
//! non-Linux dev hosts).

use std::collections::{BTreeSet, HashSet};
#[cfg(not(target_os = "linux"))]
use std::io::{BufReader, Read};

#[cfg(target_os = "linux")]
fn fill_os_random(mut buf: &mut [u8]) {
    while !buf.is_empty() {
        let rc = unsafe {
            libc::syscall(
                libc::SYS_getrandom,
                buf.as_mut_ptr() as *mut libc::c_void,
                buf.len(),
                0 as libc::c_uint,
            )
        };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            panic!("getrandom failed: {err}");
        }
        assert!(rc > 0, "getrandom returned 0 bytes");
        buf = &mut buf[rc as usize..];
    }
}

#[cfg(target_os = "linux")]
struct OsStream {
    buf: [u8; 4096],
    pos: usize,
}

#[cfg(target_os = "linux")]
impl OsStream {
    fn open() -> Self {
        Self {
            buf: [0u8; 4096],
            pos: 4096,
        }
    }

    fn u64(&mut self) -> u64 {
        if self.pos + 8 > self.buf.len() {
            fill_os_random(&mut self.buf);
            self.pos = 0;
        }
        let b: [u8; 8] = self.buf[self.pos..self.pos + 8].try_into().unwrap();
        self.pos += 8;
        u64::from_le_bytes(b)
    }

    /// Uniform u64 in [0, n) by rejection sampling.
    fn below(&mut self, n: u64) -> u64 {
        assert!(n > 0);
        let zone = u64::MAX - (u64::MAX % n);
        loop {
            let v = self.u64();
            if v < zone {
                return v % n;
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
struct OsStream(BufReader<std::fs::File>);

#[cfg(not(target_os = "linux"))]
impl OsStream {
    fn open() -> Self {
        let f = std::fs::File::open("/dev/urandom").expect("cannot open /dev/urandom");
        Self(BufReader::with_capacity(8192, f))
    }

    fn u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.0.read_exact(&mut b).expect("cannot read /dev/urandom");
        u64::from_le_bytes(b)
    }

    /// Uniform u64 in [0, n) by rejection sampling.
    fn below(&mut self, n: u64) -> u64 {
        assert!(n > 0);
        let zone = u64::MAX - (u64::MAX % n);
        loop {
            let v = self.u64();
            if v < zone {
                return v % n;
            }
        }
    }
}

pub fn os_random<const N: usize>() -> [u8; N] {
    let mut b = [0u8; N];
    #[cfg(target_os = "linux")]
    fill_os_random(&mut b);
    #[cfg(not(target_os = "linux"))]
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut b))
        .expect("cannot read /dev/urandom");
    b
}

/// Uniform u64 in [0, n) by rejection sampling.
pub fn below(n: u64) -> u64 {
    OsStream::open().below(n)
}

/// `k` distinct uniform interior indices in `(0, n - 1)` plus the first (`0`)
/// and last (`n - 1`) index, sorted ascending.
pub fn audit_indices(n: u64, k: u64) -> Vec<u64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }
    let target = k.saturating_add(2).min(n);
    if target == n {
        return (0..n).collect();
    }
    let interior = n - 2;
    let need = target - 2;
    if need == 0 {
        return vec![0, n - 1];
    }
    let mut rng = OsStream::open();
    // Avoid coupon-collector slowdown when `need` is more than half of the interior.
    if need > interior / 2 {
        let drop_count = interior - need;
        let mut excluded = HashSet::with_capacity(drop_count as usize);
        while (excluded.len() as u64) < drop_count {
            excluded.insert(1 + rng.below(interior));
        }
        return (0..n).filter(|i| !excluded.contains(i)).collect();
    }
    let mut set = BTreeSet::new();
    set.insert(0);
    set.insert(n - 1);
    while (set.len() as u64) < target {
        set.insert(1 + rng.below(interior));
    }
    set.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn below_respects_bounds() {
        assert_eq!(below(1), 0);
        for n in [2u64, 3, 7, 16, 1000, 1u64 << 40] {
            for _ in 0..32 {
                assert!(below(n) < n);
            }
        }
    }

    #[test]
    fn audit_indices_invariants() {
        assert!(audit_indices(0, 5).is_empty());
        assert_eq!(audit_indices(1, 5), vec![0]);
        assert_eq!(audit_indices(2, 0), vec![0, 1]);
        assert_eq!(audit_indices(2, 10), vec![0, 1]);
        assert_eq!(audit_indices(10, 0), vec![0, 9]);
        assert_eq!(audit_indices(10, 8), (0..10).collect::<Vec<_>>());
        assert_eq!(audit_indices(10, u64::MAX), (0..10).collect::<Vec<_>>());

        for &(n, k) in &[(10u64, 3u64), (10, 7), (100, 95), (10_000, 1024)] {
            let idx = audit_indices(n, k);
            assert_eq!(idx.len() as u64, k.saturating_add(2).min(n));
            assert_eq!(idx[0], 0);
            assert_eq!(*idx.last().unwrap(), n - 1);
            assert!(idx.windows(2).all(|w| w[0] < w[1]));
        }
    }
}
