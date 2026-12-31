//! Interval estimates: Wilson score interval for proportions and item-level
//! (query-level) percentile bootstrap, single-system and paired.

/// SplitMix64: tiny, deterministic, good enough for resampling indices.
/// Kept in-crate so a seed gives the same draws on every platform and build.
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform integer in [0, n). Lemire multiply-shift; bias is negligible for n << 2^64.
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }
}

/// Wilson score interval for k successes out of n at normal quantile z.
pub fn wilson(k: u64, n: u64, z: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let nf = n as f64;
    let p = k as f64 / nf;
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let centre = (p + z2 / (2.0 * nf)) / denom;
    let half = z * (p * (1.0 - p) / nf + z2 / (4.0 * nf * nf)).sqrt() / denom;
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn percentile_ci(mut draws: Vec<f64>, alpha: f64) -> (f64, f64) {
    draws.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let b = draws.len();
    let lo = ((alpha / 2.0) * b as f64).floor() as usize;
    let hi = (((1.0 - alpha / 2.0) * b as f64).ceil() as usize).saturating_sub(1);
    (draws[lo.min(b - 1)], draws[hi.min(b - 1)])
}

/// Percentile bootstrap CI for the mean of per-query scores. Returns (mean, lo, hi).
pub fn bootstrap_mean(xs: &[f64], n_boot: usize, alpha: f64, seed: u64) -> Option<(f64, f64, f64)> {
    if xs.is_empty() || n_boot == 0 {
        return None;
    }
    let n = xs.len();
    let mut rng = SplitMix64::new(seed);
    let draws: Vec<f64> = (0..n_boot)
        .map(|_| (0..n).map(|_| xs[rng.below(n)]).sum::<f64>() / n as f64)
        .collect();
    let (lo, hi) = percentile_ci(draws, alpha);
    Some((mean(xs), lo, hi))
}

/// Paired bootstrap for mean(a - b): the same resampled queries are used for both systems,
/// so query difficulty cancels. Returns (mean diff, lo, hi). a and b must align by query.
pub fn paired_bootstrap(
    a: &[f64],
    b: &[f64],
    n_boot: usize,
    alpha: f64,
    seed: u64,
) -> Result<Option<(f64, f64, f64)>, String> {
    if a.len() != b.len() {
        return Err(format!("length mismatch: {} vs {}", a.len(), b.len()));
    }
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    Ok(bootstrap_mean(&d, n_boot, alpha, seed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wilson_known_values() {
        // 8 of 10 at z = 1.96: (0.4902, 0.9433), standard textbook value.
        let (lo, hi) = wilson(8, 10, 1.96);
        assert!((lo - 0.4902).abs() < 1e-3, "{lo}");
        assert!((hi - 0.9433).abs() < 1e-3, "{hi}");
    }

    #[test]
    fn wilson_edges() {
        assert_eq!(wilson(0, 0, 1.96), (0.0, 1.0));
        let (lo, hi) = wilson(0, 20, 1.96);
        assert_eq!(lo, 0.0);
        assert!(hi > 0.0 && hi < 0.2);
        let (lo, hi) = wilson(20, 20, 1.96);
        assert!(lo > 0.8 && hi <= 1.0);
    }

    #[test]
    fn rng_is_deterministic_and_in_range() {
        let mut a = SplitMix64::new(7);
        let mut b = SplitMix64::new(7);
        for _ in 0..1000 {
            let x = a.below(13);
            assert_eq!(x, b.below(13));
            assert!(x < 13);
        }
    }

    #[test]
    fn bootstrap_constant_has_zero_width() {
        let (m, lo, hi) = bootstrap_mean(&[0.5; 50], 200, 0.05, 1).unwrap();
        assert_eq!((m, lo, hi), (0.5, 0.5, 0.5));
    }

    #[test]
    fn bootstrap_brackets_mean_and_is_seeded() {
        let xs: Vec<f64> = (0..100).map(|i| (i % 2) as f64).collect();
        let r1 = bootstrap_mean(&xs, 2000, 0.05, 42).unwrap();
        let r2 = bootstrap_mean(&xs, 2000, 0.05, 42).unwrap();
        assert_eq!(r1, r2);
        assert!(r1.1 < 0.5 && 0.5 < r1.2);
        // SE of a mean of 100 Bernoulli(0.5) is 0.05, so the 95% half-width is near 0.1.
        assert!((r1.2 - r1.1 - 0.196).abs() < 0.04, "{:?}", r1);
    }

    #[test]
    fn bootstrap_empty_is_none() {
        assert_eq!(bootstrap_mean(&[], 10, 0.05, 0), None);
        assert_eq!(bootstrap_mean(&[1.0], 0, 0.05, 0), None);
    }

    #[test]
    fn paired_identical_systems_give_zero() {
        let a: Vec<f64> = (0..30).map(|i| i as f64 / 30.0).collect();
        assert_eq!(paired_bootstrap(&a, &a, 500, 0.05, 3).unwrap(), Some((0.0, 0.0, 0.0)));
    }

    #[test]
    fn paired_shift_detected() {
        let a: Vec<f64> = (0..60).map(|i| (i % 3) as f64 / 2.0).collect();
        let b: Vec<f64> = a.iter().map(|x| x - 0.1).collect();
        let (m, lo, hi) = paired_bootstrap(&a, &b, 500, 0.05, 3).unwrap().unwrap();
        assert!((m - 0.1).abs() < 1e-12 && (lo - 0.1).abs() < 1e-9 && (hi - 0.1).abs() < 1e-9);
    }

    #[test]
    fn paired_length_mismatch_errors() {
        assert!(paired_bootstrap(&[1.0], &[1.0, 2.0], 10, 0.05, 0).is_err());
    }
}
