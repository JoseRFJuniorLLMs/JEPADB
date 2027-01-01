//! Acaso com semente, para a mesma janela dar sempre a mesma decisão.

/// SplitMix64.
#[derive(Debug, Clone)]
pub(crate) struct SplitMix(u64);

impl SplitMix {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// De zero a `n - 1`, por igual.
    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next() as u128 * n as u128) >> 64) as u64
    }

    #[cfg(test)]
    pub fn normal(&mut self) -> f64 {
        let unit = |r: u64| (r >> 11) as f64 / (1u64 << 53) as f64;
        let r = (-2.0 * (1.0 - unit(self.next())).ln()).sqrt();
        r * (std::f64::consts::TAU * unit(self.next())).cos()
    }
}
