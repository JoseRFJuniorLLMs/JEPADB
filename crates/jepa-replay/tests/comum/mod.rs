//! Peças dos testes.
#![allow(dead_code)]

use jepa_replay::*;
use jepa_types::{BundleId, EpochId, Lsn, Role, TrajectoryId};

pub const SPACE: SpaceKey = SpaceKey {
    epoch: EpochId(1),
    role: Role::Shared,
};

pub const KEY: SignalKey = SignalKey {
    bundle: BundleId(1),
    horizon: 1,
    mask_policy: String::new(),
};

/// Gerador pequeno (SplitMix64), para o teste não depender do que ele confere.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// De `a` até `b - 1`.
    pub fn range(&mut self, a: u64, b: u64) -> u64 {
        a + self.next() % (b - a)
    }

    pub fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.range(0, i as u64 + 1) as usize);
        }
    }
}

/// Trecho elegível e sem falhas.
pub fn segment(
    trajectory: u64,
    source: u64,
    first_step: u32,
    step_count: u32,
    lsn: u64,
) -> SegmentInput {
    SegmentInput {
        space: SPACE,
        trajectory: TrajectoryId(trajectory),
        source: SourceId(source as u32),
        first_step,
        step_count,
        born_lsn: Lsn(lsn),
        eligible: true,
        imagined: false,
        has_media: true,
        missing_steps: vec![],
    }
}
