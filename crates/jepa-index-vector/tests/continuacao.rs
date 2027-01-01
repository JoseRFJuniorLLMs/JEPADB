//! O que veio depois do estado achado.

use jepa_index_vector::*;
use jepa_types::{
    BlockAddr, BlockId, BlockReader, BlockRef, BundleId, EpochId, Error, Result, Role, ShardId,
    StepData, TrajectoryId, Want,
};
use std::ops::Range;

/// Uma trajetória de 100 passos em blocos de 16, com um buraco no passo 50.
#[derive(Debug)]
struct Memory;

fn data(s: u32) -> StepData {
    StepData {
        step_index: s,
        absent: vec![s == 50; 4],
        // A ação que levou a `s` carrega o número do passo de onde saiu.
        action_in: (s > 0).then(|| vec![s as f32 - 1.0]),
        ..StepData::default()
    }
}

impl BlockReader for Memory {
    fn read_steps(&self, b: &BlockRef, steps: Range<u32>, want: Want) -> Result<Vec<StepData>> {
        assert!(want.action);
        if steps.is_empty() || steps.start < b.steps().start || steps.end > b.steps().end {
            return Err(Error::Invalid(format!("{steps:?} fora de {:?}", b.steps())));
        }
        Ok(steps.map(data).collect())
    }
}

fn blocks(trajectory: u64) -> Vec<BlockRef> {
    (0..100u32)
        .step_by(16)
        .map(|first_step| BlockRef {
            addr: BlockAddr {
                shard: ShardId([0; 16]),
                offset: 0,
                len: 0,
                block: BlockId([0; 16]),
                hash: [0; 32],
            },
            trajectory: TrajectoryId(trajectory),
            epoch: EpochId(1),
            role: Role::Shared,
            bundle: BundleId(0),
            first_step,
            step_count: 16.min(100 - first_step) as u16,
            gap_steps: 0,
            min_ts_capture_us: 0,
            max_ts_capture_us: 0,
        })
        .collect()
}

fn run(blocks: &[BlockRef], step: u32, horizon: u32) -> Result<(Range<u32>, Stop)> {
    let from = StepRef {
        trajectory: TrajectoryId(1),
        step,
        slot: 0,
    };
    let c = follow(&Memory, blocks, from, horizon, Want::ALL)?;
    let n = c.steps.len() as u32;
    let steps = step..step + n;
    assert!(c.steps.iter().map(|s| s.step_index).eq(steps.clone()));
    for pair in c.steps.windows(2) {
        assert_eq!(pair[1].action_in, Some(vec![pair[0].step_index as f32]));
    }
    Ok((steps, c.stop))
}

#[test]
fn jepa_0012_r9_devolve_os_passos_seguintes_com_a_acao() {
    let b = blocks(1);
    for (step, horizon, expected) in [
        (0, 8, (0..9, Stop::Horizon)),
        (10, 20, (10..31, Stop::Horizon)),
        (15, 1, (15..17, Stop::Horizon)),
        (20, 0, (20..21, Stop::Horizon)),
        (45, 16, (45..50, Stop::Gap)),
        (49, 1, (49..50, Stop::Gap)),
        (51, 16, (51..68, Stop::Horizon)),
        (90, 9, (90..100, Stop::Horizon)),
        (90, 10, (90..100, Stop::End)),
        (99, u32::MAX, (99..100, Stop::End)),
    ] {
        assert_eq!(
            run(&b, step, horizon).unwrap(),
            expected,
            "do passo {step}, {horizon}"
        );
    }
}

#[test]
fn jepa_0012_r9_nao_atravessa_o_que_o_leitor_nao_pode_ver() {
    let mut b = blocks(1);
    b.remove(1);
    assert_eq!(run(&b, 10, 30).unwrap(), (10..16, Stop::End));
    for step in [20, 50, 100] {
        assert_eq!(
            run(&b, step, 4).unwrap_err().code(),
            "JEPA_E_NOT_FOUND",
            "passo {step}"
        );
    }
    assert_eq!(run(&blocks(2), 0, 4).unwrap_err().code(), "JEPA_E_INVALID");
}
