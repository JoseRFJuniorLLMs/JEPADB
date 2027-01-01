//! O que veio depois de um estado: os passos seguintes, com a ação que levou a
//! cada um. É o que um planejador usa: "da última vez que foi assim, fizeram
//! isto e aconteceu aquilo".

use crate::StepRef;
use jepa_types::{BlockReader, BlockRef, Error, Result, StepData, Want};

/// Por que o trecho acabou.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// Chegou ao horizonte pedido.
    Horizon,
    /// Não há mais passo gravado, ou o próximo não pode ser usado.
    End,
    /// O próximo passo é um buraco de captura: a transição não foi observada.
    Gap,
}

/// Um trecho real de trajetória, a partir de um estado achado.
#[derive(Debug, Clone, PartialEq)]
pub struct Continuation {
    pub from: StepRef,
    /// O estado achado e os seguintes. O passo `i + 1` traz em `action_in` a ação
    /// aplicada no passo `i`.
    pub steps: Vec<StepData>,
    pub stop: Stop,
}

/// Lê o estado `from` e até `horizon` passos depois dele.
///
/// `blocks` são os blocos da trajetória, na época e no papel da busca, em ordem
/// de passo e **já filtrados** pelo que o leitor pode ver: onde faltar um bloco,
/// o trecho acaba. Nada é inventado para cobrir a falta.
pub fn follow(
    reader: &dyn BlockReader,
    blocks: &[BlockRef],
    from: StepRef,
    horizon: u32,
    want: Want,
) -> Result<Continuation> {
    let mut steps: Vec<StepData> = Vec::new();
    let mut next = from.step;
    let last = from.step.saturating_add(horizon);
    let first = blocks.partition_point(|b| b.steps().end <= from.step);
    for b in &blocks[first..] {
        if b.trajectory != from.trajectory {
            return Err(Error::Invalid(format!(
                "um bloco da trajetória {} veio junto dos da {}",
                b.trajectory, from.trajectory
            )));
        }
        if next > last || b.first_step > next {
            break;
        }
        let end = b.steps().end.min(last.saturating_add(1));
        for s in reader.read_steps(b, next..end, want)? {
            if s.is_gap() {
                if steps.is_empty() {
                    return Err(Error::NotFound(format!(
                        "o passo {} da trajetória {} é um buraco de captura",
                        from.step, from.trajectory
                    )));
                }
                return Ok(Continuation {
                    from,
                    steps,
                    stop: Stop::Gap,
                });
            }
            steps.push(s);
        }
        next = end;
    }
    if steps.is_empty() {
        return Err(Error::NotFound(format!(
            "o passo {} da trajetória {} não está nos blocos dados",
            from.step, from.trajectory
        )));
    }
    let stop = if next > last {
        Stop::Horizon
    } else {
        Stop::End
    };
    Ok(Continuation { from, steps, stop })
}
