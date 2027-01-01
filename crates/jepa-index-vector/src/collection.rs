//! Uma coleção: os vetores de resumo de **uma** época e **um** papel.

use crate::kernel::Data;
use jepa_types::{BlockRef, Dtype, EpochSpec, Error, Lsn, Metric, Result, StepData, TrajectoryId};
use std::ops::Range;
use std::sync::Arc;

/// Vetores por página. Página é a unidade de trabalho e a de cópia: quem clona o
/// índice divide as páginas, e quem escreve copia só a que mudou.
pub(crate) const PAGE: usize = 1024;

const NEVER: Lsn = Lsn(u64::MAX);

/// De que passo é um vetor, e em que versões do catálogo ele existe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Row {
    pub trajectory: TrajectoryId,
    pub born: Lsn,
    pub retired: Lsn,
    pub step: u32,
    /// Qual vetor de resumo do passo. Zero é a cena.
    pub slot: u16,
}

impl Row {
    pub(crate) fn visible(&self, at: Lsn) -> bool {
        self.born <= at && at < self.retired
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Page {
    pub data: Arc<Data>,
    pub rows: Arc<Vec<Row>>,
    pub inverse: Arc<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub(crate) struct Collection {
    pub dim: usize,
    pub dtype: Dtype,
    pub metric: Metric,
    pub pages: Vec<Page>,
}

impl Collection {
    pub(crate) fn new(spec: &EpochSpec) -> Self {
        Self {
            dim: spec.latent_dim as usize,
            dtype: spec.dtype,
            metric: spec.metric,
            pages: Vec::new(),
        }
    }

    pub(crate) fn same_space(&self, spec: &EpochSpec) -> bool {
        (self.dim, self.dtype, self.metric) == (spec.latent_dim as usize, spec.dtype, spec.metric)
    }

    pub(crate) fn len(&self) -> usize {
        self.pages.iter().map(|p| p.rows.len()).sum()
    }

    /// Bytes de vetores, sem contar a identificação de cada um.
    pub(crate) fn vector_bytes(&self) -> usize {
        self.len() * self.dim * self.dtype.size()
    }

    /// Confere tudo antes de pôr qualquer coisa: ou entra o bloco, ou nada.
    pub(crate) fn insert(
        &mut self,
        born: Lsn,
        block: &BlockRef,
        steps: &[StepData],
        stride: u32,
    ) -> Result<u64> {
        let bytes = self.dim * self.dtype.size();
        let chosen = |s: &&StepData| s.step_index.is_multiple_of(stride) && !s.is_gap();
        let mut expected = block.steps();
        for s in steps {
            let place = || format!("trajetória {}, passo {}", block.trajectory, s.step_index);
            if !expected.contains(&s.step_index) {
                return Err(Error::Invalid(format!(
                    "{}: passo repetido, fora de ordem ou fora do bloco",
                    place()
                )));
            }
            expected.start = s.step_index + 1;
            if !chosen(&s) {
                continue;
            }
            let n = s.summary.len() / bytes;
            if n == 0 || n > usize::from(u16::MAX) || s.summary.len() % bytes != 0 {
                return Err(Error::Invalid(format!(
                    "{}: o resumo tem {} bytes, e cada vetor tem {bytes}",
                    place(),
                    s.summary.len()
                )));
            }
            if !finite(self.dtype, &s.summary) {
                return Err(Error::NonFinite(format!("resumo da {}", place())));
            }
        }
        let mut added = 0;
        for s in steps.iter().filter(chosen) {
            for (slot, vector) in s.summary.chunks_exact(bytes).enumerate() {
                let row = Row {
                    trajectory: block.trajectory,
                    born,
                    retired: NEVER,
                    step: s.step_index,
                    slot: slot as u16,
                };
                self.push(row, vector);
                added += 1;
            }
        }
        Ok(added)
    }

    fn push(&mut self, row: Row, vector: &[u8]) {
        if self.pages.last().is_none_or(|p| p.rows.len() == PAGE) {
            let n = PAGE * self.dim;
            self.pages.push(Page {
                data: Arc::new(match self.dtype {
                    Dtype::Bf16 => Data::Bf16(Vec::with_capacity(n)),
                    Dtype::F16 => Data::F16(Vec::with_capacity(n)),
                    Dtype::F32 => Data::F32(Vec::with_capacity(n)),
                }),
                rows: Arc::new(Vec::with_capacity(PAGE)),
                inverse: Arc::new(Vec::with_capacity(PAGE)),
            });
        }
        let page = self.pages.last_mut().expect("acabou de ser criada");
        let data = Arc::make_mut(&mut page.data);
        let pairs = || {
            vector
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
        };
        match data {
            Data::Bf16(v) => v.extend(pairs()),
            Data::F16(v) => v.extend(pairs().map(half::f16::from_bits)),
            Data::F32(v) => v.extend(
                vector
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            ),
        }
        let inverse = match self.metric {
            Metric::Cosine => data.inverse_norm(page.rows.len(), self.dim),
            Metric::L2 => 0.0,
        };
        Arc::make_mut(&mut page.rows).push(row);
        Arc::make_mut(&mut page.inverse).push(inverse);
    }

    /// Marca a saída. Quem lê uma versão anterior do catálogo continua vendo.
    pub(crate) fn retire(&mut self, at: Lsn, trajectory: TrajectoryId, steps: &Range<u32>) -> u64 {
        let hit = |r: &Row| r.trajectory == trajectory && steps.contains(&r.step) && r.retired > at;
        let mut n = 0;
        for p in &mut self.pages {
            if p.rows.iter().any(hit) {
                for r in Arc::make_mut(&mut p.rows).iter_mut().filter(|r| hit(r)) {
                    r.retired = at;
                    n += 1;
                }
            }
        }
        n
    }

    /// Tira da memória os vetores que `keep` recusar. Só copia as páginas que mudam.
    pub(crate) fn keep(&mut self, keep: impl Fn(&Row) -> bool) -> u64 {
        let before = self.len();
        let dim = self.dim;
        for p in &mut self.pages {
            if p.rows.iter().all(&keep) {
                continue;
            }
            let stay: Vec<usize> = (0..p.rows.len()).filter(|&i| keep(&p.rows[i])).collect();
            *p = Page {
                data: Arc::new(p.data.select(&stay, dim)),
                rows: Arc::new(stay.iter().map(|&i| p.rows[i]).collect()),
                inverse: Arc::new(stay.iter().map(|&i| p.inverse[i]).collect()),
            };
        }
        self.pages.retain(|p| !p.rows.is_empty());
        (before - self.len()) as u64
    }
}

fn finite(dtype: Dtype, v: &[u8]) -> bool {
    match dtype {
        Dtype::Bf16 => v
            .chunks_exact(2)
            .all(|b| b[1] & 0x7f != 0x7f || b[0] & 0x80 == 0),
        Dtype::F16 => v.chunks_exact(2).all(|b| b[1] & 0x7c != 0x7c),
        Dtype::F32 => v
            .chunks_exact(4)
            .all(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_finite()),
    }
}
