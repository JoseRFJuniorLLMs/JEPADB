//! O que a ingestão e o vigia precisam do motor.
//!
//! Quem implementa é o `jepa-engine`. Ficar atrás desta interface deixa a fila e o
//! vigia serem testados sem disco nenhum.

use jepa_catalog::{Draft, Snapshot};
use jepa_format::EncodedBlock;
use jepa_types::{BlockCipher, BlockReader, BlockRef, Lsn, Result, TrajectoryId};
use std::sync::Arc;

/// Um bloco pronto para gravar, e de quem ele é.
#[derive(Debug, Clone)]
pub struct NewBlock {
    pub block: EncodedBlock,
    pub writer_token: u64,
}

/// Um bloco confirmado no disco.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Committed {
    pub lsn: Lsn,
    pub block: BlockRef,
}

/// Uma mudança no catálogo. Pode ser chamada de novo sobre outro rascunho.
pub type Change<'a> = &'a mut dyn FnMut(&mut Draft) -> Result<()>;

/// O banco, visto de quem grava.
pub trait Store: BlockReader {
    /// O catálogo mais novo que já está no disco.
    fn snapshot(&self) -> Arc<Snapshot>;

    /// Muda o catálogo. Volta quando a mudança está no disco, ou quando se viu que
    /// não havia o que mudar.
    fn update(&self, change: Change<'_>) -> Result<()>;

    /// Grava blocos e os confirma em um evento só. Um resultado por bloco, na
    /// ordem: um bloco recusado não leva os outros.
    fn commit(&self, blocks: Vec<NewBlock>) -> Vec<Result<Committed>>;

    /// A cifra de uma trajetória; `None` se ela é gravada em claro.
    fn cipher(&self, trajectory: TrajectoryId) -> Result<Option<Arc<dyn BlockCipher>>>;
}
