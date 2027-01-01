//! O que a entrada e o vigia usam do banco.
//!
//! É o [`Engine`]. A interface existe para os testes poderem travar uma leitura ou
//! falhar uma gravação na hora que interessa.

use jepa_catalog::{Draft, Snapshot};
use jepa_engine::Engine;
pub use jepa_engine::{Committed, NewBlock};
use jepa_types::{BlockCipher, BlockReader, Result, TrajectoryId};
use std::sync::Arc;

/// Uma mudança no catálogo.
pub type Change<'a> = &'a mut dyn FnMut(&mut Draft) -> Result<()>;

/// O banco, visto de quem grava. Cada função é a de mesmo nome do [`Engine`].
pub trait Store: BlockReader {
    fn snapshot(&self) -> Arc<Snapshot>;
    fn update(&self, change: Change<'_>) -> Result<()>;
    fn commit(&self, blocks: Vec<NewBlock>) -> Vec<Result<Committed>>;
    fn cipher(&self, trajectory: TrajectoryId) -> Result<Option<Arc<dyn BlockCipher>>>;
}

impl Store for Engine {
    fn snapshot(&self) -> Arc<Snapshot> {
        self.snapshot()
    }
    fn update(&self, change: Change<'_>) -> Result<()> {
        self.update(|d| change(d))
    }
    fn commit(&self, blocks: Vec<NewBlock>) -> Vec<Result<Committed>> {
        self.commit(blocks)
    }
    fn cipher(&self, trajectory: TrajectoryId) -> Result<Option<Arc<dyn BlockCipher>>> {
        self.cipher(trajectory)
    }
}
