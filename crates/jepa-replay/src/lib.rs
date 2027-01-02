//! Sorteio de janelas de treino do JEPADB (SPEC-007).
//!
//! Recebe trechos de trajetória e sinais do treinador, e devolve lotes de
//! janelas com a chance real de cada uma e o peso que corrige o viés. Não abre
//! arquivo, não usa rede e não roda rede neural.
//!
//! O padrão é sortear por igual, [`ReplayPolicy::uniform`]. A prioridade,
//! [`ReplayPolicy::jepadb`], é experimental: no experimento de valor ela empatou com
//! o sorteio por igual (`experimentos/valor/RESULTADO.md`).
//!
//! No banco, a tabela sai do catálogo: [`ReplayTable::from_catalog`]. Dá para
//! montar uma à mão, como aqui:
//!
//! ```
//! use jepa_replay::*;
//! use jepa_types::{EpochId, Lsn, Role, TrajectoryId};
//!
//! let space = SpaceKey { epoch: EpochId(1), role: Role::Shared };
//! let trecho = SegmentInput {
//!     space,
//!     trajectory: TrajectoryId(7),
//!     source: SourceId(1),
//!     first_step: 0,
//!     step_count: 100,
//!     born_lsn: Lsn(10),
//!     eligible: true,
//!     imagined: false,
//!     has_media: true,
//!     missing_steps: vec![],
//! };
//! // Janelas de 2 passos: 1 de contexto e 1 para prever.
//! let tabela = ReplayTable::build(space, Lsn(10), ReplayPolicy::uniform(2, 1), &[trecho], None, &[])?;
//! let lote = tabela.draw(Seed::from(42), 0, 32)?;
//! assert_eq!(lote.draws.len(), 32);
//! # Ok::<(), jepa_types::Error>(())
//! ```

mod catalog;
mod draw;
mod input;
mod policy;
mod table;

pub use catalog::signals_in;
pub use draw::{Batch, Draw, Seed, MAX_BATCH};
pub use input::{AnchorRange, SegmentInput, SignalBlock, SpaceKey};
pub use jepa_catalog::{SignalKey, SourceId};
pub use policy::{Delivery, Mix, PriorityRule, ReplayPolicy, Target, SHARE_TOTAL};
pub use table::{Component, ReplayTable, Signals, TableReport, WindowRef};
