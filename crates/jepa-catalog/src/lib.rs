//! O catálogo do JEPADB: o que existe, onde está, de que espaço é e se presta.
//!
//! - [`Event`]: cada mudança. Um registro do log leva um ou mais, e vale inteiro.
//! - [`Snapshot`]: o catálogo em um instante. Imutável; clonar copia ponteiros.
//! - [`Draft`]: a próxima transação, validada enquanto se monta.
//! - [`Snapshot::open`]: refaz tudo a partir do log, com ou sem *checkpoint*.
//! - [`adapter`]: os adaptadores entre épocas, e as regras para usá-los.
//!
//! Esta crate não abre arquivo, não lê relógio e não sorteia. Quem grava,
//! sincroniza e publica é o `jepa-engine`.

pub mod adapter;
pub mod algebra;
mod checkpoint;
mod cow;
mod draft;
mod event;
mod health;
mod ids;
mod snapshot;

pub use checkpoint::OpenReport;
pub use cow::{CowMap, Iter};
pub use draft::{Draft, Prepared};
pub use event::{
    decode_record, encode_record, read_event, AdapterEvaluation, AdapterKind, AdapterSpec, Anchor,
    AnchorSet, Annotation, CommittedBlock, Delivery, DomainRecall, EpochCheck, Event, Media,
    Origin, Sealed, Signal, SignalKey, SourceSpec, Split, TrajectorySpec, RECORD_KIND,
};
pub use health::{Actor, Baseline, Decision, Health, Metrics, Reason, Reasons, StepRange};
pub use ids::{AdapterId, AnchorSetId, EventRef, SourceId, TrackKey};
pub use snapshot::*;
