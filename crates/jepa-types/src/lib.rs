//! O que todas as crates do JEPADB dividem: identidades, espaço latente, erros,
//! codificação binária e as interfaces entre as partes.
//!
//! Esta crate não abre arquivo nem conhece formato em disco. Quem implementa
//! cada interface está dito nela.

pub mod contracts;
pub mod error;
pub mod ids;
pub mod io;
pub mod limits;
pub mod space;
pub mod step;
pub mod wire;

pub use contracts::{
    BlockAddr, BlockCipher, BlockReader, BlockRef, BlockStore, EventLog, LogRecord, ShardKey, Want,
};
pub use error::{Error, Result};
pub use ids::{BlockId, BundleId, EpochId, Lsn, ShardId, TrajectoryId};
pub use io::Env;
pub use space::{BundleSpec, Dtype, EncoderId, EpochSpec, Metric, Normalization, Role};
pub use step::{NonFinite, StepData, StepInput};
