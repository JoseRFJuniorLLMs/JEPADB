//! A entrada do JEPADB: a fila que recebe os passos e o vigia que os avalia.
//!
//! - [`queue`]: valida, junta em blocos e confirma em grupo. Tem teto, e diz
//!   quando encheu. Reenviar não duplica.
//! - [`watchdog`]: mede o que já foi gravado e marca o que perdeu a utilidade.
//!   Não segura a gravação.
//!
//! Os dois falam com o banco por [`Store`].

pub mod queue;
mod rng;
pub mod store;
pub mod watchdog;

pub use queue::{
    Ack, Ingest, IngestConfig, IngestStatus, IngestWorker, Ticket, TrackSpec, TrackWriter, Writer,
};
pub use store::{Committed, NewBlock, Store};
pub use watchdog::{Watchdog, WatchdogConfig, WatchdogReport, WatchdogWorker};
