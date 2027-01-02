//! O log do JEPADB, que é o único ponto de commit, e as chaves por trajetória.
//!
//! - [`Log`]: registros numerados, conferidos e encadeados, em arquivos que só
//!   crescem. Implementa [`jepa_types::EventLog`].
//! - [`KeyStore`]: uma chave por trajetória. Destruir a chave é apagar os dados.
//!
//! Escrito do zero. As regras de cauda, de `fsync` e de chave vêm do que o
//! HeraclitusDB aprendeu em produção; ver a SPEC-008.

mod frame;
mod keys;
mod log;
mod mark;
mod segment;

pub use keys::{KeyStore, KeyStoreReport, MasterKey, Names, TrajectoryCipher};
pub use log::{Log, LogOptions, LogReport, OpenReport, TailCut};
