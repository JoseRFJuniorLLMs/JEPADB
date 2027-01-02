//! Os bytes do JEPADB: bloco latente e shard (SPEC-003).
//!
//! Esta crate transforma passos em bytes e bytes em passos. Não abre arquivo,
//! não tem chave e não decide o que existe: quem decide é o log.
//!
//! Regras de toda leitura aqui: número little-endian por deslocamento
//! (JEPA-0003-R1); soma, limite e campo reservado conferidos antes de alocar ou
//! usar um tamanho lido (JEPA-0003-R2); versão desconhecida é erro
//! (JEPA-0003-R3). Dado malformado dá erro, nunca pânico.
//!
//! O codec com previsão (`DELTA_COPY`, `DELTA_PRED`, SQ4) espera a decisão do
//! experimento de valor (JEPA-0010-R1). Por ora só há `ABS`.

pub mod block;
pub mod builder;
mod bytes;
mod cipher;
pub mod header;
pub mod levels;
pub mod num;
pub mod order;
pub mod shard;

pub use block::{Block, BlockHead, Step};
pub use builder::{BlockBuilder, BlockSpec, EncodedBlock};
pub use header::{BlockHeader, StepEntry, BLOCK_HEADER_LEN};
pub use order::PatchOrder;
pub use shard::{Footer, ShardHeader, Trailer};

use jepa_types::Error;

pub(crate) fn corrupt(what: &str, detail: impl std::fmt::Display) -> Error {
    Error::Corrupt(format!("{what}: {detail}"))
}

pub(crate) fn unknown(what: &str, detail: impl std::fmt::Display) -> Error {
    Error::Format(format!("{what}: {detail}"))
}

pub(crate) fn invalid(what: &str, detail: impl std::fmt::Display) -> Error {
    Error::Invalid(format!("{what}: {detail}"))
}
