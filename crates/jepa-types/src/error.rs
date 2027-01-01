//! O erro do JEPADB. Cada variante tem um código estável, que é o que o cliente
//! compara; o texto é para gente e pode mudar.

use crate::ids::{Lsn, TrajectoryId};
use std::fmt;
use std::io;

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// É `Clone` porque um commit junta vários pedidos, e a mesma falha volta para
/// todos eles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// O sistema operacional recusou a operação.
    Io {
        what: String,
        kind: io::ErrorKind,
        detail: String,
    },
    /// O que está gravado não é o que foi confirmado. Nunca se conserta sozinho.
    Corrupt(String),
    /// Formato ou versão que este programa não conhece.
    Format(String),
    /// Épocas ou papéis diferentes, sem adaptador aprovado.
    SpaceMismatch(String),
    /// Fila cheia. Nada foi aceito; tente de novo depois deste tempo.
    Busy {
        retry_after_ms: u64,
    },
    TooLarge {
        what: String,
        got: u64,
        max: u64,
    },
    /// O pedido está errado, e repetir não adianta.
    Invalid(String),
    /// NaN ou infinito onde a fonte não pediu para aceitar.
    NonFinite(String),
    NotFound(String),
    /// Já existe, e com outro conteúdo.
    Conflict(String),
    /// Outro escritor assumiu a trajetória.
    Fenced {
        trajectory: TrajectoryId,
        token: u64,
        current: u64,
    },
    /// Uma escrita falhou de um jeito que não dá para saber o que ficou no disco.
    /// As leituras continuam; para voltar a escrever, reabra o banco.
    ReadOnly(String),
    /// Outro processo está com o banco aberto.
    Locked(String),
    /// A chave da trajetória foi destruída. Os dados não voltam.
    Shredded(TrajectoryId),
    /// A chave da trajetória não está aqui, e não há registro de que foi destruída.
    KeyMissing(TrajectoryId),
    /// O passo reconstruído não é o que foi gravado.
    ReconMismatch(String),
    /// O formato prevê, mas esta versão não faz.
    Unsupported(String),
    /// O índice ou a vista está atrás do LSN pedido.
    Stale {
        at: Lsn,
        wanted: Lsn,
    },
}

impl Error {
    /// O código que vai para o cliente.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Io { kind, .. } if *kind == io::ErrorKind::StorageFull => "JEPA_E_DISK_FULL",
            Self::Io { .. } => "JEPA_E_IO",
            Self::Corrupt(_) => "JEPA_E_CORRUPT",
            Self::Format(_) => "JEPA_E_FORMAT",
            Self::SpaceMismatch(_) => "JEPA_E_SPACE_MISMATCH",
            Self::Busy { .. } => "JEPA_E_BUSY",
            Self::TooLarge { .. } => "JEPA_E_TOO_LARGE",
            Self::Invalid(_) => "JEPA_E_INVALID",
            Self::NonFinite(_) => "JEPA_E_NON_FINITE",
            Self::NotFound(_) => "JEPA_E_NOT_FOUND",
            Self::Conflict(_) => "JEPA_E_CONFLICT",
            Self::Fenced { .. } => "JEPA_E_FENCED",
            Self::ReadOnly(_) => "JEPA_E_READ_ONLY",
            Self::Locked(_) => "JEPA_E_LOCKED",
            Self::Shredded(_) => "JEPA_E_SHREDDED",
            Self::KeyMissing(_) => "JEPA_E_KEY_MISSING",
            Self::ReconMismatch(_) => "JEPA_E_RECON_MISMATCH",
            Self::Unsupported(_) => "JEPA_E_UNSUPPORTED",
            Self::Stale { .. } => "JEPA_E_STALE",
        }
    }

    pub fn io(what: impl Into<String>, e: &io::Error) -> Self {
        Self::Io {
            what: what.into(),
            kind: e.kind(),
            detail: e.to_string(),
        }
    }

    pub fn too_large(what: impl Into<String>, got: u64, max: u64) -> Self {
        Self::TooLarge {
            what: what.into(),
            got,
            max,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: ", self.code())?;
        match self {
            Self::Io { what, detail, .. } => write!(f, "{what}: {detail}"),
            Self::Corrupt(s)
            | Self::Format(s)
            | Self::SpaceMismatch(s)
            | Self::Invalid(s)
            | Self::NonFinite(s)
            | Self::NotFound(s)
            | Self::Conflict(s)
            | Self::ReadOnly(s)
            | Self::Locked(s)
            | Self::ReconMismatch(s)
            | Self::Unsupported(s) => f.write_str(s),
            Self::Busy { retry_after_ms } => {
                write!(f, "fila cheia, tente de novo em {retry_after_ms} ms")
            }
            Self::TooLarge { what, got, max } => write!(f, "{what}: {got} passa do teto de {max}"),
            Self::Fenced {
                trajectory,
                token,
                current,
            } => write!(
                f,
                "a trajetória {trajectory} tem outro escritor (seu número é {token}, o atual é {current})"
            ),
            Self::Shredded(t) => write!(f, "a chave da trajetória {t} foi destruída"),
            Self::KeyMissing(t) => write!(f, "falta a chave da trajetória {t}"),
            Self::Stale { at, wanted } => write!(f, "está no LSN {at}, e foi pedido o {wanted}"),
        }
    }
}

impl std::error::Error for Error {}

/// Põe o contexto em um erro do sistema operacional.
pub trait IoContext<T> {
    fn ctx(self, what: impl FnOnce() -> String) -> Result<T>;
}

impl<T> IoContext<T> for io::Result<T> {
    fn ctx(self, what: impl FnOnce() -> String) -> Result<T> {
        self.map_err(|e| Error::io(what(), &e))
    }
}
