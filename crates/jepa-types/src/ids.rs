//! Identidades. São tipos diferentes para que uma não entre no lugar da outra.

use std::fmt;

macro_rules! id {
    ($(#[$doc:meta])* $nome:ident($t:ty)) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
        pub struct $nome(pub $t);

        impl fmt::Display for $nome {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(f)
            }
        }
    };
}

id!(
    /// Posição no log. O primeiro registro é o 1; 0 quer dizer "antes de tudo".
    /// A versão do catálogo é o LSN do último evento aplicado.
    Lsn(u64)
);
id!(
    /// Trajetória. Dada pelo banco, em sequência, a partir de 1.
    TrajectoryId(u64)
);
id!(
    /// Arquivo de blocos. Dado pelo banco, em sequência, a partir de 1.
    ShardId(u64)
);
id!(
    /// Versão do espaço latente. Dada pelo banco, a partir de 1.
    EpochId(u32)
);
id!(
    /// Conjunto de modelos que produziu previsões. Dado pelo banco, a partir de 1;
    /// 0 quer dizer "nenhum".
    BundleId(u32)
);

impl Lsn {
    pub const ZERO: Lsn = Lsn(0);

    pub fn next(self) -> Lsn {
        Lsn(self.0 + 1)
    }
}

/// Identidade de um bloco: 48 bits de milissegundos e 80 de acaso, como um ULID.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BlockId(pub [u8; 16]);

impl BlockId {
    pub fn new(wall_us: i64, acaso: [u8; 10]) -> Self {
        let ms = (wall_us.max(0) / 1000) as u64;
        let mut b = [0u8; 16];
        b[..6].copy_from_slice(&ms.to_be_bytes()[2..]);
        b[6..].copy_from_slice(&acaso);
        Self(b)
    }
}

impl fmt::Display for BlockId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

impl fmt::Debug for BlockId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
