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

macro_rules! ulid {
    ($(#[$doc:meta])* $nome:ident) => {
        $(#[$doc])*
        ///
        /// 48 bits de milissegundos e 80 de acaso, como um ULID: quem cria não
        /// precisa perguntar a ninguém qual é o próximo, e um arquivo que sobrou
        /// de uma queda nunca tem o nome do seguinte.
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
        pub struct $nome(pub [u8; 16]);

        impl $nome {
            pub fn new(wall_us: i64, acaso: [u8; 10]) -> Self {
                let ms = (wall_us.max(0) / 1000) as u64;
                let mut b = [0u8; 16];
                b[..6].copy_from_slice(&ms.to_be_bytes()[2..]);
                b[6..].copy_from_slice(&acaso);
                Self(b)
            }

            /// Lê os 32 dígitos hexadecimais que o `Display` escreve.
            pub fn parse(s: &str) -> Option<Self> {
                let s = s.as_bytes();
                if s.len() != 32 || s.iter().any(|c| !matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
                    return None;
                }
                let d = |c: u8| if c <= b'9' { c - b'0' } else { c - b'a' + 10 };
                let mut b = [0u8; 16];
                for (b, par) in b.iter_mut().zip(s.chunks_exact(2)) {
                    *b = d(par[0]) << 4 | d(par[1]);
                }
                Some(Self(b))
            }
        }

        impl fmt::Display for $nome {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
            }
        }

        impl fmt::Debug for $nome {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Display::fmt(self, f)
            }
        }
    };
}

ulid!(
    /// Identidade de um bloco.
    BlockId
);
ulid!(
    /// Identidade de um arquivo de blocos.
    ShardId
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ulid_ordena_no_tempo_e_volta_do_texto() {
        let a = BlockId::new(1_700_000_000_000_000, [255; 10]);
        let b = BlockId::new(1_700_000_000_001_000, [0; 10]);
        assert!(a < b && a.to_string() < b.to_string());
        assert_eq!(BlockId::parse(&a.to_string()), Some(a));
        for ruim in ["", "xx", &"g".repeat(32), &"A".repeat(32), &"é".repeat(16)] {
            assert_eq!(BlockId::parse(ruim), None);
        }
    }
}
