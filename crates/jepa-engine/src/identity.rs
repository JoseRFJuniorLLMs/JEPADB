//! Quem é este banco: o arquivo `JEPADB` na raiz da pasta.
//!
//! O número sorteado aqui entra no log, nas chaves e nos *checkpoints*. Um
//! arquivo de outro banco, copiado para cá, é recusado por ele.

use jepa_types::error::IoContext;
use jepa_types::io::Env;
use jepa_types::wire::{Dec, Enc};
use jepa_types::{Error, Result};
use std::path::Path;

const MAGIC: &[u8; 4] = b"JPDB";
const VERSION: u16 = 1;
const LEN: usize = 64;
const NAME: &str = "JEPADB";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Identity {
    pub db_id: [u8; 16],
    pub created_us: i64,
}

impl Identity {
    fn encode(&self) -> Vec<u8> {
        let mut e = Enc::new();
        e.raw(MAGIC).u16(VERSION).u16(0).raw(&self.db_id);
        e.i64(self.created_us);
        e.raw(&[0; LEN - 4 - 32]);
        let sum = crc32c::crc32c(e.as_slice());
        e.u32(sum);
        e.into_vec()
    }

    fn decode(b: &[u8]) -> Result<Self> {
        let mut d = Dec::new(b, "identidade do banco");
        if d.array::<4>()? != *MAGIC {
            return Err(Error::Format(
                "o arquivo JEPADB não é deste programa".into(),
            ));
        }
        let version = (d.u16()?, d.u16()?);
        if version != (VERSION, 0) {
            return Err(Error::Format(format!(
                "banco no formato {version:?}; este programa lê o {VERSION}"
            )));
        }
        if b.len() != LEN || crc32c::crc32c(&b[..LEN - 4]).to_le_bytes() != b[LEN - 4..] {
            return Err(Error::Corrupt("o arquivo JEPADB não confere".into()));
        }
        Ok(Self {
            db_id: d.array()?,
            created_us: d.i64()?,
        })
    }

    /// Lê a identidade, ou cria uma se a pasta não tem banco. O segundo valor diz
    /// se criou.
    ///
    /// É o primeiro arquivo a existir. Uma pasta com log e sem ele perdeu a
    /// identidade, e criar outra faria o log inteiro parecer de um estranho.
    pub fn open(env: &Env, dir: &Path, log: &Path) -> Result<(Self, bool)> {
        let path = dir.join(NAME);
        let what = || format!("ler {}", path.display());
        if env.fs.exists(&path).ctx(what)? {
            let b = env.read(&path, 4096).ctx(what)?;
            return Ok((Self::decode(&b)?, false));
        }
        if env.fs.exists(log).ctx(what)? {
            return Err(Error::Corrupt(format!(
                "{} tem um log, e falta o arquivo {NAME}",
                dir.display()
            )));
        }
        let novo = || format!("criar {}", path.display());
        let id = Self {
            db_id: env.random().ctx(novo)?,
            created_us: env.clock.wall_us(),
        };
        env.publish(&path, &id.encode()).ctx(novo)?;
        Ok((id, true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cada_bit_da_identidade_e_conferido() {
        let id = Identity {
            db_id: [7; 16],
            created_us: -3,
        };
        let b = id.encode();
        assert_eq!(b.len(), LEN);
        assert_eq!(Identity::decode(&b).unwrap(), id);
        for i in 0..LEN * 8 {
            let mut x = b.clone();
            x[i / 8] ^= 1 << (i % 8);
            assert!(Identity::decode(&x).is_err(), "bit {i}");
        }
        for n in 0..LEN {
            assert!(Identity::decode(&b[..n]).is_err(), "{n} bytes");
        }
    }
}
