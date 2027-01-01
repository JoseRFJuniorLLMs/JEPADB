//! A senha de acesso: uma por banco, num arquivo que só o dono lê.

use jepa_types::error::IoContext;
use jepa_types::{Env, Error, Result};
use std::fmt;
use std::path::{Path, PathBuf};

/// Nome do arquivo, dentro da pasta do banco.
pub const TOKEN_FILE: &str = "token";

/// Confere quem chama. Guarda só o *hash* da senha: nem um despejo da memória nem
/// um `Debug` esquecido num registro a mostram.
#[derive(Clone)]
pub struct Auth {
    hash: blake3::Hash,
}

impl fmt::Debug for Auth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Auth(..)")
    }
}

impl Auth {
    /// Lê a senha da pasta do banco, ou sorteia uma na primeira vez.
    pub fn open(env: &Env, dir: &Path) -> Result<Self> {
        let path: PathBuf = dir.join(TOKEN_FILE);
        let ctx = || format!("senha de acesso em {}", path.display());
        if !env.fs.exists(&path).ctx(ctx)? {
            let raw: [u8; 32] = env.random().ctx(ctx)?;
            let text: String = raw.iter().map(|b| format!("{b:02x}")).collect();
            env.publish(&path, text.as_bytes()).ctx(ctx)?;
        }
        let bytes = env.read(&path, 4096).ctx(ctx)?;
        let text = std::str::from_utf8(&bytes)
            .map(str::trim)
            .unwrap_or_default();
        if text.len() < 32 {
            return Err(Error::Invalid(format!(
                "{}: a senha precisa de ao menos 32 letras ou números; apague o arquivo para sortear outra",
                path.display()
            )));
        }
        Ok(Self::from_token(text))
    }

    pub fn from_token(token: &str) -> Self {
        Self {
            hash: blake3::hash(token.as_bytes()),
        }
    }

    /// `header` é o valor de `authorization`. O tempo da comparação não depende de
    /// quantas letras acertaram.
    pub fn allows(&self, header: Option<&[u8]>) -> bool {
        let token = header.and_then(|h| {
            h.strip_prefix(b"Bearer ")
                .or_else(|| h.strip_prefix(b"bearer "))
        });
        token.is_some_and(|t| blake3::hash(t) == self.hash)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jepa_testkit::{crash_everywhere, CrashPlan, Machine};

    #[test]
    fn a_senha_e_sorteada_uma_vez_e_confere() {
        let m = Machine::new(3);
        let (env, dir) = (m.env(), Path::new("/banco"));
        env.create_dir(dir).unwrap();
        let a = Auth::open(&env, dir).unwrap();
        let token = String::from_utf8(m.disk.peek(&dir.join(TOKEN_FILE)).unwrap()).unwrap();
        assert_eq!(token.len(), 64);
        let bearer = format!("Bearer {token}");
        assert!(a.allows(Some(bearer.as_bytes())));
        assert!(Auth::open(&env, dir)
            .unwrap()
            .allows(Some(bearer.as_bytes())));
        for bad in ["", "Bearer ", &token, &bearer[..70], &format!("{bearer} ")] {
            assert!(!a.allows(Some(bad.as_bytes())), "{bad}");
        }
        assert!(!a.allows(None));
        assert!(!format!("{a:?}").contains(&token[..8]));
        assert_ne!(Some(token.into_bytes()), {
            let m = Machine::new(4);
            m.env().create_dir(dir).unwrap();
            Auth::open(&m.env(), dir).unwrap();
            m.disk.peek(&dir.join(TOKEN_FILE))
        });
    }

    #[test]
    fn senha_curta_e_recusada() {
        let m = Machine::new(3);
        let env = m.env();
        env.create_dir(Path::new("/b")).unwrap();
        env.publish(Path::new("/b/token"), b"1234").unwrap();
        let e = Auth::open(&env, Path::new("/b")).unwrap_err();
        assert!(!e.to_string().contains("1234"), "{e}");
    }

    /// Uma queda ao criar não deixa o banco com meia senha.
    #[test]
    fn queda_ao_criar_a_senha() {
        let dir = Path::new("/b");
        crash_everywhere(
            &CrashPlan::default(),
            |m| {
                let env = m.env();
                let _ = env
                    .create_dir(dir)
                    .and_then(|()| Auth::open(&env, dir).map_err(std::io::Error::other));
            },
            |m, ()| {
                let env = m.env();
                env.create_dir(dir).map_err(|e| e.to_string())?;
                Auth::open(&env, dir).map(drop).map_err(|e| e.to_string())
            },
        )
        .unwrap();
    }
}
