//! O espaço latente: o que precisa ser igual para dois vetores se compararem.

use crate::error::{Error, Result};
use crate::limits::{MAX_LATENT_DIM, MAX_NAME_BYTES, MAX_PATCHES};
use crate::wire::{Dec, Enc};

macro_rules! codigo {
    ($(#[$doc:meta])* $nome:ident { $($(#[$d:meta])* $v:ident = $n:literal => $s:literal),+ $(,)? }) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(u8)]
        pub enum $nome { $($(#[$d])* $v = $n),+ }

        impl $nome {
            pub const ALL: &'static [Self] = &[$(Self::$v),+];

            pub fn code(self) -> u8 {
                self as u8
            }
            pub fn from_code(n: u8) -> Result<Self> {
                match n {
                    $($n => Ok(Self::$v),)+
                    _ => Err(Error::Format(format!(concat!(stringify!($nome), " desconhecido: {}"), n))),
                }
            }
            pub fn name(self) -> &'static str {
                match self { $(Self::$v => $s),+ }
            }
            pub fn from_name(s: &str) -> Result<Self> {
                match s {
                    $($s => Ok(Self::$v),)+
                    _ => Err(Error::Invalid(format!(concat!(stringify!($nome), " desconhecido: {}"), s))),
                }
            }
        }

        impl std::fmt::Display for $nome {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.name())
            }
        }
    };
}

codigo!(
    /// Como cada número do vetor é guardado.
    Dtype {
        /// Os 16 bits altos do binary32. Não é o binary16 do IEEE.
        Bf16 = 1 => "bf16",
        F16 = 2 => "f16",
        F32 = 3 => "f32",
    }
);
codigo!(
    /// Qual *encoder* produziu o vetor.
    Role { Context = 0 => "context", Target = 1 => "target", Shared = 2 => "shared" }
);
codigo!(Normalization { None = 0 => "none", LayerNorm = 1 => "layer_norm", L2 = 2 => "l2" });
codigo!(Metric { Cosine = 0 => "cosine", L2 = 1 => "l2" });

impl Dtype {
    pub fn size(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Um *encoder*, conhecido pelo *hash* dos pesos e nunca pelo nome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderId {
    pub weights_sha256: [u8; 32],
    /// Como está na fonte, por exemplo `CC-BY-NC-4.0`.
    pub license: String,
    /// De qual *encoder* esta média móvel veio.
    pub ema_of: Option<[u8; 32]>,
}

/// O contrato de uma época. O ID é dado pelo catálogo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpochSpec {
    pub context_encoder: EncoderId,
    /// Igual ao de contexto quando há um *encoder* só: aí o papel é `shared`.
    pub target_encoder: EncoderId,
    pub preprocess_sha256: [u8; 32],
    pub normalization: Normalization,
    pub latent_dim: u32,
    /// Linhas e colunas da grade de *patches*.
    pub grid: (u16, u16),
    /// Tempo, altura e largura de cada *patch*.
    pub tubelet: (u16, u16, u16),
    pub dtype: Dtype,
    pub metric: Metric,
    /// Se blocos desta época podem ser comprimidos com perda.
    pub lossy_allowed: bool,
}

/// Os modelos que usam uma época. Trocar o preditor não muda a época.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleSpec {
    pub predictor_sha256: Option<[u8; 32]>,
    pub runtime_sha256: Option<[u8; 32]>,
    pub action_schema_sha256: Option<[u8; 32]>,
    /// Quem deu o custo de cada estado. Custos de críticos diferentes não se
    /// comparam.
    pub critic_sha256: Option<[u8; 32]>,
    pub max_horizon: u16,
}

impl EncoderId {
    fn encode(&self, e: &mut Enc) {
        e.raw(&self.weights_sha256).str(&self.license);
        e.opt(self.ema_of, |e, h| {
            e.raw(&h);
        });
    }
    fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            weights_sha256: d.array()?,
            license: d.str()?.to_owned(),
            ema_of: d.opt(|d| d.array())?,
        })
    }
}

impl EpochSpec {
    pub fn num_patches(&self) -> u32 {
        self.grid.0 as u32 * self.grid.1 as u32
    }

    /// Bytes de um vetor.
    pub fn vector_bytes(&self) -> usize {
        self.latent_dim as usize * self.dtype.size()
    }

    /// Bytes de um passo inteiro, sem nenhum *patch* ausente.
    pub fn step_bytes(&self) -> usize {
        self.num_patches() as usize * self.vector_bytes()
    }

    pub fn validate(&self) -> Result<()> {
        let n = self.num_patches();
        if n == 0 || n > MAX_PATCHES {
            return Err(Error::Invalid(format!(
                "a grade {}x{} tem {n} patches; o permitido é de 1 a {MAX_PATCHES}",
                self.grid.0, self.grid.1
            )));
        }
        if self.latent_dim == 0 || self.latent_dim > MAX_LATENT_DIM {
            return Err(Error::Invalid(format!(
                "latent_dim {} fora de 1 a {MAX_LATENT_DIM}",
                self.latent_dim
            )));
        }
        for e in [&self.context_encoder, &self.target_encoder] {
            if e.license.is_empty() || e.license.len() > MAX_NAME_BYTES {
                return Err(Error::Invalid("diga a licença do encoder".into()));
            }
        }
        Ok(())
    }

    /// A identidade do espaço: o que muda o significado dos números. A licença e
    /// a permissão de perda ficam de fora, porque não mudam.
    pub fn fingerprint(&self) -> [u8; 32] {
        let mut e = Enc::new();
        e.raw(b"jepadb.epoch.v1\0");
        e.raw(&self.context_encoder.weights_sha256);
        e.raw(&self.target_encoder.weights_sha256);
        e.raw(&self.preprocess_sha256);
        self.geometry(&mut e);
        *blake3::hash(e.as_slice()).as_bytes()
    }

    fn geometry(&self, e: &mut Enc) {
        e.u8(self.normalization.code())
            .u32(self.latent_dim)
            .u16(self.grid.0)
            .u16(self.grid.1)
            .u16(self.tubelet.0)
            .u16(self.tubelet.1)
            .u16(self.tubelet.2)
            .u8(self.dtype.code())
            .u8(self.metric.code());
    }

    pub fn encode(&self, e: &mut Enc) {
        self.context_encoder.encode(e);
        self.target_encoder.encode(e);
        e.raw(&self.preprocess_sha256);
        self.geometry(e);
        e.bool(self.lossy_allowed);
    }

    pub fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            context_encoder: EncoderId::decode(d)?,
            target_encoder: EncoderId::decode(d)?,
            preprocess_sha256: d.array()?,
            normalization: Normalization::from_code(d.u8()?)?,
            latent_dim: d.u32()?,
            grid: (d.u16()?, d.u16()?),
            tubelet: (d.u16()?, d.u16()?, d.u16()?),
            dtype: Dtype::from_code(d.u8()?)?,
            metric: Metric::from_code(d.u8()?)?,
            lossy_allowed: d.bool()?,
        })
    }
}

impl BundleSpec {
    pub fn encode(&self, e: &mut Enc) {
        for h in [
            self.predictor_sha256,
            self.runtime_sha256,
            self.action_schema_sha256,
            self.critic_sha256,
        ] {
            e.opt(h, |e, h| {
                e.raw(&h);
            });
        }
        e.u16(self.max_horizon);
    }
    pub fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            predictor_sha256: d.opt(|d| d.array())?,
            runtime_sha256: d.opt(|d| d.array())?,
            action_schema_sha256: d.opt(|d| d.array())?,
            critic_sha256: d.opt(|d| d.array())?,
            max_horizon: d.u16()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> EpochSpec {
        let enc = EncoderId {
            weights_sha256: [7; 32],
            license: "CC-BY-NC-4.0".into(),
            ema_of: Some([8; 32]),
        };
        EpochSpec {
            context_encoder: enc.clone(),
            target_encoder: enc,
            preprocess_sha256: [1; 32],
            normalization: Normalization::LayerNorm,
            latent_dim: 1024,
            grid: (16, 16),
            tubelet: (1, 16, 16),
            dtype: Dtype::F16,
            metric: Metric::Cosine,
            lossy_allowed: false,
        }
    }

    #[test]
    fn jepa_0005_r2_a_epoca_e_o_hash_e_nao_o_nome() {
        let a = spec();
        let mut e = Enc::new();
        a.encode(&mut e);
        let v = e.into_vec();
        let mut d = Dec::new(&v, "época");
        assert_eq!(EpochSpec::decode(&mut d).unwrap(), a);
        d.finish().unwrap();
        assert_eq!(a.step_bytes(), 524_288);

        let mut outro_peso = a.clone();
        outro_peso.target_encoder.weights_sha256[0] ^= 1;
        assert_ne!(a.fingerprint(), outro_peso.fingerprint());
        let mut outra_licenca = a.clone();
        outra_licenca.context_encoder.license = "MIT".into();
        assert_eq!(a.fingerprint(), outra_licenca.fingerprint());
    }

    #[test]
    fn grade_e_dimensao_fora_do_limite() {
        for (grid, dim) in [((0, 4), 8), ((256, 256), 8), ((2, 2), 0), ((2, 2), 65_537)] {
            let s = EpochSpec {
                grid,
                latent_dim: dim,
                ..spec()
            };
            assert_eq!(s.validate().unwrap_err().code(), "JEPA_E_INVALID");
        }
        spec().validate().unwrap();
    }
}
