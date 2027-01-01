//! As ordens, em JSON. Campo desconhecido é erro: um nome digitado errado não pode
//! passar calado.

use jepa_catalog::{Media, Origin, SignalKey};
use jepa_types::{
    BundleId, BundleSpec, Dtype, EncoderId, EpochId, EpochSpec, Error, Metric, NonFinite,
    Normalization, Result, Role, TrajectoryId,
};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Versão desta API. Não tem relação com a do formato em disco.
pub const API_VERSION: u64 = 1;

/// Lê uma ordem. Confere a versão antes de olhar o resto: uma ordem de outra
/// versão dá `JEPA_E_UNSUPPORTED`, e não um erro de campo que confunde.
pub fn parse<T: DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    let bad = |e: serde_json::Error| Error::Invalid(format!("ordem em JSON: {e}"));
    let mut v: Value = serde_json::from_slice(bytes).map_err(bad)?;
    let map = v
        .as_object_mut()
        .ok_or_else(|| Error::Invalid("a ordem precisa ser um objeto JSON".into()))?;
    match map.remove("v").and_then(|v| v.as_u64()) {
        Some(API_VERSION) => {}
        Some(n) => {
            return Err(Error::Unsupported(format!(
                "API versão {n}; este servidor fala a {API_VERSION}"
            )));
        }
        None => return Err(Error::Invalid("falta \"v\", a versão da API".into())),
    }
    serde_json::from_value(v).map_err(bad)
}

/// 32 bytes em hexadecimal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hash(pub [u8; 32]);

impl Serialize for Hash {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(
            &self
                .0
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
        )
    }
}

impl<'de> Deserialize<'de> for Hash {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        let wrong =
            || serde::de::Error::custom("esperava um sha256: 64 letras e números em hexadecimal");
        if s.len() != 64 || !s.is_ascii() {
            return Err(wrong());
        }
        let mut out = [0u8; 32];
        for (o, i) in out.iter_mut().zip((0..64).step_by(2)) {
            *o = u8::from_str_radix(&s[i..i + 2], 16).map_err(|_| wrong())?;
        }
        Ok(Self(out))
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Encoder {
    pub weights_sha256: Hash,
    pub license: String,
    #[serde(default)]
    pub ema_of: Option<Hash>,
}

impl From<Encoder> for EncoderId {
    fn from(e: Encoder) -> Self {
        Self {
            weights_sha256: e.weights_sha256.0,
            license: e.license,
            ema_of: e.ema_of.map(|h| h.0),
        }
    }
}

/// Registra a época, ou devolve a que já existe com a mesma identidade.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegisterEpoch {
    /// Só para gente ler. A identidade é o *hash* dos pesos.
    pub name: String,
    pub context_encoder: Encoder,
    /// Ausente: o mesmo do contexto, e o papel é `shared`.
    #[serde(default)]
    pub target_encoder: Option<Encoder>,
    pub preprocess_sha256: Hash,
    #[serde(default = "no_normalization")]
    pub normalization: String,
    pub dim: u32,
    pub grid: (u16, u16),
    #[serde(default = "one_image")]
    pub tubelet: (u16, u16, u16),
    pub dtype: String,
    #[serde(default = "cosine")]
    pub metric: String,
    #[serde(default)]
    pub lossy: bool,
}

fn no_normalization() -> String {
    "none".into()
}
fn cosine() -> String {
    "cosine".into()
}
fn one_image() -> (u16, u16, u16) {
    (1, 16, 16)
}

impl RegisterEpoch {
    pub fn spec(self) -> Result<EpochSpec> {
        let context: EncoderId = self.context_encoder.into();
        let spec = EpochSpec {
            target_encoder: self
                .target_encoder
                .map_or_else(|| context.clone(), Into::into),
            context_encoder: context,
            preprocess_sha256: self.preprocess_sha256.0,
            normalization: Normalization::from_name(&self.normalization)?,
            latent_dim: self.dim,
            grid: self.grid,
            tubelet: self.tubelet,
            dtype: Dtype::from_name(&self.dtype)?,
            metric: Metric::from_name(&self.metric)?,
            lossy_allowed: self.lossy,
        };
        spec.validate()?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegisterBundle {
    pub epoch: u32,
    #[serde(default)]
    pub predictor_sha256: Option<Hash>,
    #[serde(default)]
    pub runtime_sha256: Option<Hash>,
    #[serde(default)]
    pub action_schema_sha256: Option<Hash>,
    /// Quem calcula o custo de cada estado.
    #[serde(default)]
    pub critic_sha256: Option<Hash>,
    #[serde(default = "one")]
    pub max_horizon: u16,
}

fn one() -> u16 {
    1
}

impl RegisterBundle {
    pub fn spec(&self) -> BundleSpec {
        BundleSpec {
            predictor_sha256: self.predictor_sha256.map(|h| h.0),
            runtime_sha256: self.runtime_sha256.map(|h| h.0),
            action_schema_sha256: self.action_schema_sha256.map(|h| h.0),
            critic_sha256: self.critic_sha256.map(|h| h.0),
            max_horizon: self.max_horizon,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OriginName {
    #[default]
    Observed,
    Simulated,
    Imagined,
}

/// Abre uma trajetória e assume a escrita nela. Registra a fonte se for nova. Com
/// a mesma fonte e a mesma chave, devolve a que já existe e o próximo passo.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenTrajectory {
    pub source: String,
    #[serde(default = "no_domain")]
    pub domain: String,
    /// Só `true` deixa os dados em claro.
    #[serde(default)]
    pub without_people: bool,
    pub key: String,
    #[serde(default)]
    pub origin: OriginName,
    /// Trajetória e passo de onde a imaginada partiu.
    #[serde(default)]
    pub imagined_from: Option<(u64, u32)>,
    #[serde(default)]
    pub media: Option<String>,
    #[serde(default)]
    pub media_sha256: Option<Hash>,
}

fn no_domain() -> String {
    "geral".into()
}

impl OpenTrajectory {
    pub fn origin(&self) -> Result<Origin> {
        match (self.origin, self.imagined_from) {
            (OriginName::Imagined, from) => Ok(Origin::Imagined {
                from: from.map(|(t, s)| (TrajectoryId(t), s)),
            }),
            (_, Some(_)) => Err(Error::Invalid(
                "imagined_from só vale com origin \"imagined\"".into(),
            )),
            (OriginName::Observed, None) => Ok(Origin::Observed),
            (OriginName::Simulated, None) => Ok(Origin::Simulated),
        }
    }

    pub fn media(&self) -> Result<Option<Media>> {
        match (&self.media, self.media_sha256) {
            (None, Some(_)) => Err(Error::Invalid("media_sha256 sem media".into())),
            (None, None) => Ok(None),
            (Some(uri), h) => Ok(Some(Media {
                uri: uri.clone(),
                sha256: h.map(|h| h.0),
            })),
        }
    }
}

/// Um espaço: época e papel. Sem papel, vale o único que a época tiver.
#[derive(Debug, Clone, Deserialize)]
pub struct Space {
    pub epoch: u32,
    #[serde(default)]
    pub role: Option<String>,
}

impl Space {
    pub fn epoch(&self) -> EpochId {
        EpochId(self.epoch)
    }

    pub fn role(&self, possible: &[Role]) -> Result<Role> {
        match &self.role {
            Some(r) => Role::from_name(r),
            None if possible.len() == 1 => Ok(possible[0]),
            None => Err(Error::Invalid(format!(
                "a época {} tem mais de um papel; diga qual: {}",
                self.epoch,
                possible
                    .iter()
                    .map(|r| r.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }
}

/// Abre o envio de passos.
#[derive(Debug, Clone, Deserialize)]
pub struct Append {
    pub trajectory: u64,
    pub writer_token: u64,
    #[serde(flatten)]
    pub space: Space,
    #[serde(default)]
    pub bundle: u32,
    #[serde(default)]
    pub mark_non_finite_absent: bool,
}

impl Append {
    pub fn bundle(&self) -> BundleId {
        BundleId(self.bundle)
    }

    pub fn non_finite(&self) -> NonFinite {
        if self.mark_non_finite_absent {
            NonFinite::MarkAbsent
        } else {
            NonFinite::Reject
        }
    }
}

/// Abre o envio de medidas por passo. As colunas do lote dizem a trajetória, o
/// passo e cada medida.
#[derive(Debug, Clone, Deserialize)]
pub struct Annotate {
    #[serde(flatten)]
    pub space: Space,
    pub bundle: u32,
    #[serde(default = "one")]
    pub horizon: u16,
    #[serde(default = "no_mask")]
    pub mask_policy: String,
}

fn no_mask() -> String {
    "none".into()
}

impl Annotate {
    pub fn key(&self) -> SignalKey {
        SignalKey {
            bundle: BundleId(self.bundle),
            horizon: self.horizon,
            mask_policy: self.mask_policy.clone(),
        }
    }
}

/// Que perda a leitura aceita.
#[derive(Debug, Clone, Copy, PartialEq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    #[default]
    Exact,
    Within(f32),
    Any,
}

impl Precision {
    /// O maior erro relativo aceito.
    pub fn limit(self) -> f32 {
        match self {
            Self::Exact => 0.0,
            Self::Within(e) => e,
            Self::Any => f32::INFINITY,
        }
    }

    pub fn check(self, step: u32, err: f32) -> Result<()> {
        if err <= self.limit() {
            return Ok(());
        }
        Err(Error::ReconMismatch(format!(
            "o passo {step} foi guardado com erro de até {err}, e o pedido aceita {}",
            self.limit()
        )))
    }
}

/// Lê passos seguidos de uma trajetória.
#[derive(Debug, Clone, Deserialize)]
pub struct Read {
    pub trajectory: u64,
    #[serde(flatten)]
    pub space: Space,
    pub from: u32,
    /// Ausente: até o último confirmado.
    #[serde(default)]
    pub to: Option<u32>,
    #[serde(default = "yes")]
    pub patches: bool,
    #[serde(default)]
    pub precision: Precision,
}

fn yes() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: &str = "00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff";

    #[test]
    fn jepa_0009_r9_versao_desconhecida_e_recusada() {
        let code = |s: &str| parse::<Read>(s.as_bytes()).unwrap_err().code();
        assert_eq!(code(r#"{"v":2,"qualquer":1}"#), "JEPA_E_UNSUPPORTED");
        assert_eq!(
            code(r#"{"trajectory":1,"epoch":1,"from":0}"#),
            "JEPA_E_INVALID"
        );
        assert_eq!(code("[]"), "JEPA_E_INVALID");
        assert_eq!(code("{"), "JEPA_E_INVALID");
        let r: Read =
            parse(br#"{"v":1,"trajectory":1,"epoch":1,"from":3,"precision":{"within":0.05}}"#)
                .unwrap();
        assert_eq!(
            (r.from, r.to, r.precision),
            (3, None, Precision::Within(0.05))
        );
    }

    #[test]
    fn epoca_pelo_hash_e_campo_errado_recusado() {
        let text = format!(
            r#"{{"v":1,"name":"a","context_encoder":{{"weights_sha256":"{H}","license":"MIT"}},
                "preprocess_sha256":"{H}","dim":8,"grid":[2,2],"dtype":"f16"}}"#
        );
        let s = parse::<RegisterEpoch>(text.as_bytes())
            .unwrap()
            .spec()
            .unwrap();
        assert_eq!(s.context_encoder.weights_sha256[1], 0xff);
        assert_eq!(s.context_encoder, s.target_encoder);

        // Só o nome não basta, e um erro de digitação aparece.
        for (from, to) in [
            (H, "ijepa-v1"),
            ("\"dim\"", "\"dims\""),
            ("f16", "half"),
            ("[2,2]", "[0,2]"),
        ] {
            let e = parse::<RegisterEpoch>(text.replace(from, to).as_bytes())
                .and_then(RegisterEpoch::spec);
            assert_eq!(e.unwrap_err().code(), "JEPA_E_INVALID", "{to}");
        }
    }

    #[test]
    fn precisao_pedida() {
        assert!(Precision::Exact.check(1, 0.0).is_ok());
        assert_eq!(
            Precision::Exact.check(1, 0.01).unwrap_err().code(),
            "JEPA_E_RECON_MISMATCH"
        );
        assert!(Precision::Within(0.05).check(1, 0.05).is_ok());
        assert!(Precision::Within(0.05).check(1, 0.06).is_err());
        assert!(Precision::Any.check(1, 9.0).is_ok());
        assert!(Precision::Any.check(1, f32::NAN).is_err());
    }

    #[test]
    fn papel_so_e_adivinhado_quando_ha_um() {
        let s = Space {
            epoch: 1,
            role: None,
        };
        assert_eq!(s.role(&[Role::Shared]).unwrap(), Role::Shared);
        assert!(s.role(&[Role::Context, Role::Target]).is_err());
    }
}
