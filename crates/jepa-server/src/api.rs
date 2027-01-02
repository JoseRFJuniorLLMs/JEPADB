//! As ordens, em JSON. Campo desconhecido é erro: um nome digitado errado não pode
//! passar calado.

use jepa_catalog::{Media, Origin, SignalKey};
use jepa_replay::{Delivery, ReplayPolicy};
use jepa_types::{
    BundleId, BundleSpec, Dtype, EncoderId, EpochSpec, Error, Metric, NonFinite, Normalization,
    Result, Role, TrajectoryId,
};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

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

/// O papel pedido, ou o único que a época tem.
pub fn role(asked: Option<&str>, epoch: u32, possible: &[Role]) -> Result<Role> {
    match asked {
        Some(r) => Role::from_name(r),
        None if possible.len() == 1 => Ok(possible[0]),
        None => Err(Error::Invalid(format!(
            "a época {epoch} tem mais de um papel; diga qual: {}",
            possible
                .iter()
                .map(|r| r.name())
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

/// Lê o nome da ordem e devolve os bytes da ordem sem ele. É como o `DoGet` e o
/// `DoPut` dizem o que querem; no `DoAction` o nome vem no tipo da ação.
pub fn operation(bytes: &[u8]) -> Result<(String, Vec<u8>)> {
    let bad = |e: serde_json::Error| Error::Invalid(format!("ordem em JSON: {e}"));
    let mut v: Value = serde_json::from_slice(bytes).map_err(bad)?;
    let op = v
        .as_object_mut()
        .and_then(|m| m.remove("op"))
        .and_then(|o| o.as_str().map(str::to_owned))
        .ok_or_else(|| Error::Invalid("falta \"op\", o nome da ordem".into()))?;
    Ok((op, serde_json::to_vec(&v).map_err(bad)?))
}

/// Confere uma época com o que o *encoder* deu para o conjunto de referência. Os
/// passos vêm no lote Arrow. Só depois de aprovada ela recebe dados.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckEpoch {
    pub epoch: u32,
    #[serde(default)]
    pub role: Option<String>,
}

/// Uma pessoa responde pela época, sem conjunto de referência. Fica registrado.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApproveEpoch {
    pub epoch: u32,
    pub person: String,
    pub why: String,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CloseTrajectory {
    pub trajectory: u64,
    pub writer_token: u64,
}

/// Apaga uma trajetória para sempre. Ela se diz pelo número, ou pela fonte e pela
/// chave. Não há volta.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EraseTrajectory {
    #[serde(default)]
    pub trajectory: Option<u64>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub key: Option<String>,
    /// Quem mandou. Fica no log, com a hora.
    pub person: String,
    /// Apaga também o que foi imaginado a partir dela.
    #[serde(default)]
    pub with_imagined: bool,
}

/// Que lotes de treino levaram esta trajetória, ou só os passos de `from` até antes
/// de `to`. Vale também pelo número de uma já apagada.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainedOn {
    #[serde(default)]
    pub trajectory: Option<u64>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub key: Option<String>,
    #[serde(default)]
    pub from: u32,
    #[serde(default)]
    pub to: Option<u32>,
}

/// Muda a saúde de um trecho à mão. Fica registrado quem foi e por quê.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetHealth {
    pub epoch: u32,
    #[serde(default)]
    pub role: Option<String>,
    pub trajectory: u64,
    pub from: u32,
    pub to: u32,
    pub health: String,
    pub person: String,
    pub why: String,
}

/// Copia o banco inteiro para uma pasta da máquina do servidor.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Backup {
    pub to: PathBuf,
}

pub fn backup_json(b: &jepa_engine::Backup) -> Value {
    let damaged = b.damaged.iter().map(|(b, e)| {
        let at = b.addr;
        format!("shard {}, bloco {}: {e}", at.shard, at.block)
    });
    json!({
        "lsn": b.lsn.0,
        "shards": b.shards,
        "blocks": b.blocks,
        "bytes": b.bytes,
        "damaged": damaged.collect::<Vec<_>>(),
    })
}

/// Ordem sem nenhum campo.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Empty {}

/// Abre o envio de passos.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Append {
    pub trajectory: u64,
    pub writer_token: u64,
    pub epoch: u32,
    #[serde(default)]
    pub role: Option<String>,
    /// O *hash* dos pesos em uso agora. Vetor do modelo errado tem a mesma forma,
    /// e só assim se percebe.
    pub weights_sha256: Hash,
    #[serde(default)]
    pub bundle: u32,
    #[serde(default)]
    pub mark_non_finite_absent: bool,
}

impl Append {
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
#[serde(deny_unknown_fields)]
pub struct Annotate {
    pub epoch: u32,
    #[serde(default)]
    pub role: Option<String>,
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
#[serde(deny_unknown_fields)]
pub struct Read {
    pub trajectory: u64,
    pub epoch: u32,
    #[serde(default)]
    pub role: Option<String>,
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

/// Como escolher as janelas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyName {
    /// Toda janela com a mesma chance. É o padrão porque, até aqui, nenhuma outra
    /// treinou melhor (`experimentos/valor/RESULTADO.md`).
    #[default]
    Uniform,
    UniformByTrajectory,
    /// A mistura do JEPADB: prioridade, recentes e âncoras.
    Jepadb,
    SurpriseOnly,
}

/// De que medidas vem a prioridade.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Signals {
    pub bundle: u32,
    #[serde(default = "one")]
    pub horizon: u16,
    #[serde(default = "no_mask")]
    pub mask_policy: String,
}

/// Pede lotes de janelas para treinar.
///
/// A mesma semente, no mesmo `lsn`, dá os mesmos lotes. Para repartir entre
/// processos, cada um começa em um `first_batch` e anda de `stride` em `stride`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Replay {
    pub epoch: u32,
    #[serde(default)]
    pub role: Option<String>,
    /// Passos por janela.
    pub window: u32,
    /// Passos iniciais que são só contexto.
    pub context: u32,
    pub batch_size: u32,
    pub seed: u64,
    #[serde(default)]
    pub first_batch: u64,
    #[serde(default = "stride")]
    pub stride: u64,
    /// Ausente: até o cliente parar de ler.
    #[serde(default)]
    pub batches: Option<u64>,
    /// O retrato do catálogo. Ausente: o de agora, que vem dito na resposta.
    #[serde(default)]
    pub lsn: Option<u64>,
    #[serde(default)]
    pub policy: PolicyName,
    /// Expoente da prioridade.
    #[serde(default)]
    pub omega: Option<f64>,
    /// Quanto do viés o peso corrige, de 0 a 1.
    #[serde(default)]
    pub beta: Option<f64>,
    /// Quantas janelas contam como recentes. Acervo menor que o padrão pede um valor
    /// daqui: se tudo é recente, a fatia dos recentes não escolhe nada.
    #[serde(default)]
    pub recent_windows: Option<u64>,
    #[serde(default)]
    pub signals: Option<Signals>,
    #[serde(default)]
    pub include_imagined: bool,
    /// Também o que o vigia ainda não julgou.
    #[serde(default)]
    pub include_unjudged: bool,
    /// Só a referência à mídia, sem latente: para treinar o *encoder*.
    #[serde(default)]
    pub media_only: bool,
    /// Com `false`, vêm só resumo, ação e estado do corpo.
    #[serde(default = "yes")]
    pub patches: bool,
    #[serde(default)]
    pub precision: Precision,
    /// Número desta rodada de treino, em 32 letras hexadecimais. Ausente: o
    /// servidor sorteia um e o devolve.
    #[serde(default)]
    pub run: Option<String>,
}

fn stride() -> u64 {
    1
}

impl Replay {
    pub fn policy(&self) -> Result<ReplayPolicy> {
        let (w, c) = (self.window, self.context);
        let mut p = match self.policy {
            PolicyName::Uniform => ReplayPolicy::uniform(w, c),
            PolicyName::UniformByTrajectory => ReplayPolicy::uniform_by_trajectory(w, c),
            PolicyName::Jepadb => ReplayPolicy::jepadb(w, c),
            PolicyName::SurpriseOnly => ReplayPolicy::surprise_only(w, c),
        };
        p.omega = self.omega.unwrap_or(p.omega);
        p.beta = self.beta.unwrap_or(p.beta);
        p.recent_windows = self.recent_windows.unwrap_or(p.recent_windows);
        p.include_imagined = self.include_imagined;
        p.include_unjudged = self.include_unjudged;
        if self.media_only {
            p.delivery = Delivery::MediaOnly;
        }
        p.validate()?;
        Ok(p)
    }

    pub fn run(&self) -> Result<Option<[u8; 16]>> {
        let wrong = || Error::Invalid("run: esperava 32 letras e números em hexadecimal".into());
        let Some(s) = &self.run else { return Ok(None) };
        if s.len() != 32 || !s.is_ascii() {
            return Err(wrong());
        }
        let mut out = [0; 16];
        for (o, i) in out.iter_mut().zip((0..32).step_by(2)) {
            *o = u8::from_str_radix(&s[i..i + 2], 16).map_err(|_| wrong())?;
        }
        Ok(Some(out))
    }
}

impl From<&Signals> for SignalKey {
    fn from(s: &Signals) -> Self {
        Self {
            bundle: BundleId(s.bundle),
            horizon: s.horizon,
            mask_policy: s.mask_policy.clone(),
        }
    }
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
        let two = [Role::Context, Role::Target];
        assert_eq!(role(None, 1, &[Role::Shared]).unwrap(), Role::Shared);
        assert_eq!(role(Some("target"), 1, &two).unwrap(), Role::Target);
        assert!(role(None, 1, &two).is_err());
    }

    /// Um nome digitado errado não pode passar calado: quem escreve `batchs` tem de
    /// saber, e não receber lotes sem fim.
    #[test]
    fn campo_desconhecido_e_erro_em_toda_ordem() {
        let code = |r: Result<()>| r.unwrap_err().code();
        let (op, rest) = operation(
            br#"{"v":1,"op":"replay","epoch":1,"window":4,"context":2,"batch_size":8,"seed":1,"batchs":3}"#,
        )
        .unwrap();
        assert_eq!(op, "replay");
        assert_eq!(code(parse::<Replay>(&rest).map(drop)), "JEPA_E_INVALID");
        let right = String::from_utf8(rest)
            .unwrap()
            .replace("batchs", "batches");
        let r: Replay = parse(right.as_bytes()).unwrap();
        assert_eq!(
            (r.batches, r.stride, r.policy),
            (Some(3), 1, PolicyName::Uniform)
        );
        assert_eq!(r.policy().unwrap().window_len, 4);
        assert_eq!(code(operation(br#"{"v":1}"#).map(drop)), "JEPA_E_INVALID");
    }
}
