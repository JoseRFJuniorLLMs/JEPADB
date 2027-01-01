//! A saúde de um segmento: estados, medidas e decisões.
//!
//! Aqui está só o que se grava. Quem mede e decide é o vigia, no `jepa-ingest`.

use crate::ids::{SourceId, TrackKey};
use jepa_types::wire::{Dec, Enc};
use jepa_types::{Error, Result};
use std::fmt;

/// O que se sabe de um segmento. Ver o diagrama na SPEC-006.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Health {
    /// Ainda não avaliado. Chamá-lo de saudável seria mentira.
    Unknown = 0,
    Healthy = 1,
    Suspect = 2,
    Quarantined = 3,
    /// Saiu da quarentena e espera uma janela boa.
    Recovering = 4,
    /// Não recebe mais escrita nem volta atrás.
    Retired = 5,
}

impl Health {
    pub const ALL: [Self; 6] = [
        Self::Unknown,
        Self::Healthy,
        Self::Suspect,
        Self::Quarantined,
        Self::Recovering,
        Self::Retired,
    ];

    pub fn code(self) -> u8 {
        self as u8
    }

    pub fn from_code(n: u8) -> Result<Self> {
        Self::ALL
            .get(n as usize)
            .copied()
            .ok_or_else(|| Error::Format(format!("estado de saúde desconhecido: {n}")))
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Healthy => "healthy",
            Self::Suspect => "suspect",
            Self::Quarantined => "quarantined",
            Self::Recovering => "recovering",
            Self::Retired => "retired",
        }
    }

    /// As mudanças que a SPEC-006 permite. Da quarentena só se sai por
    /// `recovering`, e de `retired` não se sai.
    pub fn can_become(self, to: Self) -> bool {
        use Health::*;
        matches!(
            (self, to),
            (Unknown, Healthy | Suspect | Quarantined)
                | (Healthy, Suspect | Quarantined | Retired)
                | (Suspect, Healthy | Quarantined)
                | (Quarantined, Recovering)
                | (Recovering, Healthy | Quarantined)
        )
    }

    /// Entra no replay e no índice padrão. `Suspect` entra, com a marca:
    /// uma câmera parada é suspeita, e não é lixo.
    pub fn is_eligible(self) -> bool {
        matches!(self, Self::Healthy | Self::Suspect)
    }
}

impl fmt::Display for Health {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Um motivo de decisão. Vários cabem em [`Reasons`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Reason {
    /// Nenhum sinal passou do limite.
    Passed = 0,
    /// Vetor com NaN ou infinito, gravado como ausente.
    NonFinite = 1,
    /// O posto efetivo caiu em relação à linha de base.
    LowRank = 2,
    /// O espalhamento por dimensão caiu em relação à linha de base.
    LowSpread = 3,
    /// A norma média saiu da faixa da linha de base.
    NormShift = 4,
    /// Quase todo passo repete o anterior. É cena parada, e não colapso.
    StillScene = 5,
    /// Há poucos vetores diferentes para medir o posto.
    FewDistinct = 6,
    /// Fontes diferentes dão quase o mesmo vetor: o *encoder* parou de
    /// distinguir o que vê.
    ConstantOutput = 7,
    /// Alguém mudou o estado à mão.
    Manual = 8,
    /// Um bloco do trecho não passou na conferência de leitura.
    Unreadable = 9,
}

impl Reason {
    pub const ALL: [Self; 10] = [
        Self::Passed,
        Self::NonFinite,
        Self::LowRank,
        Self::LowSpread,
        Self::NormShift,
        Self::StillScene,
        Self::FewDistinct,
        Self::ConstantOutput,
        Self::Manual,
        Self::Unreadable,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::NonFinite => "non_finite",
            Self::LowRank => "low_rank",
            Self::LowSpread => "low_spread",
            Self::NormShift => "norm_shift",
            Self::StillScene => "still_scene",
            Self::FewDistinct => "few_distinct",
            Self::ConstantOutput => "constant_output",
            Self::Manual => "manual",
            Self::Unreadable => "unreadable",
        }
    }
}

/// Os motivos de uma decisão.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Reasons(u32);

impl Reasons {
    pub fn add(&mut self, r: Reason) {
        self.0 |= 1 << r as u8;
    }
    pub fn with(mut self, r: Reason) -> Self {
        self.add(r);
        self
    }
    pub fn has(self, r: Reason) -> bool {
        self.0 & (1 << r as u8) != 0
    }
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
    pub fn iter(self) -> impl Iterator<Item = Reason> {
        Reason::ALL.into_iter().filter(move |r| self.has(*r))
    }
    fn decode(d: &mut Dec<'_>) -> Result<Self> {
        let n = d.u32()?;
        if n >> Reason::ALL.len() != 0 {
            return Err(d.erro(format!("motivo desconhecido em {n:#x}")));
        }
        Ok(Self(n))
    }
}

impl fmt::Debug for Reasons {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set()
            .entries(self.iter().map(Reason::name))
            .finish()
    }
}

/// O que se mediu em uma janela.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Metrics {
    /// Passos vistos, fora os de buraco de captura.
    pub steps: u64,
    /// Vetores examinados.
    pub vectors: u64,
    /// Vetores com NaN ou infinito, que a ingestão gravou como ausentes.
    pub non_finite: u64,
    /// Fração dos passos quase iguais ao anterior, de 0 a 1.
    pub repeated: f64,
    pub norm_mean: f64,
    /// Desvio da norma de um vetor para outro.
    pub norm_std: f64,
    /// Percentis do desvio padrão por dimensão.
    pub std_p5: f64,
    pub std_p50: f64,
    /// Variância total sobre a média de `|z|²`. Zero: todo vetor é igual.
    pub dispersion: f64,
    /// O mesmo, só entre os *patches* de cada passo. Uma cena parada mantém;
    /// um *encoder* que dá sempre a mesma saída perde.
    pub step_dispersion: f64,
    /// Vetores diferentes usados no posto.
    pub sampled: u32,
    /// `None`: a amostra era pequena demais para medir.
    pub effective_rank: Option<f64>,
}

impl Metrics {
    pub(crate) fn encode(&self, e: &mut Enc) {
        e.u64(self.steps).u64(self.vectors).u64(self.non_finite);
        for x in [
            self.repeated,
            self.norm_mean,
            self.norm_std,
            self.std_p5,
            self.std_p50,
            self.dispersion,
            self.step_dispersion,
        ] {
            e.f64(x);
        }
        e.u32(self.sampled).opt(self.effective_rank, |e, r| {
            e.f64(r);
        });
    }

    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            steps: d.u64()?,
            vectors: d.u64()?,
            non_finite: d.u64()?,
            repeated: d.f64()?,
            norm_mean: d.f64()?,
            norm_std: d.f64()?,
            std_p5: d.f64()?,
            std_p50: d.f64()?,
            dispersion: d.f64()?,
            step_dispersion: d.f64()?,
            sampled: d.u32()?,
            effective_rank: d.opt(|d| d.f64())?,
        })
    }
}

/// O normal de uma época e papel, ou de uma fonte dentro dela.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Baseline {
    /// A média das janelas que a formaram.
    pub metrics: Metrics,
    pub windows: u32,
}

impl Baseline {
    pub(crate) fn encode(&self, e: &mut Enc) {
        self.metrics.encode(e);
        e.u32(self.windows);
    }
    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            metrics: Metrics::decode(d)?,
            windows: d.u32()?,
        })
    }
}

/// Quem decidiu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Actor {
    /// O vigia, com a versão das regras.
    Watchdog(u32),
    /// Uma pessoa ou sistema, pelo nome que deu.
    Person(String),
}

impl Actor {
    pub(crate) fn encode(&self, e: &mut Enc) {
        match self {
            Self::Watchdog(v) => e.u8(0).u32(*v),
            Self::Person(p) => e.u8(1).str(p),
        };
    }
    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        match d.u8()? {
            0 => Ok(Self::Watchdog(d.u32()?)),
            1 => Ok(Self::Person(d.str()?.to_owned())),
            n => Err(d.erro(format!("autor de tipo desconhecido: {n}"))),
        }
    }
}

/// Passos seguidos de uma trajetória, em uma época e papel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StepRange {
    pub track: TrackKey,
    pub first: u32,
    /// O primeiro passo **depois** do trecho.
    pub end: u32,
}

impl StepRange {
    pub(crate) const MIN_LEN: usize = TrackKey::ENCODED_LEN + 8;

    pub(crate) fn encode(&self, e: &mut Enc) {
        self.track.encode(e);
        e.u32(self.first).u32(self.end);
    }
    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        let r = Self {
            track: TrackKey::decode(d)?,
            first: d.u32()?,
            end: d.u32()?,
        };
        if r.first >= r.end {
            return Err(d.erro(format!("trecho vazio, de {} a {}", r.first, r.end)));
        }
        Ok(r)
    }
}

/// Uma decisão de saúde. Fica no log para sempre, com o que a justificou.
#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub to: Health,
    pub reasons: Reasons,
    /// A fonte da janela; `None` na janela global, que junta várias.
    pub source: Option<SourceId>,
    /// Vazio na mudança à mão.
    pub metrics: Option<Metrics>,
    /// A linha de base usada, como estava.
    pub baseline: Option<Baseline>,
    /// De 0 (péssimo) a 1 (igual à linha de base): a pior razão entre a medida
    /// e a linha de base.
    pub score: f64,
    /// De 0 a 1: quanto da amostra pedida a janela teve.
    pub confidence: f64,
    pub actor: Actor,
    pub note: String,
    /// Relógio de parede, em microssegundos. Só para gente ler.
    pub at_us: i64,
    pub ranges: Vec<StepRange>,
}

impl Decision {
    pub(crate) fn encode(&self, e: &mut Enc) {
        self.encode_head(e);
        e.list(&self.ranges, |e, r| r.encode(e));
    }

    /// Tudo menos os trechos. É o que o retrato guarda.
    pub(crate) fn encode_head(&self, e: &mut Enc) {
        e.u8(self.to.code()).u32(self.reasons.0);
        e.opt(self.source, |e, s| {
            e.u32(s.0);
        });
        e.opt(self.metrics, |e, m| m.encode(e));
        e.opt(self.baseline, |e, b| b.encode(e));
        e.f64(self.score).f64(self.confidence);
        self.actor.encode(e);
        e.str(&self.note).i64(self.at_us);
    }

    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        let mut r = Self::decode_head(d)?;
        r.ranges = d.list(StepRange::MIN_LEN, StepRange::decode)?;
        Ok(r)
    }

    pub(crate) fn decode_head(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            to: Health::from_code(d.u8()?)?,
            reasons: Reasons::decode(d)?,
            source: d.opt(|d| Ok(SourceId(d.u32()?)))?,
            metrics: d.opt(Metrics::decode)?,
            baseline: d.opt(Baseline::decode)?,
            score: d.f64()?,
            confidence: d.f64()?,
            actor: Actor::decode(d)?,
            note: d.str()?.to_owned(),
            at_us: d.i64()?,
            ranges: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jepa_0006_r5_so_saudavel_e_suspeito_sao_elegiveis() {
        for h in Health::ALL {
            assert_eq!(h.is_eligible(), matches!(h.name(), "healthy" | "suspect"));
            assert_eq!(Health::from_code(h.code()).unwrap(), h);
            assert!(!h.can_become(h));
            assert!(!h.can_become(Health::Unknown));
        }
        assert!(Health::from_code(6).is_err());
        // Ninguém sai da quarentena direto para o replay.
        assert!(!Health::Quarantined.can_become(Health::Healthy));
        assert!(!Health::Quarantined.can_become(Health::Suspect));
    }
}
