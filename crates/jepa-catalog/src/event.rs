//! Os eventos do catálogo, e como viram bytes.
//!
//! Um registro do log é uma **transação**: um ou mais eventos, aplicados todos ou
//! nenhum. O log guarda os bytes e não os entende. Versão ou tipo desconhecido é
//! erro, nunca é pulado.

use crate::health::{Actor, Baseline, Decision, Metrics, Reasons, StepRange};
use crate::ids::{AdapterId, AnchorSetId, EventRef, SourceId, TrackKey};
use jepa_types::limits::{MAX_BLOCKS_PER_COMMIT, MAX_NAME_BYTES, MAX_RECORD_BYTES};
use jepa_types::wire::{Dec, Enc};
use jepa_types::{
    BlockRef, BundleId, BundleSpec, EpochId, EpochSpec, Error, EventLog, Lsn, Result, Role,
    TrajectoryId,
};
use std::sync::Arc;

/// O tipo do registro no log. O catálogo só tem um.
pub const RECORD_KIND: u16 = 1;

/// A versão do formato do registro e dos eventos dentro dele.
const VERSION: u8 = 1;

/// De onde vem uma trajetória.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    Observed,
    Simulated,
    /// Gerada por um modelo. Fica fora do replay por padrão.
    Imagined {
        /// O passo real de onde partiu.
        from: Option<(TrajectoryId, u32)>,
    },
}

/// A mídia bruta de onde os latentes saíram.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Media {
    pub uri: String,
    pub sha256: Option<[u8; 32]>,
}

/// Uma fonte, como o cliente a registra.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceSpec {
    /// Única no banco.
    pub name: String,
    /// O assunto: por ele se mede a cobertura das âncoras e do replay.
    pub domain: String,
    /// `true` só quando o dono declara que ali não aparecem pessoas. Sem isso, as
    /// trajetórias são cifradas, cada uma com a sua chave.
    pub without_people: bool,
}

/// Uma trajetória, como o cliente a abre.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrajectorySpec {
    pub source: SourceId,
    /// O nome que o cliente deu, único na fonte. Abrir de novo com o mesmo nome
    /// devolve a mesma trajetória.
    pub key: String,
    pub origin: Origin,
    pub media: Option<Media>,
}

/// O nome e a mídia de uma trajetória, como vão ao log quando a fonte tem pessoas:
/// cifrados com a chave dela. Apagar a chave leva os dois (JEPA-0008-R17).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sealed {
    /// Em claro: o sorteio de quem só quer a mídia é o mesmo com a chave e sem ela.
    pub has_media: bool,
    pub bytes: Arc<[u8]>,
}

impl Sealed {
    pub(crate) fn encode(&self, e: &mut Enc) {
        e.bool(self.has_media).bytes(&self.bytes);
    }
    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            has_media: d.bool()?,
            bytes: d.bytes()?.into(),
        })
    }
}

/// Um bloco já no disco, e o que só quem gravou sabe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommittedBlock {
    pub block: BlockRef,
    /// O número do escritor; tem de ser o atual da trajetória.
    pub writer_token: u64,
    /// Passos sem nenhum *patch*, em trechos `(primeiro, quantos)`.
    pub gaps: Vec<(u32, u32)>,
    /// Vetores com NaN ou infinito gravados como ausentes.
    pub non_finite: u32,
}

/// A conferência de uma época contra o conjunto de referência.
#[derive(Debug, Clone, PartialEq)]
pub struct EpochCheck {
    pub epoch: EpochId,
    pub passed: bool,
    pub reasons: Reasons,
    /// O que se mediu em cada papel; vira a linha de base da época se passou.
    pub references: Vec<(Role, Metrics)>,
    pub actor: Actor,
    pub note: String,
}

/// Em que parte do conjunto uma âncora entra. Ajustar e testar com a mesma
/// âncora esconde o erro do adaptador.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Split {
    Fit = 0,
    Validation = 1,
    Test = 2,
}

impl Split {
    pub const ALL: [Self; 3] = [Self::Fit, Self::Validation, Self::Test];

    fn from_code(n: u8) -> Result<Self> {
        Self::ALL
            .get(n as usize)
            .copied()
            .ok_or_else(|| Error::Format(format!("parte de âncora desconhecida: {n}")))
    }
}

/// Um exemplo de mídia **bruta**. O vetor dela muda a cada época; a mídia não.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Anchor {
    pub media: Media,
    /// Posição em [`AnchorSet::domains`].
    pub domain: u16,
    pub split: Split,
}

/// Uma versão de um conjunto de âncoras.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorSet {
    pub id: AnchorSetId,
    /// A primeira é 1. Apagar uma âncora é publicar a versão seguinte sem ela.
    pub version: u32,
    pub name: String,
    pub domains: Vec<String>,
    pub anchors: Vec<Anchor>,
}

/// Como o adaptador foi ajustado.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AdapterKind {
    /// Só gira e espelha. Pede a mesma dimensão nas duas épocas.
    Procrustes,
    Ridge {
        lambda: f64,
    },
}

/// O quanto um adaptador acerta em um assunto, medido em consultas que não
/// entraram no ajuste.
#[derive(Debug, Clone, PartialEq)]
pub struct DomainRecall {
    pub domain: String,
    pub queries: u32,
    pub recall: f64,
}

/// Um adaptador: leva uma consulta da época nova para o espaço da antiga.
#[derive(Debug, Clone, PartialEq)]
pub struct AdapterSpec {
    /// Onde a consulta nasce.
    pub query: (EpochId, Role),
    /// Onde o acervo está.
    pub index: (EpochId, Role),
    pub kind: AdapterKind,
    pub anchors: (AnchorSetId, u32),
    pub evaluation: AdapterEvaluation,
}

/// A medida que decide se o adaptador serve.
#[derive(Debug, Clone, PartialEq)]
pub struct AdapterEvaluation {
    /// O `k` de recall@k.
    pub k: u16,
    pub domains: Vec<DomainRecall>,
    /// Percentil 5 do cosseno na validação. Informa, e não aprova.
    pub cosine_p05: f64,
    /// `adapter.min_recall` no dia da medida.
    pub min_recall: f64,
    /// `adapter.degraded_recall` no dia da medida.
    pub degraded_recall: f64,
}

/// A chave de uma anotação: quem calculou, e sobre o quê.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SignalKey {
    /// Os modelos que calcularam.
    pub bundle: BundleId,
    /// Quantos passos à frente se previu. Zero: a medida é do próprio passo, sem
    /// previsão, como o custo.
    pub horizon: u16,
    /// O nome da política de máscara. A surpresa só se compara dentro da mesma.
    pub mask_policy: String,
}

/// O que o treinador ou o crítico mandou depois, por passo. NaN quer dizer "não
/// medido".
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Signal {
    pub surprise: f32,
    /// Incerteza que mais dado resolveria.
    pub uncertainty: f32,
    /// Quanto o erro caiu desde a última medida.
    pub gain: f32,
    /// O custo do estado, ou a energia: o que o planejador quer diminuir. Pode ser
    /// negativo, e só se compara dentro do mesmo bundle.
    pub cost: f32,
}

impl Signal {
    /// Nada medido.
    pub const NONE: Signal = Signal {
        surprise: f32::NAN,
        uncertainty: f32::NAN,
        gain: f32::NAN,
        cost: f32::NAN,
    };
}

/// Surpresa, incerteza, ganho e custo de passos seguidos já confirmados.
#[derive(Debug, Clone, PartialEq)]
pub struct Annotation {
    pub track: TrackKey,
    pub key: SignalKey,
    pub first_step: u32,
    pub signals: Vec<Signal>,
}

/// Lotes que o replay entregou. Guarda quais trechos saíram, para achar depois
/// quem treinou com um dado que virou suspeito.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Delivery {
    pub run: [u8; 16],
    pub first_batch: u64,
    pub batches: u32,
    /// O retrato usado no sorteio.
    pub catalog: Lsn,
    pub ranges: Vec<StepRange>,
}

/// Uma mudança no catálogo.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    EpochRegistered {
        id: EpochId,
        /// Só para gente ler: a identidade é o [`EpochSpec::fingerprint`].
        name: String,
        spec: EpochSpec,
    },
    EpochChecked(EpochCheck),
    EpochRetired {
        id: EpochId,
        actor: Actor,
        note: String,
    },
    BundleRegistered {
        id: BundleId,
        epoch: EpochId,
        spec: BundleSpec,
    },
    SourceRegistered {
        id: SourceId,
        spec: SourceSpec,
    },
    TrajectoryOpened {
        id: TrajectoryId,
        spec: TrajectorySpec,
    },
    /// O mesmo, de fonte com pessoas. É [`crate::Draft::seal`] que troca um pelo outro
    /// antes de gravar.
    TrajectorySealed {
        id: TrajectoryId,
        source: SourceId,
        origin: Origin,
        sealed: Sealed,
    },
    /// Um escritor novo assume; o anterior passa a ser recusado.
    WriterAcquired {
        trajectory: TrajectoryId,
        token: u64,
    },
    TrajectoryClosed {
        trajectory: TrajectoryId,
    },
    /// Blocos novos, já sincronizados. Um só evento para muitos fluxos.
    Commit {
        blocks: Vec<CommittedBlock>,
    },
    /// Troca blocos por outros com os **mesmos** passos, de uma vez só.
    BlocksReplaced {
        track: TrackKey,
        /// O primeiro passo de cada bloco que sai.
        remove: Vec<u32>,
        add: Vec<BlockRef>,
    },
    /// Tira uma trilha de uma época antiga, já inteira em outra época.
    TrackRetired {
        track: TrackKey,
        covered_by: (EpochId, Role),
    },
    /// Apaga tudo de uma trajetória. Fica só o número dela, quem mandou apagar e
    /// quando.
    TrajectoryErased {
        trajectory: TrajectoryId,
        actor: Actor,
        at_us: i64,
    },
    Health(Decision),
    BaselineSet {
        epoch: EpochId,
        role: Role,
        /// `None`: a da época inteira.
        source: Option<SourceId>,
        baseline: Baseline,
        actor: Actor,
    },
    AnchorSetPublished(AnchorSet),
    AdapterRegistered {
        id: AdapterId,
        spec: AdapterSpec,
        /// Linhas = dimensão da consulta; colunas = dimensão do acervo.
        matrix: Vec<f32>,
    },
    Annotated(Annotation),
    ReplayDelivered(Delivery),
}

/// Tipo e nome de cada evento. O tipo é gravado: não se renumera nem se reusa.
macro_rules! kinds {
    ($($pat:pat => $n:literal $s:literal),+ $(,)?) => {
        impl Event {
            /// O tipo, como é gravado.
            pub fn kind(&self) -> u16 { match self { $($pat => $n),+ } }
            pub fn name(&self) -> &'static str { match self { $($pat => $s),+ } }
        }
        #[cfg(test)]
        const KINDS: &[u16] = &[$($n),+];
    };
}

kinds! {
    Event::EpochRegistered { .. } => 1 "epoch_registered",
    Event::EpochChecked(_) => 2 "epoch_checked",
    Event::EpochRetired { .. } => 3 "epoch_retired",
    Event::BundleRegistered { .. } => 4 "bundle_registered",
    Event::SourceRegistered { .. } => 5 "source_registered",
    Event::TrajectoryOpened { .. } => 6 "trajectory_opened",
    Event::WriterAcquired { .. } => 7 "writer_acquired",
    Event::TrajectoryClosed { .. } => 8 "trajectory_closed",
    Event::Commit { .. } => 9 "commit",
    Event::BlocksReplaced { .. } => 10 "blocks_replaced",
    Event::TrackRetired { .. } => 11 "track_retired",
    Event::TrajectoryErased { .. } => 12 "trajectory_erased",
    Event::Health(_) => 13 "health",
    Event::BaselineSet { .. } => 14 "baseline_set",
    Event::AnchorSetPublished(_) => 15 "anchor_set_published",
    Event::AdapterRegistered { .. } => 16 "adapter_registered",
    Event::Annotated(_) => 17 "annotated",
    Event::ReplayDelivered(_) => 18 "replay_delivered",
    Event::TrajectorySealed { .. } => 19 "trajectory_sealed",
}

/// Um nome dado de fora: nem vazio, nem maior que o teto.
pub(crate) fn check_name(what: &str, s: &str) -> Result<()> {
    if s.is_empty() {
        return Err(Error::Invalid(format!("{what} está vazio")));
    }
    if s.len() > MAX_NAME_BYTES {
        return Err(Error::too_large(
            format!("bytes de {what}"),
            s.len() as u64,
            MAX_NAME_BYTES as u64,
        ));
    }
    Ok(())
}

impl Media {
    pub(crate) fn encode(&self, e: &mut Enc) {
        e.str(&self.uri).opt(self.sha256, |e, h| {
            e.raw(&h);
        });
    }
    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            uri: d.str()?.to_owned(),
            sha256: d.opt(|d| d.array())?,
        })
    }
}

impl SourceSpec {
    pub(crate) fn encode(&self, e: &mut Enc) {
        e.str(&self.name)
            .str(&self.domain)
            .bool(self.without_people);
    }
    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            name: d.str()?.to_owned(),
            domain: d.str()?.to_owned(),
            without_people: d.bool()?,
        })
    }
}

impl Origin {
    pub(crate) fn encode(&self, e: &mut Enc) {
        match *self {
            Origin::Observed => e.u8(0),
            Origin::Simulated => e.u8(1),
            Origin::Imagined { from } => e.u8(2).opt(from, |e, (t, s)| {
                e.u64(t.0).u32(s);
            }),
        };
    }
    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(match d.u8()? {
            0 => Origin::Observed,
            1 => Origin::Simulated,
            2 => Origin::Imagined {
                from: d.opt(|d| Ok((TrajectoryId(d.u64()?), d.u32()?)))?,
            },
            n => return Err(d.erro(format!("origem desconhecida: {n}"))),
        })
    }
}

impl TrajectorySpec {
    pub(crate) fn encode(&self, e: &mut Enc) {
        e.u32(self.source.0).str(&self.key);
        self.origin.encode(e);
        e.opt(self.media.as_ref(), |e, m| m.encode(e));
    }
    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            source: SourceId(d.u32()?),
            key: d.str()?.to_owned(),
            origin: Origin::decode(d)?,
            media: d.opt(Media::decode)?,
        })
    }

    pub(crate) fn check_names(&self) -> Result<()> {
        check_name("o nome da trajetória", &self.key)?;
        match &self.media {
            Some(m) => check_name("o endereço da mídia", &m.uri),
            None => Ok(()),
        }
    }

    /// O nome e a mídia, prontos para cifrar. O tamanho sobe de 32 em 32 bytes, para
    /// o que sobra no log depois de apagar dizer menos.
    pub(crate) fn secret(&self) -> Vec<u8> {
        let mut e = Enc::new();
        e.str(&self.key)
            .opt(self.media.as_ref(), |e, m| m.encode(e));
        let mut v = e.into_vec();
        v.resize(v.len().next_multiple_of(SECRET_STEP), 0);
        v
    }

    pub(crate) fn reveal(&mut self, secret: &[u8]) -> Result<()> {
        let mut d = Dec::new(secret, "nome da trajetória");
        let open = Self {
            key: d.str()?.to_owned(),
            media: d.opt(Media::decode)?,
            ..*self
        };
        let rest = d.raw(d.remaining())?;
        if rest.len() >= SECRET_STEP || rest.iter().any(|b| *b != 0) {
            return Err(Error::Corrupt("sobra no nome da trajetória".into()));
        }
        open.check_names()?;
        *self = open;
        Ok(())
    }
}

const SECRET_STEP: usize = 32;
/// Um nome, um endereço e um *hash* no tamanho máximo, com folga para a cifra.
pub(crate) const MAX_SEALED: usize = 2 * MAX_NAME_BYTES + 256;

impl CommittedBlock {
    const MIN_LEN: usize = BlockRef::ENCODED_LEN + 8 + 4 + 4;

    fn encode(&self, e: &mut Enc) {
        self.block.encode(e);
        e.u64(self.writer_token);
        e.list(&self.gaps, |e, (a, n)| {
            e.u32(*a).u32(*n);
        });
        e.u32(self.non_finite);
    }
    fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            block: BlockRef::decode(d)?,
            writer_token: d.u64()?,
            gaps: d.list(8, |d| Ok((d.u32()?, d.u32()?)))?,
            non_finite: d.u32()?,
        })
    }
}

impl AdapterSpec {
    pub(crate) fn encode(&self, e: &mut Enc) {
        for (epoch, role) in [self.query, self.index] {
            e.u32(epoch.0).u8(role.code());
        }
        match self.kind {
            AdapterKind::Procrustes => e.u8(0),
            AdapterKind::Ridge { lambda } => e.u8(1).f64(lambda),
        };
        e.u32(self.anchors.0 .0).u32(self.anchors.1);
        let v = &self.evaluation;
        e.u16(v.k);
        e.list(&v.domains, |e, r| {
            e.str(&r.domain).u32(r.queries).f64(r.recall);
        });
        e.f64(v.cosine_p05).f64(v.min_recall).f64(v.degraded_recall);
    }

    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        let space = |d: &mut Dec<'_>| Ok((EpochId(d.u32()?), Role::from_code(d.u8()?)?));
        Ok(Self {
            query: space(d)?,
            index: space(d)?,
            kind: match d.u8()? {
                0 => AdapterKind::Procrustes,
                1 => AdapterKind::Ridge { lambda: d.f64()? },
                n => return Err(d.erro(format!("adaptador de tipo desconhecido: {n}"))),
            },
            anchors: (AnchorSetId(d.u32()?), d.u32()?),
            evaluation: AdapterEvaluation {
                k: d.u16()?,
                domains: d.list(16, |d| {
                    Ok(DomainRecall {
                        domain: d.str()?.to_owned(),
                        queries: d.u32()?,
                        recall: d.f64()?,
                    })
                })?,
                cosine_p05: d.f64()?,
                min_recall: d.f64()?,
                degraded_recall: d.f64()?,
            },
        })
    }
}

impl SignalKey {
    pub(crate) fn encode(&self, e: &mut Enc) {
        e.u32(self.bundle.0)
            .u16(self.horizon)
            .str(&self.mask_policy);
    }
    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            bundle: BundleId(d.u32()?),
            horizon: d.u16()?,
            mask_policy: d.str()?.to_owned(),
        })
    }
}

impl EpochCheck {
    pub(crate) fn encode(&self, e: &mut Enc) {
        // Os motivos usam o mesmo código da decisão de saúde.
        let d = Decision {
            to: crate::Health::Unknown,
            reasons: self.reasons,
            source: None,
            metrics: None,
            baseline: None,
            score: 0.0,
            confidence: 0.0,
            actor: self.actor.clone(),
            note: self.note.clone(),
            at_us: 0,
            ranges: Vec::new(),
        };
        e.u32(self.epoch.0).bool(self.passed);
        d.encode_head(e);
        e.list(&self.references, |e, (r, m)| {
            e.u8(r.code());
            m.encode(e);
        });
    }

    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        let epoch = EpochId(d.u32()?);
        let passed = d.bool()?;
        let h = Decision::decode_head(d)?;
        Ok(Self {
            epoch,
            passed,
            reasons: h.reasons,
            actor: h.actor,
            note: h.note,
            references: d.list(80, |d| Ok((Role::from_code(d.u8()?)?, Metrics::decode(d)?)))?,
        })
    }
}

impl Event {
    fn encode(&self, e: &mut Enc) -> Result<()> {
        match self {
            Event::EpochRegistered { id, name, spec } => {
                e.u32(id.0).str(name);
                spec.encode(e);
            }
            Event::EpochChecked(c) => c.encode(e),
            Event::EpochRetired { id, actor, note } => {
                e.u32(id.0);
                actor.encode(e);
                e.str(note);
            }
            Event::BundleRegistered { id, epoch, spec } => {
                e.u32(id.0).u32(epoch.0);
                spec.encode(e);
            }
            Event::SourceRegistered { id, spec } => {
                e.u32(id.0);
                spec.encode(e);
            }
            Event::TrajectoryOpened { id, spec } => {
                e.u64(id.0);
                spec.encode(e);
            }
            Event::TrajectorySealed {
                id,
                source,
                origin,
                sealed,
            } => {
                e.u64(id.0).u32(source.0);
                origin.encode(e);
                sealed.encode(e);
            }
            Event::WriterAcquired { trajectory, token } => {
                e.u64(trajectory.0).u64(*token);
            }
            Event::TrajectoryClosed { trajectory } => {
                e.u64(trajectory.0);
            }
            Event::TrajectoryErased {
                trajectory,
                actor,
                at_us,
            } => {
                e.u64(trajectory.0);
                actor.encode(e);
                e.i64(*at_us);
            }
            Event::Commit { blocks } => {
                if blocks.len() > MAX_BLOCKS_PER_COMMIT {
                    return Err(Error::too_large(
                        "blocos em um commit",
                        blocks.len() as u64,
                        MAX_BLOCKS_PER_COMMIT as u64,
                    ));
                }
                e.list(blocks, |e, b| b.encode(e));
            }
            Event::BlocksReplaced { track, remove, add } => {
                track.encode(e);
                e.list(remove, |e, s| {
                    e.u32(*s);
                });
                e.list(add, |e, b| b.encode(e));
            }
            Event::TrackRetired { track, covered_by } => {
                track.encode(e);
                e.u32(covered_by.0 .0).u8(covered_by.1.code());
            }
            Event::Health(d) => d.encode(e),
            Event::BaselineSet {
                epoch,
                role,
                source,
                baseline,
                actor,
            } => {
                e.u32(epoch.0).u8(role.code());
                e.opt(*source, |e, s| {
                    e.u32(s.0);
                });
                baseline.encode(e);
                actor.encode(e);
            }
            Event::AnchorSetPublished(s) => {
                e.u32(s.id.0).u32(s.version).str(&s.name);
                e.list(&s.domains, |e, x| {
                    e.str(x);
                });
                e.list(&s.anchors, |e, a| {
                    a.media.encode(e);
                    e.u16(a.domain).u8(a.split as u8);
                });
            }
            Event::AdapterRegistered { id, spec, matrix } => {
                e.u32(id.0);
                spec.encode(e);
                e.list(matrix, |e, x| {
                    e.f32(*x);
                });
            }
            Event::Annotated(a) => {
                a.track.encode(e);
                a.key.encode(e);
                e.u32(a.first_step);
                e.list(&a.signals, |e, s| {
                    e.f32(s.surprise).f32(s.uncertainty).f32(s.gain).f32(s.cost);
                });
            }
            Event::ReplayDelivered(r) => {
                e.raw(&r.run)
                    .u64(r.first_batch)
                    .u32(r.batches)
                    .u64(r.catalog.0);
                e.list(&r.ranges, |e, x| x.encode(e));
            }
        }
        Ok(())
    }

    fn decode(kind: u16, d: &mut Dec<'_>) -> Result<Self> {
        Ok(match kind {
            1 => Event::EpochRegistered {
                id: EpochId(d.u32()?),
                name: d.str()?.to_owned(),
                spec: EpochSpec::decode(d)?,
            },
            2 => Event::EpochChecked(EpochCheck::decode(d)?),
            3 => Event::EpochRetired {
                id: EpochId(d.u32()?),
                actor: Actor::decode(d)?,
                note: d.str()?.to_owned(),
            },
            4 => Event::BundleRegistered {
                id: BundleId(d.u32()?),
                epoch: EpochId(d.u32()?),
                spec: BundleSpec::decode(d)?,
            },
            5 => Event::SourceRegistered {
                id: SourceId(d.u32()?),
                spec: SourceSpec::decode(d)?,
            },
            6 => Event::TrajectoryOpened {
                id: TrajectoryId(d.u64()?),
                spec: TrajectorySpec::decode(d)?,
            },
            7 => Event::WriterAcquired {
                trajectory: TrajectoryId(d.u64()?),
                token: d.u64()?,
            },
            8 => Event::TrajectoryClosed {
                trajectory: TrajectoryId(d.u64()?),
            },
            9 => Event::Commit {
                blocks: d.list(CommittedBlock::MIN_LEN, CommittedBlock::decode)?,
            },
            10 => Event::BlocksReplaced {
                track: TrackKey::decode(d)?,
                remove: d.list(4, |d| d.u32())?,
                add: d.list(BlockRef::ENCODED_LEN, BlockRef::decode)?,
            },
            11 => Event::TrackRetired {
                track: TrackKey::decode(d)?,
                covered_by: (EpochId(d.u32()?), Role::from_code(d.u8()?)?),
            },
            12 => Event::TrajectoryErased {
                trajectory: TrajectoryId(d.u64()?),
                actor: Actor::decode(d)?,
                at_us: d.i64()?,
            },
            13 => Event::Health(Decision::decode(d)?),
            14 => Event::BaselineSet {
                epoch: EpochId(d.u32()?),
                role: Role::from_code(d.u8()?)?,
                source: d.opt(|d| Ok(SourceId(d.u32()?)))?,
                baseline: Baseline::decode(d)?,
                actor: Actor::decode(d)?,
            },
            15 => Event::AnchorSetPublished(AnchorSet {
                id: AnchorSetId(d.u32()?),
                version: d.u32()?,
                name: d.str()?.to_owned(),
                domains: d.list(4, |d| Ok(d.str()?.to_owned()))?,
                anchors: d.list(8, |d| {
                    Ok(Anchor {
                        media: Media::decode(d)?,
                        domain: d.u16()?,
                        split: Split::from_code(d.u8()?)?,
                    })
                })?,
            }),
            16 => Event::AdapterRegistered {
                id: AdapterId(d.u32()?),
                spec: AdapterSpec::decode(d)?,
                matrix: d.list(4, |d| d.f32())?,
            },
            17 => Event::Annotated(Annotation {
                track: TrackKey::decode(d)?,
                key: SignalKey::decode(d)?,
                first_step: d.u32()?,
                signals: d.list(16, |d| {
                    Ok(Signal {
                        surprise: d.f32()?,
                        uncertainty: d.f32()?,
                        gain: d.f32()?,
                        cost: d.f32()?,
                    })
                })?,
            }),
            18 => Event::ReplayDelivered(Delivery {
                run: d.array()?,
                first_batch: d.u64()?,
                batches: d.u32()?,
                catalog: Lsn(d.u64()?),
                ranges: d.list(StepRange::MIN_LEN, StepRange::decode)?,
            }),
            19 => Event::TrajectorySealed {
                id: TrajectoryId(d.u64()?),
                source: SourceId(d.u32()?),
                origin: Origin::decode(d)?,
                sealed: Sealed::decode(d)?,
            },
            _ => return Err(d.erro(format!("evento de tipo desconhecido: {kind}"))),
        })
    }
}

/// Os bytes de uma transação, para o log. Recusa o que passa do teto de um
/// registro, para o erro aparecer antes de gravar.
pub fn encode_record(events: &[Event]) -> Result<Vec<u8>> {
    let mut e = Enc::new();
    e.u8(VERSION).u32(events.len() as u32);
    for ev in events {
        e.u16(ev.kind());
        ev.encode(&mut e)?;
    }
    if e.len() > MAX_RECORD_BYTES {
        return Err(Error::too_large(
            "bytes de um registro do catálogo",
            e.len() as u64,
            MAX_RECORD_BYTES as u64,
        ));
    }
    Ok(e.into_vec())
}

/// Os eventos de um registro do log.
pub fn decode_record(kind: u16, payload: &[u8]) -> Result<Vec<Event>> {
    if kind != RECORD_KIND {
        return Err(Error::Format(format!(
            "registro do tipo {kind}, que não é do catálogo"
        )));
    }
    let mut d = Dec::new(payload, "registro do catálogo");
    let version = d.u8()?;
    if version != VERSION {
        return Err(Error::Format(format!(
            "registro do catálogo na versão {version}; este programa lê a {VERSION}"
        )));
    }
    let events = d.list(3, |d| {
        let kind = d.u16()?;
        Event::decode(kind, d)
    })?;
    d.finish()?;
    Ok(events)
}

/// Lê um evento do log. É assim que se busca o que o retrato não guarda: os
/// valores de uma anotação, a matriz de um adaptador, as âncoras, os trechos de
/// um lote.
pub fn read_event(log: &dyn EventLog, at: EventRef) -> Result<Event> {
    let (kind, payload) = log.read_one(at.lsn)?;
    let mut events = decode_record(kind, &payload)?;
    if at.index as usize >= events.len() {
        return Err(Error::NotFound(format!("não há evento {at} no log")));
    }
    Ok(events.swap_remove(at.index as usize))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::health::{Health, Reason};
    use jepa_types::{BlockAddr, BlockId, Dtype, EncoderId, Metric, Normalization, ShardId};

    fn encoder(n: u8) -> EncoderId {
        EncoderId {
            weights_sha256: [n; 32],
            license: "MIT".into(),
            ema_of: None,
        }
    }

    pub(crate) fn samples() -> Vec<Event> {
        let track = TrackKey {
            epoch: EpochId(1),
            role: Role::Shared,
            trajectory: TrajectoryId(1),
        };
        let range = StepRange {
            track,
            first: 0,
            end: 16,
        };
        let block = BlockRef {
            addr: BlockAddr {
                shard: ShardId([1; 16]),
                offset: 4096,
                len: 900,
                block: BlockId([3; 16]),
                hash: [4; 32],
            },
            trajectory: TrajectoryId(1),
            epoch: EpochId(1),
            role: Role::Shared,
            bundle: BundleId(1),
            first_step: 0,
            step_count: 16,
            gap_steps: 1,
            min_ts_capture_us: 1,
            max_ts_capture_us: 2,
        };
        let metrics = Metrics {
            steps: 16,
            vectors: 64,
            effective_rank: Some(12.5),
            ..Metrics::default()
        };
        let baseline = Baseline {
            metrics,
            windows: 4,
        };
        let media = Media {
            uri: "s3://b/v.mp4".into(),
            sha256: Some([9; 32]),
        };
        let spec = EpochSpec {
            context_encoder: encoder(1),
            target_encoder: encoder(1),
            preprocess_sha256: [2; 32],
            normalization: Normalization::LayerNorm,
            latent_dim: 8,
            grid: (2, 2),
            tubelet: (1, 16, 16),
            dtype: Dtype::F16,
            metric: Metric::Cosine,
            lossy_allowed: false,
        };
        vec![
            Event::EpochRegistered {
                id: EpochId(1),
                name: "e1".into(),
                spec,
            },
            Event::EpochChecked(EpochCheck {
                epoch: EpochId(1),
                passed: true,
                reasons: Reasons::default().with(Reason::Passed),
                references: vec![(Role::Shared, metrics)],
                actor: Actor::Watchdog(1),
                note: String::new(),
            }),
            Event::EpochRetired {
                id: EpochId(1),
                actor: Actor::Person("ana".into()),
                note: "trocado".into(),
            },
            Event::BundleRegistered {
                id: BundleId(1),
                epoch: EpochId(1),
                spec: BundleSpec {
                    predictor_sha256: Some([1; 32]),
                    runtime_sha256: None,
                    action_schema_sha256: None,
                    critic_sha256: None,
                    max_horizon: 8,
                },
            },
            Event::SourceRegistered {
                id: SourceId(1),
                spec: SourceSpec {
                    name: "cam-1".into(),
                    domain: "rua".into(),
                    without_people: false,
                },
            },
            Event::TrajectoryOpened {
                id: TrajectoryId(1),
                spec: TrajectorySpec {
                    source: SourceId(1),
                    key: "t".into(),
                    origin: Origin::Imagined {
                        from: Some((TrajectoryId(4), 7)),
                    },
                    media: Some(media.clone()),
                },
            },
            Event::WriterAcquired {
                trajectory: TrajectoryId(1),
                token: 2,
            },
            Event::TrajectoryClosed {
                trajectory: TrajectoryId(1),
            },
            Event::Commit {
                blocks: vec![CommittedBlock {
                    block,
                    writer_token: 1,
                    gaps: vec![(3, 1)],
                    non_finite: 2,
                }],
            },
            Event::BlocksReplaced {
                track,
                remove: vec![0, 16],
                add: vec![block],
            },
            Event::TrackRetired {
                track,
                covered_by: (EpochId(2), Role::Shared),
            },
            Event::TrajectoryErased {
                trajectory: TrajectoryId(1),
                actor: Actor::Person("Ana".into()),
                at_us: 1_798_761_600_000_000,
            },
            Event::Health(Decision {
                to: Health::Suspect,
                reasons: Reasons::default()
                    .with(Reason::LowRank)
                    .with(Reason::StillScene),
                source: Some(SourceId(1)),
                metrics: Some(metrics),
                baseline: Some(baseline),
                score: 0.5,
                confidence: 1.0,
                actor: Actor::Watchdog(1),
                note: String::new(),
                at_us: 5,
                ranges: vec![range],
            }),
            Event::BaselineSet {
                epoch: EpochId(1),
                role: Role::Shared,
                source: Some(SourceId(1)),
                baseline,
                actor: Actor::Watchdog(1),
            },
            Event::AnchorSetPublished(AnchorSet {
                id: AnchorSetId(1),
                version: 1,
                name: "a".into(),
                domains: vec!["rua".into()],
                anchors: vec![Anchor {
                    media,
                    domain: 0,
                    split: Split::Test,
                }],
            }),
            Event::AdapterRegistered {
                id: AdapterId(1),
                spec: AdapterSpec {
                    query: (EpochId(2), Role::Shared),
                    index: (EpochId(1), Role::Shared),
                    kind: AdapterKind::Ridge { lambda: 1e-3 },
                    anchors: (AnchorSetId(1), 1),
                    evaluation: AdapterEvaluation {
                        k: 10,
                        domains: vec![DomainRecall {
                            domain: "rua".into(),
                            queries: 500,
                            recall: 0.93,
                        }],
                        cosine_p05: 0.95,
                        min_recall: 0.9,
                        degraded_recall: 0.7,
                    },
                },
                matrix: vec![1.0, 0.0, 0.0, 1.0],
            },
            Event::Annotated(Annotation {
                track,
                key: SignalKey {
                    bundle: BundleId(1),
                    horizon: 1,
                    mask_policy: "multibloco".into(),
                },
                first_step: 3,
                signals: vec![Signal {
                    surprise: 0.5,
                    uncertainty: 0.25,
                    gain: 0.125,
                    cost: -3.0,
                }],
            }),
            Event::ReplayDelivered(Delivery {
                run: [7; 16],
                first_batch: 100,
                batches: 50,
                catalog: Lsn(33),
                ranges: vec![range],
            }),
            Event::TrajectorySealed {
                id: TrajectoryId(1),
                source: SourceId(1),
                origin: Origin::Observed,
                sealed: Sealed {
                    has_media: true,
                    bytes: vec![7; 60].into(),
                },
            },
        ]
    }

    #[test]
    fn jepa_0003_r1_todo_evento_vai_e_volta() {
        let all = samples();
        let kinds: Vec<u16> = all.iter().map(Event::kind).collect();
        assert_eq!(kinds, KINDS, "falta exemplo de algum evento");
        let whole = encode_record(&all).unwrap();
        assert_eq!(decode_record(RECORD_KIND, &whole).unwrap(), all);
        for ev in all {
            let bytes = encode_record(std::slice::from_ref(&ev)).unwrap();
            // Cortado em qualquer ponto, ou com sobra, é erro e não pânico.
            for n in 0..bytes.len() {
                assert!(decode_record(RECORD_KIND, &bytes[..n]).is_err());
            }
            let mut more = bytes.clone();
            more.push(0);
            assert!(decode_record(RECORD_KIND, &more).is_err());
        }
    }

    #[test]
    fn jepa_0003_r3_versao_e_tipo_desconhecidos_sao_recusados() {
        let mut b = encode_record(&samples()[6..7]).unwrap();
        let code = |k, b: &[u8]| decode_record(k, b).unwrap_err().code();
        assert_eq!(code(2, &b), "JEPA_E_FORMAT");
        b[5] = 99;
        assert_eq!(code(RECORD_KIND, &b), "JEPA_E_FORMAT", "tipo de evento");
        b[5] = 7;
        assert!(decode_record(RECORD_KIND, &b).is_ok());
        b[0] = 2;
        assert_eq!(code(RECORD_KIND, &b), "JEPA_E_FORMAT", "versão");
    }

    #[test]
    fn registro_grande_demais_e_recusado_antes_de_gravar() {
        let Event::AdapterRegistered { id, spec, .. } = samples().remove(15) else {
            unreachable!()
        };
        let e = Event::AdapterRegistered {
            id,
            spec,
            matrix: vec![0.0; 5 << 20],
        };
        assert_eq!(encode_record(&[e]).unwrap_err().code(), "JEPA_E_TOO_LARGE");
    }
}
