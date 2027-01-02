//! O retrato: o catálogo inteiro em um instante, imutável.
//!
//! Só se muda por evento, com um [`Draft`](crate::Draft). Validar e aplicar são a
//! **mesma função**, e o retrato antigo continua como estava. Por isso o que não
//! se aplica não chega ao log, e o que está no log sempre se aplica de novo ao
//! reabrir.
//!
//! O retrato depende só da sequência de eventos. Nada aqui lê relógio, sorteia
//! ou olha arquivo.

use crate::cow::CowMap;
use crate::event::*;
use crate::health::{Actor, Baseline, Decision, Health, StepRange};
use crate::ids::{AdapterId, AnchorSetId, EventRef, SourceId, TrackKey};
use jepa_types::limits::{BLOCK_ALIGN, MAX_STEPS_PER_BLOCK};
use jepa_types::{
    BlockRef, BundleId, BundleSpec, EpochId, EpochSpec, Error, EventLog, Lsn, Result, Role,
    ShardId, TrajectoryId,
};
use std::ops::Range;
use std::sync::Arc;

/// Onde uma época está na vida dela.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum EpochState {
    /// Existe, mas não recebe escrita: falta passar pelo conjunto de referência.
    Registered = 0,
    Active = 1,
    /// Legível para sempre, e fechada para escrita.
    Retired = 2,
}

/// Uma época registrada.
#[derive(Debug, Clone, PartialEq)]
pub struct Epoch {
    pub id: EpochId,
    pub name: String,
    pub spec: EpochSpec,
    pub state: EpochState,
    /// Papéis que passaram pela referência: só neles se grava.
    pub roles: Vec<Role>,
    /// Cada conferência, e se passou. O detalhe está no evento.
    pub checks: Vec<(EventRef, bool)>,
}

impl Epoch {
    /// Os papéis que existem nesta época: com um *encoder* só, `shared`; com
    /// dois, `context` e `target`.
    pub fn possible_roles(&self) -> &'static [Role] {
        if self.spec.context_encoder.weights_sha256 == self.spec.target_encoder.weights_sha256 {
            &[Role::Shared]
        } else {
            &[Role::Context, Role::Target]
        }
    }
}

/// Um conjunto de modelos registrado.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bundle {
    pub id: BundleId,
    pub epoch: EpochId,
    pub spec: BundleSpec,
}

/// Uma trajetória registrada.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trajectory {
    pub id: TrajectoryId,
    /// Com o nome vazio e sem mídia se ela foi apagada, ou se a chave não está aqui:
    /// veja [`Trajectory::name`].
    pub spec: TrajectorySpec,
    /// O nome e a mídia como estão no log, se vão cifrados.
    pub sealed: Option<Sealed>,
    /// O número do escritor atual. Quem tem outro é recusado.
    pub writer_token: u64,
    pub closed: bool,
    /// Apagada: sobra só o número, sem nome nem mídia.
    pub erased: bool,
    /// O passo seguinte ao último gravado, em qualquer época e papel.
    pub next_step: u32,
}

impl Trajectory {
    pub fn is_imagined(&self) -> bool {
        matches!(self.spec.origin, Origin::Imagined { .. })
    }

    /// O nome que o cliente deu. `None`: foi apagada, ou o nome está cifrado e a chave
    /// não está aqui. Sobra o número.
    pub fn name(&self) -> Option<&str> {
        Some(self.spec.key.as_str()).filter(|k| !k.is_empty())
    }

    /// Há mídia, ainda que o endereço não se leia.
    pub fn has_media(&self) -> bool {
        self.spec.media.is_some() || self.sealed.as_ref().is_some_and(|s| s.has_media)
    }

    /// O que o log diz em claro.
    pub(crate) fn without_names(&self) -> TrajectorySpec {
        TrajectorySpec {
            key: String::new(),
            media: None,
            ..self.spec
        }
    }

    /// O nome está no log, e não se consegue ler.
    pub fn is_locked(&self) -> bool {
        self.sealed.is_some() && self.spec.key.is_empty()
    }
}

/// Nomes que continuaram cifrados depois de [`Snapshot::unlock`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Locked {
    pub no_key: Vec<TrajectoryId>,
    pub damaged: Vec<TrajectoryId>,
}

/// Os passos gravados de uma trilha: `first..end`, sem falha no meio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Track {
    pub first: u32,
    pub end: u32,
}

/// Um bloco visível.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockEntry {
    pub block: BlockRef,
    /// O commit que trouxe os passos pela primeira vez. A compactação mantém.
    pub first_lsn: Lsn,
    /// O evento que pôs **este** bloco no catálogo.
    pub lsn: Lsn,
    pub non_finite: u32,
}

/// Passos seguidos com um só estado de saúde.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub first: u32,
    pub end: u32,
    pub health: Health,
    /// O commit do primeiro e o do último passo. Se o segmento for partido depois de
    /// uma compactação, pode ser um pouco antes do certo: o do bloco que os juntou.
    pub first_lsn: Lsn,
    pub last_lsn: Lsn,
    /// Toda decisão que tocou nele, em ordem.
    pub decisions: Vec<EventRef>,
}

impl Segment {
    /// Espera uma janela do vigia.
    pub fn is_waiting(&self) -> bool {
        matches!(self.health, Health::Unknown | Health::Recovering)
    }
}

/// Um segmento com o que o replay precisa para escolher.
#[derive(Debug, Clone)]
pub struct SegmentView<'a> {
    pub track: TrackKey,
    pub segment: &'a Segment,
    pub trajectory: &'a Trajectory,
}

impl SegmentView<'_> {
    pub fn source(&self) -> SourceId {
        self.trajectory.spec.source
    }

    /// Entra no replay e no índice padrão: saúde boa e passo que aconteceu.
    pub fn is_eligible(&self) -> bool {
        self.segment.health.is_eligible() && !self.trajectory.is_imagined()
    }

    pub fn range(&self) -> StepRange {
        StepRange {
            track: self.track,
            first: self.segment.first,
            end: self.segment.end,
        }
    }
}

/// O que há de vivo em um arquivo de blocos.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shard {
    pub epoch: EpochId,
    pub role: Role,
    pub blocks: u64,
    pub bytes: u64,
    /// Fim do último bloco confirmado. O que houver depois ninguém confirmou.
    pub end: u64,
}

/// Uma linha de base em vigor.
#[derive(Debug, Clone, PartialEq)]
pub struct BaselineEntry {
    pub baseline: Baseline,
    pub actor: Actor,
    pub at: EventRef,
}

/// A versão atual de um conjunto de âncoras. As âncoras estão no evento.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorInfo {
    pub id: AnchorSetId,
    pub version: u32,
    pub name: String,
    pub domains: Vec<String>,
    /// Por assunto: quantas em ajuste, validação e teste.
    pub counts: Vec<[u32; 3]>,
    pub at: EventRef,
}

/// Para que um adaptador serve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterStatus {
    Accepted,
    /// Só a pedido, e recodificando os finalistas.
    Degraded,
    /// Não serve: recodifique.
    Rejected,
}

/// Um adaptador registrado. A matriz está no evento.
#[derive(Debug, Clone, PartialEq)]
pub struct Adapter {
    pub id: AdapterId,
    pub spec: AdapterSpec,
    pub at: EventRef,
}

impl AdapterEvaluation {
    /// Decide pelo **pior** assunto. O cosseno não entra na conta: na simulação,
    /// 0,946 no percentil 5 deu recall de 0,47.
    pub fn status(&self) -> AdapterStatus {
        let worst = self
            .domains
            .iter()
            .map(|d| d.recall)
            .fold(f64::INFINITY, f64::min);
        if self.domains.is_empty() || worst < self.degraded_recall {
            AdapterStatus::Rejected
        } else if worst < self.min_recall {
            AdapterStatus::Degraded
        } else {
            AdapterStatus::Accepted
        }
    }
}

/// Uma anotação em vigor. Os valores por passo estão no evento.
#[derive(Debug, Clone, PartialEq)]
pub struct AnnotationInfo {
    pub track: TrackKey,
    pub key: SignalKey,
    pub first: u32,
    pub end: u32,
    pub at: EventRef,
}

/// Lotes entregues. Os trechos estão no evento.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeliveryInfo {
    pub run: [u8; 16],
    pub first_batch: u64,
    pub batches: u32,
    pub catalog: Lsn,
    pub at: EventRef,
}

pub(crate) type StepKey = (TrackKey, u32);
pub(crate) type BaselineKey = (EpochId, Role, Option<SourceId>);

/// O catálogo inteiro em um instante. Clonar copia ponteiros.
#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    pub(crate) lsn: Lsn,
    /// O evento que se está aplicando. Só tem uso dentro de `change`.
    pub(crate) at: EventRef,
    /// BLAKE3 do último registro aplicado: prova que o retrato é **deste** log.
    pub(crate) last_record: [u8; 32],
    pub(crate) epochs: CowMap<EpochId, Arc<Epoch>>,
    pub(crate) bundles: CowMap<BundleId, Arc<Bundle>>,
    pub(crate) sources: CowMap<SourceId, Arc<SourceSpec>>,
    pub(crate) trajectories: CowMap<TrajectoryId, Arc<Trajectory>>,
    pub(crate) tracks: CowMap<TrackKey, Track>,
    pub(crate) blocks: CowMap<StepKey, Arc<BlockEntry>>,
    pub(crate) gaps: CowMap<StepKey, u32>,
    pub(crate) segments: CowMap<StepKey, Arc<Segment>>,
    pub(crate) shards: CowMap<ShardId, Shard>,
    /// Sem os trechos, que ficam no evento.
    pub(crate) decisions: CowMap<EventRef, Arc<Decision>>,
    pub(crate) baselines: CowMap<BaselineKey, Arc<BaselineEntry>>,
    pub(crate) anchors: CowMap<AnchorSetId, Arc<AnchorInfo>>,
    pub(crate) adapters: CowMap<AdapterId, Arc<Adapter>>,
    pub(crate) annotations: CowMap<(TrackKey, u32, EventRef), Arc<AnnotationInfo>>,
    pub(crate) deliveries: CowMap<EventRef, Arc<DeliveryInfo>>,
    // Os de baixo saem dos de cima; não vão para o *checkpoint*.
    /// Segmentos que esperam o vigia: `unknown` e `recovering`.
    pub(crate) waiting: CowMap<StepKey, ()>,
    pub(crate) epoch_by_print: CowMap<[u8; 32], EpochId>,
    pub(crate) source_by_name: CowMap<String, SourceId>,
    /// O número vai na chave porque o nome pode repetir: quem reabre sem uma chave, e
    /// grava de novo com o mesmo nome, abre outra trajetória. Vale a mais nova.
    pub(crate) trajectory_by_key: CowMap<NameKey, ()>,
}

pub(crate) type NameKey = (SourceId, String, TrajectoryId);

pub(crate) fn invalid<T>(s: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(s.into()))
}

fn expect_id(what: &str, got: u64, want: u64) -> Result<()> {
    if got == want {
        return Ok(());
    }
    Err(Error::Conflict(format!(
        "{what} veio com o número {got}, e o próximo é {want}"
    )))
}

impl Snapshot {
    pub fn new() -> Self {
        Self::default()
    }

    /// A versão do catálogo: o LSN do último registro aplicado.
    pub fn lsn(&self) -> Lsn {
        self.lsn
    }

    // ---------------------------------------------------------------- mudança

    /// Aplica um registro do log e devolve o retrato com ele. Este não muda.
    pub fn apply_record(&self, lsn: Lsn, kind: u16, payload: &[u8]) -> Result<Self> {
        if lsn != self.lsn.next() {
            return Err(Error::Corrupt(format!(
                "o catálogo está no LSN {} e recebeu o {lsn}",
                self.lsn
            )));
        }
        let mut s = self.clone();
        s.lsn = lsn;
        for (i, ev) in decode_record(kind, payload)?.iter().enumerate() {
            s.change(i as u32, ev)?;
        }
        s.last_record = record_hash(kind, payload);
        Ok(s)
    }

    /// Valida e aplica um evento **neste** retrato. Se der erro, o retrato fica
    /// pela metade: quem chama trabalha em um clone e o joga fora.
    pub(crate) fn change(&mut self, index: u32, ev: &Event) -> Result<()> {
        let lsn = self.lsn;
        self.at = EventRef { lsn, index };
        let s = self;
        match ev {
            Event::EpochRegistered { id, name, spec } => s.epoch_registered(*id, name, spec)?,
            Event::EpochChecked(c) => s.epoch_checked(c)?,
            Event::EpochRetired { id, .. } => {
                let mut e = s.epoch_or(*id)?.clone();
                if e.state == EpochState::Retired {
                    return invalid(format!("a época {id} já está aposentada"));
                }
                e.state = EpochState::Retired;
                s.epochs.insert(*id, Arc::new(e));
            }
            Event::BundleRegistered { id, epoch, spec } => {
                expect_id("o bundle", id.0 as u64, s.next_bundle().0 as u64)?;
                s.epoch_or(*epoch)?;
                let b = Bundle {
                    id: *id,
                    epoch: *epoch,
                    spec: spec.clone(),
                };
                s.bundles.insert(*id, Arc::new(b));
            }
            Event::SourceRegistered { id, spec } => {
                expect_id("a fonte", id.0 as u64, s.next_source().0 as u64)?;
                check_name("o nome da fonte", &spec.name)?;
                check_name("o assunto da fonte", &spec.domain)?;
                if s.source_by_name.contains_key(&spec.name) {
                    return Err(Error::Conflict(format!("a fonte {} já existe", spec.name)));
                }
                s.source_by_name.insert(spec.name.clone(), *id);
                s.sources.insert(*id, Arc::new(spec.clone()));
            }
            Event::TrajectoryOpened { id, spec } => s.trajectory_opened(*id, spec)?,
            Event::TrajectorySealed {
                id,
                source,
                origin,
                sealed,
            } => {
                let spec = TrajectorySpec {
                    source: *source,
                    key: String::new(),
                    origin: *origin,
                    media: None,
                };
                if s.source_or(*source)?.without_people || sealed.bytes.len() > MAX_SEALED {
                    return invalid(format!("o nome cifrado da trajetória {id} não cabe aqui"));
                }
                s.new_trajectory(*id, spec, Some(sealed.clone()))?;
            }
            Event::WriterAcquired { trajectory, token } => {
                let mut t = s.trajectory_or(*trajectory)?.clone();
                expect_id("o escritor", *token, t.writer_token + 1)?;
                t.writer_token = *token;
                s.trajectories.insert(*trajectory, Arc::new(t));
            }
            Event::TrajectoryClosed { trajectory } => {
                let mut t = s.trajectory_or(*trajectory)?.clone();
                if t.closed {
                    return invalid(format!("a trajetória {trajectory} já está fechada"));
                }
                t.closed = true;
                s.trajectories.insert(*trajectory, Arc::new(t));
            }
            Event::Commit { blocks } => {
                if blocks.is_empty() {
                    return invalid("commit sem bloco");
                }
                for b in blocks {
                    s.committed(b)?;
                }
            }
            Event::BlocksReplaced { track, remove, add } => s.replaced(track, remove, add)?,
            Event::TrackRetired { track, covered_by } => s.track_retired(track, *covered_by)?,
            Event::TrajectoryErased { trajectory, .. } => s.erased(*trajectory)?,
            Event::Health(d) => s.decided(d)?,
            Event::BaselineSet {
                epoch,
                role,
                source,
                baseline,
                actor,
            } => {
                if !s.epoch_or(*epoch)?.possible_roles().contains(role) {
                    return invalid(format!("a época {epoch} não tem o papel {role}"));
                }
                if let Some(f) = source {
                    s.source_or(*f)?;
                }
                s.set_baseline((*epoch, *role, *source), *baseline, actor)?;
            }
            Event::AnchorSetPublished(a) => s.anchors_published(a)?,
            Event::AdapterRegistered { id, spec, matrix } => s.adapter(*id, spec, matrix)?,
            Event::Annotated(a) => s.annotated(a)?,
            Event::ReplayDelivered(d) => {
                if d.batches == 0 || d.ranges.is_empty() {
                    return invalid("entrega sem lote ou sem trecho");
                }
                if d.catalog >= lsn {
                    return invalid("o sorteio diz ter usado um retrato que não existia");
                }
                let info = DeliveryInfo {
                    run: d.run,
                    first_batch: d.first_batch,
                    batches: d.batches,
                    catalog: d.catalog,
                    at: s.at,
                };
                s.deliveries.insert(s.at, Arc::new(info));
            }
        }
        Ok(())
    }

    fn epoch_registered(&mut self, id: EpochId, name: &str, spec: &EpochSpec) -> Result<()> {
        expect_id("a época", id.0 as u64, self.next_epoch().0 as u64)?;
        check_name("o nome da época", name)?;
        spec.validate()?;
        let print = spec.fingerprint();
        if let Some(other) = self.epoch_by_print.get(&print) {
            return Err(Error::Conflict(format!("este espaço já é a época {other}")));
        }
        self.epoch_by_print.insert(print, id);
        let e = Epoch {
            id,
            name: name.to_owned(),
            spec: spec.clone(),
            state: EpochState::Registered,
            roles: Vec::new(),
            checks: Vec::new(),
        };
        self.epochs.insert(id, Arc::new(e));
        Ok(())
    }

    fn epoch_checked(&mut self, c: &EpochCheck) -> Result<()> {
        let mut e = self.epoch_or(c.epoch)?.clone();
        if e.state == EpochState::Retired {
            return invalid(format!("a época {} está aposentada", c.epoch));
        }
        if c.references.is_empty() {
            return invalid("conferência sem medida nenhuma");
        }
        for (role, metrics) in &c.references {
            if !e.possible_roles().contains(role) {
                return invalid(format!("a época {} não tem o papel {role}", c.epoch));
            }
            if c.passed {
                let baseline = Baseline {
                    metrics: *metrics,
                    windows: 1,
                };
                self.set_baseline((c.epoch, *role, None), baseline, &c.actor)?;
                if !e.roles.contains(role) {
                    e.roles.push(*role);
                    e.roles.sort_unstable();
                }
            }
        }
        if c.passed {
            e.state = EpochState::Active;
        }
        e.checks.push((self.at, c.passed));
        self.epochs.insert(c.epoch, Arc::new(e));
        Ok(())
    }

    fn trajectory_opened(&mut self, id: TrajectoryId, spec: &TrajectorySpec) -> Result<()> {
        spec.check_names()?;
        if let Some(other) = self.trajectory_named(spec.source, &spec.key) {
            return Err(Error::Conflict(format!(
                "{} já é a trajetória {} desta fonte",
                spec.key, other.id
            )));
        }
        self.new_trajectory(id, spec.clone(), None)
    }

    fn new_trajectory(
        &mut self,
        id: TrajectoryId,
        spec: TrajectorySpec,
        sealed: Option<Sealed>,
    ) -> Result<()> {
        expect_id("a trajetória", id.0, self.next_trajectory().0)?;
        self.source_or(spec.source)?;
        if let Origin::Imagined {
            from: Some((t, step)),
        } = spec.origin
        {
            if step >= self.trajectory_or(t)?.next_step {
                return invalid(format!(
                    "a trajetória imaginada parte do passo {step} da {t}, que não existe"
                ));
            }
        }
        if !spec.key.is_empty() {
            self.trajectory_by_key
                .insert((spec.source, spec.key.clone(), id), ());
        }
        let t = Trajectory {
            id,
            spec,
            sealed,
            writer_token: 0,
            closed: false,
            erased: false,
            next_step: 0,
        };
        self.trajectories.insert(id, Arc::new(t));
        Ok(())
    }

    /// O que vale para todo bloco, venha de commit ou de compactação.
    fn check_block(&self, b: &BlockRef) -> Result<()> {
        let n = b.step_count as usize;
        if n == 0 || n > MAX_STEPS_PER_BLOCK || b.first_step.checked_add(n as u32).is_none() {
            return invalid(format!("bloco com {n} passos a partir do {}", b.first_step));
        }
        if b.gap_steps > b.step_count || b.min_ts_capture_us > b.max_ts_capture_us {
            return invalid("bloco com contagem ou tempos impossíveis");
        }
        let a = &b.addr;
        if a.len == 0
            || !a.offset.is_multiple_of(BLOCK_ALIGN)
            || a.offset.checked_add(a.len).is_none()
        {
            return invalid(format!("endereço de bloco impossível: {a:?}"));
        }
        if b.bundle != BundleId(0) && self.bundle_or(b.bundle)?.epoch != b.epoch {
            return Err(Error::SpaceMismatch(format!(
                "o bundle {} não é da época {}",
                b.bundle, b.epoch
            )));
        }
        match self.shards.get(&a.shard) {
            Some(s) if (s.epoch, s.role) != (b.epoch, b.role) => {
                Err(Error::SpaceMismatch(format!(
                    "o arquivo {} é da época {} ({}), e o bloco é da {} ({})",
                    a.shard, s.epoch, s.role, b.epoch, b.role
                )))
            }
            _ => Ok(()),
        }
    }

    fn committed(&mut self, c: &CommittedBlock) -> Result<()> {
        let b = &c.block;
        self.check_block(b)?;
        self.writable(b.epoch, b.role)?;
        let t = self.trajectory_or(b.trajectory)?.clone();
        if c.writer_token != t.writer_token {
            return Err(Error::Fenced {
                trajectory: b.trajectory,
                token: c.writer_token,
                current: t.writer_token,
            });
        }
        let steps = b.steps();
        if t.closed && steps.end > t.next_step {
            return invalid(format!("a trajetória {} está fechada", b.trajectory));
        }
        let track = TrackKey::of(b);
        // Trilha nova pode começar antes do fim da trajetória (recodificação) ou
        // no fim dela (troca de época ao vivo), e nunca depois: deixaria falha.
        let (want, exact) = match self.tracks.get(&track) {
            Some(k) => (k.end, true),
            None => (t.next_step, false),
        };
        if steps.start > want {
            return invalid(format!(
                "falta do passo {want} ao {} em {track}",
                steps.start - 1
            ));
        }
        if exact && steps.start < want {
            return Err(Error::Conflict(format!(
                "{track} já tem até o passo {}, e veio o {}",
                want - 1,
                steps.start
            )));
        }

        let mut covered = 0u32;
        let mut at = steps.start;
        for &(first, n) in &c.gaps {
            let end = first.checked_add(n).filter(|e| *e <= steps.end);
            let (true, Some(end)) = (n > 0 && first >= at, end) else {
                return invalid(format!("buraco ({first}, {n}) fora do bloco {steps:?}"));
            };
            covered += n;
            at = end;
            self.add_gap(track, first, n);
        }
        if covered != b.gap_steps as u32 {
            return invalid(format!(
                "o bloco diz ter {} passos de buraco, e a lista tem {covered}",
                b.gap_steps
            ));
        }

        let next_step = t.next_step.max(steps.end);
        if next_step != t.next_step {
            self.trajectories
                .insert(b.trajectory, Arc::new(Trajectory { next_step, ..t }));
        }
        let first = self.tracks.get(&track).map_or(steps.start, |k| k.first);
        let end = steps.end;
        self.tracks.insert(track, Track { first, end });
        self.put_block(BlockEntry {
            block: *b,
            first_lsn: self.lsn,
            lsn: self.lsn,
            non_finite: c.non_finite,
        });
        self.extend_segment(track, steps);
        Ok(())
    }

    /// Buracos vizinhos viram um.
    fn add_gap(&mut self, track: TrackKey, first: u32, n: u32) {
        if let Some((&(t, f), &m)) = self.gaps.last_le(&(track, first)) {
            if t == track && f + m == first {
                self.gaps.insert((track, f), m + n);
                return;
            }
        }
        self.gaps.insert((track, first), n);
    }

    fn put_block(&mut self, e: BlockEntry) {
        let b = &e.block;
        let end = b.addr.offset + b.addr.len;
        let mut s = self.shards.get(&b.addr.shard).copied().unwrap_or(Shard {
            epoch: b.epoch,
            role: b.role,
            blocks: 0,
            bytes: 0,
            end,
        });
        s.blocks += 1;
        s.bytes += b.addr.len;
        s.end = s.end.max(end);
        self.shards.insert(b.addr.shard, s);
        self.blocks
            .insert((TrackKey::of(b), b.first_step), Arc::new(e));
    }

    /// Tira o bloco. Arquivo sem nenhum bloco vivo sai do mapa: pode ser apagado
    /// quando nenhum retrato antigo o usar.
    fn take_block(&mut self, track: TrackKey, first: u32) -> Option<Arc<BlockEntry>> {
        let e = self.blocks.remove(&(track, first))?;
        let id = e.block.addr.shard;
        let mut s = *self.shards.get(&id).expect("todo bloco tem arquivo");
        s.blocks -= 1;
        s.bytes -= e.block.addr.len;
        if s.blocks == 0 {
            self.shards.remove(&id);
        } else {
            self.shards.insert(id, s);
        }
        Some(e)
    }

    /// Passos novos entram no segmento do fim se ele ainda não foi avaliado.
    fn extend_segment(&mut self, track: TrackKey, steps: Range<u32>) {
        let last = self.segments.last_le(&(track, u32::MAX));
        if let Some((&(t, _), g)) = last {
            if t == track && g.end == steps.start && g.decisions.is_empty() {
                let mut g = (**g).clone();
                g.end = steps.end;
                g.last_lsn = self.lsn;
                self.put_segment(track, g);
                return;
            }
        }
        let g = Segment {
            first: steps.start,
            end: steps.end,
            health: Health::Unknown,
            first_lsn: self.lsn,
            last_lsn: self.lsn,
            decisions: Vec::new(),
        };
        self.put_segment(track, g);
    }

    fn put_segment(&mut self, track: TrackKey, g: Segment) {
        let k = (track, g.first);
        if g.is_waiting() {
            self.waiting.insert(k, ());
        } else {
            self.waiting.remove(&k);
        }
        self.segments.insert(k, Arc::new(g));
    }

    fn replaced(&mut self, track: &TrackKey, remove: &[u32], add: &[BlockRef]) -> Result<()> {
        if remove.is_empty() || add.is_empty() {
            return invalid("troca sem bloco para tirar ou para pôr");
        }
        let mut old = Vec::with_capacity(remove.len());
        for &first in remove {
            let Some(e) = self.take_block(*track, first) else {
                return Err(Error::Conflict(format!(
                    "não há bloco no passo {first} em {track}"
                )));
            };
            old.push(e);
        }
        let chain = |mut it: Box<dyn Iterator<Item = Range<u32>> + '_>| -> Result<Range<u32>> {
            let mut all = it.next().expect("lista conferida acima");
            for r in it {
                if r.start != all.end {
                    return invalid(format!("os blocos da troca não são seguidos em {track}"));
                }
                all.end = r.end;
            }
            Ok(all)
        };
        let out = chain(Box::new(old.iter().map(|e| e.block.steps())))?;
        for b in add {
            if TrackKey::of(b) != *track {
                return Err(Error::SpaceMismatch(format!(
                    "a troca é em {track}, e o bloco novo é de {}",
                    TrackKey::of(b)
                )));
            }
            self.check_block(b)?;
        }
        let new = chain(Box::new(add.iter().map(BlockRef::steps)))?;
        if new != out {
            return invalid(format!("saem os passos {out:?} e entram os {new:?}"));
        }
        for b in add {
            let s = b.steps();
            let from = |e: &&Arc<BlockEntry>| {
                e.block.steps().start < s.end && e.block.steps().end > s.start
            };
            let first_lsn = old.iter().filter(from).map(|e| e.first_lsn).min();
            self.put_block(BlockEntry {
                block: *b,
                first_lsn: first_lsn.expect("os mesmos passos"),
                lsn: self.lsn,
                non_finite: old
                    .iter()
                    .filter(|e| s.contains(&e.block.first_step))
                    .map(|e| e.non_finite)
                    .fold(0, u32::saturating_add),
            });
        }
        Ok(())
    }

    fn track_retired(&mut self, track: &TrackKey, by: (EpochId, Role)) -> Result<()> {
        let old = self.track_or(track)?;
        let new = TrackKey {
            epoch: by.0,
            role: by.1,
            trajectory: track.trajectory,
        };
        if new.epoch == track.epoch {
            return invalid("uma trilha só sai em troca de outra época");
        }
        match self.tracks.get(&new) {
            Some(n) if n.first <= old.first && n.end >= old.end => {}
            n => {
                return invalid(format!(
                    "{track} tem os passos {} a {}, e {new} ainda não os cobre ({n:?})",
                    old.first,
                    old.end - 1
                ))
            }
        }
        self.drop_track(*track);
        Ok(())
    }

    fn erased(&mut self, id: TrajectoryId) -> Result<()> {
        let t = self.trajectory_or(id)?.clone();
        self.trajectory_by_key
            .remove(&(t.spec.source, t.spec.key.clone(), id));
        let gone = Trajectory {
            sealed: None,
            spec: t.without_names(),
            closed: true,
            erased: true,
            ..t
        };
        self.trajectories.insert(id, Arc::new(gone));
        for track in self.tracks_of(id).collect::<Vec<_>>() {
            self.drop_track(track);
        }
        Ok(())
    }

    fn drop_track(&mut self, track: TrackKey) {
        for first in of_track(&self.blocks, track).collect::<Vec<_>>() {
            self.take_block(track, first);
        }
        for first in of_track(&self.segments, track).collect::<Vec<_>>() {
            self.segments.remove(&(track, first));
            self.waiting.remove(&(track, first));
        }
        for first in of_track(&self.gaps, track).collect::<Vec<_>>() {
            self.gaps.remove(&(track, first));
        }
        let notes: Vec<_> = self
            .annotations
            .iter_from(&(track, 0, EventRef::default()))
            .map(|(k, _)| *k)
            .take_while(|k| k.0 == track)
            .collect();
        for k in notes {
            self.annotations.remove(&k);
        }
        self.tracks.remove(&track);
    }

    fn decided(&mut self, d: &Decision) -> Result<()> {
        if d.to == Health::Unknown || d.ranges.is_empty() || d.reasons.is_empty() {
            return invalid("decisão sem estado, sem trecho ou sem motivo");
        }
        if let Some(f) = d.source {
            self.source_or(f)?;
        }
        for r in &d.ranges {
            let k = self.track_or(&r.track)?;
            if r.first >= r.end || r.first < k.first || r.end > k.end {
                return invalid(format!(
                    "decisão sobre os passos {} a {} de {}, que tem {k:?}",
                    r.first, r.end, r.track
                ));
            }
            self.set_health(r, d)?;
        }
        let head = Decision {
            ranges: Vec::new(),
            ..d.clone()
        };
        self.decisions.insert(self.at, Arc::new(head));
        Ok(())
    }

    /// Parte os segmentos nas bordas do trecho e muda o estado do meio. A decisão
    /// fica no histórico mesmo quando não muda nada. Do vigia, uma mudança que o
    /// diagrama não permite não vale; de uma pessoa, é erro, para ela saber.
    fn set_health(&mut self, r: &StepRange, d: &Decision) -> Result<()> {
        let start = match self.segments.last_le(&(r.track, r.first)) {
            Some((k, _)) if k.0 == r.track => *k,
            _ => (r.track, r.first),
        };
        let touched: Vec<_> = self
            .segments
            .iter_from(&start)
            .take_while(|(k, _)| k.0 == r.track && k.1 < r.end)
            .filter(|(_, g)| g.end > r.first)
            .map(|(_, g)| g.clone())
            .collect();
        for g in touched {
            let allowed = g.health.can_become(d.to);
            if !allowed && matches!(d.actor, Actor::Person(_)) {
                return invalid(format!(
                    "os passos {} a {} de {} estão em {}, e daí não se vai para {}",
                    g.first,
                    g.end - 1,
                    r.track,
                    g.health,
                    d.to
                ));
            }
            let mid = g.first.max(r.first)..g.end.min(r.end);
            if g.first < mid.start {
                self.put_piece(r.track, &g, g.first..mid.start, None);
            }
            if mid.end < g.end {
                self.put_piece(r.track, &g, mid.end..g.end, None);
            }
            let to = if allowed { d.to } else { g.health };
            self.put_piece(r.track, &g, mid, Some(to));
        }
        Ok(())
    }

    fn put_piece(&mut self, track: TrackKey, g: &Segment, steps: Range<u32>, to: Option<Health>) {
        let mut p = g.clone();
        if steps.start != g.first {
            p.first_lsn = self.lsn_of(track, steps.start);
        }
        if steps.end != g.end {
            p.last_lsn = self.lsn_of(track, steps.end - 1);
        }
        (p.first, p.end) = (steps.start, steps.end);
        if let Some(h) = to {
            p.health = h;
            p.decisions.push(self.at);
        }
        self.put_segment(track, p);
    }

    fn lsn_of(&self, track: TrackKey, step: u32) -> Lsn {
        self.block_at(track, step).map_or(self.lsn, |e| e.first_lsn)
    }

    fn set_baseline(&mut self, key: BaselineKey, baseline: Baseline, actor: &Actor) -> Result<()> {
        let m = &baseline.metrics;
        let all = [
            m.norm_mean,
            m.norm_std,
            m.std_p5,
            m.std_p50,
            m.dispersion,
            m.step_dispersion,
            m.effective_rank.unwrap_or(0.0),
        ];
        if baseline.windows == 0 || !all.iter().all(|x| x.is_finite() && *x >= 0.0) {
            return invalid("linha de base vazia ou com medida impossível");
        }
        let e = BaselineEntry {
            baseline,
            actor: actor.clone(),
            at: self.at,
        };
        self.baselines.insert(key, Arc::new(e));
        Ok(())
    }

    fn anchors_published(&mut self, a: &AnchorSet) -> Result<()> {
        match self.anchors.get(&a.id) {
            Some(old) => expect_id(
                "a versão do conjunto de âncoras",
                a.version as u64,
                old.version as u64 + 1,
            )?,
            None => {
                expect_id(
                    "o conjunto de âncoras",
                    a.id.0 as u64,
                    self.next_anchor_set().0 as u64,
                )?;
                expect_id("a versão do conjunto de âncoras", a.version as u64, 1)?;
            }
        }
        check_name("o nome do conjunto de âncoras", &a.name)?;
        let mut counts = vec![[0u32; 3]; a.domains.len()];
        for (i, d) in a.domains.iter().enumerate() {
            check_name("o assunto", d)?;
            if a.domains[..i].contains(d) {
                return invalid(format!("o assunto {d} aparece duas vezes"));
            }
        }
        for x in &a.anchors {
            check_name("o endereço da mídia da âncora", &x.media.uri)?;
            if x.media.sha256.is_none() {
                return invalid(format!("âncora sem o hash da mídia: {}", x.media.uri));
            }
            match counts.get_mut(x.domain as usize) {
                Some(c) => c[x.split as usize] += 1,
                None => return invalid(format!("âncora em assunto inexistente: {}", x.domain)),
            }
        }
        if counts.is_empty() {
            return invalid("conjunto de âncoras sem assunto");
        }
        for (d, c) in a.domains.iter().zip(&counts) {
            if c.contains(&0) {
                return invalid(format!(
                    "o assunto {d} precisa de âncora em ajuste, validação e teste; tem {c:?}"
                ));
            }
        }
        let info = AnchorInfo {
            id: a.id,
            version: a.version,
            name: a.name.clone(),
            domains: a.domains.clone(),
            counts,
            at: self.at,
        };
        self.anchors.insert(a.id, Arc::new(info));
        Ok(())
    }

    fn adapter(&mut self, id: AdapterId, spec: &AdapterSpec, matrix: &[f32]) -> Result<()> {
        expect_id("o adaptador", id.0 as u64, self.next_adapter().0 as u64)?;
        if spec.query == spec.index {
            return invalid("adaptador de um espaço para ele mesmo");
        }
        let mut dims = [0usize; 2];
        for (dim, (epoch, role)) in dims.iter_mut().zip([spec.query, spec.index]) {
            let e = self.epoch_or(epoch)?;
            if !e.possible_roles().contains(&role) {
                return invalid(format!("a época {epoch} não tem o papel {role}"));
            }
            *dim = e.spec.latent_dim as usize;
        }
        if matches!(spec.kind, AdapterKind::Procrustes) && dims[0] != dims[1] {
            return invalid(format!(
                "Procrustes pede a mesma dimensão, e são {} e {}",
                dims[0], dims[1]
            ));
        }
        if Some(matrix.len()) != dims[0].checked_mul(dims[1])
            || !matrix.iter().all(|x| x.is_finite())
        {
            return invalid(format!(
                "a matriz do adaptador tem de ter {}x{} números finitos, e tem {}",
                dims[0],
                dims[1],
                matrix.len()
            ));
        }
        let set = self
            .anchors
            .get(&spec.anchors.0)
            .filter(|a| a.version == spec.anchors.1)
            .ok_or_else(|| {
                Error::NotFound(format!(
                    "a versão {} do conjunto de âncoras {} não é a atual",
                    spec.anchors.1, spec.anchors.0
                ))
            })?;
        let v = &spec.evaluation;
        for d in &set.domains {
            if v.domains.iter().filter(|r| r.domain == *d).count() != 1 {
                return invalid(format!("falta o recall do assunto {d}, ou veio repetido"));
            }
        }
        let bounds = (0.0..=v.min_recall).contains(&v.degraded_recall) && v.min_recall <= 1.0;
        let measured = v
            .domains
            .iter()
            .all(|r| r.queries > 0 && (0.0..=1.0).contains(&r.recall));
        if !bounds || !measured || v.k == 0 || v.domains.len() != set.domains.len() {
            return invalid("medida de adaptador impossível ou de assunto desconhecido");
        }
        let a = Adapter {
            id,
            spec: spec.clone(),
            at: self.at,
        };
        self.adapters.insert(id, Arc::new(a));
        Ok(())
    }

    fn annotated(&mut self, a: &Annotation) -> Result<()> {
        check_name("a política de máscara", &a.key.mask_policy)?;
        let bundle = self.bundle_or(a.key.bundle)?;
        if bundle.epoch != a.track.epoch {
            return Err(Error::SpaceMismatch(format!(
                "o bundle {} não é da época {}",
                bundle.id, a.track.epoch
            )));
        }
        if a.key.horizon > bundle.spec.max_horizon {
            return invalid(format!(
                "horizonte {} fora de 0 a {}",
                a.key.horizon, bundle.spec.max_horizon
            ));
        }
        let k = self.track_or(&a.track)?;
        let n = u32::try_from(a.signals.len()).unwrap_or(u32::MAX);
        let end = a.first_step.saturating_add(n);
        if n == 0 || a.first_step < k.first || end > k.end {
            return invalid(format!(
                "anotação dos passos {} a {end} de {}, que tem {k:?}",
                a.first_step, a.track
            ));
        }
        if a.signals.iter().any(|s| {
            let all = [s.surprise, s.uncertainty, s.gain, s.cost];
            all.iter().any(|x| x.is_infinite()) || s.surprise < 0.0
        }) {
            return invalid("surpresa negativa ou valor infinito na anotação");
        }
        // A anterior sai do retrato quando a nova a cobre inteira; no log ela
        // continua.
        let covered: Vec<_> = self
            .annotations
            .iter_from(&(a.track, a.first_step, EventRef::default()))
            .take_while(|(k, _)| k.0 == a.track && k.1 < end)
            .filter(|(_, x)| x.end <= end && x.key == a.key)
            .map(|(k, _)| *k)
            .collect();
        for k in covered {
            self.annotations.remove(&k);
        }
        let info = AnnotationInfo {
            track: a.track,
            key: a.key.clone(),
            first: a.first_step,
            end,
            at: self.at,
        };
        self.annotations
            .insert((a.track, a.first_step, self.at), Arc::new(info));
        Ok(())
    }

    // -------------------------------------------------------------- consultas

    pub fn next_epoch(&self) -> EpochId {
        EpochId(self.epochs.last().map_or(0, |(k, _)| k.0) + 1)
    }
    pub fn next_bundle(&self) -> BundleId {
        BundleId(self.bundles.last().map_or(0, |(k, _)| k.0) + 1)
    }
    pub fn next_source(&self) -> SourceId {
        SourceId(self.sources.last().map_or(0, |(k, _)| k.0) + 1)
    }
    pub fn next_trajectory(&self) -> TrajectoryId {
        TrajectoryId(self.trajectories.last().map_or(0, |(k, _)| k.0) + 1)
    }
    pub fn next_anchor_set(&self) -> AnchorSetId {
        AnchorSetId(self.anchors.last().map_or(0, |(k, _)| k.0) + 1)
    }
    pub fn next_adapter(&self) -> AdapterId {
        AdapterId(self.adapters.last().map_or(0, |(k, _)| k.0) + 1)
    }

    pub fn epoch(&self, id: EpochId) -> Option<&Epoch> {
        self.epochs.get(&id).map(|e| &**e)
    }
    pub fn epochs(&self) -> impl Iterator<Item = &Epoch> {
        self.epochs.values().map(|e| &**e)
    }
    /// A época deste espaço, pelos *hashes*.
    pub fn epoch_of(&self, spec: &EpochSpec) -> Option<&Epoch> {
        self.epoch(*self.epoch_by_print.get(&spec.fingerprint())?)
    }
    pub fn epoch_or(&self, id: EpochId) -> Result<&Epoch> {
        self.epoch(id)
            .ok_or_else(|| Error::NotFound(format!("a época {id} não existe")))
    }

    pub fn bundle(&self, id: BundleId) -> Option<&Bundle> {
        self.bundles.get(&id).map(|b| &**b)
    }
    pub fn bundles(&self) -> impl Iterator<Item = &Bundle> {
        self.bundles.values().map(|b| &**b)
    }
    fn bundle_or(&self, id: BundleId) -> Result<&Bundle> {
        self.bundle(id)
            .ok_or_else(|| Error::NotFound(format!("o bundle {id} não existe")))
    }

    pub fn source(&self, id: SourceId) -> Option<&SourceSpec> {
        self.sources.get(&id).map(|s| &**s)
    }
    pub fn sources(&self) -> impl Iterator<Item = (SourceId, &SourceSpec)> {
        self.sources.iter().map(|(k, s)| (*k, &**s))
    }
    pub(crate) fn source_or(&self, id: SourceId) -> Result<&Arc<SourceSpec>> {
        self.sources
            .get(&id)
            .ok_or_else(|| Error::NotFound(format!("a fonte {id} não existe")))
    }

    pub fn trajectory(&self, id: TrajectoryId) -> Option<&Trajectory> {
        self.trajectories.get(&id).map(|t| &**t)
    }
    /// A trajetória que a fonte chama de `key`. O nome de uma apagada sumiu com ela.
    pub fn trajectory_named(&self, source: SourceId, key: &str) -> Option<&Trajectory> {
        let last = (source, key.to_owned(), TrajectoryId(u64::MAX));
        let ((s, k, id), ()) = self.trajectory_by_key.last_le(&last)?;
        let found = *s == source && k == key;
        self.trajectory(*id).filter(|_| found)
    }

    /// Abre os nomes que vieram cifrados do log. `open` devolve os bytes em claro, ou
    /// `None` se a chave não está aqui: a trajetória fica só com o número, e isso não é
    /// estrago. Volta com as que ficaram fechadas, e com as que têm chave e não abrem.
    ///
    /// O catálogo do log não depende disto: [`Snapshot::state_hash`] e o *checkpoint*
    /// são os mesmos com as chaves e sem elas.
    pub fn unlock(
        &mut self,
        mut open: impl FnMut(TrajectoryId, &[u8]) -> Result<Option<Vec<u8>>>,
    ) -> Result<Locked> {
        let mut report = Locked::default();
        let mut named = Vec::new();
        for t in self.trajectories().filter(|t| t.is_locked()) {
            let Some(sealed) = &t.sealed else { continue };
            let mut spec = t.spec.clone();
            let opened = open(t.id, &sealed.bytes).and_then(|secret| {
                let Some(secret) = secret else {
                    return Ok(None);
                };
                spec.reveal(&secret)?;
                if spec.media.is_some() != sealed.has_media {
                    return Err(Error::Corrupt("a mídia não é a que o log diz".into()));
                }
                Ok(Some(()))
            });
            match opened {
                Ok(Some(())) => named.push(Trajectory { spec, ..t.clone() }),
                Ok(None) => report.no_key.push(t.id),
                Err(e @ (Error::Io { .. } | Error::ReadOnly(_))) => return Err(e),
                Err(_) => report.damaged.push(t.id),
            }
        }
        for t in named {
            let key = (t.spec.source, t.spec.key.clone(), t.id);
            self.trajectory_by_key.insert(key, ());
            self.trajectories.insert(t.id, Arc::new(t));
        }
        Ok(report)
    }
    pub fn trajectories(&self) -> impl Iterator<Item = &Trajectory> {
        self.trajectories.values().map(|t| &**t)
    }
    /// A trajetória, se existe e não foi apagada.
    pub fn trajectory_or(&self, id: TrajectoryId) -> Result<&Trajectory> {
        match self.trajectory(id) {
            Some(t) if t.erased => Err(Error::Shredded(id)),
            Some(t) => Ok(t),
            None => Err(Error::NotFound(format!("a trajetória {id} não existe"))),
        }
    }

    /// Os blocos desta trajetória são cifrados com uma chave só dela. Vale para
    /// toda fonte que ninguém declarou sem pessoas.
    pub fn is_encrypted(&self, t: &Trajectory) -> bool {
        self.has_people(t.spec.source)
    }
    /// Sem a declaração do dono de que não há, há.
    pub(crate) fn has_people(&self, source: SourceId) -> bool {
        !self.source(source).is_some_and(|s| s.without_people)
    }

    /// A época aceita escrita neste papel.
    pub fn writable(&self, epoch: EpochId, role: Role) -> Result<&Epoch> {
        let e = self.epoch_or(epoch)?;
        match e.state {
            EpochState::Active if e.roles.contains(&role) => Ok(e),
            EpochState::Active if e.possible_roles().contains(&role) => invalid(format!(
                "o papel {role} da época {epoch} não passou pelo conjunto de referência"
            )),
            EpochState::Active => invalid(format!("a época {epoch} não tem o papel {role}")),
            EpochState::Registered => invalid(format!(
                "a época {epoch} ainda não passou pelo conjunto de referência"
            )),
            EpochState::Retired => invalid(format!("a época {epoch} está aposentada")),
        }
    }

    pub fn track(&self, k: &TrackKey) -> Option<Track> {
        self.tracks.get(k).copied()
    }
    fn track_or(&self, k: &TrackKey) -> Result<Track> {
        self.track(k)
            .ok_or_else(|| Error::NotFound(format!("não há passos em {k}")))
    }
    pub fn tracks(&self) -> impl Iterator<Item = (TrackKey, Track)> + '_ {
        self.tracks.iter().map(|(k, t)| (*k, *t))
    }
    /// As trilhas de uma trajetória, em todas as épocas e papéis.
    pub fn tracks_of(&self, trajectory: TrajectoryId) -> impl Iterator<Item = TrackKey> + '_ {
        self.epochs
            .keys()
            .flat_map(|e| Role::ALL.iter().map(move |r| (*e, *r)))
            .map(move |(epoch, role)| TrackKey {
                epoch,
                role,
                trajectory,
            })
            .filter(|k| self.tracks.contains_key(k))
    }

    /// O bloco que tem este passo.
    pub fn block_at(&self, track: TrackKey, step: u32) -> Option<&BlockEntry> {
        let ((t, _), e) = self.blocks.last_le(&(track, step))?;
        (*t == track && e.block.steps().contains(&step)).then_some(&**e)
    }

    /// Os blocos com algum destes passos, em ordem.
    pub fn blocks_in(
        &self,
        track: TrackKey,
        steps: Range<u32>,
    ) -> impl Iterator<Item = &BlockEntry> {
        let from = self
            .block_at(track, steps.start)
            .map_or(steps.start, |e| e.block.first_step);
        self.blocks
            .iter_from(&(track, from))
            .take_while(move |(k, _)| k.0 == track && k.1 < steps.end)
            .map(|(_, e)| &**e)
    }

    /// Todos os blocos visíveis.
    pub fn blocks(&self) -> impl Iterator<Item = &BlockEntry> {
        self.blocks.values().map(|e| &**e)
    }

    /// Os buracos de captura, em trechos de passos.
    pub fn gaps_in(&self, track: TrackKey, steps: Range<u32>) -> Vec<Range<u32>> {
        let from = match self.gaps.last_le(&(track, steps.start)) {
            Some((k, _)) if k.0 == track => *k,
            _ => (track, steps.start),
        };
        self.gaps
            .iter_from(&from)
            .take_while(|(k, _)| k.0 == track && k.1 < steps.end)
            .map(|(k, n)| k.1.max(steps.start)..(k.1 + n).min(steps.end))
            .filter(|r| r.start < r.end)
            .collect()
    }

    fn view<'a>(&'a self, k: &StepKey, g: &'a Arc<Segment>) -> SegmentView<'a> {
        SegmentView {
            track: k.0,
            segment: g,
            trajectory: self
                .trajectory(k.0.trajectory)
                .expect("todo segmento tem trajetória"),
        }
    }

    /// Os segmentos de uma época e papel, por trajetória e por passo.
    pub fn segments(&self, epoch: EpochId, role: Role) -> impl Iterator<Item = SegmentView<'_>> {
        let from = TrackKey {
            epoch,
            role,
            trajectory: TrajectoryId(0),
        };
        self.segments
            .iter_from(&(from, 0))
            .take_while(move |(k, _)| (k.0.epoch, k.0.role) == (epoch, role))
            .map(|(k, g)| self.view(k, g))
    }

    /// Os segmentos de uma trilha que têm algum destes passos.
    pub fn segments_in(
        &self,
        track: TrackKey,
        steps: Range<u32>,
    ) -> impl Iterator<Item = SegmentView<'_>> {
        let from = match self.segments.last_le(&(track, steps.start)) {
            Some((k, _)) if k.0 == track => *k,
            _ => (track, steps.start),
        };
        self.segments
            .iter_from(&from)
            .take_while(move |(k, _)| k.0 == track && k.1 < steps.end)
            .filter(move |(_, g)| g.end > steps.start)
            .map(|(k, g)| self.view(k, g))
    }

    /// Os segmentos que esperam o vigia, por época, papel, trajetória e passo.
    pub fn waiting(&self) -> impl Iterator<Item = SegmentView<'_>> {
        self.waiting
            .keys()
            .map(|k| self.view(k, self.segments.get(k).expect("tirado junto")))
    }

    pub fn shard(&self, id: ShardId) -> Option<Shard> {
        self.shards.get(&id).copied()
    }
    /// Os arquivos com algum bloco vivo neste retrato.
    pub fn shards(&self) -> impl Iterator<Item = (ShardId, Shard)> + '_ {
        self.shards.iter().map(|(k, s)| (*k, *s))
    }

    /// Uma decisão de saúde, sem os trechos.
    pub fn decision(&self, at: EventRef) -> Option<&Decision> {
        self.decisions.get(&at).map(|d| &**d)
    }

    /// A linha de base da fonte; sem ela, a da época.
    pub fn baseline(
        &self,
        epoch: EpochId,
        role: Role,
        source: Option<SourceId>,
    ) -> Option<&BaselineEntry> {
        self.baselines.get(&(epoch, role, source)).map(|b| &**b)
    }

    pub fn anchor_set(&self, id: AnchorSetId) -> Option<&AnchorInfo> {
        self.anchors.get(&id).map(|a| &**a)
    }

    pub fn adapter_info(&self, id: AdapterId) -> Option<&Adapter> {
        self.adapters.get(&id).map(|a| &**a)
    }
    pub fn adapters(&self) -> impl Iterator<Item = &Adapter> {
        self.adapters.values().map(|a| &**a)
    }
    /// O conjunto de âncoras mudou depois do ajuste, por exemplo porque alguém
    /// pediu a exclusão de uma delas.
    pub fn adapter_is_outdated(&self, a: &Adapter) -> bool {
        self.anchor_set(a.spec.anchors.0)
            .is_none_or(|s| s.version != a.spec.anchors.1)
    }

    /// As anotações em vigor de uma trilha, por passo inicial. Onde duas da mesma
    /// chave se cruzam, vale a de `at` maior.
    pub fn annotations(&self, track: TrackKey) -> impl Iterator<Item = &AnnotationInfo> {
        self.annotations
            .iter_from(&(track, 0, EventRef::default()))
            .take_while(move |(k, _)| k.0 == track)
            .map(|(_, a)| &**a)
    }

    /// Os lotes entregues desde `from`, em ordem.
    pub fn deliveries(&self, from: Lsn) -> impl Iterator<Item = &DeliveryInfo> {
        let from = EventRef {
            lsn: from,
            index: 0,
        };
        self.deliveries.iter_from(&from).map(|(_, d)| &**d)
    }

    /// As entregas que usaram algum destes passos: é como se acham os lotes que já
    /// saíram com um trecho que depois foi para a quarentena. Os trechos de cada
    /// entrega são lidos do log.
    ///
    /// Vale também para o que já saiu do catálogo, apagado ou recodificado. Por isso
    /// olha todas: o trecho de hoje pode ter entrado depois da entrega.
    pub fn deliveries_using(&self, log: &dyn EventLog, r: &StepRange) -> Result<Vec<DeliveryInfo>> {
        let mut out = Vec::new();
        for info in self.deliveries(Lsn::ZERO) {
            let Event::ReplayDelivered(d) = read_event(log, info.at)? else {
                return Err(Error::Corrupt(format!("{:?} não é uma entrega", info.at)));
            };
            let uses = |x: &StepRange| x.track == r.track && x.first < r.end && r.first < x.end;
            if d.ranges.iter().any(uses) {
                out.push(info.clone());
            }
        }
        Ok(out)
    }

    /// Os passos de `track` que ainda faltam na época nova. É por aqui que uma
    /// recodificação interrompida sabe de onde continuar.
    ///
    /// Erro se a trilha nova começa depois da antiga, como na troca de época ao vivo:
    /// trilha só cresce para a frente, e o começo não entra mais nela.
    pub fn missing_in(&self, track: TrackKey, epoch: EpochId, role: Role) -> Result<Range<u32>> {
        let old = self.track_or(&track)?;
        let new = TrackKey {
            epoch,
            role,
            ..track
        };
        Ok(match self.track(&new) {
            Some(n) if n.first > old.first => {
                return Err(Error::Conflict(format!(
                    "{new} começa no passo {}, e os passos {} a {} de {track} não entram mais nela",
                    n.first,
                    old.first,
                    n.first.min(old.end) - 1
                )))
            }
            Some(n) => n.end.clamp(old.first, old.end)..old.end,
            None => old.first..old.end,
        })
    }

    /// A licença de cada *encoder* das épocas pedidas. Toda exportação leva.
    pub fn licenses(&self, epochs: impl IntoIterator<Item = EpochId>) -> Result<Vec<License>> {
        let mut out = Vec::new();
        for id in epochs {
            let e = self.epoch_or(id)?;
            let mut push = |role, enc: &jepa_types::EncoderId| {
                out.push(License {
                    epoch: id,
                    role,
                    weights_sha256: enc.weights_sha256,
                    license: enc.license.clone(),
                })
            };
            if e.possible_roles() == [Role::Shared] {
                push(Role::Shared, &e.spec.target_encoder);
            } else {
                push(Role::Context, &e.spec.context_encoder);
                push(Role::Target, &e.spec.target_encoder);
            }
        }
        Ok(out)
    }
}

/// A licença de um *encoder*, para acompanhar os latentes que ele gerou.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct License {
    pub epoch: EpochId,
    pub role: Role,
    pub weights_sha256: [u8; 32],
    pub license: String,
}

/// Os passos iniciais do que há de uma trilha em um mapa.
fn of_track<V: Clone>(m: &CowMap<StepKey, V>, track: TrackKey) -> impl Iterator<Item = u32> + '_ {
    m.iter_from(&(track, 0))
        .take_while(move |(k, _)| k.0 == track)
        .map(|(k, _)| k.1)
}

pub(crate) fn record_hash(kind: u16, payload: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&kind.to_le_bytes()).update(payload);
    *h.finalize().as_bytes()
}
