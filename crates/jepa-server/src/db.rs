//! O que cada ordem faz no banco. Nada aqui fala com a rede.

use crate::api::{self, Append, Hash, OpenTrajectory, RegisterBundle, RegisterEpoch, Replay};
use crate::arrow::Shape;
use crate::windows::{Content, WindowRow, WindowSchema};
use jepa_catalog::{
    Actor, Annotation, Draft, EpochCheck, EpochState, Event, Health, Metrics, Reason, Reasons,
    Signal, SignalKey, Snapshot, SourceSpec, StepRange, TrackKey, TrajectorySpec,
};
use jepa_engine::{Engine, VerifyReport};
use jepa_format::{Block, BlockBuilder, BlockSpec};
use jepa_ingest::watchdog::{check_reference, set_health, WatchdogStatus, WatchdogWorker};
use jepa_ingest::{Committed, NewBlock, Store, Watchdog, WatchdogConfig};
use jepa_replay::{Batch, Delivery, ReplayPolicy, ReplayTable, Seed, SpaceKey, WindowRef};
use jepa_types::limits::MAX_BLOCKS_PER_COMMIT;
use jepa_types::{
    BlockCipher, BlockReader, BlockRef, Env, EpochId, Error, EventLog, LogRecord, Lsn, Result,
    Role, StepData, StepInput, TrajectoryId, Want,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

/// Parâmetros do banco servido.
#[derive(Debug, Clone)]
pub struct DbOptions {
    /// Passos por bloco quando o cliente manda muitos de uma vez.
    pub block_steps: usize,
    /// Passos em um pedido de leitura, e em um lote de treino.
    pub max_read_steps: u32,
    /// Lotes de treino anotados no log de uma vez.
    pub deliveries_per_record: usize,
    /// Linhas de execução que leem um lote de treino.
    pub read_threads: usize,
    /// Tabelas de sorteio guardadas entre um pedido e outro.
    pub tables_kept: usize,
    pub watchdog: WatchdogConfig,
    /// Descanso do vigia entre duas rondas. `None`: ninguém o liga aqui.
    pub watchdog_pause: Option<Duration>,
}

impl Default for DbOptions {
    fn default() -> Self {
        Self {
            block_steps: 16,
            max_read_steps: 65_536,
            deliveries_per_record: 64,
            read_threads: std::thread::available_parallelism().map_or(4, |n| n.get().min(16)),
            tables_kept: 4,
            watchdog: WatchdogConfig::default(),
            watchdog_pause: Some(Duration::from_millis(500)),
        }
    }
}

/// O motor, visto pelo vigia.
#[derive(Debug)]
struct Shared(Engine);

impl BlockReader for Shared {
    fn read_steps(&self, block: &BlockRef, steps: Range<u32>, want: Want) -> Result<Vec<StepData>> {
        self.0.read_steps(block, steps, want)
    }
}

impl Store for Shared {
    fn snapshot(&self) -> Arc<Snapshot> {
        self.0.snapshot()
    }

    fn update(&self, change: jepa_ingest::store::Change<'_>) -> Result<()> {
        self.0.update(|d: &mut Draft| change(d))
    }

    fn commit(&self, blocks: Vec<NewBlock>) -> Vec<Result<Committed>> {
        let blocks = blocks.into_iter().map(|b| jepa_engine::NewBlock {
            block: b.block,
            writer_token: b.writer_token,
        });
        let done = self.0.commit(blocks.collect());
        done.into_iter()
            .map(|r| {
                r.map(|c| Committed {
                    lsn: c.lsn,
                    block: c.block,
                })
            })
            .collect()
    }

    fn cipher(&self, t: TrajectoryId) -> Result<Option<Arc<dyn BlockCipher>>> {
        self.0.cipher(t)
    }
}

/// Até onde uma gravação está garantida no disco.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ack {
    /// O primeiro passo que ainda não chegou.
    pub next_step: u32,
    pub lsn: Lsn,
}

/// O que identifica uma tabela de sorteio.
#[derive(Debug, Clone, PartialEq)]
struct TableKey {
    space: SpaceKey,
    lsn: Lsn,
    policy: [u8; 32],
    signals: Option<SignalKey>,
}

/// O banco aberto, com o vigia ao lado.
#[derive(Debug)]
pub struct Database {
    shared: Arc<Shared>,
    env: Env,
    watchdog: Arc<Watchdog>,
    worker: Option<WatchdogWorker>,
    options: DbOptions,
    tables: Mutex<VecDeque<(TableKey, Arc<ReplayTable>)>>,
    /// Tamanho da ação e do estado do corpo de cada espaço, depois de achados.
    extras: Mutex<BTreeMap<SpaceKey, (usize, usize)>>,
}

impl Database {
    pub fn open(
        env: Env,
        dir: &Path,
        engine: jepa_engine::Options,
        options: DbOptions,
    ) -> Result<(Self, jepa_engine::OpenReport)> {
        let (engine, report) = Engine::open(env.clone(), dir, engine)?;
        let shared = Arc::new(Shared(engine));
        let watchdog = Arc::new(Watchdog::new(options.watchdog.clone(), env.clock.clone()));
        let worker = match options.watchdog_pause {
            None => None,
            Some(pause) => Some(
                WatchdogWorker::start(watchdog.clone(), shared.clone(), pause)
                    .map_err(|e| Error::io("ligar o vigia", &e))?,
            ),
        };
        let db = Self {
            shared,
            env,
            watchdog,
            worker,
            options,
            tables: Mutex::default(),
            extras: Mutex::default(),
        };
        Ok((db, report))
    }

    pub fn engine(&self) -> &Engine {
        &self.shared.0
    }

    pub fn options(&self) -> &DbOptions {
        &self.options
    }

    /// Para o vigia e fecha o banco. Se alguém ainda o usa, só grava o
    /// *checkpoint*: sair sem fechar não perde nada.
    pub fn close(mut self) -> Result<()> {
        if let Some(w) = self.worker.take() {
            w.join();
        }
        match Arc::try_unwrap(self.shared) {
            Ok(s) => s.0.close(),
            Err(s) => s.0.checkpoint(),
        }
    }

    /// Uma ronda do vigia agora.
    pub fn patrol(&self) -> Result<jepa_ingest::WatchdogReport> {
        self.watchdog.run_once(&*self.shared)
    }

    fn space(&self, s: &Snapshot, epoch: u32, role: Option<&str>) -> Result<SpaceKey> {
        let e = s.epoch_or(EpochId(epoch))?;
        Ok(SpaceKey {
            epoch: e.id,
            role: api::role(role, epoch, e.possible_roles())?,
        })
    }

    // --- Registro ---

    pub fn register_epoch(&self, o: RegisterEpoch) -> Result<Value> {
        let (name, spec) = (o.name.clone(), o.spec()?);
        let id = self.engine().update(|d| d.epoch(&name, &spec))?;
        self.epoch_info(id)
    }

    fn epoch_info(&self, id: EpochId) -> Result<Value> {
        let s = self.engine().snapshot();
        let e = s.epoch_or(id)?;
        Ok(epoch_json(e))
    }

    /// Passa a época pelo conjunto de referência. Reprovar também fica registrado,
    /// e a resposta diz por quê.
    pub fn check_epoch(&self, epoch: u32, references: &[(Role, Vec<StepInput>)]) -> Result<Value> {
        let s = self.engine().snapshot();
        let e = s.epoch_or(EpochId(epoch))?;
        let check = check_reference(&self.options.watchdog, e, references)?;
        let (passed, note) = (check.passed, check.note.clone());
        let reasons: Vec<&str> = check.reasons.iter().map(Reason::name).collect();
        self.engine()
            .update(|d| d.push(Event::EpochChecked(check.clone())))?;
        let mut info = self.epoch_info(e.id)?;
        info["check"] = json!({"passed": passed, "reasons": reasons, "note": note});
        Ok(info)
    }

    pub fn approve_epoch(&self, o: &api::ApproveEpoch) -> Result<Value> {
        if o.person.trim().is_empty() || o.why.trim().is_empty() {
            return Err(Error::Invalid(
                "diga quem responde pela época e por quê".into(),
            ));
        }
        let s = self.engine().snapshot();
        let e = s.epoch_or(EpochId(o.epoch))?;
        let check = EpochCheck {
            epoch: e.id,
            passed: true,
            reasons: Reasons::default().with(Reason::Manual),
            references: e
                .possible_roles()
                .iter()
                .map(|r| (*r, Metrics::default()))
                .collect(),
            actor: Actor::Person(o.person.clone()),
            note: o.why.clone(),
        };
        self.engine()
            .update(|d| d.push(Event::EpochChecked(check.clone())))?;
        self.epoch_info(e.id)
    }

    pub fn register_bundle(&self, o: &RegisterBundle) -> Result<Value> {
        let id = self
            .engine()
            .update(|d| d.bundle(EpochId(o.epoch), &o.spec()))?;
        Ok(json!({"bundle": id.0, "epoch": o.epoch}))
    }

    /// Abre a trajetória, ou acha a que já existe, e assume a escrita nela.
    pub fn open_trajectory(&self, o: &OpenTrajectory) -> Result<Value> {
        let (origin, media) = (o.origin()?, o.media()?);
        let (id, token) = self.engine().update(|d| {
            let source = d.source(&SourceSpec {
                name: o.source.clone(),
                domain: o.domain.clone(),
                without_people: o.without_people,
            })?;
            let t = d.trajectory(&TrajectorySpec {
                source,
                key: o.key.clone(),
                origin,
                media: media.clone(),
            })?;
            Ok((t, d.writer(t)?))
        })?;
        let s = self.engine().snapshot();
        // Quem retoma precisa saber até onde foi, em cada espaço.
        let tracks: Vec<Value> = s
            .tracks_of(id)
            .filter_map(|k| {
                let t = s.track(&k)?;
                Some(json!({"epoch": k.epoch.0, "role": k.role.name(), "next_step": t.end}))
            })
            .collect();
        Ok(json!({
            "trajectory": id.0,
            "writer_token": token,
            "next_step": s.trajectory_or(id)?.next_step,
            "tracks": tracks,
        }))
    }

    pub fn close_trajectory(&self, o: api::CloseTrajectory) -> Result<Value> {
        let id = TrajectoryId(o.trajectory);
        self.engine().update(|d| {
            let t = d.snapshot().trajectory_or(id)?;
            if t.writer_token != o.writer_token {
                return Err(Error::Fenced {
                    trajectory: id,
                    token: o.writer_token,
                    current: t.writer_token,
                });
            }
            if t.closed {
                return Ok(());
            }
            d.push(Event::TrajectoryClosed { trajectory: id })
        })?;
        Ok(json!({"trajectory": o.trajectory, "closed": true}))
    }

    pub fn set_health(&self, o: &api::SetHealth) -> Result<Value> {
        let s = self.engine().snapshot();
        let space = self.space(&s, o.epoch, o.role.as_deref())?;
        let to = Health::ALL
            .into_iter()
            .find(|h| h.name() == o.health)
            .ok_or_else(|| Error::Invalid(format!("saúde desconhecida: {}", o.health)))?;
        let range = StepRange {
            track: track(space, TrajectoryId(o.trajectory)),
            first: o.from,
            end: o.to,
        };
        set_health(
            &*self.shared,
            &*self.env.clock,
            vec![range],
            to,
            &o.person,
            &o.why,
        )?;
        Ok(json!({"lsn": self.engine().snapshot().lsn().0}))
    }

    // --- Gravação ---

    /// A forma dos passos de uma época, com ação e corpo dos tamanhos dados.
    pub fn shape(&self, epoch: u32, action: usize, proprio: usize) -> Result<Shape> {
        let s = self.engine().snapshot();
        Ok(Shape::new(
            &s.epoch_or(EpochId(epoch))?.spec,
            action,
            proprio,
        ))
    }

    /// Grava passos seguidos. Volta quando estão no disco.
    ///
    /// Passo que já existe com o mesmo conteúdo é aceito de novo; com outro, é
    /// `JEPA_E_CONFLICT`. É o que deixa o cliente reenviar sem medo depois de
    /// perder a conexão.
    pub fn append(
        &self,
        o: &Append,
        shape: &Shape,
        mut steps: Vec<(u32, StepInput)>,
    ) -> Result<Ack> {
        let Some(&(first, _)) = steps.first() else {
            return Err(Error::Invalid("gravação sem nenhum passo".into()));
        };
        for (want, (got, _)) in (first..).zip(&steps) {
            if want != *got {
                return Err(Error::Invalid(format!(
                    "depois do passo {} veio o {got}; buraco de captura se grava com patches nulo",
                    want - 1
                )));
            }
        }
        let s = self.engine().snapshot();
        let space = self.space(&s, o.epoch, o.role.as_deref())?;
        let trajectory = TrajectoryId(o.trajectory);
        let key = track(space, trajectory);
        // Recusado aqui o que o catálogo recusaria, antes de gravar bloco à toa.
        let t = s.trajectory_or(trajectory)?;
        if t.writer_token != o.writer_token {
            return Err(Error::Fenced {
                trajectory,
                token: o.writer_token,
                current: t.writer_token,
            });
        }
        let spec = &s.writable(space.epoch, space.role)?.spec;
        let base = BlockSpec {
            trajectory,
            bundle: jepa_types::BundleId(o.bundle),
            action_dim: small("ação", shape.action)?,
            proprio_dim: small("estado do corpo", shape.proprio)?,
            non_finite: o.non_finite(),
            ..BlockSpec::new(space.epoch, spec, space.role)
        };
        let end = match s.track(&key) {
            Some(t) if first < t.first => {
                return Err(Error::Conflict(format!(
                    "{key} começa no passo {}, e veio o {first}",
                    t.first
                )))
            }
            Some(t) => t.end,
            None => first,
        };
        if first > end {
            return Err(Error::Invalid(format!(
                "falta do passo {end} ao {}",
                first - 1
            )));
        }
        let repeated = ((end - first) as usize).min(steps.len());
        let fresh = steps.split_off(repeated);
        self.same_as_stored(&s, key, &base, &steps)?;

        let mut ack = Ack {
            next_step: end,
            lsn: s.lsn(),
        };
        if fresh.is_empty() {
            return Ok(ack);
        }
        let cipher = self.engine().cipher(trajectory)?;
        let mut gap_before = end > 0 && !s.gaps_in(key, end - 1..end).is_empty();
        let mut blocks = Vec::new();
        for chunk in fresh.chunks(self.options.block_steps.max(1)) {
            let mut b = BlockBuilder::new(BlockSpec {
                block: jepa_types::BlockId::new(
                    self.env.clock.wall_us(),
                    self.env
                        .random()
                        .map_err(|e| Error::io("sortear o número do bloco", &e))?,
                ),
                first_step: chunk[0].0,
                gap_before,
                ..base
            })?;
            for (_, step) in chunk {
                b.push(step)?;
            }
            let block = match &cipher {
                None => b.finish()?,
                Some(c) => b.finish_sealed(&**c, &*self.env.entropy)?,
            };
            let last = block.header().end_step() as u32 - 1;
            gap_before = block.gaps().last().is_some_and(|g| g.end == last + 1);
            blocks.push(jepa_engine::NewBlock {
                block,
                writer_token: o.writer_token,
            });
        }
        while !blocks.is_empty() {
            let rest = blocks.split_off(blocks.len().min(MAX_BLOCKS_PER_COMMIT));
            for done in self.engine().commit(std::mem::replace(&mut blocks, rest)) {
                let done = done?;
                ack = Ack {
                    next_step: done.block.steps().end,
                    lsn: done.lsn,
                };
            }
        }
        Ok(ack)
    }

    /// Compara o que foi reenviado com o que está gravado. O reenviado passa antes
    /// pelo mesmo caminho de um bloco novo: o resumo calculado e o *patch* com NaN
    /// que virou ausente ficam iguais dos dois lados.
    fn same_as_stored(
        &self,
        s: &Snapshot,
        key: TrackKey,
        base: &BlockSpec,
        steps: &[(u32, StepInput)],
    ) -> Result<()> {
        for chunk in steps.chunks(self.options.block_steps.max(1)) {
            let first = chunk[0].0;
            let mut b = BlockBuilder::new(BlockSpec {
                first_step: first,
                ..*base
            })?;
            for (_, step) in chunk {
                b.push(step)?;
            }
            let sent = Block::open(b.finish()?.bytes().to_vec(), None)?;
            let stored = self.steps(s, key, first..first + chunk.len() as u32, Want::ALL)?;
            for (i, old) in stored.iter().enumerate() {
                if sent.step_data(i, Want::ALL)? != *old {
                    return Err(Error::Conflict(format!(
                        "o passo {} de {key} já está gravado com outro conteúdo",
                        old.step_index
                    )));
                }
            }
        }
        Ok(())
    }

    /// Medidas que o treinador ou o crítico mandou, por passo.
    pub fn annotate(
        &self,
        o: &api::Annotate,
        rows: impl IntoIterator<Item = (u64, u32, Signal)>,
    ) -> Result<Value> {
        let s = self.engine().snapshot();
        let space = self.space(&s, o.epoch, o.role.as_deref())?;
        // Linhas seguidas da mesma trajetória viram uma anotação só.
        let mut all: Vec<Annotation> = Vec::new();
        let mut steps = 0u64;
        for (trajectory, step, signal) in rows {
            steps += 1;
            match all.last_mut() {
                Some(a)
                    if a.track.trajectory.0 == trajectory
                        && a.first_step as u64 + a.signals.len() as u64 == step as u64 =>
                {
                    a.signals.push(signal)
                }
                _ => all.push(Annotation {
                    track: track(space, TrajectoryId(trajectory)),
                    key: o.key(),
                    first_step: step,
                    signals: vec![signal],
                }),
            }
        }
        if all.is_empty() {
            return Err(Error::Invalid("anotação sem nenhum passo".into()));
        }
        self.engine().update(|d| {
            all.iter()
                .try_for_each(|a| d.push(Event::Annotated(a.clone())))
        })?;
        Ok(json!({"steps": steps, "lsn": self.engine().snapshot().lsn().0}))
    }

    // --- Leitura ---

    /// Passos seguidos, de um ou mais blocos.
    fn steps(
        &self,
        s: &Snapshot,
        key: TrackKey,
        steps: Range<u32>,
        want: Want,
    ) -> Result<Vec<StepData>> {
        let mut out = Vec::with_capacity(steps.len());
        let mut at = steps.start;
        for e in s.blocks_in(key, steps.clone()) {
            let of = e.block.steps();
            let part = of.start.max(steps.start)..of.end.min(steps.end);
            if part.start != at {
                break;
            }
            at = part.end;
            out.extend(self.shared.read_steps(&e.block, part, want)?);
        }
        if at != steps.end {
            s.trajectory_or(key.trajectory)?;
            return Err(Error::NotFound(format!(
                "passos {at} a {} de {key}",
                steps.end
            )));
        }
        Ok(out)
    }

    /// Prepara uma leitura: confere o pedido e diz a forma dos passos.
    pub fn read(&self, o: &api::Read) -> Result<Reading> {
        let s = self.engine().snapshot();
        let space = self.space(&s, o.epoch, o.role.as_deref())?;
        let key = track(space, TrajectoryId(o.trajectory));
        s.trajectory_or(key.trajectory)?;
        let have = s
            .track(&key)
            .ok_or_else(|| Error::NotFound(format!("não há passos em {key}")))?;
        let steps = o.from..o.to.unwrap_or(have.end);
        if steps.start < have.first || steps.end > have.end || steps.start > steps.end {
            return Err(Error::NotFound(format!(
                "passos {} a {} de {key}, que tem do {} ao {}",
                steps.start,
                steps.end,
                have.first,
                have.end - 1
            )));
        }
        let n = steps.len() as u64;
        if n > self.options.max_read_steps as u64 {
            return Err(Error::too_large(
                "passos em uma leitura",
                n,
                self.options.max_read_steps as u64,
            ));
        }
        let (action, proprio) = self.extras_of(&s, key)?;
        let spec = &s.epoch_or(space.epoch)?.spec;
        Ok(Reading {
            shape: Shape::new(spec, action, proprio),
            space,
            key,
            steps,
            want: Want {
                patches: o.patches,
                ..Want::ALL
            },
            precision: o.precision,
            snapshot: s,
        })
    }

    /// Os passos de um pedaço da leitura, já conferidos contra a precisão pedida.
    pub fn read_part(&self, r: &Reading, part: Range<u32>) -> Result<Vec<StepData>> {
        let steps = self.steps(&r.snapshot, r.key, part, r.want)?;
        for s in &steps {
            r.precision.check(s.step_index, s.err_rel_max)?;
        }
        Ok(steps)
    }

    /// Tamanho da ação e do estado do corpo em uma trilha, pelo primeiro passo que
    /// os tem. Olha até alguns blocos: o passo 0 nunca tem ação.
    fn extras_of(&self, s: &Snapshot, key: TrackKey) -> Result<(usize, usize)> {
        const LOOK: usize = 4;
        let want = Want {
            action: true,
            proprio: true,
            ..Want::default()
        };
        let (mut action, mut proprio) = (0, 0);
        for e in s.blocks_in(key, 0..u32::MAX).take(LOOK) {
            for d in self.shared.read_steps(&e.block, e.block.steps(), want)? {
                action = action.max(d.action_in.map_or(0, |a| a.len()));
                proprio = proprio.max(d.proprio.map_or(0, |p| p.len()));
            }
            if action > 0 {
                break;
            }
        }
        Ok((action, proprio))
    }

    /// O mesmo para um espaço inteiro. Se uma trajetória não olhada tiver ação de
    /// outro tamanho, montar o lote dá erro; nada é jogado fora calado.
    fn extras(&self, s: &Snapshot, space: SpaceKey) -> Result<(usize, usize)> {
        const LOOK: usize = 16;
        let known = |m: &Mutex<BTreeMap<_, _>>| lock(m).get(&space).copied();
        if let Some(e) = known(&self.extras) {
            return Ok(e);
        }
        let of_space = s
            .tracks()
            .map(|(k, _)| k)
            .filter(|k| (k.epoch, k.role) == (space.epoch, space.role));
        let mut all = (0, 0);
        for key in of_space.take(LOOK) {
            let (a, p) = self.extras_of(s, key)?;
            all = (all.0.max(a), all.1.max(p));
            if all.0 > 0 {
                lock(&self.extras).insert(space, all);
                break;
            }
        }
        Ok(all)
    }

    // --- Replay ---

    /// A tabela de sorteio deste pedido: a guardada, ou uma nova.
    fn table(
        &self,
        space: SpaceKey,
        lsn: Option<Lsn>,
        policy: ReplayPolicy,
        signals: Option<SignalKey>,
    ) -> Result<Arc<ReplayTable>> {
        let now = self.engine().snapshot();
        let lsn = lsn.unwrap_or(now.lsn());
        if lsn > now.lsn() {
            return Err(Error::Stale {
                at: now.lsn(),
                wanted: lsn,
            });
        }
        let key = TableKey {
            space,
            lsn,
            policy: policy.id(),
            signals,
        };
        if let Some((_, t)) = lock(&self.tables).iter().find(|(k, _)| *k == key) {
            return Ok(t.clone());
        }
        let log = self.engine().log();
        // Um retrato antigo se refaz do log: é assim que um treino continua igual
        // depois de o servidor reiniciar.
        let past;
        let snapshot = if lsn == now.lsn() {
            &*now
        } else {
            past = Snapshot::open(None, &Until { log, last: lsn })?.0;
            &past
        };
        let table =
            ReplayTable::from_catalog(snapshot, log, space, policy, key.signals.as_ref(), &[])
                .map_err(|e| self.why_empty(&now, space, e))?;
        let table = Arc::new(table);
        let mut tables = lock(&self.tables);
        tables.push_front((key, table.clone()));
        tables.truncate(self.options.tables_kept.max(1));
        Ok(table)
    }

    /// "Nenhuma janela" quase sempre é o vigia que ainda não olhou: diz isso.
    fn why_empty(&self, s: &Snapshot, space: SpaceKey, e: Error) -> Error {
        let waiting: u64 = s
            .segments(space.epoch, space.role)
            .filter(|g| g.segment.health == Health::Unknown)
            .map(|g| (g.segment.end - g.segment.first) as u64)
            .sum();
        match e {
            Error::NotFound(text) if waiting > 0 => Error::NotFound(format!(
                "{text}; {waiting} passos ainda esperam o vigia, que avalia uma fonte parada depois de {} ms",
                self.options.watchdog.idle_ms
            )),
            e => e,
        }
    }

    pub fn replay(&self, o: &Replay) -> Result<Replaying> {
        let s = self.engine().snapshot();
        let space = self.space(&s, o.epoch, o.role.as_deref())?;
        let policy = o.policy()?;
        if o.batch_size == 0 || o.stride == 0 {
            return Err(Error::Invalid("batch_size e stride começam em 1".into()));
        }
        let steps = o.batch_size as u64 * o.window as u64;
        if steps > self.options.max_read_steps as u64 {
            return Err(Error::too_large(
                "passos em um lote de treino",
                steps,
                self.options.max_read_steps as u64,
            ));
        }
        let signals = o.signals.as_ref().map(SignalKey::from);
        let table = self.table(space, o.lsn.map(Lsn), policy, signals)?;
        let run = match o.run()? {
            Some(r) => r,
            None => self
                .env
                .random()
                .map_err(|e| Error::io("sortear o número do treino", &e))?,
        };
        let media_only = table.policy().delivery == Delivery::MediaOnly;
        let (action, proprio) = if media_only {
            (0, 0)
        } else {
            self.extras(&s, space)?
        };
        let shape = Shape::new(&s.epoch_or(space.epoch)?.spec, action, proprio);
        let text = |x: String| x;
        let metadata = [
            ("jepadb.api", text(api::API_VERSION.to_string())),
            ("jepadb.epoch", text(space.epoch.0.to_string())),
            ("jepadb.role", text(space.role.name().into())),
            ("jepadb.lsn", text(table.snapshot().0.to_string())),
            ("jepadb.table", hex(&table.id())),
            ("jepadb.policy", hex(&table.policy().id())),
            ("jepadb.run", hex(&run)),
            ("jepadb.windows", text(table.windows().to_string())),
            ("jepadb.window", text(o.window.to_string())),
            ("jepadb.context", text(o.context.to_string())),
            ("jepadb.batch_size", text(o.batch_size.to_string())),
        ];
        let metadata = metadata
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .chain(shape_metadata(&shape, s.epoch_or(space.epoch)?.spec.grid))
            .collect();
        let schema = WindowSchema::new(shape, o.window, o.patches, media_only, metadata)?;
        Ok(Replaying {
            schema,
            space,
            table,
            run,
            seed: Seed::from(o.seed),
            size: o.batch_size,
            next: o.first_batch,
            stride: o.stride,
            left: o.batches.unwrap_or(u64::MAX),
            want: Want {
                patches: o.patches,
                ..Want::ALL
            },
            precision: o.precision,
            media_only,
            drawn: VecDeque::new(),
        })
    }

    /// Sorteia os próximos lotes e os anota no log **antes** de entregar: se um
    /// trecho for para a quarentena, dá para saber quem treinou com ele. Um cliente
    /// que some no meio deixa anotado um lote que não recebeu, e nunca o contrário.
    fn draw(&self, r: &mut Replaying) -> Result<()> {
        let n = (self.options.deliveries_per_record.max(1) as u64).min(r.left);
        let mut batches = Vec::with_capacity(n as usize);
        for _ in 0..n {
            batches.push(r.table.draw(r.seed, r.next, r.size)?);
            r.left -= 1;
            match r.next.checked_add(r.stride) {
                Some(next) => r.next = next,
                None => r.left = 0,
            }
        }
        let events = if r.stride == 1 {
            vec![r.table.delivery(r.run, &batches)?]
        } else {
            batches
                .iter()
                .map(|b| r.table.delivery(r.run, std::slice::from_ref(b)))
                .collect::<Result<_>>()?
        };
        self.engine().update(|d| {
            events
                .iter()
                .try_for_each(|e| d.push(Event::ReplayDelivered(e.clone())))
        })?;
        r.drawn.extend(batches);
        Ok(())
    }

    /// O próximo lote, já lido. `None`: acabou.
    pub fn next_batch(&self, r: &mut Replaying) -> Result<Option<Vec<WindowRow>>> {
        if r.drawn.is_empty() {
            if r.left == 0 {
                return Ok(None);
            }
            self.draw(r)?;
        }
        let Some(batch) = r.drawn.pop_front() else {
            return Ok(None);
        };
        // Os blocos se acham pelo retrato de agora: a compactação pode ter mudado o
        // lugar deles, e nunca o conteúdo.
        let s = self.engine().snapshot();
        let windows: Vec<WindowRef> = batch.draws.iter().map(|d| d.window).collect();
        let contents = self.contents(&s, r, &windows)?;
        let rows = batch.draws.iter().zip(contents);
        Ok(Some(
            rows.map(|(d, content)| WindowRow {
                batch: batch.index,
                trajectory: d.window.trajectory.0,
                first_step: d.window.first_step,
                probability: d.probability,
                weight: d.weight,
                content,
            })
            .collect(),
        ))
    }

    fn contents(&self, s: &Snapshot, r: &Replaying, windows: &[WindowRef]) -> Result<Vec<Content>> {
        if r.media_only {
            return windows
                .iter()
                .map(|w| {
                    let t = s.trajectory_or(w.trajectory)?;
                    let m = t.spec.media.as_ref().ok_or_else(|| {
                        Error::Corrupt(format!(
                            "a trajetória {} entrou no modo de mídia sem ter mídia",
                            w.trajectory
                        ))
                    })?;
                    Ok(Content::Media {
                        uri: m.uri.clone(),
                        sha256: m.sha256,
                    })
                })
                .collect();
        }
        let len = r.table.policy().window_len;
        let read = |w: &WindowRef| -> Result<Content> {
            let key = track(r.space, w.trajectory);
            let steps = self.steps(s, key, w.first_step..w.first_step + len, r.want)?;
            for d in &steps {
                r.precision.check(d.step_index, d.err_rel_max)?;
            }
            Ok(Content::Steps(steps))
        };
        let threads = self.options.read_threads.clamp(1, windows.len().max(1));
        if threads == 1 {
            return windows.iter().map(read).collect();
        }
        let per_thread = windows.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let parts: Vec<_> = windows
                .chunks(per_thread)
                .map(|part| scope.spawn(|| part.iter().map(read).collect::<Result<Vec<_>>>()))
                .collect();
            let mut out = Vec::with_capacity(windows.len());
            for p in parts {
                let part = p
                    .join()
                    .map_err(|_| Error::Corrupt("uma leitura do lote parou no meio".into()))?;
                out.extend(part?);
            }
            Ok(out)
        })
    }

    // --- Situação ---

    pub fn verify(&self) -> Result<VerifyReport> {
        self.engine().verify()
    }

    pub fn status(&self) -> Value {
        let s = self.engine().snapshot();
        let mut health: BTreeMap<&str, u64> = BTreeMap::new();
        let mut steps = 0u64;
        for e in s.epochs() {
            for role in e.possible_roles() {
                for g in s.segments(e.id, *role) {
                    let n = (g.segment.end - g.segment.first) as u64;
                    *health.entry(g.segment.health.name()).or_default() += n;
                    steps += n;
                }
            }
        }
        let bytes: u64 = s.shards().map(|(_, x)| x.bytes).sum();
        let watchdog = self.worker.as_ref().map(|w| {
            let WatchdogStatus {
                rounds,
                total,
                error,
            } = w.status();
            json!({
                "rounds": rounds,
                "decisions": total.decisions,
                "pending_steps": total.pending_steps,
                "error": error.map(|e| e.to_string()),
            })
        });
        json!({
            "api": api::API_VERSION,
            "version": env!("CARGO_PKG_VERSION"),
            "database": hex(&self.engine().id()),
            "lsn": s.lsn().0,
            "read_only": self.engine().read_only(),
            "epochs": s.epochs().map(epoch_json).collect::<Vec<_>>(),
            "trajectories": s.trajectories().filter(|t| !t.erased).count(),
            "steps": steps,
            "steps_by_health": health,
            "blocks": s.blocks().count(),
            "block_bytes": bytes,
            "watchdog": watchdog,
        })
    }
}

/// Uma leitura aceita. Segura o retrato: a coleta não apaga o que ele cita.
#[derive(Debug)]
pub struct Reading {
    pub shape: Shape,
    pub space: SpaceKey,
    pub steps: Range<u32>,
    key: TrackKey,
    want: Want,
    precision: api::Precision,
    snapshot: Arc<Snapshot>,
}

impl Reading {
    /// Os *patches* foram pedidos.
    pub fn patches(&self) -> bool {
        self.want.patches
    }

    /// Os metadados que vão no esquema da resposta.
    pub fn metadata(&self) -> Vec<(String, String)> {
        let spec = self.snapshot.epoch(self.space.epoch).map(|e| e.spec.grid);
        let head = [
            ("jepadb.api", api::API_VERSION.to_string()),
            ("jepadb.epoch", self.space.epoch.0.to_string()),
            ("jepadb.role", self.space.role.name().to_owned()),
            ("jepadb.lsn", self.snapshot.lsn().0.to_string()),
        ];
        head.into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .chain(shape_metadata(&self.shape, spec.unwrap_or_default()))
            .collect()
    }
}

/// Uma sequência de lotes em entrega.
#[derive(Debug)]
pub struct Replaying {
    pub schema: WindowSchema,
    space: SpaceKey,
    table: Arc<ReplayTable>,
    run: [u8; 16],
    seed: Seed,
    size: u32,
    next: u64,
    stride: u64,
    left: u64,
    want: Want,
    precision: api::Precision,
    media_only: bool,
    drawn: VecDeque<Batch>,
}

impl Replaying {
    pub fn table(&self) -> &ReplayTable {
        &self.table
    }
}

/// O log até um registro, e mais nada.
#[derive(Debug)]
struct Until<'a> {
    log: &'a dyn EventLog,
    last: Lsn,
}

impl EventLog for Until<'_> {
    fn append(&self, _: u16, _: &[u8]) -> Result<Lsn> {
        Err(Error::ReadOnly("vista do passado".into()))
    }
    fn sync(&self, _: Lsn) -> Result<()> {
        Ok(())
    }
    fn head(&self) -> Lsn {
        self.last
    }
    fn durable(&self) -> Lsn {
        self.last
    }
    fn read_from(&self, from: Lsn, f: &mut dyn FnMut(LogRecord<'_>) -> Result<()>) -> Result<()> {
        // O log só para com erro; este é nosso, e não sai daqui.
        let stop = Error::Stale {
            at: self.last,
            wanted: self.last.next(),
        };
        let mut stopped = false;
        let r = self.log.read_from(from, &mut |rec| {
            if rec.lsn > self.last {
                stopped = true;
                return Err(stop.clone());
            }
            f(rec)
        });
        if stopped {
            return Ok(());
        }
        r
    }
    fn read_one(&self, lsn: Lsn) -> Result<(u16, Vec<u8>)> {
        self.log.read_one(lsn)
    }
}

fn track(space: SpaceKey, trajectory: TrajectoryId) -> TrackKey {
    TrackKey {
        epoch: space.epoch,
        role: space.role,
        trajectory,
    }
}

fn small(what: &str, n: usize) -> Result<u16> {
    u16::try_from(n).map_err(|_| Error::too_large(what, n as u64, u16::MAX as u64))
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// O que o cliente precisa para dar forma às colunas.
fn shape_metadata(s: &Shape, grid: (u16, u16)) -> [(String, String); 5] {
    [
        ("jepadb.dtype", s.dtype.name().to_owned()),
        ("jepadb.dim", s.dim.to_string()),
        ("jepadb.grid", format!("{}x{}", grid.0, grid.1)),
        ("jepadb.action_dim", s.action.to_string()),
        ("jepadb.proprio_dim", s.proprio.to_string()),
    ]
    .map(|(k, v)| (k.to_owned(), v))
}

fn epoch_json(e: &jepa_catalog::Epoch) -> Value {
    let roles = |r: &[Role]| r.iter().map(|r| r.name()).collect::<Vec<_>>();
    json!({
        "epoch": e.id.0,
        "name": e.name,
        "state": match e.state {
            EpochState::Registered => "registered",
            EpochState::Active => "active",
            EpochState::Retired => "retired",
        },
        "roles": roles(e.possible_roles()),
        "roles_ready": roles(&e.roles),
        "weights_sha256": Hash(e.spec.context_encoder.weights_sha256),
        "license": e.spec.context_encoder.license,
        "dim": e.spec.latent_dim,
        "grid": e.spec.grid,
        "dtype": e.spec.dtype.name(),
        "metric": e.spec.metric.name(),
    })
}
