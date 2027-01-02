//! O que cada ordem faz no banco. Nada aqui fala com a rede.

use crate::api::{self, Append, Hash, OpenTrajectory, RegisterBundle, RegisterEpoch, Replay};
use crate::arrow::{steps_to_batch, steps_to_batch_with, Shape};
use crate::erase::Collector;
use crate::pool::{Pool, Sheet};
use crate::windows::{Content, WindowRow, WindowSchema};
use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use jepa_catalog::{
    Actor, Annotation, EpochCheck, EpochState, Event, Health, Metrics, Reason, Reasons, Signal,
    SignalKey, Snapshot, SourceSpec, StepRange, TrackKey, TrajectorySpec,
};
use jepa_engine::{Engine, VerifyReport};
use jepa_index_vector::{IndexOptions, VectorIndex};
use jepa_ingest::watchdog::{check_reference, set_health, Wait, Waiting};
use jepa_ingest::watchdog::{WatchdogStatus, WatchdogWorker};
use jepa_ingest::{
    Ack, Ingest, IngestConfig, IngestWorker, Ticket, TrackSpec, TrackWriter, Watchdog,
    WatchdogConfig, Writer,
};
use jepa_replay::{Batch, Delivery, ReplayPolicy, ReplayTable, Seed, SpaceKey, WindowRef};
use jepa_types::{
    BlockReader, Env, EpochId, Error, EventLog, LogRecord, Lsn, Result, Role, StepData, StepInput,
    TrajectoryId, Want,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Parâmetros do banco servido.
#[derive(Debug, Clone)]
pub struct DbOptions {
    pub ingest: IngestConfig,
    /// Com a fila cheia, quanto segurar o cliente antes de lhe dizer que espere.
    pub busy_wait: Duration,
    /// Passos em um pedido de leitura, e em um lote de treino.
    pub max_read_steps: u32,
    /// Lotes de treino anotados no log de uma vez.
    pub deliveries_per_record: usize,
    /// Linhas de execução que leem um lote de treino.
    pub read_threads: usize,
    /// Tabelas de sorteio guardadas entre um pedido e outro.
    pub tables_kept: usize,
    /// Da busca de estados parecidos.
    pub index: IndexOptions,
    pub watchdog: WatchdogConfig,
    /// Descanso do vigia entre duas rondas.
    pub watchdog_pause: Duration,
    /// De quanto em quanto tempo devolver ao disco o que foi apagado.
    pub compact_pause: Duration,
    /// A partir de que parte morta um arquivo é copiado para poder sair.
    pub compact_min_dead: f64,
    /// Entrada, vigia e coleta em linhas próprias. Sem isto, quem chama confirma a própria
    /// gravação e faz as rondas: serve para os testes, que precisam da mesma ordem
    /// de operações toda vez.
    pub background: bool,
}

impl Default for DbOptions {
    fn default() -> Self {
        Self {
            ingest: IngestConfig::default(),
            busy_wait: Duration::from_secs(1),
            max_read_steps: 65_536,
            deliveries_per_record: 64,
            // O dobro dos núcleos: metade do tempo de cada linha é esperar o disco.
            read_threads: std::thread::available_parallelism().map_or(4, |n| (2 * n.get()).min(16)),
            tables_kept: 4,
            index: IndexOptions::default(),
            watchdog: WatchdogConfig::default(),
            watchdog_pause: Duration::from_millis(500),
            compact_pause: Duration::from_secs(60),
            compact_min_dead: 0.5,
            background: true,
        }
    }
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
    engine: Arc<Engine>,
    pub(crate) ingest: Arc<Ingest>,
    ingest_worker: Option<IngestWorker>,
    pub(crate) collector: Collector,
    /// Quem grava cada trajetória agora.
    pub(crate) writers: Mutex<BTreeMap<TrajectoryId, Writer>>,
    env: Env,
    watchdog: Arc<Watchdog>,
    worker: Option<WatchdogWorker>,
    options: DbOptions,
    tables: Mutex<VecDeque<(TableKey, Arc<ReplayTable>)>>,
    /// Tamanho da ação e do estado do corpo de cada espaço, depois de achados.
    extras: Mutex<BTreeMap<SpaceKey, (usize, usize)>>,
    /// O mesmo, de cada trilha.
    track_extras: Mutex<BTreeMap<TrackKey, (usize, usize)>>,
    /// A busca. Vazio até alguém buscar.
    pub(crate) index: Mutex<VectorIndex>,
}

impl Database {
    pub fn open(
        env: Env,
        dir: &Path,
        engine: jepa_engine::Options,
        options: DbOptions,
    ) -> Result<(Self, jepa_engine::OpenReport)> {
        let index = Mutex::new(VectorIndex::new(options.index)?);
        let (engine, report) = Engine::open(env.clone(), dir, engine)?;
        let engine = Arc::new(engine);
        let ingest = Ingest::new(engine.clone(), env.clone(), options.ingest.clone())?;
        let watchdog = Arc::new(Watchdog::new(options.watchdog.clone(), env.clock.clone()));
        let (mut worker, mut ingest_worker) = (None, None);
        let started = |what: &str, e| Error::io(format!("ligar {what}"), &e);
        if options.background {
            let w = WatchdogWorker::start(watchdog.clone(), engine.clone(), options.watchdog_pause)
                .map_err(|e| started("o vigia", e))?;
            worker = Some(w);
            let i = IngestWorker::start(ingest.clone()).map_err(|e| started("a entrada", e))?;
            ingest_worker = Some(i);
        }
        let pause = options.background.then_some(options.compact_pause);
        let collector = Collector::start(&engine, pause, options.compact_min_dead)
            .map_err(|e| started("a compactação", e))?;
        let db = Self {
            collector,
            engine,
            ingest,
            ingest_worker,
            writers: Mutex::default(),
            env,
            watchdog,
            worker,
            options,
            tables: Mutex::default(),
            extras: Mutex::default(),
            track_extras: Mutex::default(),
            index,
        };
        Ok((db, report))
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    pub fn options(&self) -> &DbOptions {
        &self.options
    }

    /// Confirma o que está na fila, para o vigia e fecha o banco. Se alguém ainda o
    /// usa, só grava o *checkpoint*: sair sem fechar não perde nada do que foi
    /// confirmado.
    pub fn close(mut self) -> Result<()> {
        match self.ingest_worker.take() {
            Some(w) => w.close(),
            None => self.ingest.close(),
        }
        if let Some(w) = self.worker.take() {
            w.join();
        }
        let Self {
            engine,
            ingest,
            writers,
            collector,
            ..
        } = self;
        collector.join();
        drop((writers, ingest));
        match Arc::try_unwrap(engine) {
            Ok(e) => e.close(),
            Err(e) => e.checkpoint(),
        }
    }

    /// Uma ronda do vigia agora.
    pub fn patrol(&self) -> Result<jepa_ingest::WatchdogReport> {
        self.watchdog.run_once(&*self.engine)
    }

    pub(crate) fn space(&self, s: &Snapshot, epoch: u32, role: Option<&str>) -> Result<SpaceKey> {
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
        let writer = self.ingest.open(&mut |d| {
            let source = d.source(&SourceSpec {
                name: o.source.clone(),
                domain: o.domain.clone(),
                without_people: o.without_people,
            })?;
            d.trajectory(&TrajectorySpec {
                source,
                key: o.key.clone(),
                origin,
                media: media.clone(),
            })
        })?;
        let (id, token) = (writer.trajectory(), writer.token());
        {
            // Dois que abrem juntos podem chegar aqui fora de ordem: fica o último a
            // assumir, que é o que o catálogo aceita.
            let mut all = lock(&self.writers);
            if all.get(&id).is_none_or(|w| w.token() < token) {
                all.insert(id, writer);
            }
        }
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
        // Quem reabriu entre uma linha e outra não perde a vez.
        let mut all = lock(&self.writers);
        if all.get(&id).is_some_and(|w| w.token() == o.writer_token) {
            all.remove(&id);
        }
        drop(all);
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
            &*self.engine,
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

    /// Abre uma trilha para gravar a partir do passo `first`.
    pub fn open_track(&self, o: &Append, shape: &Shape, first: u32) -> Result<TrackWriter> {
        let s = self.engine().snapshot();
        let space = self.space(&s, o.epoch, o.role.as_deref())?;
        let id = TrajectoryId(o.trajectory);
        let current = s.trajectory_or(id)?.writer_token;
        if current != o.writer_token {
            return Err(Error::Fenced {
                trajectory: id,
                token: o.writer_token,
                current,
            });
        }
        let writer = lock(&self.writers).get(&id).cloned().ok_or_else(|| {
            Error::NotFound(format!(
                "a trajetória {id} não está aberta neste servidor, que reiniciou; abra-a de novo"
            ))
        })?;
        let spec = TrackSpec {
            bundle: jepa_types::BundleId(o.bundle),
            action_dim: small("ação", shape.action)?,
            proprio_dim: small("estado do corpo", shape.proprio)?,
            non_finite: o.non_finite(),
            start: Some(first),
            ..TrackSpec::new(space.epoch, space.role, o.weights_sha256.0)
        };
        match writer.track(&spec) {
            // A conexão anterior caiu e o que ela mandou ainda está na fila.
            Err(Error::Conflict(_)) => {
                self.ingest.flush();
                writer.track(&spec)
            }
            r => r,
        }
    }

    /// Põe passos seguidos na fila. Com ela cheia, espera um pouco e então diz que
    /// o cliente espere: nada do pedido fica gravado pela metade.
    ///
    /// Passo que já existe com o mesmo conteúdo é aceito de novo; com outro, é
    /// `JEPA_E_CONFLICT`. É o que deixa o cliente reenviar sem medo depois de
    /// perder a conexão.
    pub fn submit(&self, track: &TrackWriter, steps: Vec<(u32, StepInput)>) -> Result<Ticket> {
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
        let steps: Vec<StepInput> = steps.into_iter().map(|(_, s)| s).collect();
        let since = Instant::now();
        loop {
            match track.submit(first, &steps) {
                Err(Error::Busy { retry_after_ms }) if since.elapsed() < self.options.busy_wait => {
                    std::thread::sleep(Duration::from_millis(retry_after_ms.clamp(1, 50)));
                }
                r => return r,
            }
        }
    }

    /// Espera uma gravação chegar ao disco.
    pub fn wait(&self, t: &Ticket) -> Result<Ack> {
        if self.ingest_worker.is_none() {
            self.ingest.flush();
        }
        loop {
            if let Some(done) = t.wait(Duration::from_secs(1)) {
                return done;
            }
        }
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
        self.steps_to(s, key, steps, want, None)
    }

    /// O mesmo. Com `place`, os *patches* vão para lá, um passo atrás do outro.
    fn steps_to(
        &self,
        s: &Snapshot,
        key: TrackKey,
        steps: Range<u32>,
        want: Want,
        mut place: Option<&mut [u8]>,
    ) -> Result<Vec<StepData>> {
        let mut out = Vec::with_capacity(steps.len());
        let mut at = steps.start;
        let per_step = place.as_ref().map_or(0, |p| p.len() / steps.len().max(1));
        for e in s.blocks_in(key, steps.clone()) {
            let of = e.block.steps();
            let part = of.start.max(steps.start)..of.end.min(steps.end);
            if part.start != at {
                break;
            }
            at = part.end;
            out.extend(match place.take() {
                None => self.engine.read_steps(&e.block, part, want)?,
                Some(p) => {
                    let (here, rest) = p.split_at_mut(per_step * part.len());
                    place = Some(rest);
                    self.engine.read_steps_into(&e.block, part, want, here)?
                }
            });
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
            pool: Pool::default(),
        })
    }

    /// Uma parte de uma leitura, já em uma mensagem, com os *patches* escritos direto
    /// nela. As linhas de leitura a repartem.
    pub fn read_message(
        &self,
        r: &Reading,
        part: Range<u32>,
        schema: &SchemaRef,
    ) -> Result<RecordBatch> {
        if !r.want.patches || part.is_empty() {
            return steps_to_batch(&r.shape, schema, &self.read_part(r, part)?);
        }
        let per_step = r.shape.step_numbers() * r.shape.dtype.size();
        let per_thread = part.len().div_ceil(self.options.read_threads.max(1));
        let mut sheet = r.pool.take(part.len() * per_step);
        let pieces = part.clone().step_by(per_thread).map(|first| {
            let end = first.saturating_add(per_thread as u32).min(part.end);
            first..end
        });
        let places = sheet.bytes_mut().chunks_mut(per_thread * per_step);
        let steps = self.in_parallel(pieces.zip(places).collect(), |(steps, place)| {
            self.steps_to(&r.snapshot, r.key, steps, r.want, Some(place))
        })?;
        let steps = steps.concat();
        for s in &steps {
            r.precision.check(s.step_index, s.err_rel_max)?;
        }
        steps_to_batch_with(&r.shape, schema, &steps, Some(sheet.freeze()))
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
    pub(crate) fn extras_of(&self, s: &Snapshot, key: TrackKey) -> Result<(usize, usize)> {
        const LOOK: usize = 4;
        if let Some(known) = lock(&self.track_extras).get(&key) {
            return Ok(*known);
        }
        let want = Want {
            action: true,
            proprio: true,
            ..Want::default()
        };
        let (mut action, mut proprio) = (0, 0);
        let mut looked = 0;
        for e in s.blocks_in(key, 0..u32::MAX).take(LOOK) {
            looked += 1;
            for d in self.engine.read_steps(&e.block, e.block.steps(), want)? {
                action = action.max(d.action_in.map_or(0, |a| a.len()));
                proprio = proprio.max(d.proprio.map_or(0, |p| p.len()));
            }
            if action > 0 {
                break;
            }
        }
        // Trilha curta e sem ação: a ação ainda pode chegar.
        if action > 0 || looked == LOOK {
            lock(&self.track_extras).insert(key, (action, proprio));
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
        let mut past;
        let snapshot = if lsn == now.lsn() {
            &*now
        } else {
            past = Snapshot::open(None, &Until { log, last: lsn })?.0;
            self.engine().unlock(&mut past)?;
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
        let Error::NotFound(text) = e else { return e };
        if waiting == 0 {
            return Error::NotFound(text);
        }
        let seen = self.worker.as_ref().map(|w| w.status().total.waiting);
        let stuck = seen.and_then(|all| {
            let here = all
                .into_iter()
                .filter(|w| w.space == (space.epoch, space.role));
            here.filter(|w| w.why != Wait::Arriving)
                .max_by_key(|w| w.steps)
        });
        let why = match stuck {
            Some(w) => explain(&w),
            None => format!(
                "uma fonte parada é avaliada depois de {} ms",
                self.options.watchdog.idle_ms
            ),
        };
        Error::NotFound(format!(
            "{text}; {waiting} passos ainda esperam o vigia: {why}. Para treinar com eles agora, peça \
             include_unjudged"
        ))
    }

    /// Quem espera o vigia, os de mais passos primeiro. São as primeiras [`SHOWN`]: um
    /// banco pode ter milhares de fontes.
    fn waiting_json(&self, s: &Snapshot, mut all: Vec<Waiting>) -> Vec<Value> {
        all.sort_by_key(|w| {
            (
                w.why == Wait::Arriving,
                std::cmp::Reverse(w.steps),
                w.source,
            )
        });
        let first = all.iter().take(SHOWN).map(|w| {
            json!({
                "epoch": w.space.0 .0,
                "role": w.space.1.name(),
                "source": s.source(w.source).map(|x| x.name.as_str()),
                "steps": w.steps,
                "vectors": w.vectors,
                "missing_steps": w.missing,
                "reason": w.why.name(),
                "why": explain(w),
            })
        });
        first.collect()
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
        let base = self.table(space, o.lsn.map(Lsn), policy, signals)?;
        let gone = base.revoked(&self.engine().snapshot());
        let table = without(&base, &gone)?;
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
            base,
            gone,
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
            pool: Pool::default(),
        })
    }

    /// Sorteia os próximos lotes e os anota no log **antes** de entregar: se um
    /// trecho for para a quarentena, dá para saber quem treinou com ele. Um cliente
    /// que some no meio deixa anotado um lote que não recebeu, e nunca o contrário.
    ///
    /// Antes, tira da tabela o que foi apagado ou foi para a quarentena desde que o
    /// treino começou (JEPA-0006-R9). Quem retoma o treino com o mesmo `lsn` chega à
    /// mesma tabela, e aos mesmos lotes, enquanto a saúde não mudar outra vez.
    fn draw(&self, r: &mut Replaying) -> Result<()> {
        let gone = r.base.revoked(&self.engine().snapshot());
        if gone != r.gone {
            r.table = without(&r.base, &gone)?;
            r.gone = gone;
        }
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
        let read = |s: &Snapshot, r: &Replaying, w: &[WindowRef]| {
            self.contents(s, r, w.iter().map(|w| (*w, None)).collect())
        };
        let next = self.next_with(r, read)?;
        Ok(next.map(|(batch, contents)| rows_of(&batch, contents)))
    }

    /// O mesmo lote, já em mensagens de até `per_message` janelas. Os *patches* são
    /// escritos uma vez só, do bloco para o lugar em que a rede os lê.
    pub fn next_messages(
        &self,
        r: &mut Replaying,
        per_message: usize,
    ) -> Result<Option<Vec<RecordBatch>>> {
        let Some(size) = r.schema.patch_bytes() else {
            let rows = self.next_batch(r)?;
            let parts = |rows: Vec<WindowRow>| {
                let parts = rows.chunks(per_message);
                parts.map(|p| r.schema.batch(p)).collect()
            };
            return rows.map(parts).transpose();
        };
        let read = |s: &Snapshot, r: &Replaying, w: &[WindowRef]| {
            let parts = w.chunks(per_message);
            let mut sheets: Vec<Sheet> = parts.map(|p| r.pool.take(p.len() * size)).collect();
            let places = sheets
                .iter_mut()
                .flat_map(|s| s.bytes_mut().chunks_exact_mut(size));
            let items = w.iter().copied().zip(places.map(Some)).collect();
            Ok((self.contents(s, r, items)?, sheets))
        };
        let Some((batch, (contents, sheets))) = self.next_with(r, read)? else {
            return Ok(None);
        };
        let rows = rows_of(&batch, contents);
        let parts = rows.chunks(per_message).zip(sheets);
        parts
            .map(|(rows, sheet)| r.schema.batch_with(rows, Some(sheet.freeze())))
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    /// Sorteia o próximo lote e o lê com `read`.
    fn next_with<T>(
        &self,
        r: &mut Replaying,
        read: impl Fn(&Snapshot, &Replaying, &[WindowRef]) -> Result<T>,
    ) -> Result<Option<(Batch, T)>> {
        // Cada volta pede uma exclusão ou quarentena bem entre o sorteio e a leitura.
        const TRIES: u32 = 16;
        let mut tries = 0;
        loop {
            tries += 1;
            if tries > TRIES {
                return Err(Error::Busy {
                    retry_after_ms: 1000,
                });
            }
            if r.drawn.is_empty() {
                if r.left == 0 {
                    return Ok(None);
                }
                self.draw(r)?;
            }
            let Some(batch) = r.drawn.pop_front() else {
                return Ok(None);
            };
            // Os blocos se acham pelo retrato de agora: a compactação pode ter mudado
            // o lugar deles, e nunca o conteúdo.
            let s = self.engine().snapshot();
            if r.table.is_current(&s, &batch) {
                let windows: Vec<WindowRef> = batch.draws.iter().map(|d| d.window).collect();
                match read(&s, r, &windows) {
                    Ok(content) => return Ok(Some((batch, content))),
                    // Apagada durante a leitura: sorteia de novo.
                    Err(_) if !r.table.is_current(&self.engine().snapshot(), &batch) => {}
                    Err(e) => return Err(e),
                }
            }
            r.left += 1 + r.drawn.len() as u64;
            r.next = batch.index;
            r.drawn.clear();
        }
    }

    /// O conteúdo de cada janela. Com um lugar, os *patches* dela vão para lá, e não
    /// nos passos.
    fn contents(
        &self,
        s: &Snapshot,
        r: &Replaying,
        windows: Vec<(WindowRef, Option<&mut [u8]>)>,
    ) -> Result<Vec<Content>> {
        if r.media_only {
            return windows
                .iter()
                .map(|(w, _)| {
                    let t = s.trajectory_or(w.trajectory)?;
                    if t.is_locked() {
                        return Err(Error::KeyMissing(t.id));
                    }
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
        let read = |(w, place): (WindowRef, Option<&mut [u8]>)| -> Result<Content> {
            let key = track(r.space, w.trajectory);
            let steps = self.steps_to(s, key, w.first_step..w.first_step + len, r.want, place)?;
            for d in &steps {
                r.precision.check(d.step_index, d.err_rel_max)?;
            }
            Ok(Content::Steps(steps))
        };
        self.in_parallel(windows, read)
    }

    /// Lê cada item, repartidos entre as linhas de leitura, e devolve na ordem.
    pub(crate) fn in_parallel<T: Send, R: Send>(
        &self,
        items: Vec<T>,
        read: impl Fn(T) -> Result<R> + Sync,
    ) -> Result<Vec<R>> {
        let threads = self.options.read_threads.clamp(1, items.len().max(1));
        if threads == 1 {
            return items.into_iter().map(read).collect();
        }
        let (n, per_thread) = (items.len(), items.len().div_ceil(threads));
        let mut items = items.into_iter();
        let (read, mut next) = (&read, || {
            items.by_ref().take(per_thread).collect::<Vec<_>>()
        });
        std::thread::scope(|scope| {
            let parts: Vec<_> = std::iter::from_fn(|| Some(next()).filter(|p| !p.is_empty()))
                .map(|part| {
                    scope.spawn(move || part.into_iter().map(read).collect::<Result<Vec<_>>>())
                })
                .collect();
            let mut out = Vec::with_capacity(n);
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

    /// O caminho é desta máquina, e inteiro: a pasta onde o servidor foi ligado não diz
    /// nada a quem pede de longe.
    pub fn backup(&self, o: &api::Backup) -> Result<Value> {
        if !o.to.is_absolute() {
            return Err(Error::Invalid(format!(
                "{}: a cópia pede o caminho inteiro, a começar da raiz",
                o.to.display()
            )));
        }
        Ok(api::backup_json(&self.engine().backup(&o.to)?))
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
        let queue = self.ingest.status();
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
                "waiting_sources": total.waiting.len(),
                "waiting": self.waiting_json(&s, total.waiting),
                "error": error.map(|e| e.to_string()),
            })
        });
        let collected = self.collector.status();
        json!({
            "compaction": {
                "freed_bytes": collected.freed_bytes,
                "moved_bytes": collected.moved_bytes,
                "unreadable": collected.unreadable,
                "error": collected.error.map(|e| e.to_string()),
            },
            "api": api::API_VERSION,
            "version": env!("CARGO_PKG_VERSION"),
            "database": hex(&self.engine().id()),
            "lsn": s.lsn().0,
            "read_only": self.engine().read_only(),
            "epochs": s.epochs().map(epoch_json).collect::<Vec<_>>(),
            "trajectories": s.trajectories().filter(|t| !t.erased).count(),
            "trajectories_without_key": s.trajectories().filter(|t| t.is_locked()).count(),
            "steps": steps,
            "steps_by_health": health,
            "blocks": s.blocks().count(),
            "block_bytes": bytes,
            "watchdog": watchdog,
            "search": self.index_status(),
            "queue": {
                "bytes": queue.queued_bytes,
                "max_bytes": queue.max_bytes,
                "refused": queue.refused,
                "failed_steps": queue.failed_steps,
            },
        })
    }
}

/// Quantas fontes à espera o `status` mostra.
const SHOWN: usize = 20;

fn explain(w: &Waiting) -> String {
    match w.why {
        Wait::Arriving => "a janela ainda não encheu; enche com mais passos, ou fecha quando a fonte parar".into(),
        Wait::Short if w.missing == 0 => "a fonte parou com poucos passos e está para ser avaliada".into(),
        Wait::Short => format!(
            "a fonte parou com poucos passos para medir; faltam pelo menos {} passos que mudem de um \
             para o outro, desta fonte ou de qualquer outra da mesma época",
            w.missing
        ),
        Wait::Recovering => "são poucos passos para medir; quem devolveu o trecho ao vigia precisa decidir".into(),
        Wait::NoBaseline => "a época não tem linha de base; mande o conjunto de referência".into(),
        Wait::Unreadable => {
            "não se consegue ler: falta a chave, ou o bloco é de uma versão que este programa não conhece".into()
        }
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
    pool: Pool,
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
    /// A tabela do `lsn` pedido, e os passos dela que já não servem.
    base: Arc<ReplayTable>,
    gone: Vec<(TrajectoryId, Range<u32>)>,
    /// A de agora: `base` sem eles.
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
    pool: Pool,
}

impl Replaying {
    pub fn table(&self) -> &ReplayTable {
        &self.table
    }
}

fn rows_of(batch: &Batch, contents: Vec<Content>) -> Vec<WindowRow> {
    let rows = batch.draws.iter().zip(contents);
    rows.map(|(d, content)| WindowRow {
        batch: batch.index,
        trajectory: d.window.trajectory.0,
        first_step: d.window.first_step,
        probability: d.probability,
        weight: d.weight,
        content,
    })
    .collect()
}

fn without(
    base: &Arc<ReplayTable>,
    gone: &[(TrajectoryId, Range<u32>)],
) -> Result<Arc<ReplayTable>> {
    if gone.is_empty() {
        return Ok(base.clone());
    }
    base.without(gone).map(Arc::new)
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

pub(crate) fn track(space: SpaceKey, trajectory: TrajectoryId) -> TrackKey {
    TrackKey {
        epoch: space.epoch,
        role: space.role,
        trajectory,
    }
}

fn small(what: &str, n: usize) -> Result<u16> {
    u16::try_from(n).map_err(|_| Error::too_large(what, n as u64, u16::MAX as u64))
}

pub(crate) fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// O que o cliente precisa para dar forma às colunas.
pub(crate) fn shape_metadata(s: &Shape, grid: (u16, u16)) -> [(String, String); 5] {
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
