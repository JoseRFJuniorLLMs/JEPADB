//! A entrada: passos chegam, viram blocos, e os blocos são confirmados em grupo.
//!
//! A fila tem teto em bytes. O que não cabe é recusado com [`Error::Busy`] e um
//! tempo sugerido, **inteiro**: nada de um pedido recusado fica gravado. O que foi
//! aceito ou chega ao disco, ou o seu [`Ticket`] traz o erro.

mod lane;
mod step;
mod ticket;
mod worker;

pub use ticket::{Ack, Ticket};
pub use worker::IngestWorker;

use crate::store::{NewBlock, Store};
use jepa_catalog::{Draft, Snapshot, TrackKey};
use jepa_format::{BlockBuilder, BlockSpec, EncodedBlock};
use jepa_types::io::Env;
use jepa_types::limits::{MAX_BLOCKS_PER_COMMIT, MAX_BLOCK_BYTES, MAX_STEPS_PER_BLOCK};
use jepa_types::{
    BlockId, BundleId, EpochId, Error, NonFinite, Result, Role, StepInput, TrajectoryId, Want,
};
use lane::{Lane, LaneState, Open};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;
use step::{Checked, Shape};
use worker::Signal;

/// Os parâmetros `ingest.*`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IngestConfig {
    /// Teto do que foi aceito e ainda não está no disco.
    pub queue_max_bytes: u64,
    /// Passos de um bloco cheio.
    pub max_block_steps: u32,
    /// Bytes de *patches* a partir dos quais um bloco fecha.
    pub max_block_bytes: u64,
    /// Espera máxima de um passo dentro do bloco.
    pub max_block_delay_ms: u64,
    /// Espera máxima de um bloco para se juntar a outros no mesmo commit. Só há por
    /// quem esperar enquanto outro bloco está se enchendo.
    pub commit_interval_ms: u64,
    /// Bytes a partir dos quais o grupo é confirmado sem esperar.
    pub max_group_bytes: u64,
}

impl Default for IngestConfig {
    fn default() -> Self {
        Self {
            queue_max_bytes: 256 << 20,
            max_block_steps: 16,
            max_block_bytes: 32 << 20,
            max_block_delay_ms: 200,
            commit_interval_ms: 50,
            max_group_bytes: 64 << 20,
        }
    }
}

/// Uma trilha que se vai gravar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackSpec {
    pub epoch: EpochId,
    pub role: Role,
    /// O *hash* dos pesos que o cliente está usando agora. Tem de ser o da época:
    /// vetor do modelo errado tem a mesma forma, e só assim se percebe.
    pub weights_sha256: [u8; 32],
    pub bundle: BundleId,
    /// Vetores de resumo por passo.
    pub scene_count: u16,
    pub action_dim: u16,
    pub proprio_dim: u16,
    pub non_finite: NonFinite,
    /// Onde começa uma trilha que ainda não existe. `None`: onde a trajetória
    /// está. Recodificar começa de antes.
    pub start: Option<u32>,
}

impl TrackSpec {
    /// Um resumo por passo, calculado pelo banco, sem ação nem estado do corpo.
    pub fn new(epoch: EpochId, role: Role, weights_sha256: [u8; 32]) -> Self {
        Self {
            epoch,
            role,
            weights_sha256,
            bundle: BundleId::default(),
            scene_count: 1,
            action_dim: 0,
            proprio_dim: 0,
            non_finite: NonFinite::Reject,
            start: None,
        }
    }
}

/// O que se vê da fila de fora.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IngestStatus {
    /// Aceitos e ainda não confirmados.
    pub queued_bytes: u64,
    pub max_bytes: u64,
    /// Blocos fechados, à espera do commit.
    pub ready_blocks: u64,
    /// Desde que a entrada abriu.
    pub committed_blocks: u64,
    pub committed_steps: u64,
    pub commits: u64,
    /// Pedidos recusados por fila cheia.
    pub refused: u64,
    /// Passos que já estavam gravados ou na fila, e vieram de novo.
    pub repeated_steps: u64,
    /// Passos aceitos cuja gravação falhou. Quem mandou foi avisado.
    pub failed_steps: u64,
}

/// A entrada do banco.
#[derive(Debug)]
pub struct Ingest {
    store: Arc<dyn Store>,
    env: Env,
    config: IngestConfig,
    lanes: Mutex<Vec<Arc<Lane>>>,
    ready: Mutex<VecDeque<Ready>>,
    budget: Mutex<Budget>,
    /// Um grupo por vez: a ordem dos blocos de uma trilha é a da fila.
    pumping: Mutex<()>,
    signal: Signal,
}

#[derive(Debug)]
struct Ready {
    lane: Arc<Lane>,
    generation: u64,
    block: EncodedBlock,
    steps: Range<u32>,
    after_gap: bool,
    bytes: u64,
    since_us: u64,
}

#[derive(Debug, Default)]
struct Budget {
    status: IngestStatus,
    /// Bytes por segundo que o disco vem aceitando, e quando foi o último commit.
    rate: f64,
    last_us: u64,
    /// Não se aceita mais nada, e por quê.
    refuse: Option<Error>,
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Ingest {
    pub fn new(store: Arc<dyn Store>, env: Env, config: IngestConfig) -> Result<Arc<Self>> {
        let steps_ok = (1..=MAX_STEPS_PER_BLOCK as u32).contains(&config.max_block_steps);
        if !steps_ok || config.max_block_bytes > MAX_BLOCK_BYTES / 2 || config.queue_max_bytes == 0
        {
            return Err(Error::Invalid(format!(
                "configuração da entrada: {config:?}"
            )));
        }
        let budget = Budget {
            last_us: env.clock.mono_us(),
            status: IngestStatus {
                max_bytes: config.queue_max_bytes,
                ..IngestStatus::default()
            },
            ..Budget::default()
        };
        Ok(Arc::new(Self {
            store,
            env,
            config,
            lanes: Mutex::default(),
            ready: Mutex::default(),
            budget: Mutex::new(budget),
            pumping: Mutex::default(),
            signal: Signal::default(),
        }))
    }

    pub fn config(&self) -> &IngestConfig {
        &self.config
    }

    pub fn status(&self) -> IngestStatus {
        let ready_blocks = locked(&self.ready).len() as u64;
        IngestStatus {
            ready_blocks,
            ..locked(&self.budget).status
        }
    }

    /// Assume a escrita de uma trajetória. Quem gravava antes é recusado daqui em
    /// diante, inclusive no que ainda estava na fila.
    pub fn writer(self: &Arc<Self>, trajectory: TrajectoryId) -> Result<Writer> {
        self.open(&mut |_| Ok(trajectory))
    }

    /// Como [`writer`](Self::writer), para a trajetória que `which` achar ou criar. Os
    /// dois vão em um registro só do log: criar e assumir em dois custaria mais uma
    /// espera pelo disco.
    pub fn open(
        self: &Arc<Self>,
        which: &mut dyn FnMut(&mut Draft) -> Result<TrajectoryId>,
    ) -> Result<Writer> {
        let (mut trajectory, mut token) = (TrajectoryId::default(), 0);
        self.store.update(&mut |d| {
            trajectory = which(d)?;
            if d.snapshot().trajectory_or(trajectory)?.erased {
                return Err(Error::Shredded(trajectory));
            }
            token = d.writer(trajectory)?;
            Ok(())
        })?;
        Ok(Writer {
            ingest: self.clone(),
            trajectory,
            token,
        })
    }

    /// Fecha os blocos que já esperaram o bastante e confirma um grupo, se é hora.
    /// Devolve quanto falta para haver o que fazer.
    ///
    /// Quem usa [`IngestWorker`] não precisa chamar.
    pub fn pump(&self) -> Option<Duration> {
        let _one = locked(&self.pumping);
        let now = self.env.clock.mono_us();
        let delay = self.config.max_block_delay_ms * 1000;
        let blocks = self.seal_due(now.checked_sub(delay));
        let blocks = blocks.map(|since| since + delay);
        let interval = self.config.commit_interval_ms * 1000;
        let group = {
            let ready = locked(&self.ready);
            let waiting: u64 = ready.iter().map(|r| r.bytes).sum();
            let due = ready.front().map(|r| r.since_us + interval);
            // Sem nenhum bloco aberto, esperar só atrasa: quem importa um acervo, uma
            // trajetória depois da outra, esperaria o prazo inteiro em cada uma.
            due.filter(|due| {
                *due > now && blocks.is_some() && waiting < self.config.max_group_bytes
            })
            .map_or_else(|| Ok(ready.is_empty()), Err)
        };
        let group = match group {
            Ok(true) => None,
            Ok(false) => {
                self.commit();
                // O resto da fila espera o prazo dele, ou já passou dele.
                locked(&self.ready).front().map(|r| r.since_us + interval)
            }
            Err(due) => Some(due),
        };
        let next = blocks.into_iter().chain(group).min()?;
        Some(Duration::from_micros(next.saturating_sub(now)))
    }

    /// Fecha todos os blocos abertos e confirma tudo o que foi aceito até aqui.
    pub fn flush(&self) {
        let _one = locked(&self.pumping);
        self.seal_due(Some(u64::MAX));
        let mut left = locked(&self.ready).len();
        while left > 0 {
            left = left.saturating_sub(self.commit());
        }
    }

    /// Uma trajetória foi apagada: solta o que havia dela na fila e a chave. Quem
    /// ainda a grava recebe `JEPA_E_SHREDDED`.
    pub fn forget(&self, trajectory: TrajectoryId) {
        let why = Error::Shredded(trajectory);
        for lane in locked(&self.lanes).iter() {
            if lane.track.trajectory == trajectory {
                self.undo(&mut lane.lock(), &why, 0);
            }
        }
    }

    /// Para de aceitar e confirma o que já foi aceito.
    pub fn close(&self) {
        let closed = Error::ReadOnly("a entrada foi fechada".into());
        locked(&self.budget).refuse.get_or_insert(closed);
        self.flush();
    }

    /// Fecha os blocos abertos até o instante `limit`, e os de quem foi embora.
    /// Devolve desde quando está aberto o mais antigo dos que ficaram.
    fn seal_due(&self, limit: Option<u64>) -> Option<u64> {
        let mut oldest = None;
        locked(&self.lanes).retain(|lane| {
            let mut st = lane.lock();
            if let Some(since) = st.open.as_ref().map(|o| o.since_us) {
                if st.leaving || limit.is_some_and(|limit| since <= limit) {
                    // Falhando, os donos dos passos já foram avisados.
                    drop(self.seal(lane, &mut st));
                } else {
                    oldest = oldest.into_iter().chain([since]).min();
                }
            }
            !(st.leaving && st.is_settled())
        });
        oldest
    }

    /// Tira da fila um grupo.
    fn group(&self) -> Vec<Ready> {
        let mut ready = locked(&self.ready);
        let (mut bytes, mut n) = (0, 0);
        for r in ready.iter().take(MAX_BLOCKS_PER_COMMIT) {
            if n > 0 && bytes + r.bytes > self.config.max_group_bytes {
                break;
            }
            bytes += r.bytes;
            n += 1;
        }
        ready.drain(..n).collect()
    }

    /// Confirma o próximo grupo. Devolve quantos blocos saíram da fila.
    fn commit(&self) -> usize {
        let group = self.group();
        let taken = group.len();
        let bytes: u64 = group.iter().map(|r| r.bytes).sum();
        let since = group.first().map_or(0, |r| r.since_us);
        // Blocos de uma fila que foi desfeita não se gravam: quem os mandou já
        // soube que falharam.
        let group: Vec<Ready> = group
            .into_iter()
            .filter(|r| r.lane.lock().generation == r.generation)
            .collect();
        let (mut who, mut blocks) = (Vec::new(), Vec::new());
        for r in group {
            blocks.push(NewBlock {
                block: r.block,
                writer_token: r.lane.token,
            });
            who.push((r.lane, r.generation, r.steps, r.after_gap));
        }
        let sent = blocks.len() as u64;
        let mut results = match blocks.is_empty() {
            true => Vec::new(),
            false => self.store.commit(blocks),
        }
        .into_iter();
        let (mut steps_ok, mut blocks_ok, mut freed, mut failed) = (0, 0, bytes, 0);
        let mut broken = None;
        for (lane, generation, steps, after_gap) in who {
            let r = results.next().unwrap_or_else(|| {
                let s = "o motor não respondeu por um bloco do grupo";
                Err(Error::Corrupt(s.into()))
            });
            let mut st = lane.lock();
            match r {
                Ok(c) => {
                    blocks_ok += 1;
                    steps_ok += steps.len() as u64;
                    st.confirm(steps.end, after_gap, c.lsn);
                }
                // O primeiro bloco que falha já avisou por todos da trilha.
                Err(_) if st.generation != generation => {}
                Err(e) => {
                    failed += (st.next - st.durable) as u64;
                    freed += st.undo(&e);
                    if matches!(e, Error::ReadOnly(_)) {
                        broken = Some(e);
                    }
                }
            }
        }

        let now = self.env.clock.mono_us();
        let mut b = locked(&self.budget);
        b.status.queued_bytes -= freed;
        b.status.failed_steps += failed;
        b.status.committed_blocks += blocks_ok;
        b.status.committed_steps += steps_ok;
        b.status.commits += u64::from(sent > 0);
        if b.refuse.is_none() {
            b.refuse = broken;
        }
        let took = (now - b.last_us.max(since)).max(1) as f64 / 1e6;
        let rate = bytes as f64 / took;
        b.rate = if b.rate == 0.0 {
            rate
        } else {
            0.7 * b.rate + 0.3 * rate
        };
        b.last_us = now;
        taken
    }

    /// Guarda lugar na fila, ou recusa sem guardar nada.
    fn reserve(&self, bytes: u64) -> Result<()> {
        let max = self.config.queue_max_bytes;
        if bytes > max {
            return Err(Error::too_large("pedido, para a fila", bytes, max));
        }
        let mut b = locked(&self.budget);
        if let Some(e) = &b.refuse {
            return Err(e.clone());
        }
        let over = (b.status.queued_bytes + bytes).saturating_sub(max);
        if over > 0 {
            b.status.refused += 1;
            let least = self.config.commit_interval_ms.max(1);
            let wait = match b.rate > 0.0 {
                true => (over as f64 / b.rate * 1000.0).ceil() as u64,
                false => least + self.config.max_block_delay_ms,
            };
            return Err(Error::Busy {
                retry_after_ms: wait.clamp(least, least.max(5_000)),
            });
        }
        b.status.queued_bytes += bytes;
        Ok(())
    }

    /// Fecha o bloco aberto da trilha e o põe na fila. Se não der, a fila da trilha
    /// já foi desfeita, e quem esperava já soube: `next` voltou, e quem estava no meio
    /// de um pedido não pode seguir com ele.
    fn seal(&self, lane: &Arc<Lane>, st: &mut LaneState) -> Result<()> {
        let Some(open) = st.open.take() else {
            return Ok(());
        };
        let steps = open.builder.spec().first_step..open.builder.next_step() as u32;
        match lane.finish(st, open.builder, &*self.env.entropy) {
            Ok(block) => {
                let mut ready = locked(&self.ready);
                ready.push_back(Ready {
                    lane: lane.clone(),
                    generation: st.generation,
                    block,
                    steps,
                    after_gap: st.next_after_gap,
                    bytes: open.bytes,
                    since_us: self.env.clock.mono_us(),
                });
                drop(ready);
                self.signal.notify();
                Ok(())
            }
            Err(e) => {
                self.undo(st, &e, open.bytes);
                Err(e)
            }
        }
    }

    fn undo(&self, st: &mut LaneState, why: &Error, more: u64) {
        let failed = (st.next - st.durable) as u64;
        let bytes = st.undo(why) + more;
        let mut b = locked(&self.budget);
        b.status.queued_bytes -= bytes;
        b.status.failed_steps += failed;
    }
}

/// O direito de gravar uma trajetória. Só um vale por vez.
#[derive(Debug, Clone)]
pub struct Writer {
    ingest: Arc<Ingest>,
    trajectory: TrajectoryId,
    token: u64,
}

impl Writer {
    pub fn trajectory(&self) -> TrajectoryId {
        self.trajectory
    }

    pub fn token(&self) -> u64 {
        self.token
    }

    /// Abre uma trilha para gravar, de onde ela parou.
    pub fn track(&self, spec: &TrackSpec) -> Result<TrackWriter> {
        let ingest = &self.ingest;
        let snap = ingest.store.snapshot();
        let t = snap.trajectory_or(self.trajectory)?;
        if t.writer_token != self.token {
            return Err(Error::Fenced {
                trajectory: self.trajectory,
                token: self.token,
                current: t.writer_token,
            });
        }
        let epoch = snap.writable(spec.epoch, spec.role)?;
        let e = &epoch.spec;
        let encoder = match spec.role {
            Role::Context => &e.context_encoder,
            Role::Target | Role::Shared => &e.target_encoder,
        };
        if encoder.weights_sha256 != spec.weights_sha256 {
            return Err(Error::SpaceMismatch(format!(
                "os pesos em uso não são os do papel {} da época {} ({})",
                spec.role, spec.epoch, epoch.name
            )));
        }
        let track = TrackKey {
            epoch: spec.epoch,
            role: spec.role,
            trajectory: self.trajectory,
        };
        let shape = Shape {
            dtype: e.dtype,
            dim: e.latent_dim as usize,
            patches: e.num_patches() as usize,
            scene_count: spec.scene_count as usize,
            action_dim: spec.action_dim as usize,
            proprio_dim: spec.proprio_dim as usize,
            non_finite: spec.non_finite,
        };
        if e.step_bytes() as u64 > MAX_BLOCK_BYTES / 2 {
            let max = MAX_BLOCK_BYTES / 2;
            return Err(Error::too_large("passo", e.step_bytes() as u64, max));
        }
        let template = BlockSpec {
            trajectory: self.trajectory,
            bundle: spec.bundle,
            scene_count: spec.scene_count,
            action_dim: spec.action_dim,
            proprio_dim: spec.proprio_dim,
            non_finite: spec.non_finite,
            ..BlockSpec::new(spec.epoch, e, spec.role)
        };
        BlockBuilder::new(template)?;
        let cipher = ingest.store.cipher(self.trajectory)?;

        let mut lanes = locked(&ingest.lanes);
        let ours = |l: &&Arc<Lane>| l.track.trajectory == self.trajectory && l.token == self.token;
        if lanes.iter().filter(ours).any(|l| l.track == track) {
            return Err(Error::Conflict(format!(
                "{track} já está aberta neste escritor"
            )));
        }
        // Troca de época ao vivo: a trilha nova continua de onde a outra parou, e
        // os blocos da outra têm de ir para o disco antes.
        let mut reached = t.next_step;
        for l in lanes.iter().filter(ours) {
            let mut st = l.lock();
            ingest.seal(l, &mut st)?;
            reached = reached.max(st.next);
        }
        let (start, after_gap) = match snap.track(&track) {
            Some(k) => (k.end, !snap.gaps_in(track, k.end - 1..k.end).is_empty()),
            None => match spec.start {
                Some(s) if s > reached => {
                    let s = format!(
                        "a trajetória está no passo {reached}, e a trilha começaria no {s}"
                    );
                    return Err(Error::Invalid(s));
                }
                s => (s.unwrap_or(reached), false),
            },
        };
        let lane = Lane::new(track, self.token, shape, template, cipher, start, after_gap);
        let lane = Arc::new(lane);
        lanes.push(lane.clone());
        Ok(TrackWriter {
            ingest: ingest.clone(),
            lane,
        })
    }
}

/// Uma trilha aberta para gravar.
#[derive(Debug)]
pub struct TrackWriter {
    ingest: Arc<Ingest>,
    lane: Arc<Lane>,
}

impl TrackWriter {
    pub fn key(&self) -> TrackKey {
        self.lane.track
    }

    /// O próximo passo que se espera. Ao reconectar, é daqui que se continua.
    pub fn next_step(&self) -> u32 {
        self.lane.lock().next
    }

    /// Até onde está no disco.
    pub fn durable_step(&self) -> u32 {
        self.lane.lock().durable
    }

    /// Aceita passos seguidos, a partir de `first`. Ou entram todos, ou nenhum.
    ///
    /// Passo que já foi aceito pode vir de novo: igual, conta como gravado; com
    /// outro conteúdo, é [`Error::Conflict`]. Passo pulado é erro: o que a câmera
    /// perdeu se manda com todos os *patches* ausentes.
    pub fn submit(&self, first: u32, steps: &[StepInput]) -> Result<Ticket> {
        let lane = &*self.lane;
        let end = u32::try_from(steps.len()).ok().filter(|n| *n > 0);
        let Some(end) = end.and_then(|n| first.checked_add(n)) else {
            return Err(Error::Invalid(format!(
                "{} passos a partir do {first}",
                steps.len()
            )));
        };
        let mut checked = Vec::with_capacity(steps.len());
        for (i, s) in steps.iter().enumerate() {
            let at = |s: String| format!("passo {}: {s}", first + i as u32);
            checked.push(lane.shape.check(s).map_err(|e| match e {
                Error::Invalid(s) => Error::Invalid(at(s)),
                Error::NonFinite(s) => Error::NonFinite(at(s)),
                e => e,
            })?);
        }

        // Até aqui o pedido foi comparado com o disco.
        let mut compared = first;
        loop {
            let mut st = lane.lock();
            if let Some(e) = &st.refuse {
                return Err(e.clone());
            }
            if first > st.next {
                return Err(Error::Invalid(format!(
                    "veio o passo {first}, e faltam os de {} a {}",
                    st.next,
                    first - 1
                )));
            }
            let stored = st.durable.min(end);
            if compared < stored {
                // A leitura é na linha de quem mandou, e sem segurar a trilha.
                drop(st);
                self.compare(compared..stored, first, steps, &checked)?;
                compared = stored;
                continue;
            }
            st.check_queued(first, &checked).map_err(conflict)?;
            let repeated = (st.next.min(end) - first) as usize;
            self.accept(&mut st, &steps[repeated..], &checked[repeated..])?;
            if repeated > 0 {
                locked(&self.ingest.budget).status.repeated_steps += repeated as u64;
            }
            let lsn = (end <= st.durable).then(|| {
                let snap = self.ingest.store.snapshot();
                let b = snap.block_at(lane.track, end - 1);
                b.map_or(snap.lsn(), |b| b.first_lsn)
            });
            return Ok(Ticket(st.promise(first..end, lsn)));
        }
    }

    fn accept(&self, st: &mut LaneState, steps: &[StepInput], checked: &[Checked]) -> Result<()> {
        if steps.is_empty() {
            return Ok(());
        }
        let ingest = &*self.ingest;
        ingest.reserve(checked.iter().map(|c| c.bytes).sum())?;
        let config = &ingest.config;
        for (i, (s, c)) in steps.iter().zip(checked).enumerate() {
            let full = st.open.as_ref().is_some_and(|o| {
                let bytes = (o.builder.payload_bytes() + s.patches.len()) as u64;
                o.builder.len() as u32 >= config.max_block_steps || bytes > config.max_block_bytes
            });
            let r = match full {
                true => ingest.seal(&self.lane, st),
                false => Ok(()),
            };
            let r = r.and_then(|()| match st.open {
                Some(_) => Ok(()),
                None => self.open(st, steps.len() - i, s.patches.len()),
            });
            if let Err(e) = r.and_then(|()| st.push(s, c)) {
                let left = checked[i..].iter().map(|c| c.bytes).sum();
                ingest.undo(st, &e, left);
                return Err(e);
            }
        }
        let full = |o: &Open| o.builder.len() as u32 >= config.max_block_steps;
        if st.open.as_ref().is_some_and(full) {
            ingest.seal(&self.lane, st)?;
        }
        // Há um prazo novo: o do bloco aberto.
        ingest.signal.notify();
        Ok(())
    }

    /// Abre um bloco para os próximos `coming` passos, de `bytes` cada.
    fn open(&self, st: &mut LaneState, coming: usize, bytes: usize) -> Result<()> {
        let env = &self.ingest.env;
        let mut luck = [0; 10];
        env.entropy
            .fill(&mut luck)
            .map_err(|e| Error::io("acaso para o nome do bloco", &e))?;
        let mut builder = BlockBuilder::new(BlockSpec {
            block: BlockId::new(env.clock.wall_us(), luck),
            first_step: st.next,
            gap_before: st.next_after_gap,
            ..self.lane.template
        })?;
        // Só para o que já chegou: ao vivo, um passo ou dois, e não o bloco inteiro.
        let config = &self.ingest.config;
        let fit = (config.max_block_bytes / bytes.max(1) as u64).max(1);
        builder.reserve(
            coming
                .min(config.max_block_steps as usize)
                .min(fit as usize),
        );
        st.open = Some(Open {
            builder,
            since_us: env.clock.mono_us(),
            bytes: 0,
        });
        Ok(())
    }

    /// Os passos `range` do pedido são os que estão no disco?
    fn compare(
        &self,
        range: Range<u32>,
        first: u32,
        steps: &[StepInput],
        checked: &[Checked],
    ) -> Result<()> {
        let snap: Arc<Snapshot> = self.ingest.store.snapshot();
        let track = self.lane.track;
        let mut at = range.start;
        for b in snap.blocks_in(track, range.clone()) {
            let here = b.block.steps();
            let piece = at.max(here.start)..range.end.min(here.end);
            if piece.start != at {
                break;
            }
            for d in self
                .ingest
                .store
                .read_steps(&b.block, piece.clone(), Want::ALL)?
            {
                let i = (at - first) as usize;
                if !self.lane.shape.is_stored(&steps[i], &checked[i], &d) {
                    return Err(conflict(at));
                }
                at += 1;
            }
        }
        if at < range.end {
            return Err(Error::Invalid(format!(
                "o passo {at} é de antes do começo de {track}"
            )));
        }
        Ok(())
    }
}

fn conflict(step: u32) -> Error {
    Error::Conflict(format!("o passo {step} já foi gravado com outro conteúdo"))
}

impl Drop for TrackWriter {
    /// O que foi aceito segue para o disco.
    fn drop(&mut self) {
        self.lane.lock().leaving = true;
        self.ingest.signal.notify();
    }
}
