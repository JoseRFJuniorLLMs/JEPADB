//! Um banco em memória e câmeras inventadas, para a ingestão e o vigia.
#![allow(dead_code)]

use jepa_catalog::*;
use jepa_format::{Block, BlockBuilder, BlockSpec};
use jepa_ingest::store::{Change, Committed, NewBlock, Store};
use jepa_ingest::watchdog::*;
use jepa_testkit::{Rng, SimClock};
use jepa_types::*;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex};

pub const PATCHES: usize = 16;
pub const DIM: usize = 64;

/// O motor, sem disco: o log é uma lista, e os blocos ficam num mapa.
#[derive(Debug, Default)]
pub struct MemStore {
    state: Mutex<State>,
    /// Enquanto `true`, toda leitura de bloco espera.
    stuck: Mutex<bool>,
    unstuck: Condvar,
    /// Com ele, as trajetórias são cifradas. Os blocos não se leem de volta.
    pub seal: Mutex<Option<Arc<FailingSeal>>>,
}

/// Uma cifra de mentira, que falha quando mandam.
#[derive(Debug, Default)]
pub struct FailingSeal {
    /// Quantos blocos ainda fecham antes da falha. Negativo: não falha.
    pub left: std::sync::atomic::AtomicI64,
}

impl BlockCipher for FailingSeal {
    fn overhead(&self) -> usize {
        16
    }
    fn seal(&self, _: &[u8; 12], _: &[u8], _: &mut [u8]) -> Result<()> {
        use std::sync::atomic::Ordering::SeqCst;
        // Cada parte do bloco passa aqui; a falha vale para a próxima parte de qualquer um.
        match self.left.fetch_sub(1, SeqCst) {
            0 => Err(Error::Io {
                what: "cifrar".into(),
                kind: std::io::ErrorKind::Other,
                detail: "falha de teste".into(),
            }),
            _ => Ok(()),
        }
    }
    fn open(&self, _: &[u8; 12], _: &[u8], _: &mut [u8]) -> Result<()> {
        unreachable!("estes blocos não se leem")
    }
}

#[derive(Debug, Default)]
struct State {
    snap: Arc<Snapshot>,
    log: Vec<Vec<u8>>,
    blocks: HashMap<BlockId, Vec<u8>>,
    offset: u64,
    next_block: u128,
    /// O erro que a próxima gravação de blocos devolve.
    fail: Option<Error>,
    /// Blocos que não se leem, e por quê.
    unreadable: HashMap<BlockId, Error>,
}

impl EventLog for MemStore {
    fn append(&self, _: u16, payload: &[u8]) -> Result<Lsn> {
        let log = &mut self.state.lock().unwrap().log;
        log.push(payload.to_vec());
        Ok(Lsn(log.len() as u64))
    }
    fn sync(&self, _: Lsn) -> Result<()> {
        Ok(())
    }
    fn head(&self) -> Lsn {
        Lsn(self.state.lock().unwrap().log.len() as u64)
    }
    fn durable(&self) -> Lsn {
        self.head()
    }
    fn read_from(&self, from: Lsn, f: &mut dyn FnMut(LogRecord<'_>) -> Result<()>) -> Result<()> {
        let log = self.state.lock().unwrap().log.clone();
        for (i, payload) in log.iter().enumerate().skip(from.0.max(1) as usize - 1) {
            f(LogRecord {
                lsn: Lsn(i as u64 + 1),
                hlc: 0,
                kind: RECORD_KIND,
                payload,
            })?;
        }
        Ok(())
    }
    fn read_one(&self, lsn: Lsn) -> Result<(u16, Vec<u8>)> {
        let log = &self.state.lock().unwrap().log;
        let r = log.get((lsn.0 as usize).wrapping_sub(1));
        r.map(|p| (RECORD_KIND, p.clone()))
            .ok_or_else(|| Error::NotFound(format!("registro {lsn}")))
    }
}

impl State {
    fn write(&mut self, mut d: Draft) -> Result<()> {
        // Este banco de mentira não tem chaves.
        d.seal(|_, name| Ok(name))?;
        if let Some(p) = d.finish()? {
            self.log.push(p.record);
            assert_eq!(p.snapshot.lsn().0, self.log.len() as u64);
            self.snap = Arc::new(p.snapshot);
        }
        Ok(())
    }
}

impl BlockReader for MemStore {
    fn read_steps(&self, b: &BlockRef, steps: Range<u32>, want: Want) -> Result<Vec<StepData>> {
        drop(self.unstuck.wait_while(self.stuck.lock().unwrap(), |s| *s));
        let bytes = {
            let st = self.state.lock().unwrap();
            st.snap.trajectory_or(b.trajectory)?;
            if let Some(e) = st.unreadable.get(&b.addr.block) {
                return Err(e.clone());
            }
            st.blocks[&b.addr.block].clone()
        };
        let block = Block::open(bytes, None)?;
        steps
            .map(|s| block.step_data((s - b.first_step) as usize, want))
            .collect()
    }
}

impl Store for MemStore {
    fn snapshot(&self) -> Arc<Snapshot> {
        self.state.lock().unwrap().snap.clone()
    }

    fn update(&self, change: Change<'_>) -> Result<()> {
        let mut st = self.state.lock().unwrap();
        let mut d = Draft::new(&st.snap);
        change(&mut d)?;
        st.write(d)
    }

    fn commit(&self, blocks: Vec<NewBlock>) -> Vec<Result<Committed>> {
        let mut st = self.state.lock().unwrap();
        if let Some(e) = st.fail.take() {
            return blocks.iter().map(|_| Err(e.clone())).collect();
        }
        let mut d = Draft::new(&st.snap);
        let mut out = Vec::new();
        for n in blocks {
            let h = *n.block.header();
            let offset = st.offset + 4096;
            let block = n.block.block_ref(BlockAddr {
                shard: ShardId([(h.epoch.0 * 4 + h.role.code() as u32) as u8; 16]),
                offset,
                len: n.block.bytes().len() as u64,
                block: h.block,
                hash: n.block.hash(),
            });
            let gaps = n.block.gaps().iter();
            let done = d.push(Event::Commit {
                blocks: vec![CommittedBlock {
                    block,
                    writer_token: n.writer_token,
                    gaps: gaps.map(|g| (g.start, g.end - g.start)).collect(),
                    non_finite: n.block.non_finite(),
                }],
            });
            out.push(done.map(|()| {
                st.offset = offset + (block.addr.len).next_multiple_of(4096);
                st.blocks.insert(h.block, n.block.bytes().to_vec());
                Committed {
                    lsn: d.snapshot().lsn(),
                    block,
                }
            }));
        }
        st.write(d).unwrap();
        out
    }

    fn cipher(&self, _: TrajectoryId) -> Result<Option<Arc<dyn BlockCipher>>> {
        let seal = self.seal.lock().unwrap().clone();
        Ok(seal.map(|s| s as Arc<dyn BlockCipher>))
    }
}

impl MemStore {
    pub fn with<T>(&self, mut f: impl FnMut(&mut Draft) -> Result<T>) -> Result<T> {
        let mut out = None;
        self.update(&mut |d| {
            out = Some(f(d)?);
            Ok(())
        })?;
        Ok(out.expect("a mudança foi chamada"))
    }

    pub fn block_id(&self) -> BlockId {
        let st = &mut *self.state.lock().unwrap();
        st.next_block += 1;
        BlockId(st.next_block.to_le_bytes())
    }

    pub fn stick(&self, stuck: bool) {
        *self.stuck.lock().unwrap() = stuck;
        self.unstuck.notify_all();
    }

    pub fn fail_next(&self, e: Error) {
        self.state.lock().unwrap().fail = Some(e);
    }

    /// Estraga um bloco no disco.
    pub fn corrupt(&self, b: BlockId) {
        let st = &mut *self.state.lock().unwrap();
        let bytes = st.blocks.get_mut(&b).unwrap();
        let at = bytes.len() - 9;
        bytes[at] ^= 0x10;
    }

    /// A leitura de um bloco passa a falhar. `None`: volta a funcionar.
    pub fn refuse_reads(&self, b: BlockId, why: Option<Error>) {
        let all = &mut self.state.lock().unwrap().unreadable;
        match why {
            Some(e) => drop(all.insert(b, e)),
            None => drop(all.remove(&b)),
        }
    }

    pub fn erase(&self, trajectory: TrajectoryId) {
        let actor = Actor::Person("Ana".into());
        self.with(|d| {
            d.push(Event::TrajectoryErased {
                trajectory,
                actor: actor.clone(),
                at_us: 0,
            })
        })
        .unwrap();
    }

    pub fn open(&self, b: &BlockRef) -> Block {
        let bytes = self.state.lock().unwrap().blocks[&b.addr.block].clone();
        Block::open(bytes, None).unwrap()
    }

    pub fn log_len(&self) -> usize {
        self.state.lock().unwrap().log.len()
    }

    /// O catálogo refeito do log tem de ser o que está na memória.
    pub fn check_rebuild(&self) {
        let (again, _) = Snapshot::open(None, self).unwrap();
        assert_eq!(again.state_hash(), self.snapshot().state_hash());
    }

    /// Uma fonte e uma trajetória dela, já com escritor.
    pub fn camera(&self, name: &str) -> Camera {
        let (source, trajectory, token) = self
            .with(|d| {
                let source = d.source(&SourceSpec {
                    name: name.into(),
                    domain: "rua".into(),
                    without_people: true,
                })?;
                let t = d.trajectory(&TrajectorySpec {
                    source,
                    key: "0".into(),
                    origin: Origin::Observed,
                    media: None,
                })?;
                Ok((source, t, d.writer(t)?))
            })
            .unwrap();
        Camera {
            source,
            trajectory,
            token,
            next: 0,
        }
    }

    /// Grava passos prontos, em blocos de 16.
    pub fn record(&self, e: EpochId, c: &mut Camera, steps: &[StepInput]) {
        let snap = self.snapshot();
        let spec = &snap.epoch(e).unwrap().spec;
        for group in steps.chunks(16) {
            let mut b = BlockBuilder::new(BlockSpec {
                block: self.block_id(),
                trajectory: c.trajectory,
                first_step: c.next,
                non_finite: NonFinite::MarkAbsent,
                ..BlockSpec::new(e, spec, Role::Shared)
            })
            .unwrap();
            group.iter().for_each(|s| b.push(s).unwrap());
            c.next += group.len() as u32;
            let new = NewBlock {
                block: b.finish().unwrap(),
                writer_token: c.token,
            };
            for r in self.commit(vec![new]) {
                r.unwrap();
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Camera {
    pub source: SourceId,
    pub trajectory: TrajectoryId,
    pub token: u64,
    pub next: u32,
}

impl Camera {
    pub fn track(&self, epoch: EpochId) -> TrackKey {
        TrackKey {
            epoch,
            role: Role::Shared,
            trajectory: self.trajectory,
        }
    }
}

pub fn epoch_spec(n: u8, dim: usize) -> EpochSpec {
    let encoder = EncoderId {
        weights_sha256: [n; 32],
        license: "MIT".into(),
        ema_of: None,
    };
    EpochSpec {
        context_encoder: encoder.clone(),
        target_encoder: encoder,
        preprocess_sha256: [0; 32],
        normalization: Normalization::None,
        latent_dim: dim as u32,
        grid: (4, 4),
        tubelet: (1, 16, 16),
        dtype: Dtype::F32,
        metric: Metric::Cosine,
        lossy_allowed: false,
    }
}

pub fn input(z: &[f32]) -> StepInput {
    StepInput {
        patches: z.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ..StepInput::default()
    }
}

/// Um *encoder* inventado: cada *patch* tem conteúdo em `dim` números, que uma
/// matriz sorteada mistura e desloca. A média longe do zero é como nos de verdade.
#[derive(Debug, Clone)]
pub struct Encoder {
    pub dim: usize,
    mix: Vec<f32>,
    mean: Vec<f32>,
}

impl Encoder {
    pub fn new(dim: usize, rng: &mut Rng) -> Self {
        let sd = 1.0 / (dim as f64).sqrt();
        Self {
            dim,
            mix: (0..dim * dim).map(|_| (rng.normal() * sd) as f32).collect(),
            mean: (0..dim).map(|_| rng.normal() as f32).collect(),
        }
    }

    pub fn encode(&self, content: &[f32]) -> Vec<f32> {
        let mut z = Vec::with_capacity(content.len());
        for c in content.chunks_exact(self.dim) {
            let mut v = self.mean.clone();
            for (c, row) in c.iter().zip(self.mix.chunks_exact(self.dim)) {
                v.iter_mut().zip(row).for_each(|(v, w)| *v += c * w);
            }
            z.extend(v);
        }
        z
    }
}

/// O que uma câmera vê: um fundo que é dela e um movimento que demora a passar.
/// Umas direções variam mais que as outras, e não são as mesmas em duas câmeras.
#[derive(Debug, Clone)]
pub struct Scene {
    dim: usize,
    rng: Rng,
    strength: Vec<f32>,
    background: Vec<f32>,
    state: Vec<f32>,
    /// Quanto do movimento resta de um passo ao outro.
    keep: f32,
}

impl Scene {
    pub fn new(dim: usize, mut rng: Rng) -> Self {
        let mut strength: Vec<f32> = (0..dim).map(|i| (-(i as f32) / dim as f32).exp()).collect();
        rng.shuffle(&mut strength);
        let mut normal = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.normal() as f32).collect() };
        let background = normal(PATCHES * dim);
        let state = normal(PATCHES * dim);
        Self {
            dim,
            rng,
            strength,
            background,
            state,
            keep: 0.8,
        }
    }

    pub fn next(&mut self) -> Vec<f32> {
        let fresh = (1.0 - self.keep * self.keep).sqrt();
        for x in &mut self.state {
            *x = self.keep * *x + fresh * self.rng.normal() as f32;
        }
        self.state
            .iter()
            .zip(&self.background)
            .zip(self.strength.iter().cycle())
            .map(|((x, b), s)| (0.5 * b + x) * s)
            .collect()
    }

    /// O mesmo quadro, com o ruído do sensor.
    pub fn still(&mut self) -> Vec<f32> {
        let rng = &mut self.rng;
        self.background
            .iter()
            .zip(self.strength.iter().cycle())
            .map(|(b, s)| (b + 0.01 * rng.normal() as f32) * s)
            .collect()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }
}

/// Muitas cenas diferentes, como o conjunto de referência de uma época.
pub fn reference(enc: &Encoder, steps: usize, rng: &mut Rng) -> Vec<Vec<f32>> {
    (0..steps)
        .map(|_| enc.encode(&Scene::new(enc.dim, rng.fork()).next()))
        .collect()
}

pub fn config() -> WatchdogConfig {
    WatchdogConfig {
        window_vectors: 8 * DIM,
        ..WatchdogConfig::default()
    }
}

/// Um banco com uma época conferida por um *encoder* bom, e câmeras.
#[derive(Debug)]
pub struct Bench {
    pub store: Arc<MemStore>,
    pub clock: SimClock,
    pub watchdog: Watchdog,
    pub encoder: Encoder,
    pub epoch: EpochId,
    pub cameras: Vec<(Camera, Scene)>,
    pub rng: Rng,
}

impl Bench {
    pub fn new(cameras: usize, seed: u64) -> Self {
        Self::sized(cameras, seed, DIM, config())
    }

    pub fn sized(cameras: usize, seed: u64, dim: usize, config: WatchdogConfig) -> Self {
        let mut rng = Rng::new(seed);
        let store = Arc::new(MemStore::default());
        let clock = SimClock::default();
        let encoder = Encoder::new(dim, &mut rng);
        let epoch = store
            .with(|d| d.epoch("época", &epoch_spec(1, dim)))
            .unwrap();
        let steps = reference(&encoder, config.window_for(dim) / 4, &mut rng);
        let steps: Vec<StepInput> = steps.iter().map(|z| input(z)).collect();
        let snap = store.snapshot();
        let e = snap.epoch(epoch).unwrap();
        let check = check_reference(&config, e, &[(Role::Shared, steps)]).unwrap();
        assert!(check.passed, "{check:?}");
        store
            .with(|d| d.push(Event::EpochChecked(check.clone())))
            .unwrap();
        let cameras = (0..cameras)
            .map(|i| {
                let c = store.camera(&format!("câmera {i}"));
                (c, Scene::new(dim, rng.fork()))
            })
            .collect();
        Self {
            watchdog: Watchdog::new(config, Arc::new(clock.clone())),
            store,
            clock,
            encoder,
            epoch,
            cameras,
            rng,
        }
    }

    /// Cada câmera grava `steps` passos, intercaladas, e `spoil` mexe no vetor que
    /// sai do *encoder*: `(câmera, passo, rng, z)`.
    pub fn run(
        &mut self,
        steps: usize,
        mut spoil: impl FnMut(usize, usize, &mut Rng, &mut Vec<f32>),
    ) {
        for group in (0..steps).step_by(16) {
            for (i, (c, scene)) in self.cameras.iter_mut().enumerate() {
                let all: Vec<StepInput> = (group..steps.min(group + 16))
                    .map(|s| {
                        let mut z = self.encoder.encode(&scene.next());
                        spoil(i, s, &mut self.rng, &mut z);
                        input(&z)
                    })
                    .collect();
                self.store.record(self.epoch, c, &all);
            }
        }
    }

    /// O vigia avalia o que dá, e depois a sobra, como se as fontes parassem: uma
    /// ronda para ver que pararam, e outra para juntar as curtas.
    pub fn watch(&self) -> WatchdogReport {
        self.watchdog.run_once(&*self.store).unwrap();
        self.clock.advance_us(10_000_000);
        self.watchdog.run_once(&*self.store).unwrap();
        self.clock.advance_us(10_000_000);
        self.watchdog.run_once(&*self.store).unwrap()
    }

    /// Passos de uma câmera em cada estado, a partir de `from`, e os motivos.
    pub fn health(&self, camera: usize, from: u32) -> (Vec<(Health, u32)>, Reasons) {
        let snap = self.store.snapshot();
        let track = self.cameras[camera].0.track(self.epoch);
        let mut out: Vec<(Health, u32)> = Vec::new();
        let mut why = Reasons::default();
        for g in snap.segments_in(track, from..u32::MAX) {
            let n = g.segment.end - g.segment.first.max(from);
            match out.iter_mut().find(|(h, _)| *h == g.segment.health) {
                Some((_, total)) => *total += n,
                None => out.push((g.segment.health, n)),
            }
            for at in &g.segment.decisions {
                let d = snap.decision(*at).unwrap();
                d.reasons.iter().for_each(|r| why.add(r));
            }
        }
        out.sort();
        (out, why)
    }

    /// Que fração dos passos a partir de `from` está em `health`.
    pub fn share(&self, camera: usize, from: u32, health: Health) -> f64 {
        let (all, _) = self.health(camera, from);
        let total: u32 = all.iter().map(|(_, n)| n).sum();
        let these = all.iter().filter(|(h, _)| *h == health);
        these.map(|(_, n)| *n as f64).sum::<f64>() / total as f64
    }
}

/// Projeta no espaço de `r` direções sorteadas. Nenhum eixo fica zerado: a
/// variância por dimensão não percebe.
pub fn squeeze(dim: usize, r: usize, rng: &mut Rng) -> impl Fn(&mut [f32]) + Clone {
    let mut basis: Vec<Vec<f32>> = Vec::new();
    while basis.len() < r {
        let mut v: Vec<f32> = (0..dim).map(|_| rng.normal() as f32).collect();
        for b in &basis {
            let dot: f32 = v.iter().zip(b).map(|(a, b)| a * b).sum();
            v.iter_mut().zip(b).for_each(|(v, b)| *v -= dot * b);
        }
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        basis.push(v.iter().map(|x| x / n).collect());
    }
    // Devolve a energia que a projeção tirou: a norma também não percebe.
    let gain = (dim as f32 / r as f32).sqrt();
    move |z: &mut [f32]| {
        for v in z.chunks_exact_mut(dim) {
            let parts: Vec<f32> = basis
                .iter()
                .map(|b| v.iter().zip(b).map(|(a, b)| a * b).sum::<f32>() * gain)
                .collect();
            v.fill(0.0);
            for (p, b) in parts.iter().zip(&basis) {
                v.iter_mut().zip(b).for_each(|(v, b)| *v += p * b);
            }
        }
    }
}
