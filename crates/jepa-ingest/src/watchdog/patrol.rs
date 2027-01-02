//! A ronda: das janelas que dá para fechar às decisões gravadas.

use super::rules::{judge_global, judge_source, WatchdogConfig, WATCHDOG_VERSION};
use super::window::Window;
use crate::store::Store;
use jepa_catalog::{
    Actor, Baseline, Decision, Event, Health, Metrics, Reason, Reasons, Snapshot, SourceId,
    StepRange,
};
use jepa_format::num::to_f32;
use jepa_types::io::Clock;
use jepa_types::{BlockRef, EpochId, EpochSpec, Error, Lsn, Result, Role, TrajectoryId, Want};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};

/// Passos lidos de uma vez. Um bloco pode ter 256, de 512 KiB cada.
const READ_STEPS: u32 = 16;

/// Julgamentos globais até esquecer a janela de uma fonte que se calou.
const STALE: u32 = 16;

type Space = (EpochId, Role);

/// O que uma ronda fez.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WatchdogReport {
    /// Janelas de fonte fechadas.
    pub windows: u32,
    /// Janelas globais fechadas.
    pub global_windows: u32,
    /// Decisões gravadas.
    pub decisions: u32,
    /// Passos ainda sem avaliação. É o atraso do vigia.
    pub pending_steps: u64,
}

/// O vigia. Faz uma ronda por vez; quem chama escolhe quando.
#[derive(Debug)]
pub struct Watchdog {
    config: WatchdogConfig,
    clock: Arc<dyn Clock>,
    memory: Mutex<Memory>,
}

/// O que se lembra de uma janela para a outra. Perder isto numa queda só atrasa:
/// a linha de base de uma fonte nova recomeça a contar, e a segunda janela seguida
/// passa a ser a primeira.
#[derive(Debug, Default)]
struct Memory {
    sources: BTreeMap<(Space, SourceId), SourceMemory>,
    pools: BTreeMap<Space, Pool>,
}

impl Memory {
    /// Vetor de trajetória apagada não fica na memória à espera da próxima janela.
    fn forget_erased(&mut self, snap: &Snapshot) {
        for pool in self.pools.values_mut() {
            pool.parts
                .retain(|_, p| p.from.iter().all(|t| snap.trajectory_or(*t).is_ok()));
        }
    }
}

#[derive(Debug, Default)]
struct SourceMemory {
    /// Janelas saudáveis, até haver o bastante para a linha de base.
    healthy: Vec<Metrics>,
    /// Trechos da última janela, se ela pediu quarentena.
    strike: Option<Vec<StepRange>>,
    /// Trechos da última janela: completam a sobra pequena no fim de uma fonte.
    last: Vec<StepRange>,
    /// Passos à espera na última olhada, e desde quando são estes.
    seen: (u64, u64),
    /// Não adianta reler antes de haver este tanto de passos à espera, e se a
    /// fonte já estava parada quando se tentou. Parar muda a conta: a janela passa
    /// a fechar com o que houver.
    retry: (u64, bool),
}

/// O conjunto de todas as fontes, para a janela global.
#[derive(Debug, Default)]
struct Pool {
    /// A última janela de cada fonte. Uma câmera rápida não toma o lugar de uma
    /// lenta, que entra com a janela que tem.
    parts: BTreeMap<SourceId, Part>,
    /// Trechos das janelas que chegaram desde o último julgamento, e quantas.
    fresh: Vec<StepRange>,
    windows: usize,
    /// Trechos do último julgamento, se ele pediu quarentena.
    strike: Option<Vec<StepRange>>,
}

#[derive(Debug)]
struct Part {
    sample: Vec<f32>,
    /// De que trajetórias veio a amostra.
    from: Vec<TrajectoryId>,
    /// Veio com pouca variedade em relação ao que a fonte costuma dar.
    low: bool,
    /// Julgamentos desde que chegou. A fonte que se calou acaba saindo.
    age: u32,
}

/// Por que se está avaliando.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Why {
    /// Passos que acabaram de chegar.
    New,
    /// Saíram da quarentena: ou voltam a servir, ou voltam para ela.
    Recovering,
    /// Alguém pediu para avaliar de novo.
    Again,
}

/// Uma fonte com passos à espera.
struct Job {
    space: Space,
    source: SourceId,
    why: Why,
    /// Na ordem em que foram gravados.
    queue: Vec<StepRange>,
    /// A linha de base da fonte.
    own: Option<Baseline>,
    /// Fontes com passos à espera no mesmo espaço, contando esta.
    peers: usize,
}

/// Quando parar de juntar passos, além de quando a amostra enche.
struct Limit {
    /// Cena parada: passos demais sem novidade.
    steps: u64,
    /// Os *patches* de cada passo são quase iguais entre si: esperar novidade não
    /// adianta, e é colapso que se quer ver logo.
    flat_after: u64,
    flat: f64,
}

impl Limit {
    const NONE: Self = Self {
        steps: u64::MAX,
        flat_after: u64::MAX,
        flat: 0.0,
    };

    fn reached(&self, w: &Window) -> bool {
        w.is_full()
            || w.steps() >= self.steps
            || (w.steps() >= self.flat_after && w.step_dispersion() < self.flat)
    }
}

struct Reading {
    window: Window,
    /// O que a janela usou.
    ranges: Vec<StepRange>,
    /// Um bloco que não passou na conferência, e por quê.
    broken: Option<(StepRange, Error)>,
}

impl Watchdog {
    pub fn new(config: WatchdogConfig, clock: Arc<dyn Clock>) -> Self {
        Self {
            config,
            clock,
            memory: Mutex::default(),
        }
    }

    pub fn config(&self) -> &WatchdogConfig {
        &self.config
    }

    /// Avalia tudo o que já dá para avaliar.
    pub fn run_once(&self, store: &dyn Store) -> Result<WatchdogReport> {
        let mut memory = self.memory.lock().unwrap_or_else(|e| e.into_inner());
        let snap = store.snapshot();
        memory.forget_erased(&snap);
        let mut queues: BTreeMap<(Space, SourceId, Why), Vec<(Lsn, StepRange)>> = BTreeMap::new();
        for g in snap.waiting() {
            let key = (
                (g.track.epoch, g.track.role),
                g.source(),
                match g.segment.health {
                    Health::Recovering => Why::Recovering,
                    _ => Why::New,
                },
            );
            let at = (g.segment.first_lsn, g.range());
            queues.entry(key).or_default().push(at);
        }
        let mut peers: BTreeMap<Space, usize> = BTreeMap::new();
        for (space, _, why) in queues.keys() {
            *peers.entry(*space).or_default() += usize::from(*why == Why::New);
        }
        let jobs = queues.into_iter().map(|((space, source, why), mut q)| {
            q.sort_unstable();
            Job {
                space,
                source,
                why,
                queue: q.into_iter().map(|(_, r)| r).collect(),
                own: own_baseline(&snap, space, source),
                peers: peers[&space],
            }
        });
        self.work(store, &snap, &mut memory, jobs.collect())
    }

    /// Avalia de novo, agora, trechos de uma fonte que já têm decisão. Não mexe na
    /// linha de base nem conta para a janela global.
    pub(super) fn again(
        &self,
        store: &dyn Store,
        space: Space,
        source: SourceId,
        queue: Vec<StepRange>,
    ) -> Result<WatchdogReport> {
        let snap = store.snapshot();
        let job = Job {
            space,
            source,
            why: Why::Again,
            queue,
            own: own_baseline(&snap, space, source),
            peers: 1,
        };
        self.work(store, &snap, &mut Memory::default(), vec![job])
    }

    /// Uma janela de cada fonte por vez. Assim, ao pôr em dia um atraso, a janela
    /// global junta fontes do mesmo momento, e não uma depois da outra.
    fn work(
        &self,
        store: &dyn Store,
        snap: &Snapshot,
        memory: &mut Memory,
        mut jobs: Vec<Job>,
    ) -> Result<WatchdogReport> {
        let mut report = WatchdogReport::default();
        let mut failed = None;
        while !jobs.is_empty() {
            let mut next = Vec::with_capacity(jobs.len());
            for mut job in jobs {
                match self.step(store, snap, memory, &mut job, &mut report) {
                    Ok(true) => next.push(job),
                    Ok(false) => {}
                    // O disco falhou nesta fonte. As outras não esperam por ela, e
                    // ela tenta de novo na próxima ronda.
                    Err(e @ Error::Io { .. }) => drop(failed.get_or_insert(e)),
                    Err(e) => return Err(e),
                }
            }
            jobs = next;
        }
        failed.map_or(Ok(report), Err)
    }

    /// Fecha uma janela da fonte. `false`: por ora não há mais o que fechar.
    fn step(
        &self,
        store: &dyn Store,
        snap: &Snapshot,
        memory: &mut Memory,
        job: &mut Job,
        report: &mut WatchdogReport,
    ) -> Result<bool> {
        let spec = &snap.epoch_or(job.space.0)?.spec;
        let (epoch, role) = job.space;
        let Some(base) = snap.baseline(epoch, role, None).map(|b| b.baseline) else {
            return Ok(false);
        };
        let min = self.config.min_samples(spec.latent_dim as usize);
        let fill = self.window(spec, 0).steps_to_fill();
        let limit = Limit {
            steps: fill * self.config.max_stretch,
            flat_after: fill,
            flat: self.config.constant * base.metrics.step_dispersion,
        };
        let now = self.clock.mono_us();
        let mem = memory.sources.entry((job.space, job.source)).or_default();
        let pending = count(&job.queue);
        if pending == 0 {
            return Ok(false);
        }
        if job.why == Why::New && mem.seen.0 != pending {
            mem.seen = (pending, now);
        }
        // A fonte parou, ou alguém pediu: avalia com o que houver.
        let idle = job.why != Why::New || now - mem.seen.1 >= self.config.idle_ms * 1000;
        let mut wanted = if idle { 1 } else { fill };
        if job.why == Why::New && mem.retry.1 == idle {
            wanted = wanted.max(mem.retry.0);
        }
        if pending < wanted {
            report.pending_steps += pending;
            return Ok(false);
        }

        let read = self.read(store, snap, spec, job, &job.queue, &limit)?;
        let mut measured = limit.reached(&read.window)
            || (idle && read.window.sampled() >= min)
            || read.broken.is_some();
        let mut metrics = read.window.metrics(min);
        let mut note = String::new();
        if job.why == Why::New && idle && !measured {
            // Sobra pequena no fim de uma fonte: o que precisa de muitos vetores,
            // que é o posto e o desvio, mede-se junto com os passos de antes dela.
            // O resto é só dela, e a decisão também.
            if mem.last.is_empty() {
                mem.last = before(snap, job, fill);
            }
            let mut both = job.queue.clone();
            both.extend(&mem.last);
            let more = self.read(store, snap, spec, job, &both, &Limit::NONE)?;
            if more.broken.is_none() && more.window.sampled() >= min {
                let all = more.window.metrics(min);
                metrics.effective_rank = all.effective_rank;
                metrics.std_p5 = all.std_p5;
                metrics.std_p50 = all.std_p50;
                metrics.sampled = all.sampled;
                note = format!("posto e desvio medidos em {} passos", all.steps);
                measured = true;
            }
        }
        if let Some((range, why)) = read.broken {
            let d = Decision {
                to: Health::Quarantined,
                reasons: Reasons::default().with(Reason::Unreadable),
                source: Some(job.source),
                metrics: None,
                baseline: None,
                score: 0.0,
                confidence: 1.0,
                actor: Actor::Watchdog(WATCHDOG_VERSION),
                note: why.to_string(),
                at_us: self.clock.wall_us(),
                ranges: vec![range],
            };
            self.write(store, vec![Event::Health(d)], report)?;
            job.queue = subtract(&job.queue, &[range]);
            return Ok(true);
        }
        // Com menos que o mínimo não se decide nada: fica como está.
        if !measured || metrics.vectors.max(metrics.sampled as u64) < min as u64 {
            mem.retry = (pending + if idle { 1 } else { pending / 2 }, idle);
            report.pending_steps += pending;
            return Ok(false);
        }
        mem.retry.0 = 0;
        report.windows += 1;
        let verdict = judge_source(
            &self.config,
            &metrics,
            job.own.as_ref().map(|b| &b.metrics),
            &base.metrics,
        );
        let mut decision = Decision {
            to: verdict.to,
            reasons: verdict.reasons,
            source: Some(job.source),
            metrics: Some(metrics),
            baseline: Some(job.own.unwrap_or(base)),
            score: verdict.score,
            confidence: self.confidence(metrics.sampled, spec),
            actor: Actor::Watchdog(WATCHDOG_VERSION),
            note,
            at_us: self.clock.wall_us(),
            ranges: read.ranges.clone(),
        };
        let mut events = Vec::new();
        if job.why != Why::New {
            if job.why == Why::Recovering && decision.to != Health::Healthy {
                decision.to = Health::Quarantined;
            }
            events.push(Event::Health(decision));
        } else {
            match (verdict.strike, mem.strike.take()) {
                (true, Some(before)) => {
                    decision.to = Health::Quarantined;
                    decision.ranges.extend(before);
                    mem.strike = Some(read.ranges.clone());
                }
                (true, None) => mem.strike = Some(read.ranges.clone()),
                _ => {}
            }
            if job.own.is_none() && decision.to == Health::Healthy {
                mem.healthy.push(metrics);
            }
            events.push(Event::Health(decision));
            if mem.healthy.len() >= self.config.baseline_windows as usize {
                let baseline = average(&std::mem::take(&mut mem.healthy));
                job.own = Some(baseline);
                events.push(Event::BaselineSet {
                    epoch,
                    role,
                    source: Some(job.source),
                    baseline,
                    actor: Actor::Watchdog(WATCHDOG_VERSION),
                });
            }
            let low = [Reason::LowRank, Reason::ConstantOutput, Reason::LowSpread];
            let low = low.iter().any(|r| verdict.reasons.has(*r));
            let pool = memory.pools.entry(job.space).or_default();
            let d = self.global(pool, &read, job, low, spec, &base, report);
            events.extend(d.map(Event::Health));
            mem.last.clone_from(&read.ranges);
        }
        self.write(store, events, report)?;
        job.queue = subtract(&job.queue, &read.ranges);
        Ok(true)
    }

    fn window(&self, spec: &EpochSpec, seed: u64) -> Window {
        let dim = spec.latent_dim as usize;
        Window::new(
            dim,
            spec.num_patches() as usize,
            self.config.patches_per_step,
            self.config.window_for(dim),
            self.config.repeat_tolerance,
            seed,
        )
    }

    fn confidence(&self, sampled: u32, spec: &EpochSpec) -> f64 {
        (sampled as f64 / self.config.window_for(spec.latent_dim as usize) as f64).min(1.0)
    }

    /// Lê trechos até encher a janela, chegar ao limite ou acabar.
    fn read(
        &self,
        store: &dyn Store,
        snap: &Snapshot,
        spec: &EpochSpec,
        job: &Job,
        ranges: &[StepRange],
        limit: &Limit,
    ) -> Result<Reading> {
        let mut out = Reading {
            window: self.window(spec, seed(job, &ranges[0])),
            ranges: Vec::new(),
            broken: None,
        };
        let mut last: Option<StepRange> = None;
        for r in ranges {
            if last.is_none_or(|l| l.track != r.track || l.end != r.first) {
                out.window.cut();
            }
            last = Some(*r);
            for b in snap.blocks_in(r.track, r.first..r.end) {
                let steps = b.block.steps();
                let (from, to) = (steps.start.max(r.first), steps.end.min(r.end));
                for at in (from..to).step_by(READ_STEPS as usize) {
                    if limit.reached(&out.window) {
                        return Ok(out);
                    }
                    let piece = StepRange {
                        track: r.track,
                        first: at,
                        end: to.min(at + READ_STEPS),
                    };
                    match read_steps(store, spec, &b.block, at..piece.end, &mut out.window) {
                        Ok(()) => {}
                        // Com a trajetória apagada no meio da ronda o trecho já não
                        // existe, e a decisão sai vazia.
                        Err(
                            e @ (Error::Corrupt(_)
                            | Error::ReconMismatch(_)
                            | Error::Format(_)
                            | Error::KeyMissing(_)
                            | Error::Shredded(_)),
                        ) => {
                            let bad = StepRange {
                                track: r.track,
                                first: from,
                                end: to,
                            };
                            out.broken = Some((bad, e));
                            return Ok(out);
                        }
                        Err(e) => return Err(e),
                    }
                    if at == steps.start {
                        out.window.add_non_finite(b.non_finite as u64);
                    }
                    match out.ranges.last_mut() {
                        Some(l) if l.track == r.track && l.end == at => l.end = piece.end,
                        _ => out.ranges.push(piece),
                    }
                }
            }
        }
        Ok(out)
    }

    /// Põe a janela da fonte no conjunto de todas, e o julga quando enche.
    #[allow(clippy::too_many_arguments)]
    fn global(
        &self,
        pool: &mut Pool,
        read: &Reading,
        job: &Job,
        low: bool,
        spec: &EpochSpec,
        base: &Baseline,
        report: &mut WatchdogReport,
    ) -> Option<Decision> {
        let dim = spec.latent_dim as usize;
        let size = self.config.window_for(dim);
        let share = size.div_ceil(job.peers.max(2));
        let part = Part {
            sample: read
                .window
                .spread_sample(share)
                .flatten()
                .copied()
                .collect(),
            from: read.ranges.iter().map(|r| r.track.trajectory).collect(),
            low,
            age: 0,
        };
        pool.parts.insert(job.source, part);
        pool.fresh.extend_from_slice(&read.ranges);
        pool.windows += 1;
        if pool.windows < job.peers {
            return None;
        }
        report.global_windows += 1;
        pool.windows = 0;
        let ranges = std::mem::take(&mut pool.fresh);
        let strike = pool.strike.take();
        // Cada fonte dá a mesma parte, para nenhuma dominar.
        let sources = pool.parts.len();
        let share = size.div_ceil(sources);
        let mut w = Window::new(dim, 1, 1, size, 0.0, 0);
        for p in pool.parts.values_mut() {
            let have = p.sample.len() / dim;
            let n = share.min(have);
            for k in 0..n {
                w.cut();
                w.push(p.sample[k * have / n * dim..][..dim].to_vec(), vec![false]);
            }
            p.age += 1;
        }
        let low = pool.parts.values().filter(|p| p.low).count() as f64 / sources as f64;
        pool.parts.retain(|_, p| p.age < STALE);
        let metrics = w.metrics(self.config.min_samples(dim));
        let verdict = judge_global(&self.config, &metrics, &base.metrics, sources, low)?;
        let mut to = verdict.to;
        let mut all = ranges.clone();
        if verdict.strike {
            if let Some(before) = strike {
                to = Health::Quarantined;
                all.extend(before);
            }
            pool.strike = Some(ranges);
        }
        Some(Decision {
            to,
            reasons: verdict.reasons,
            source: None,
            metrics: Some(metrics),
            baseline: Some(*base),
            score: verdict.score,
            confidence: self.confidence(metrics.sampled, spec),
            actor: Actor::Watchdog(WATCHDOG_VERSION),
            note: format!("janela de {sources} fontes"),
            at_us: self.clock.wall_us(),
            ranges: all,
        })
    }

    /// Grava as decisões. O catálogo pode ter andado desde a leitura: sai da
    /// decisão o trecho que não existe mais, e o que uma pessoa decidiu e não
    /// devolveu ao vigia.
    fn write(
        &self,
        store: &dyn Store,
        events: Vec<Event>,
        report: &mut WatchdogReport,
    ) -> Result<()> {
        let mut decisions = 0;
        store.update(&mut |d| {
            decisions = 0;
            for ev in &events {
                let mut ev = ev.clone();
                if let Event::Health(x) = &mut ev {
                    let all = x.ranges.iter();
                    x.ranges = all.flat_map(|r| ours(d.snapshot(), r)).collect();
                    if x.ranges.is_empty() {
                        continue;
                    }
                    decisions += 1;
                }
                d.push(ev)?;
            }
            Ok(())
        })?;
        report.decisions += decisions;
        Ok(())
    }
}

fn own_baseline(snap: &Snapshot, (epoch, role): Space, source: SourceId) -> Option<Baseline> {
    let b = snap.baseline(epoch, role, Some(source));
    b.map(|b| b.baseline)
}

fn read_steps(
    store: &dyn Store,
    spec: &EpochSpec,
    block: &BlockRef,
    steps: Range<u32>,
    window: &mut Window,
) -> Result<()> {
    let want = Want {
        patches: true,
        ..Want::default()
    };
    for s in store.read_steps(block, steps, want)? {
        let mut z = vec![0.0f32; (spec.num_patches() * spec.latent_dim) as usize];
        to_f32(&s.patches, spec.dtype, &mut z);
        window.push(z, s.absent);
    }
    Ok(())
}

/// As partes do trecho em que o vigia pode decidir.
fn ours(s: &Snapshot, r: &StepRange) -> Vec<StepRange> {
    let mut out: Vec<StepRange> = Vec::new();
    for g in s.segments_in(r.track, r.first..r.end) {
        let last = g.segment.decisions.last().and_then(|at| s.decision(*at));
        let by_person = last.is_some_and(|d| matches!(d.actor, Actor::Person(_)));
        if by_person && !g.segment.is_waiting() {
            continue;
        }
        let (first, end) = (g.segment.first.max(r.first), g.segment.end.min(r.end));
        match out.last_mut() {
            Some(l) if l.end == first => l.end = end,
            _ => out.push(StepRange { first, end, ..*r }),
        }
    }
    out
}

/// Os últimos passos já avaliados da fonte, uns `wanted`: depois de reabrir o
/// banco, é com eles que se mede uma sobra pequena.
fn before(snap: &Snapshot, job: &Job, wanted: u64) -> Vec<StepRange> {
    let mut all: Vec<(Lsn, StepRange)> = snap
        .segments(job.space.0, job.space.1)
        .filter(|g| g.source() == job.source && g.is_eligible())
        .map(|g| (g.segment.last_lsn, g.range()))
        .collect();
    all.sort_unstable();
    let mut left = wanted;
    let mut out = Vec::new();
    while let Some((_, mut r)) = all.pop().filter(|_| left > 0) {
        r.first = r.first.max(r.end.saturating_sub(left as u32));
        left -= (r.end - r.first) as u64;
        out.push(r);
    }
    out.reverse();
    out
}

/// Uma só semente para cada janela: reavaliar dá a mesma amostra.
fn seed(job: &Job, first: &StepRange) -> u64 {
    let mut h = blake3::Hasher::new();
    h.update(&job.space.0 .0.to_le_bytes());
    h.update(&[job.space.1.code()]);
    h.update(&job.source.0.to_le_bytes());
    h.update(&first.track.trajectory.0.to_le_bytes());
    h.update(&first.first.to_le_bytes());
    let mut b = [0; 8];
    b.copy_from_slice(&h.finalize().as_bytes()[..8]);
    u64::from_le_bytes(b)
}

fn average(all: &[Metrics]) -> Baseline {
    let n = all.len() as f64;
    let mean = |f: fn(&Metrics) -> f64| all.iter().map(f).sum::<f64>() / n;
    let total = |f: fn(&Metrics) -> u64| all.iter().map(f).sum();
    let ranks: Option<f64> = all.iter().map(|m| m.effective_rank).sum();
    Baseline {
        metrics: Metrics {
            steps: total(|m| m.steps),
            vectors: total(|m| m.vectors),
            non_finite: total(|m| m.non_finite),
            repeated: mean(|m| m.repeated),
            norm_mean: mean(|m| m.norm_mean),
            norm_std: mean(|m| m.norm_std),
            std_p5: mean(|m| m.std_p5),
            std_p50: mean(|m| m.std_p50),
            dispersion: mean(|m| m.dispersion),
            step_dispersion: mean(|m| m.step_dispersion),
            sampled: all.iter().map(|m| m.sampled).min().unwrap_or(0),
            effective_rank: ranks.map(|r| r / n),
        },
        windows: all.len() as u32,
    }
}

fn count(ranges: &[StepRange]) -> u64 {
    ranges.iter().map(|r| (r.end - r.first) as u64).sum()
}

/// O que sobra da fila depois de tirar o que se usou.
fn subtract(queue: &[StepRange], used: &[StepRange]) -> Vec<StepRange> {
    let mut left = queue.to_vec();
    for u in used {
        left = left
            .into_iter()
            .flat_map(|r| {
                if r.track != u.track || u.end <= r.first || r.end <= u.first {
                    return [Some(r), None];
                }
                let piece = |first, end| (first < end).then_some(StepRange { first, end, ..r });
                [piece(r.first, u.first), piece(u.end, r.end)]
            })
            .flatten()
            .collect();
    }
    left
}
