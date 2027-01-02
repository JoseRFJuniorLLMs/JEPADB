//! O que ficou curto demais para medir sozinho: fontes que são um vídeo de dez
//! segundos cada uma, e o fim de uma gravação longa.
//!
//! Medir a variedade pede várias vezes mais vetores que a dimensão, e uma fonte que
//! parou antes disso não os dará nunca. O que sobra de todas as fontes de um espaço
//! é julgado junto, de um de dois modos:
//!
//! 1. **Contra o mesmo tanto de vetores bons**, se o espaço já tem trechos saudáveis.
//!    Cada fonte curta tem o seu par: outros tantos passos seguidos, dela mesma se ela
//!    tem passado, ou de outra fonte. O posto de poucos vetores é baixo mesmo em um
//!    *encoder* bom, e assim os dois lados têm o mesmo desconto.
//! 2. **Contra a linha de base da época**, se nada ainda foi aprovado. Aí é preciso
//!    esperar que as fontes, somadas, deem o mínimo de vetores.
//!
//! `n` vetores não mostram um colapso de posto perto de `n`, nem mais alto. Enquanto são
//! menos que a dimensão, o trecho passa no máximo como `suspect`, com a marca
//! `few_distinct`, e volta a ser julgado quando os marcados somam o bastante: aí
//! todos ficam bons, ou saem todos. Depois de uma saída dessas, os próximos curtos nem
//! com a marca passam: esperam somar o bastante.
//!
//! **Nunca se mistura o que chega com o que já foi aprovado**: os vetores bons
//! esconderiam o colapso dos novos. E aqui não há segunda janela para confirmar. Na
//! dúvida, o trecho curto sai do treino: uma pessoa o devolve com uma ordem, e um
//! modelo que já treinou com lixo não desaprende.

use super::patrol::{count, Job, Limit, Memory, Reading, Space, Wait, Watchdog};
use super::patrol::{WatchdogReport, Why};
use super::rules::{judge_global, judge_source, Verdict, WatchdogConfig, WATCHDOG_VERSION};
use super::window::Window;
use crate::store::Store;
use jepa_catalog::{Actor, Decision, Event, Health, Metrics, Reason, Reasons};
use jepa_catalog::{SegmentView, Snapshot, SourceId, StepRange};
use jepa_types::{Lsn, Result};
use std::collections::BTreeMap;

/// Com quantos pares se compara. Vale o posto do meio: uma cena muito rica, ou muito
/// pobre, não decide sozinha.
const PAIRS: usize = 3;

/// Os trechos saudáveis de cada fonte, em ordem de chegada.
type Good = BTreeMap<SourceId, Vec<StepRange>>;

impl Watchdog {
    /// Avalia o que ficou curto em um espaço. `jobs`: fontes paradas, cada uma com
    /// menos do que se mede sozinho.
    pub(super) fn together(
        &self,
        store: &dyn Store,
        memory: &mut Memory,
        space: Space,
        mut jobs: Vec<Job>,
        report: &mut WatchdogReport,
    ) -> Result<()> {
        // O que esta ronda aprovou já serve de comparação.
        let snap = store.snapshot();
        let dim = snap.epoch_or(space.0)?.spec.latent_dim as usize;
        let (min, size) = (
            self.config().min_samples(dim),
            self.config().window_for(dim),
        );
        let sampled = |j: &Job| {
            let m = memory.sources.get(&(j.space, j.source));
            m.map_or(0, |m| m.sampled)
        };
        jobs.sort_by_key(|j| (j.since, j.source));
        let mut jobs: Vec<(usize, Job)> = jobs.into_iter().map(|j| (sampled(&j), j)).collect();
        let mut left: usize = jobs.iter().map(|(n, _)| n).sum();

        // Um pouco de espera junta mais fontes, e mais vetores dizem mais.
        let now = self.now_us();
        let since = *memory.short.entry(space).or_insert(now);
        let good = match now - since >= self.config().idle_ms * 1000 {
            true => healthy(&snap, space),
            false => Good::new(),
        };
        // Sem nada bom, só a linha de base da época, que pede o mínimo. Com o *encoder*
        // sob suspeita, o bastante para ver o posto.
        let needed = match (good.is_empty(), memory.distrust.contains(&space)) {
            (true, _) => min,
            (false, true) => dim,
            (false, false) => 0,
        };
        if left < needed {
            let missing = (needed - left).div_ceil(self.config().patches_per_step);
            for (n, j) in &jobs {
                report.waits(j, *n, missing as u64, Wait::Short);
            }
            return Ok(());
        }
        memory.short.remove(&space);
        let marked = self.marked(store, &snap, space, dim.saturating_sub(left))?;
        left += marked.iter().map(|(n, _)| n).sum::<usize>();
        jobs.extend(marked);

        // Janelas cheias; o que não basta para mais uma vai com a última.
        let (mut group, mut have) = (Vec::new(), 0);
        for (n, j) in jobs {
            (have, left) = (have + n, left - n);
            group.push(j);
            if left == 0 || (have >= size && left >= min) {
                let group = std::mem::take(&mut group);
                self.judge_group(store, &snap, memory, &good, group, report)?;
                have = 0;
            }
        }
        // Fontes sem nenhum vetor, só com buracos de captura.
        if !group.is_empty() {
            self.judge_group(store, &snap, memory, &good, group, report)?;
        }
        Ok(())
    }

    /// Os trechos que passaram com a marca de poucos vetores, e quantos cada fonte dá.
    /// Nenhum, se juntos não dão `needed`.
    fn marked(
        &self,
        store: &dyn Store,
        snap: &Snapshot,
        space: Space,
        needed: usize,
    ) -> Result<Vec<(usize, Job)>> {
        let found = by_source(snap, space, |g| {
            let last = g.segment.decisions.last();
            last.and_then(|at| snap.decision(*at)).is_some_and(|d| {
                g.segment.health == Health::Suspect
                    && matches!(d.actor, Actor::Watchdog(_))
                    && d.reasons.has(Reason::FewDistinct)
                    && !d.reasons.has(Reason::StillScene)
                    && d.metrics.is_some_and(|m| m.vectors > 0)
            })
        });
        // Cada passo dá até `patches_per_step`: se nem assim basta, nem lê.
        let steps: u64 = found.values().map(|r| count(r)).sum();
        if steps * (self.config().patches_per_step as u64) < needed as u64 {
            return Ok(Vec::new());
        }
        let spec = &snap.epoch_or(space.0)?.spec;
        let mut out = Vec::new();
        for (source, queue) in found {
            let job = plain_job(space, source, queue);
            let read = self.read(store, snap, spec, &job, &job.queue, &Limit::NONE)?;
            if read.broken.is_none() && read.skipped.is_none() {
                out.push((read.window.sampled(), job));
            }
        }
        if out.iter().map(|(n, _)| n).sum::<usize>() < needed {
            out.clear();
        }
        Ok(out)
    }

    fn judge_group(
        &self,
        store: &dyn Store,
        snap: &Snapshot,
        memory: &mut Memory,
        good: &Good,
        group: Vec<Job>,
        report: &mut WatchdogReport,
    ) -> Result<()> {
        let space = group[0].space;
        let spec = &snap.epoch_or(space.0)?.spec;
        let dim = spec.latent_dim as usize;
        let Some(epoch) = snap.baseline(space.0, space.1, None).map(|b| b.baseline) else {
            return Ok(());
        };
        let decide = |job: &Job, read: &Reading, v: Verdict, m: Metrics, note: &str| {
            Event::Health(Decision {
                to: v.to,
                reasons: v.reasons,
                source: Some(job.source),
                metrics: Some(m),
                baseline: Some(job.own.unwrap_or(epoch)),
                score: v.score,
                confidence: self.confidence(m.sampled, spec),
                actor: Actor::Watchdog(WATCHDOG_VERSION),
                note: note.into(),
                at_us: self.wall_us(),
                ranges: read.ranges.clone(),
            })
        };
        let mut events = Vec::new();
        let mut parts: Vec<(Job, Reading, Metrics, Verdict)> = Vec::with_capacity(group.len());
        for mut job in group {
            let mem = memory.sources.entry((space, job.source)).or_default();
            // Com passos novos, a fonte volta a ser lida.
            mem.retry = (0, false);
            let mut read = self.read(store, snap, spec, &job, &job.queue, &Limit::NONE)?;
            // O resto de uma fonte com um bloco ilegível volta na próxima ronda.
            if let Some((range, why)) = &read.broken {
                self.condemn(store, &mut job, *range, why, report)?;
                continue;
            }
            if read.skipped.is_some() {
                report.waits(&job, 0, 0, Wait::Unreadable);
                continue;
            }
            report.windows += 1;
            let m = read.window.metrics(usize::MAX);
            let own = job.own.as_ref().map(|b| &b.metrics);
            let v = once(judge_alone(self.config(), &m, own, &epoch.metrics));
            if v.to == Health::Quarantined {
                // Ruim por si só: não entra na mistura, que estragaria. E confirma a
                // janela anterior, se ela já pedia o mesmo.
                read.ranges.extend(mem.strike.take().unwrap_or_default());
                events.push(decide(&job, &read, v, m, "trecho curto"));
            } else {
                parts.push((job, read, m, v));
            }
        }

        let have: usize = parts.iter().map(|p| p.1.window.sampled()).sum();
        let measured = match good.is_empty() {
            false => self.beside(store, snap, good, &parts)?,
            true if have >= self.config().min_samples(dim) => {
                let windows = parts.iter().map(|p| &p.1.window);
                Some((self.mix(dim, windows.collect()), epoch.metrics))
            }
            // Sobrou menos do que se esperava.
            true => {
                for (job, read, ..) in parts {
                    report.waits(&job, read.window.sampled(), 0, Wait::Short);
                }
                return self.write(store, events, report);
            }
        };
        let encoder = measured
            .and_then(|(all, like)| {
                judge_global(self.config(), &all, &like, parts.len().max(2), 1.0)
            })
            .map(|mut v| {
                v.strike |= have < self.config().short_vectors;
                once(v)
            });
        if encoder.is_some_and(|v| v.to == Health::Quarantined) {
            memory.distrust.insert(space);
        } else if have >= dim {
            memory.distrust.remove(&space);
        }
        let n = parts.len();
        let note = match good.is_empty() {
            true => format!("posto medido em {n} trechos curtos, juntos"),
            false => format!("posto de {n} trechos curtos, contra outros tantos vetores bons"),
        };
        for (job, read, mut m, mut v) in parts {
            if let Some(e) = &encoder {
                v.blame(e);
            }
            if have < dim || measured.is_none() {
                v.blame(&Verdict {
                    to: Health::Suspect,
                    reasons: Reasons::default().with(Reason::FewDistinct),
                    ..v
                });
            }
            (m.sampled, m.effective_rank) = (have as u32, None);
            if let Some((all, _)) = &measured {
                (m.sampled, m.effective_rank) = (all.sampled, all.effective_rank);
            }
            events.push(decide(&job, &read, v, m, &note));
        }
        self.write(store, events, report)
    }

    /// Uma janela com a mesma parte de cada trecho. Se assim não der para medir, os que
    /// têm mais dão mais.
    fn mix(&self, dim: usize, parts: Vec<&Window>) -> Metrics {
        let (min, size) = (
            self.config().min_samples(dim),
            self.config().window_for(dim),
        );
        let total = |share: usize| parts.iter().map(|w| w.sampled().min(share)).sum::<usize>();
        let mut share = size.div_ceil(parts.len());
        while total(share) < min && total(share) < total(usize::MAX) {
            share *= 2;
        }
        let vectors = parts.iter().flat_map(|w| w.spread_sample(share));
        measure(dim, vectors.take(size), min)
    }

    /// Os trechos curtos juntos, e o que os pares deles dão com a mesma quantidade de
    /// vetores. `None`: os pares não deram vetores.
    fn beside(
        &self,
        store: &dyn Store,
        snap: &Snapshot,
        good: &Good,
        parts: &[(Job, Reading, Metrics, Verdict)],
    ) -> Result<Option<(Metrics, Metrics)>> {
        let Some((first, ..)) = parts.first() else {
            return Ok(None);
        };
        let spec = &snap.epoch_or(first.space.0)?.spec;
        let dim = spec.latent_dim as usize;
        let others: Vec<SourceId> = good.keys().copied().collect();
        let mine: usize = parts.iter().map(|p| p.1.window.sampled()).sum();
        let mut pairs: Vec<Vec<f32>> = Vec::new();
        for turn in 0..PAIRS {
            let mut sample: Vec<f32> = Vec::new();
            for (k, (job, read, ..)) in parts.iter().enumerate() {
                let w = &read.window;
                // Outra fonte a cada volta, se não há o passado desta.
                let own = good.get(&job.source).filter(|r| count(r) >= w.steps());
                let source = own.map_or(others[(k + turn * parts.len()) % others.len()], |_| {
                    job.source
                });
                let steps = stretch(&good[&source], w.steps(), (k + turn) as u64);
                let pair = plain_job(job.space, source, steps);
                let read = self.read(store, snap, spec, &pair, &pair.queue, &Limit::NONE)?;
                sample.extend(read.window.spread_sample(w.sampled()).flatten());
            }
            // Par que dá menos da metade dos vetores não é comparação.
            if !sample.is_empty() && 2 * sample.len() >= mine * dim {
                pairs.push(sample);
            }
        }
        let Some(n) = pairs.iter().map(|s| s.len() / dim).min() else {
            return Ok(None);
        };
        // O mesmo tanto dos dois lados.
        let n = n.min(mine);
        let rank = |s: &[f32]| measure(dim, pick(s, dim, n), 2);
        let mut pairs: Vec<Metrics> = pairs.iter().map(|s| rank(s)).collect();
        let key = |m: &Metrics| m.effective_rank.unwrap_or(0.0);
        pairs.sort_by(|a, b| key(a).total_cmp(&key(b)));
        let ours = parts
            .iter()
            .flat_map(|p| p.1.window.spread_sample(usize::MAX));
        let ours: Vec<f32> = ours.flatten().copied().collect();
        Ok(Some((rank(&ours), pairs[pairs.len() / 2])))
    }
}

/// O que se sabe de um trecho curto sem medir a variedade: norma, números que não são
/// números, saída constante e cena parada.
fn judge_alone(c: &WatchdogConfig, m: &Metrics, own: Option<&Metrics>, epoch: &Metrics) -> Verdict {
    let plain = |m: &Metrics| Metrics {
        effective_rank: None,
        std_p5: 0.0,
        ..*m
    };
    let m = Metrics {
        effective_rank: Some(0.0),
        ..*m
    };
    let v = judge_source(c, &m, own.map(plain).as_ref(), &plain(epoch));
    // Só buracos de captura: não há norma de que falar.
    let empty = m.vectors + m.non_finite == 0;
    Verdict {
        strike: v.strike && !empty,
        to: if empty { Health::Suspect } else { v.to },
        reasons: match empty {
            true => Reasons::default().with(Reason::FewDistinct),
            false => v.reasons,
        },
        ..v
    }
}

/// Uma chance só: o que pediria uma segunda janela para confirmar já decide.
fn once(mut v: Verdict) -> Verdict {
    if v.strike {
        v.to = Health::Quarantined;
    }
    v
}

fn measure<'a>(dim: usize, vectors: impl Iterator<Item = &'a [f32]>, min: usize) -> Metrics {
    let mut w = Window::new(dim, 1, 1, usize::MAX, 0.0, 0);
    for v in vectors {
        w.cut();
        w.push(v.to_vec(), vec![false]);
    }
    w.metrics(min)
}

/// `n` vetores, espalhados.
fn pick(sample: &[f32], dim: usize, n: usize) -> impl Iterator<Item = &[f32]> {
    let have = sample.len() / dim;
    (0..n.min(have)).map(move |k| &sample[k * have / n * dim..][..dim])
}

fn plain_job(space: Space, source: SourceId, queue: Vec<StepRange>) -> Job {
    Job {
        space,
        source,
        why: Why::Again,
        queue,
        own: None,
        peers: 1,
        since: Lsn::ZERO,
    }
}

/// O que já foi aprovado. Passo imaginado não conta: não saiu do *encoder*.
fn healthy(snap: &Snapshot, space: Space) -> Good {
    by_source(snap, space, |g| {
        g.segment.health == Health::Healthy && g.is_eligible()
    })
}

fn by_source(snap: &Snapshot, space: Space, wanted: impl Fn(&SegmentView<'_>) -> bool) -> Good {
    let mut all: BTreeMap<SourceId, Vec<(Lsn, StepRange)>> = BTreeMap::new();
    for g in snap.segments(space.0, space.1).filter(wanted) {
        let of = all.entry(g.source()).or_default();
        of.push((g.segment.last_lsn, g.range()));
    }
    let sorted = all.into_iter().map(|(source, mut r)| {
        r.sort_unstable();
        (source, r.into_iter().map(|(_, r)| r).collect())
    });
    sorted.collect()
}

/// `steps` passos seguidos de uma fonte, a partir de um lugar que muda com `turn`.
fn stretch(ranges: &[StepRange], steps: u64, turn: u64) -> Vec<StepRange> {
    let all = count(ranges);
    let steps = steps.min(all);
    // Os mais novos primeiro, e a cada volta um pouco antes.
    let end = all - (turn * steps) % (all - steps + 1);
    let mut skip = end - steps;
    let mut left = steps;
    let mut out = Vec::new();
    for r in ranges {
        let n = u64::from(r.end - r.first);
        let from = skip.min(n);
        skip -= from;
        let take = (n - from).min(left);
        left -= take;
        if take > 0 {
            let first = r.first + from as u32;
            out.push(StepRange {
                first,
                end: first + take as u32,
                ..*r
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::patrol::subtract;
    use super::*;
    use jepa_catalog::TrackKey;
    use jepa_types::{EpochId, Role, TrajectoryId};

    #[test]
    fn trecho_seguido_de_qualquer_lugar() {
        let r = |t, first, end| StepRange {
            track: TrackKey {
                epoch: EpochId(1),
                role: Role::Shared,
                trajectory: TrajectoryId(t),
            },
            first,
            end,
        };
        let all = [r(1, 0, 10), r(2, 5, 12), r(3, 0, 1)];
        assert_eq!(stretch(&all, 3, 0), [r(2, 10, 12), r(3, 0, 1)]);
        assert_eq!(stretch(&all, 3, 1), [r(2, 7, 10)]);
        assert_eq!(stretch(&all, 99, 7), all);
        for turn in 0..50 {
            for steps in 1..=18 {
                let got = stretch(&all, steps, turn);
                assert_eq!(count(&got), steps);
                assert_eq!(subtract(&got, &all), []);
            }
        }
    }
}
