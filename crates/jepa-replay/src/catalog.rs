//! Do retrato do catálogo para a tabela de sorteio, e do lote para o registro de
//! entrega.

use crate::{AnchorRange, Batch, ReplayPolicy, ReplayTable, SegmentInput, SignalBlock, Signals};
use crate::{SpaceKey, WindowRef};
use jepa_catalog::{
    decode_record, Annotation, AnnotationInfo, Delivery, Event, SegmentView, Signal, SignalKey,
    Snapshot, StepRange, TrackKey,
};
use jepa_types::{Error, EventLog, Lsn, Result, TrajectoryId};
use std::collections::BTreeMap;
use std::ops::Range;

impl ReplayTable {
    /// Monta a tabela com o que o catálogo mostra neste retrato.
    ///
    /// `signals` é a chave das anotações que dão a prioridade. Sem ela, ou onde
    /// ninguém mediu, a janela fica com a prioridade média.
    pub fn from_catalog(
        snapshot: &Snapshot,
        log: &dyn EventLog,
        space: SpaceKey,
        policy: ReplayPolicy,
        signals: Option<&SignalKey>,
        anchors: &[AnchorRange],
    ) -> Result<Self> {
        snapshot.epoch_or(space.epoch)?;
        let mut segments = Vec::new();
        let mut tracks: Vec<TrackKey> = Vec::new();
        for v in snapshot.segments(space.epoch, space.role) {
            if tracks.last() != Some(&v.track) {
                tracks.push(v.track);
            }
            push_segment(snapshot, space, &policy, &v, &mut segments);
        }
        let Some(key) = signals else {
            return Self::build(space, snapshot.lsn(), policy, &segments, None, anchors);
        };

        let wanted: Vec<&AnnotationInfo> = tracks
            .iter()
            .flat_map(|t| snapshot.annotations(*t))
            .filter(|a| a.key == *key)
            .collect();
        let mut measured: BTreeMap<TrajectoryId, Measured> = BTreeMap::new();
        for a in &wanted {
            let all = measured.entry(a.track.trajectory).or_default();
            all.cover(a.first..a.end);
        }
        read_annotations(log, wanted, |a| {
            let all = measured.get_mut(&a.track.trajectory);
            all.expect("posta logo acima").put(a.first_step, &a.signals);
        })?;
        let blocks: Vec<SignalBlock<'_>> =
            measured.iter().flat_map(|(t, m)| m.blocks(*t)).collect();
        let signals = Signals {
            key,
            blocks: &blocks,
        };
        Self::build(
            space,
            snapshot.lsn(),
            policy,
            &segments,
            Some(signals),
            anchors,
        )
    }

    /// Os passos desta tabela que o retrato já não deixa sortear: foram apagados, ou
    /// foram para a quarentena, depois que ela foi montada (JEPA-0006-R9). Sem
    /// nenhum, a tabela continua valendo; com algum, vale
    /// [`without`](Self::without) deles.
    ///
    /// O que ficou bom depois da tabela não entra nela: isso é outra tabela.
    pub fn revoked(&self, now: &Snapshot) -> Vec<(TrajectoryId, Range<u32>)> {
        let mut good = now
            .segments(self.space().epoch, self.space().role)
            .filter(|v| self.policy().admits(v.segment.health))
            .map(|v| (v.track.trajectory, v.segment.first..v.segment.end))
            .peekable();
        let mut out: Vec<(TrajectoryId, Range<u32>)> = Vec::new();
        for (t, steps) in self.steps() {
            let mut at = steps.start;
            while at < steps.end {
                while good.next_if(|(g, r)| (*g, r.end) <= (t, at)).is_some() {}
                let (from, to) = match good.peek() {
                    Some((g, r)) if *g == t => (r.start, r.end),
                    _ => (steps.end, steps.end),
                };
                if from > at {
                    out.push((t, at..from.min(steps.end)));
                }
                at = to;
            }
        }
        out
    }

    /// Todas as janelas do lote ainda servem?
    pub fn is_current(&self, now: &Snapshot, batch: &Batch) -> bool {
        let SpaceKey { epoch, role } = self.space();
        batch.draws.iter().all(|d| {
            let (trajectory, first) = (d.window.trajectory, d.window.first_step);
            let (mut at, end) = (first, first + batch.window_len);
            let track = TrackKey {
                epoch,
                role,
                trajectory,
            };
            for v in now.segments_in(track, first..end) {
                if v.segment.first > at || !self.policy().admits(v.segment.health) {
                    return false;
                }
                at = v.segment.end;
            }
            at >= end
        })
    }

    /// O registro destes lotes para o catálogo, que é por onde depois se acha quem
    /// treinou com um trecho posto em quarentena.
    ///
    /// Os lotes têm de ser desta tabela e de números seguidos.
    pub fn delivery(&self, run: [u8; 16], batches: &[Batch]) -> Result<Delivery> {
        let first = batches
            .first()
            .ok_or_else(|| Error::Invalid("entrega sem lote".into()))?
            .index;
        let in_order = |(i, b): (usize, &Batch)| {
            b.table == self.id() && Some(b.index) == first.checked_add(i as u64)
        };
        if !batches.iter().enumerate().all(in_order) {
            return Err(Error::Invalid(
                "a entrega pede lotes desta tabela, de números seguidos".into(),
            ));
        }
        let mut windows: Vec<WindowRef> = batches
            .iter()
            .flat_map(|b| b.draws.iter().map(|d| d.window))
            .collect();
        windows.sort_unstable();
        let mut ranges: Vec<StepRange> = Vec::new();
        for w in windows {
            let end = w.first_step + self.policy().window_len;
            match ranges.last_mut() {
                Some(r) if r.track.trajectory == w.trajectory && w.first_step <= r.end => {
                    r.end = end;
                }
                _ => ranges.push(StepRange {
                    track: TrackKey {
                        epoch: self.space().epoch,
                        role: self.space().role,
                        trajectory: w.trajectory,
                    },
                    first: w.first_step,
                    end,
                }),
            }
        }
        Ok(Delivery {
            run,
            first_batch: first,
            batches: u32::try_from(batches.len())
                .map_err(|_| Error::Invalid("lotes demais em uma entrega".into()))?,
            catalog: self.snapshot(),
            ranges,
        })
    }
}

/// O que se mediu em cada passo de `steps`, com a chave `key`. NaN onde ninguém
/// mediu. É assim que se põe o custo do crítico, ou a surpresa, ao lado de um
/// trecho achado na busca.
pub fn signals_in(
    snapshot: &Snapshot,
    log: &dyn EventLog,
    track: TrackKey,
    key: &SignalKey,
    steps: Range<u32>,
) -> Result<Vec<Signal>> {
    match snapshot.track(&track) {
        Some(t) if t.first <= steps.start && steps.end <= t.end => {}
        t => {
            return Err(Error::NotFound(format!(
                "passos {steps:?} de {track}, que tem {t:?}"
            )))
        }
    }
    let mut out = vec![Signal::NONE; steps.len()];
    let wanted = snapshot
        .annotations(track)
        .filter(|a| a.key == *key && a.first < steps.end && steps.start < a.end)
        .collect();
    read_annotations(log, wanted, |a| {
        for (step, s) in (a.first_step..).zip(&a.signals) {
            if steps.contains(&step) {
                out[(step - steps.start) as usize] = *s;
            }
        }
    })?;
    Ok(out)
}

/// Lê as anotações da mais antiga para a mais nova, que é a que vale onde duas se
/// cruzam. Cada registro do log é lido uma vez, tenha quantas tiver.
fn read_annotations(
    log: &dyn EventLog,
    mut wanted: Vec<&AnnotationInfo>,
    mut f: impl FnMut(&Annotation),
) -> Result<()> {
    wanted.sort_unstable_by_key(|a| a.at);
    for of_record in wanted.chunk_by(|a, b| a.at.lsn == b.at.lsn) {
        let (kind, payload) = log.read_one(of_record[0].at.lsn)?;
        let events = decode_record(kind, &payload)?;
        for info in of_record {
            match events.get(info.at.index as usize) {
                Some(Event::Annotated(a)) if a.track == info.track && a.key == info.key => f(a),
                _ => {
                    return Err(Error::Corrupt(format!(
                        "o evento {} do log não é a anotação que o catálogo diz",
                        info.at
                    )))
                }
            }
        }
    }
    Ok(())
}

/// Um segmento do catálogo vira um pedaço por bloco, porque é o bloco que sabe em
/// que commit os passos entraram.
fn push_segment(
    s: &Snapshot,
    space: SpaceKey,
    policy: &ReplayPolicy,
    v: &SegmentView<'_>,
    out: &mut Vec<SegmentInput>,
) {
    let steps = v.segment.first..v.segment.end;
    let mut piece = |steps: Range<u32>, born_lsn: Lsn, missing_steps: Vec<u32>| {
        out.push(SegmentInput {
            space,
            trajectory: v.track.trajectory,
            source: v.source(),
            first_step: steps.start,
            step_count: steps.end - steps.start,
            born_lsn,
            eligible: policy.admits(v.segment.health),
            imagined: v.trajectory.is_imagined(),
            has_media: v.trajectory.spec.media.is_some(),
            missing_steps,
        });
    };
    if !policy.admits(v.segment.health) {
        return piece(steps, v.segment.first_lsn, Vec::new());
    }
    let gaps = s.gaps_in(v.track, steps.clone());
    let mut missing = gaps.into_iter().flatten().peekable();
    for b in s.blocks_in(v.track, steps.clone()) {
        let of_block = b.block.steps();
        let part = of_block.start.max(steps.start)..of_block.end.min(steps.end);
        let mut absent = Vec::new();
        while let Some(m) = missing.next_if(|m| *m < part.end) {
            absent.push(m);
        }
        piece(part, b.first_lsn, absent);
    }
}

/// As medidas de uma trajetória, passo a passo.
#[derive(Default)]
struct Measured {
    steps: Range<u32>,
    surprise: Vec<f32>,
    uncertainty: Vec<f32>,
    gain: Vec<f32>,
}

impl Measured {
    /// Diz que haverá medida nestes passos. Antes de qualquer [`Self::put`].
    fn cover(&mut self, steps: Range<u32>) {
        self.steps = if self.steps.is_empty() {
            steps
        } else {
            self.steps.start.min(steps.start)..self.steps.end.max(steps.end)
        };
    }

    fn put(&mut self, first: u32, signals: &[Signal]) {
        for v in [&mut self.surprise, &mut self.uncertainty, &mut self.gain] {
            v.resize(self.steps.len(), f32::NAN);
        }
        for (i, s) in ((first - self.steps.start) as usize..).zip(signals) {
            self.surprise[i] = s.surprise;
            self.uncertainty[i] = s.uncertainty;
            self.gain[i] = s.gain;
        }
    }

    /// Passos seguidos com as mesmas medidas presentes. Sem surpresa não há bloco.
    fn blocks(&self, trajectory: TrajectoryId) -> impl Iterator<Item = SignalBlock<'_>> {
        let has = |i: usize| {
            let known = |v: &[f32]| !v[i].is_nan();
            (
                known(&self.surprise),
                known(&self.uncertainty),
                known(&self.gain),
            )
        };
        let mut from = 0;
        std::iter::from_fn(move || {
            while from < self.surprise.len() {
                let kind = has(from);
                let to = (from..self.surprise.len())
                    .find(|&i| has(i) != kind)
                    .unwrap_or(self.surprise.len());
                let steps = from..to;
                from = to;
                if kind.0 {
                    return Some(SignalBlock {
                        trajectory,
                        first_step: self.steps.start + steps.start as u32,
                        surprise: &self.surprise[steps.clone()],
                        uncertainty: kind.1.then(|| &self.uncertainty[steps.clone()]),
                        gain: kind.2.then(|| &self.gain[steps]),
                    });
                }
            }
            None
        })
    }
}
