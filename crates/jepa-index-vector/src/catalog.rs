//! O índice ligado ao catálogo: pôr em dia, dizer quem pode aparecer e achar o
//! trecho que veio depois.

use crate::{follow, Continuation, StepRef, Stop, VectorIndex};
use jepa_catalog::{decode_record, Event, SegmentView, Snapshot, TrackKey, RECORD_KIND};
use jepa_types::{
    BlockReader, BlockRef, EpochId, Error, EventLog, Lsn, Result, Role, StepData, TrajectoryId,
    Want,
};
use std::ops::Range;

/// Blocos lidos de uma vez antes de pôr no índice. Só os resumos ficam na memória.
const READ_AHEAD: usize = 4096;

/// Passos que o índice devia ter e não conseguiu ler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unread {
    pub track: TrackKey,
    pub steps: Range<u32>,
    /// Versão do catálogo em que entraram.
    pub born: Lsn,
    pub error: Error,
}

/// O que mudou no índice.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CatchUp {
    /// Trechos de bloco lidos.
    pub blocks: u64,
    /// Vetores que entraram.
    pub added: u64,
    /// Vetores que saíram, por apagar ou por aposentar a época.
    pub removed: u64,
}

impl VectorIndex {
    /// Põe o índice em dia com o retrato. Chame antes de buscar; sem nada novo, não
    /// custa nada.
    ///
    /// Com o índice vazio, lê os resumos de todo o acervo. Depois disso, só o que o
    /// log traz de novo. Erro deixa o índice como estava. Bloco que não se consegue
    /// ler não para o resto: fica em [`Self::unread`], é tentado de novo na próxima
    /// vez, e até lá a busca diz que não está completa.
    pub fn catch_up(
        &mut self,
        snapshot: &Snapshot,
        log: &dyn EventLog,
        reader: &dyn BlockReader,
    ) -> Result<CatchUp> {
        let to = snapshot.lsn();
        if to < self.at || (to == self.at && self.unread.is_empty()) {
            return Ok(CatchUp::default());
        }
        for e in snapshot.epochs() {
            for role in e.possible_roles() {
                self.open_space(e.id, *role, &e.spec)?;
            }
        }
        let first_time = self.at == Lsn::ZERO;
        let news = if first_time {
            Vec::new()
        } else {
            changes(log, self.at, to)?
        };

        // Daqui em diante nada falha: ou o passo entra, ou vai para `unread`.
        let mut jobs: Vec<Job> = Vec::new();
        let mut done = CatchUp::default();
        for u in std::mem::take(&mut self.unread) {
            self.push_jobs(snapshot, u.track, u.steps, u.born, &mut jobs);
        }
        if first_time {
            let all = snapshot.blocks().map(|b| Job {
                born: b.first_lsn,
                steps: b.block.steps(),
                block: b.block,
            });
            jobs.extend(all);
            // O que saiu antes deste retrato não está mais nos blocos.
            self.oldest = to;
        }
        for (lsn, event) in news {
            match event {
                Event::Commit { blocks } => {
                    for b in blocks {
                        let (track, steps) = (TrackKey::of(&b.block), b.block.steps());
                        self.push_jobs(snapshot, track, steps, lsn, &mut jobs);
                    }
                }
                Event::TrackRetired { track, .. } => {
                    if let Some(c) = self.collections.get_mut(&(track.epoch, track.role)) {
                        done.removed += c.retire(lsn, track.trajectory, &(0..u32::MAX));
                    }
                }
                Event::TrajectoryErased { trajectory, .. } => {
                    done.removed += self.erase(trajectory)
                }
                _ => {}
            }
        }
        self.load(reader, jobs, &mut done);
        self.at = to;
        Ok(done)
    }

    /// Passos que o índice devia ter e não conseguiu ler.
    pub fn unread(&self) -> &[Unread] {
        &self.unread
    }

    /// Acha no retrato os blocos destes passos, que entraram em `born`. O bloco
    /// daquele commit pode já ter sido trocado pela compactação.
    fn push_jobs(
        &mut self,
        snapshot: &Snapshot,
        track: TrackKey,
        steps: Range<u32>,
        born: Lsn,
        jobs: &mut Vec<Job>,
    ) {
        let mut found = 0;
        for b in snapshot.blocks_in(track, steps.clone()) {
            // Bloco mais novo que o commit: a trilha saiu e foi gravada de novo.
            if b.first_lsn > born {
                continue;
            }
            let of_block = b.block.steps();
            let part = of_block.start.max(steps.start)..of_block.end.min(steps.end);
            found += part.len();
            jobs.push(Job {
                born,
                block: b.block,
                steps: part,
            });
        }
        if found != steps.len() {
            // Entrou e já saiu. Quem lê uma versão do meio do caminho não pode
            // receber uma resposta com essa falta.
            self.oldest = snapshot.lsn();
        }
    }

    /// Lê os resumos, em várias linhas de execução, e põe na ordem dos pedidos.
    fn load(&mut self, reader: &dyn BlockReader, jobs: Vec<Job>, done: &mut CatchUp) {
        let stride = self.options.step_stride;
        let wanted: Vec<Job> = jobs.into_iter().filter_map(|j| j.narrow(stride)).collect();
        for batch in wanted.chunks(READ_AHEAD) {
            let piece = batch.len().div_ceil(self.options.threads);
            let read = |j: &Job| reader.read_steps(&j.block, j.steps.clone(), Want::SUMMARY);
            let results: Vec<Result<Vec<StepData>>> = if batch.len() < 2 * self.options.threads {
                batch.iter().map(read).collect()
            } else {
                std::thread::scope(|s| {
                    let threads: Vec<_> = batch
                        .chunks(piece)
                        .map(|jobs| s.spawn(move || jobs.iter().map(read).collect::<Vec<_>>()))
                        .collect();
                    let join = |t: std::thread::ScopedJoinHandle<'_, _>| {
                        t.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
                    };
                    threads.into_iter().flat_map(join).collect()
                })
            };
            for (j, steps) in batch.iter().zip(results) {
                let track = TrackKey::of(&j.block);
                let space = (track.epoch, track.role);
                let added = steps.and_then(|steps| {
                    let c = self.collections.get_mut(&space);
                    c.expect("aberta em `catch_up`")
                        .insert(j.born, &j.block, &steps, stride)
                });
                match added {
                    Ok(n) => {
                        done.blocks += 1;
                        done.added += n;
                    }
                    Err(error) => self.unread.push(Unread {
                        track,
                        steps: j.steps.clone(),
                        born: j.born,
                        error,
                    }),
                }
            }
        }
    }
}

/// Passos de um bloco, a ler.
struct Job {
    born: Lsn,
    block: BlockRef,
    steps: Range<u32>,
}

impl Job {
    /// Só do primeiro ao último passo que se indexa. `None`: nenhum.
    fn narrow(self, stride: u32) -> Option<Self> {
        let first = self.steps.start.checked_next_multiple_of(stride)?;
        let last = (self.steps.end - 1) / stride * stride;
        (first <= last).then_some(Self {
            steps: first..last + 1,
            ..self
        })
    }
}

/// O que interessa ao índice nos eventos depois de `seen`, até `to`.
fn changes(log: &dyn EventLog, seen: Lsn, to: Lsn) -> Result<Vec<(Lsn, Event)>> {
    let mut out = Vec::new();
    log.read_from(Lsn(seen.0 + 1), &mut |r| {
        if r.lsn <= to && r.kind == RECORD_KIND {
            for e in decode_record(r.kind, r.payload)? {
                if matches!(
                    e,
                    Event::Commit { .. }
                        | Event::TrackRetired { .. }
                        | Event::TrajectoryErased { .. }
                ) {
                    out.push((r.lsn, e));
                }
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// Os passos que podem aparecer em uma busca, tirados de um retrato. Monte uma vez
/// por retrato e use em quantas buscas quiser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Allowed {
    epoch: EpochId,
    role: Role,
    at: Lsn,
    /// Em ordem, e sem dois que se encostem.
    ranges: Vec<(TrajectoryId, Range<u32>)>,
}

impl Allowed {
    /// Trechos com saúde boa que aconteceram de verdade, e que `keep` aceita: é onde
    /// se filtra por fonte ou assunto. Para não filtrar mais nada, `|_| true`.
    pub fn healthy(
        snapshot: &Snapshot,
        epoch: EpochId,
        role: Role,
        mut keep: impl FnMut(&SegmentView<'_>) -> bool,
    ) -> Self {
        Self::new(snapshot, epoch, role, |v| v.is_eligible() && keep(v))
    }

    /// Tudo, inclusive quarentena e o que ninguém avaliou. Só para diagnóstico.
    pub fn diagnostic(snapshot: &Snapshot, epoch: EpochId, role: Role) -> Self {
        Self::new(snapshot, epoch, role, |_| true)
    }

    fn new(
        snapshot: &Snapshot,
        epoch: EpochId,
        role: Role,
        mut keep: impl FnMut(&SegmentView<'_>) -> bool,
    ) -> Self {
        let mut ranges: Vec<(TrajectoryId, Range<u32>)> = Vec::new();
        for v in snapshot.segments(epoch, role).filter(|v| keep(v)) {
            let (t, steps) = (v.track.trajectory, v.segment.first..v.segment.end);
            match ranges.last_mut() {
                Some((last, r)) if *last == t && r.end == steps.start => r.end = steps.end,
                _ => ranges.push((t, steps)),
            }
        }
        Self {
            epoch,
            role,
            at: snapshot.lsn(),
            ranges,
        }
    }

    /// Serve de [`Scope::Only`](crate::Scope::Only): `&|s| permitidos.contains(s)`.
    pub fn contains(&self, s: StepRef) -> bool {
        self.range_of(s).is_some()
    }

    fn range_of(&self, s: StepRef) -> Option<&Range<u32>> {
        let after = self
            .ranges
            .partition_point(|(t, r)| (*t, r.start) <= (s.trajectory, s.step));
        let (t, r) = self.ranges.get(after.checked_sub(1)?)?;
        (*t == s.trajectory && r.contains(&s.step)).then_some(r)
    }

    /// O estado `from` e até `horizon` passos depois, lidos dos blocos do retrato.
    /// Para no primeiro passo que não está entre os permitidos.
    pub fn follow(
        &self,
        snapshot: &Snapshot,
        reader: &dyn BlockReader,
        from: StepRef,
        horizon: u32,
        want: Want,
    ) -> Result<Continuation> {
        if snapshot.lsn() != self.at {
            return Err(Error::Invalid(format!(
                "a lista de passos é da versão {}, e o retrato é o {}",
                self.at,
                snapshot.lsn()
            )));
        }
        let Some(allowed) = self.range_of(from) else {
            return Err(Error::NotFound(format!(
                "o passo {} da trajetória {} não está entre os permitidos",
                from.step, from.trajectory
            )));
        };
        let track = TrackKey {
            epoch: self.epoch,
            role: self.role,
            trajectory: from.trajectory,
        };
        let possible = horizon.min(allowed.end - 1 - from.step);
        let blocks: Vec<BlockRef> = snapshot
            .blocks_in(track, from.step..from.step + possible + 1)
            .map(|b| b.block)
            .collect();
        let mut c = follow(reader, &blocks, from, possible, want)?;
        if c.stop == Stop::Horizon && possible < horizon {
            c.stop = Stop::End;
        }
        Ok(c)
    }
}
