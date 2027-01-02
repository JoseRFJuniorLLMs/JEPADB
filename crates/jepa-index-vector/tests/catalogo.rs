//! O índice ligado ao catálogo de verdade, contra um caderno passo a passo que o
//! teste mantém por conta própria.

#[path = "../../jepa-catalog/tests/comum/mod.rs"]
mod mundo;

use jepa_catalog::{Actor, CommittedBlock, Event, Health, Snapshot, TrackKey};
use jepa_index_vector::*;
use jepa_testkit::Rng;
use jepa_types::{
    BlockReader, BlockRef, EpochId, Error, Lsn, Result, Role, StepData, TrajectoryId, Want,
};
use mundo::{decision, track, watchdog, World};
use std::collections::BTreeSet;
use std::ops::Range;

const DIM: usize = 4;

/// O vetor de um passo, sempre o mesmo para a mesma época, trajetória e passo.
fn vector(epoch: EpochId, t: TrajectoryId, step: u32) -> [f32; DIM] {
    let mut g = Rng::new(u64::from(epoch.0) << 50 | t.0 << 32 | u64::from(step));
    // Valores redondos, que `f16` guarda sem perda.
    std::array::from_fn(|_| (g.below(33) as f32 - 16.0) / 8.0 + 0.0625)
}

/// Os blocos do mundo, com alguns que não se consegue ler. Buraco é o passo que
/// `gap` diz.
#[derive(Debug, Default)]
struct Disk {
    broken: BTreeSet<u64>,
}

fn gap(t: TrajectoryId, step: u32) -> bool {
    Rng::new(t.0 * 1_000_003 + u64::from(step)).below(9) == 0
}

impl BlockReader for Disk {
    fn read_steps(&self, b: &BlockRef, steps: Range<u32>, want: Want) -> Result<Vec<StepData>> {
        assert!(!steps.is_empty() && b.steps().start <= steps.start && steps.end <= b.steps().end);
        if self.broken.contains(&b.addr.offset) {
            return Err(Error::Corrupt(format!("bloco em {}", b.addr.offset)));
        }
        let bytes = |v: f32| half::f16::from_f32(v).to_le_bytes();
        Ok(steps
            .map(|step| StepData {
                step_index: step,
                absent: vec![gap(b.trajectory, step); 2],
                summary: vector(b.epoch, b.trajectory, step)
                    .into_iter()
                    .flat_map(bytes)
                    .collect(),
                action_in: want.action.then(|| vec![step as f32 - 1.0]),
                ..StepData::default()
            })
            .collect())
    }
}

/// O que o teste sabe de uma trilha.
#[derive(Clone)]
struct Notes {
    epoch: EpochId,
    id: TrajectoryId,
    healthy: Vec<bool>,
    /// Primeiro passo de cada bloco e onde ele está.
    blocks: Vec<(u32, u64)>,
}

fn commit(w: &mut World, t: &mut Notes, n: u16) {
    let first = t.healthy.len() as u32;
    let mut block = w.block(t.epoch, t.id, first, n);
    let gaps: Vec<(u32, u32)> = block
        .steps()
        .filter(|s| gap(t.id, *s))
        .map(|s| (s, 1))
        .collect();
    block.gap_steps = gaps.len() as u16;
    t.blocks.push((first, block.addr.offset));
    t.healthy.extend((0..n).map(|_| false));
    w.apply(Event::Commit {
        blocks: vec![CommittedBlock {
            block,
            writer_token: w.snap.trajectory(t.id).unwrap().writer_token,
            gaps,
            non_finite: 0,
        }],
    })
    .unwrap();
}

/// Troca dois blocos vizinhos por um.
fn compact(w: &mut World, t: &mut Notes, i: usize) {
    let (a, b) = (t.blocks[i].0, t.blocks[i + 1].0);
    let end = t.blocks.get(i + 2).map_or(t.healthy.len() as u32, |b| b.0);
    let mut block = w.block(t.epoch, t.id, a, (end - a) as u16);
    block.gap_steps = block.steps().filter(|s| gap(t.id, *s)).count() as u16;
    w.apply(Event::BlocksReplaced {
        track: track(t.epoch, t.id),
        remove: vec![a, b],
        add: vec![block],
    })
    .unwrap();
    t.blocks[i].1 = block.addr.offset;
    t.blocks.remove(i + 1);
}

const Q: [f32; DIM] = [1.0, -0.5, 0.25, 0.75];

/// Os mais próximos pela conta direta, só do que o caderno diz que pode aparecer.
fn by_hand(notes: &[Notes], epoch: EpochId, stride: u32, k: usize) -> Vec<(f64, u64, u32)> {
    let mut all = Vec::new();
    for t in notes.iter().filter(|t| t.epoch == epoch) {
        for (step, healthy) in (0u32..).zip(&t.healthy) {
            if *healthy && step.is_multiple_of(stride) && !gap(t.id, step) {
                let v = vector(epoch, t.id, step);
                let dot = |a: &[f32], b: &[f32]| -> f64 {
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| f64::from(*x) * f64::from(*y))
                        .sum()
                };
                let cos = dot(&Q, &v) / (dot(&Q, &Q) * dot(&v, &v)).sqrt();
                all.push((1.0 - cos, t.id.0, step));
            }
        }
    }
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    all.truncate(k);
    all
}

fn search(ix: &VectorIndex, s: &Snapshot, epoch: EpochId, k: usize) -> Result<SearchResult> {
    let allowed = Allowed::healthy(s, epoch, Role::Shared, |_| true);
    ix.search(&Query {
        epoch,
        role: Role::Shared,
        vector: &Q,
        k,
        min_gap: 0,
        snapshot: s.lsn(),
        allow_stale: false,
        scope: Scope::Only(&|s| allowed.contains(s)),
    })
}

fn same(got: &SearchResult, want: &[(f64, u64, u32)], what: &str) {
    assert_eq!(got.hits.len(), want.len(), "{what}");
    for (h, w) in got.hits.iter().zip(want) {
        assert!((h.distance - w.0).abs() < 1e-12, "{what}: {h:?} e {w:?}");
    }
    // Entre empatados no arredondamento a ordem pode variar; o conjunto, não.
    let set = |it: &mut dyn Iterator<Item = (u64, u32)>| it.collect::<BTreeSet<_>>();
    let last = want.last().map_or(0.0, |w| w.0);
    let inside = |d: f64| d < last - 1e-9;
    assert_eq!(
        set(&mut got
            .hits
            .iter()
            .filter(|h| inside(h.distance))
            .map(|h| (h.at.trajectory.0, h.at.step))),
        set(&mut want.iter().filter(|w| inside(w.0)).map(|w| (w.1, w.2))),
        "{what}"
    );
}

#[test]
fn jepa_0012_r6_r7_r8_r10_o_indice_segue_o_catalogo() {
    let (mut old_answers, mut too_old, mut partial) = (0, 0, 0);
    for seed in 0..200 {
        let mut g = Rng::new(seed);
        let mut w = World::default();
        let mut disk = Disk::default();
        let epochs = [w.active_epoch(1, DIM as u32), w.active_epoch(2, DIM as u32)];
        let source = w.source("camera");
        let stride = g.between(1, 5) as u32;
        let options = IndexOptions {
            step_stride: stride,
            threads: g.between(1, 3) as usize,
        };
        let mut ix = VectorIndex::new(options).unwrap();
        let mut notes: Vec<Notes> = Vec::new();
        let mut past: Vec<(Snapshot, Vec<Notes>)> = Vec::new();
        for turn in 0..g.between(10, 70) {
            let i = g.index(notes.len());
            match g.below(12) {
                0 | 1 if notes.len() < 6 => notes.push(Notes {
                    epoch: epochs[0],
                    id: w.trajectory(source, &format!("t{turn}")),
                    healthy: Vec::new(),
                    blocks: Vec::new(),
                }),
                _ if notes.is_empty() => {}
                0..=4 => commit(&mut w, &mut notes[i], g.between(1, 9) as u16),
                5 | 6 if !notes[i].healthy.is_empty() => {
                    let t = &mut notes[i];
                    let n = t.healthy.len() as u64;
                    let first = g.below(n);
                    let steps = first as u32..g.between(first + 1, n) as u32;
                    let to = [Health::Healthy, Health::Quarantined][g.index(2)];
                    let who = Actor::Person("ana".into());
                    let place = track(t.epoch, t.id);
                    if w.apply(decision(to, who, place, steps.clone())).is_ok() {
                        for s in steps {
                            t.healthy[s as usize] = to == Health::Healthy;
                        }
                    }
                }
                7 if notes[i].blocks.len() > 1 => {
                    let at = g.index(notes[i].blocks.len() - 1);
                    compact(&mut w, &mut notes[i], at);
                }
                // Recodifica na época nova e aposenta a trilha antiga.
                8 if notes[i].epoch == epochs[0] && !notes[i].healthy.is_empty() => {
                    let old = track(epochs[0], notes[i].id);
                    let n = notes[i].healthy.len() as u16;
                    notes[i].epoch = epochs[1];
                    notes[i].healthy.clear();
                    notes[i].blocks.clear();
                    commit(&mut w, &mut notes[i], n);
                    w.apply(Event::TrackRetired {
                        track: old,
                        covered_by: (epochs[1], Role::Shared),
                    })
                    .unwrap();
                }
                9 if g.below(3) == 0 => {
                    let t = notes.remove(i);
                    w.apply(Event::TrajectoryErased {
                        trajectory: t.id,
                        actor: Actor::Person("Ana".into()),
                        at_us: 0,
                    })
                    .unwrap();
                    // Apagado some até de quem lê o passado.
                    for (_, n) in &mut past {
                        n.retain(|x| x.id != t.id);
                    }
                }
                10 if !notes[i].blocks.is_empty() => {
                    let b = notes[i].blocks[g.index(notes[i].blocks.len())].1;
                    if !disk.broken.remove(&b) {
                        disk.broken.insert(b);
                    }
                }
                _ => {
                    ix.catch_up(&w.snap, &w.log, &disk).unwrap();
                    past.push((w.snap.clone(), notes.clone()));
                }
            }
        }

        ix.catch_up(&w.snap, &w.log, &disk).unwrap();
        let mut fresh = VectorIndex::new(options).unwrap();
        fresh.catch_up(&w.snap, &w.log, &disk).unwrap();
        past.push((w.snap.clone(), notes.clone()));
        for (i, (snap, notes)) in past.iter().enumerate() {
            let now = i + 1 == past.len();
            for epoch in epochs {
                let k = g.between(1, 40) as usize;
                let what = format!("semente {seed}, versão {}, {epoch}", snap.lsn());
                if now && ix.unread().is_empty() && fresh.unread().is_empty() {
                    // Em dia aos poucos ou de uma vez, dá no mesmo.
                    let (a, b) = (search(&ix, snap, epoch, k), search(&fresh, snap, epoch, k));
                    let hits = |r: Result<SearchResult>| -> Vec<(StepRef, f64)> {
                        r.unwrap().hits.iter().map(|h| (h.at, h.distance)).collect()
                    };
                    assert_eq!(hits(a), hits(b), "{what}");
                }
                match search(&ix, snap, epoch, k) {
                    Ok(r) if r.complete => {
                        same(&r, &by_hand(notes, epoch, stride, k), &what);
                        old_answers += usize::from(!now);
                    }
                    Ok(_) => {
                        assert!(!ix.unread().is_empty(), "{what}");
                        partial += 1;
                    }
                    Err(e) => {
                        assert!(!now && e.code() == "JEPA_E_NOT_FOUND", "{what}: {e}");
                        too_old += 1;
                    }
                }
            }
        }

        // Consertado o disco, a próxima vez completa o que faltava.
        disk.broken.clear();
        ix.catch_up(&w.snap, &w.log, &disk).unwrap();
        assert!(ix.unread().is_empty());
        for epoch in epochs {
            let r = search(&ix, &w.snap, epoch, 1000).unwrap();
            assert!(r.complete);
            same(
                &r,
                &by_hand(&notes, epoch, stride, 1000),
                &format!("semente {seed}"),
            );
        }
    }
    assert!(
        old_answers > 500 && too_old > 10 && partial > 50,
        "{old_answers} respostas do passado, {too_old} recusas, {partial} incompletas"
    );
}

/// Uma trajetória de 60 passos em blocos de 20, saudável menos do 30 ao 34.
fn one() -> (World, EpochId, TrajectoryId) {
    let mut w = World::default();
    let epoch = w.active_epoch(1, DIM as u32);
    let source = w.source("camera");
    let id = w.trajectory(source, "a");
    let mut t = Notes {
        epoch,
        id,
        healthy: Vec::new(),
        blocks: Vec::new(),
    };
    for _ in 0..3 {
        commit(&mut w, &mut t, 20);
    }
    for steps in [0..30, 35..60] {
        w.apply(decision(
            Health::Healthy,
            watchdog(),
            track(epoch, id),
            steps,
        ))
        .unwrap();
    }
    (w, epoch, id)
}

#[test]
fn jepa_0012_r9_o_trecho_para_onde_o_leitor_nao_pode_ver() {
    let (w, epoch, id) = one();
    let first_gap = |from: u32| (from..60).find(|s| gap(id, *s)).unwrap_or(60);
    let healthy = Allowed::healthy(&w.snap, epoch, Role::Shared, |_| true);
    let all = Allowed::diagnostic(&w.snap, epoch, Role::Shared, |_| true);
    let at = |step| StepRef {
        trajectory: id,
        step,
        slot: 0,
    };
    for from in (0..60).filter(|s| !gap(id, *s)) {
        for horizon in [0, 1, 7, 25, u32::MAX] {
            let wanted = from.saturating_add(horizon).saturating_add(1);
            for (who, edge) in [(&healthy, if from < 30 { 30 } else { 60 }), (&all, 60)] {
                let r = who.follow(&w.snap, &Disk::default(), at(from), horizon, Want::ALL);
                if who == &healthy && (30..35).contains(&from) {
                    assert_eq!(r.unwrap_err().code(), "JEPA_E_NOT_FOUND");
                    continue;
                }
                let c = r.unwrap();
                let end = wanted.min(edge).min(first_gap(from));
                assert!(c.steps.iter().map(|s| s.step_index).eq(from..end));
                let why = if end == wanted {
                    Stop::Horizon
                } else if end == first_gap(from) && end < edge {
                    Stop::Gap
                } else {
                    Stop::End
                };
                assert_eq!(c.stop, why, "do passo {from}, {horizon}");
            }
        }
    }
}

#[test]
fn jepa_0012_r5_a_lista_de_permitidos_filtra_e_vale_para_um_retrato() {
    let (mut w, epoch, id) = one();
    let other_source = w.source("robô");
    let b = w.trajectory(other_source, "b");
    w.commit(epoch, b, 0, 10).unwrap();
    w.apply(decision(
        Health::Healthy,
        watchdog(),
        track(epoch, b),
        0..10,
    ))
    .unwrap();
    let at = |trajectory, step| StepRef {
        trajectory,
        step,
        slot: 0,
    };
    let only = Allowed::healthy(&w.snap, epoch, Role::Shared, |v| v.source() == other_source);
    assert!(only.contains(at(b, 9)) && !only.contains(at(b, 10)) && !only.contains(at(id, 0)));
    let healthy = Allowed::healthy(&w.snap, epoch, Role::Shared, |_| true);
    let inside = |a: &Allowed| (0..70).filter(|s| a.contains(at(id, *s))).count();
    assert_eq!(inside(&healthy), 55);
    let all = Allowed::diagnostic(&w.snap, epoch, Role::Shared, |_| true);
    assert_eq!(inside(&all), 60);
    assert!(!Allowed::diagnostic(&w.snap, epoch, Role::Target, |_| true).contains(at(id, 0)));

    w.commit(epoch, b, 10, 10).unwrap();
    let r = healthy.follow(&w.snap, &Disk::default(), at(id, 0), 1, Want::ALL);
    assert_eq!(r.unwrap_err().code(), "JEPA_E_INVALID");
}

#[test]
fn jepa_0012_r7_trilha_gravada_de_novo_nao_duplica() {
    let mut w = World::default();
    let epochs = [w.active_epoch(1, DIM as u32), w.active_epoch(2, DIM as u32)];
    let source = w.source("camera");
    let id = w.trajectory(source, "a");
    let options = IndexOptions {
        step_stride: 1,
        threads: 1,
    };
    let mut ix = VectorIndex::new(options).unwrap();
    let disk = Disk::default();
    ix.catch_up(&w.snap, &w.log, &disk).unwrap();
    let before = w.snap.clone();

    // Entra, sai para a época nova e entra de novo, tudo entre duas leituras.
    w.commit(epochs[0], id, 0, 10).unwrap();
    let between = w.snap.clone();
    w.commit(epochs[1], id, 0, 10).unwrap();
    w.apply(Event::TrackRetired {
        track: TrackKey {
            epoch: epochs[0],
            role: Role::Shared,
            trajectory: id,
        },
        covered_by: (epochs[1], Role::Shared),
    })
    .unwrap();
    let again = w.commit(epochs[0], id, 0, 10).unwrap();
    ix.catch_up(&w.snap, &w.log, &disk).unwrap();
    let present = (0..10).filter(|s| !gap(id, *s)).count();
    assert_eq!(ix.len(), 2 * present);

    let all = |s: &Snapshot| {
        ix.search(&Query {
            epoch: epochs[0],
            role: Role::Shared,
            vector: &Q,
            k: 50,
            min_gap: 0,
            snapshot: s.lsn(),
            allow_stale: false,
            scope: Scope::Diagnostic,
        })
    };
    let now = all(&w.snap).unwrap();
    assert!(now.complete && now.hits.len() == present);
    assert!(now.hits.iter().all(|h| h.born == again.lsn));
    // O meio do caminho não foi visto: é erro, e não resposta com falta.
    for old in [&before, &between] {
        assert_eq!(all(old).unwrap_err().code(), "JEPA_E_NOT_FOUND");
    }
    assert!(ix.at() > Lsn::ZERO);
}

#[test]
fn jepa_0012_r6_r11_cada_versao_ve_o_que_existia_nela() {
    let mut w = World::default();
    let epochs = [w.active_epoch(1, DIM as u32), w.active_epoch(2, DIM as u32)];
    let source = w.source("camera");
    let id = w.trajectory(source, "a");
    let other = w.trajectory(source, "b");
    let disk = Disk::default();
    let options = IndexOptions {
        step_stride: 1,
        threads: 1,
    };
    let see = |ix: &VectorIndex, s: &Snapshot, epoch: EpochId| -> Result<Vec<(u64, Lsn)>> {
        let r = ix.search(&Query {
            epoch,
            role: Role::Shared,
            vector: &Q,
            k: 100,
            min_gap: 0,
            snapshot: s.lsn(),
            allow_stale: false,
            scope: Scope::Diagnostic,
        })?;
        assert!(r.complete);
        let mut seen: Vec<_> = r.hits.iter().map(|h| (h.at.trajectory.0, h.born)).collect();
        seen.sort_unstable();
        seen.dedup();
        Ok(seen)
    };

    let first = w.commit(epochs[0], id, 0, 8).unwrap().lsn;
    let second = w.commit(epochs[0], id, 8, 8).unwrap().lsn;
    let old = w.snap.clone();
    // A compactação junta os dois, e eles continuam velhos.
    let joined = w.block(epochs[0], id, 0, 16);
    w.apply(Event::BlocksReplaced {
        track: track(epochs[0], id),
        remove: vec![0, 8],
        add: vec![joined],
    })
    .unwrap();
    let start = w.snap.clone();
    w.commit(epochs[1], id, 0, 16).unwrap();
    let covered = w.snap.clone();
    w.apply(Event::TrackRetired {
        track: track(epochs[0], id),
        covered_by: (epochs[1], Role::Shared),
    })
    .unwrap();
    let retired = w.snap.clone();
    let late = w.commit(epochs[0], other, 0, 8).unwrap().lsn;

    // O log já está adiante do retrato: o índice só vê até o retrato.
    let mut ix = VectorIndex::new(options).unwrap();
    ix.catch_up(&start, &w.log, &disk).unwrap();
    assert_eq!(ix.at(), start.lsn());
    assert_eq!(see(&ix, &start, epochs[0]).unwrap(), [(id.0, first)]);
    assert!(first < second);
    assert_eq!(
        see(&ix, &old, epochs[0]).unwrap_err().code(),
        "JEPA_E_NOT_FOUND"
    );
    let n = ix.len();
    ix.catch_up(&covered, &w.log, &disk).unwrap();
    assert_eq!(ix.len(), 2 * n, "só o que estava no retrato");
    let done = ix.catch_up(&w.snap, &w.log, &disk).unwrap();
    assert_eq!(done.removed, n as u64);
    assert_eq!(
        ix.catch_up(&start, &w.log, &disk).unwrap(),
        CatchUp::default()
    );

    assert_eq!(see(&ix, &covered, epochs[0]).unwrap(), [(id.0, first)]);
    assert_eq!(see(&ix, &retired, epochs[0]).unwrap(), []);
    assert_eq!(see(&ix, &w.snap, epochs[0]).unwrap(), [(other.0, late)]);
    assert_eq!(see(&ix, &start, epochs[1]).unwrap(), []);

    // Depois de soltar a memória, o passado dá erro em vez de faltar.
    assert_eq!(ix.prune(retired.lsn()), n as u64);
    assert_eq!(see(&ix, &retired, epochs[0]).unwrap(), []);
    assert_eq!(
        see(&ix, &covered, epochs[0]).unwrap_err().code(),
        "JEPA_E_NOT_FOUND"
    );
}
