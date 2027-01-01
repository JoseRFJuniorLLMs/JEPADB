//! A tabela montada do catálogo de verdade, contra um caderno passo a passo que
//! o teste mantém por conta própria.

#[path = "../../jepa-catalog/tests/comum/mod.rs"]
mod mundo;

use jepa_catalog::{
    Actor, Annotation, CommittedBlock, Event, Health, Media, Origin, Signal, Snapshot, StepRange,
    TrackKey, TrajectorySpec,
};
use jepa_replay::*;
use jepa_testkit::Rng;
use jepa_types::{BundleId, BundleSpec, EpochId, Lsn, Role, TrajectoryId};
use mundo::{decision, track, watchdog, World};

/// O que o teste sabe de um passo.
#[derive(Clone)]
struct Step {
    born: Lsn,
    gap: bool,
    healthy: bool,
    signal: Signal,
}

struct Notebook {
    id: TrajectoryId,
    source: SourceId,
    imagined: bool,
    media: bool,
    steps: Vec<Step>,
    /// Primeiro passo de cada bloco.
    blocks: Vec<u32>,
}

fn space(epoch: EpochId) -> SpaceKey {
    SpaceKey {
        epoch,
        role: Role::Shared,
    }
}

fn key(bundle: BundleId, horizon: u16) -> SignalKey {
    SignalKey {
        bundle,
        horizon,
        mask_policy: "metade".into(),
    }
}

fn bundle(w: &mut World, epoch: EpochId, critic: u8) -> BundleId {
    let spec = BundleSpec {
        predictor_sha256: Some([7; 32]),
        runtime_sha256: None,
        action_schema_sha256: None,
        critic_sha256: Some([critic; 32]),
        max_horizon: 4,
    };
    w.update(|d| d.bundle(epoch, &spec)).unwrap()
}

fn open(w: &mut World, source: SourceId, name: &str, imagined: bool, media: bool) -> TrajectoryId {
    let spec = TrajectorySpec {
        source,
        key: name.into(),
        origin: if imagined {
            Origin::Imagined { from: None }
        } else {
            Origin::Observed
        },
        media: media.then(|| Media {
            uri: "file:///video.mp4".into(),
            sha256: None,
        }),
    };
    w.update(|d| {
        let id = d.trajectory(&spec)?;
        d.writer(id)?;
        Ok(id)
    })
    .unwrap()
}

fn commit(w: &mut World, epoch: EpochId, t: &mut Notebook, n: u16, g: &mut Rng) {
    let first = t.steps.len() as u32;
    let missing: Vec<u32> = (first..first + u32::from(n))
        .filter(|_| g.below(10) == 0)
        .collect();
    let mut block = w.block(epoch, t.id, first, n);
    block.gap_steps = missing.len() as u16;
    let writer_token = w.snap.trajectory(t.id).unwrap().writer_token;
    let at = w
        .apply(Event::Commit {
            blocks: vec![CommittedBlock {
                block,
                writer_token,
                gaps: missing.iter().map(|m| (*m, 1)).collect(),
                non_finite: 0,
            }],
        })
        .unwrap();
    t.blocks.push(first);
    t.steps.extend((first..first + u32::from(n)).map(|s| Step {
        born: at.lsn,
        gap: missing.contains(&s),
        healthy: false,
        signal: Signal::NONE,
    }));
}

/// Dois blocos vizinhos viram um, como faz a compactação.
fn compact(w: &mut World, epoch: EpochId, t: &mut Notebook, g: &mut Rng) {
    if t.blocks.len() < 2 {
        return;
    }
    let i = g.index(t.blocks.len() - 1);
    let (a, b) = (t.blocks[i], t.blocks[i + 1]);
    let end = t.blocks.get(i + 2).copied().unwrap_or(t.steps.len() as u32);
    let mut block = w.block(epoch, t.id, a, (end - a) as u16);
    block.gap_steps = (a..end).filter(|s| t.steps[*s as usize].gap).count() as u16;
    w.apply(Event::BlocksReplaced {
        track: track(epoch, t.id),
        remove: vec![a, b],
        add: vec![block],
    })
    .unwrap();
    // O bloco novo guarda só um commit: o mais antigo dos que juntou.
    let born = t.steps[a as usize].born.min(t.steps[b as usize].born);
    for s in a..end {
        t.steps[s as usize].born = born;
    }
    t.blocks.remove(i + 1);
}

/// Parte dos valores fica sem medir, como no mundo.
fn random_signal(g: &mut Rng) -> Signal {
    let mut v = || {
        if g.below(5) == 0 {
            f32::NAN
        } else {
            g.unit() as f32
        }
    };
    Signal {
        surprise: v(),
        uncertainty: v(),
        gain: v() - 0.5,
        cost: v(),
    }
}

/// A tabela feita de um trecho por passo, sem nada do código do catálogo.
fn by_hand(
    notes: &[Notebook],
    epoch: EpochId,
    at: Lsn,
    policy: ReplayPolicy,
    key: &SignalKey,
) -> jepa_types::Result<ReplayTable> {
    let mut segments = Vec::new();
    let mut values = Vec::new();
    for t in notes {
        for (i, s) in t.steps.iter().enumerate() {
            segments.push(SegmentInput {
                space: space(epoch),
                trajectory: t.id,
                source: t.source,
                first_step: i as u32,
                step_count: 1,
                born_lsn: s.born,
                eligible: s.healthy,
                imagined: t.imagined,
                has_media: t.media,
                missing_steps: if s.gap { vec![i as u32] } else { vec![] },
            });
            if !s.signal.surprise.is_nan() {
                let x = s.signal;
                values.push((t.id, i as u32, [x.surprise], [x.uncertainty], [x.gain]));
            }
        }
    }
    let blocks: Vec<SignalBlock<'_>> = values
        .iter()
        .map(|(t, step, s, u, g)| SignalBlock {
            trajectory: *t,
            first_step: *step,
            surprise: s,
            uncertainty: (!u[0].is_nan()).then_some(&u[..]),
            gain: (!g[0].is_nan()).then_some(&g[..]),
        })
        .collect();
    let signals = Signals {
        key,
        blocks: &blocks,
    };
    ReplayTable::build(space(epoch), at, policy, &segments, Some(signals), &[])
}

#[test]
fn jepa_0007_r1_r7_r9_a_tabela_do_catalogo_bate_com_o_caderno() {
    let mut compared = 0;
    for seed in 0..150 {
        let mut g = Rng::new(seed);
        let mut w = World::default();
        let epoch = w.active_epoch(1, 4);
        let (mine, other) = {
            let b = bundle(&mut w, epoch, 1);
            (key(b, 1), key(b, 2))
        };
        let sources = [w.source("a"), w.source("b")];
        let mut notes: Vec<Notebook> = (0..g.between(1, 5))
            .map(|i| {
                let (source, imagined, media) =
                    (sources[g.index(2)], g.below(6) == 0, g.below(2) == 0);
                Notebook {
                    id: open(&mut w, source, &format!("t{i}"), imagined, media),
                    source,
                    imagined,
                    media,
                    steps: Vec::new(),
                    blocks: Vec::new(),
                }
            })
            .collect();
        for _ in 0..g.between(5, 60) {
            let i = g.index(notes.len());
            let t = &mut notes[i];
            let n = t.steps.len() as u64;
            let action = g.below(10);
            if n == 0 || action < 3 {
                let n = g.between(1, 12) as u16;
                commit(&mut w, epoch, t, n, &mut g);
                continue;
            }
            let first = g.below(n) as u32;
            let end = g.between(u64::from(first) + 1, n) as u32;
            match action {
                3..=5 => {
                    let to = [Health::Healthy, Health::Healthy, Health::Quarantined][g.index(3)];
                    let who = Actor::Person("ana".into());
                    let asked = decision(to, who, track(epoch, t.id), first..end);
                    // O catálogo recusa a mudança que não muda nada.
                    if w.apply(asked).is_ok() {
                        for s in &mut t.steps[first as usize..end as usize] {
                            s.healthy = to == Health::Healthy;
                        }
                    }
                }
                6..=7 => {
                    let signals: Vec<Signal> =
                        (first..end).map(|_| random_signal(&mut g)).collect();
                    // Anotação de outro horizonte não pode aparecer na tabela.
                    let used = g.below(4) != 0;
                    if used {
                        for (s, x) in t.steps[first as usize..].iter_mut().zip(&signals) {
                            s.signal = *x;
                        }
                    }
                    w.apply(Event::Annotated(Annotation {
                        track: track(epoch, t.id),
                        key: if used { mine.clone() } else { other.clone() },
                        first_step: first,
                        signals,
                    }))
                    .unwrap();
                }
                8 => compact(&mut w, epoch, t, &mut g),
                _ if g.below(6) == 0 && notes.len() > 1 => {
                    let t = notes.remove(i);
                    w.apply(Event::TrajectoryErased { trajectory: t.id })
                        .unwrap();
                }
                _ => {}
            }
        }

        for rule in [
            PriorityRule::SurpriseTimesUncertainty,
            PriorityRule::SurpriseTimesGain,
            PriorityRule::Surprise,
        ] {
            let policy = ReplayPolicy {
                rule,
                recent_windows: g.between(1, 30),
                delivery: [Delivery::Latents, Delivery::MediaOnly][g.index(2)],
                include_imagined: g.below(2) == 0,
                ..ReplayPolicy::jepadb(2, 1)
            };
            let at = w.snap.lsn();
            let want = by_hand(&notes, epoch, at, policy, &mine);
            let got =
                ReplayTable::from_catalog(&w.snap, &w.log, space(epoch), policy, Some(&mine), &[]);
            match (want, got) {
                (Ok(want), Ok(got)) => {
                    assert_eq!(got.report(), want.report(), "semente {seed}");
                    assert_eq!(got.id(), want.id(), "semente {seed}, {rule:?}");
                    compared += 1;
                }
                (Err(want), Err(got)) => assert_eq!(got.code(), want.code(), "semente {seed}"),
                (want, got) => panic!("semente {seed}: {want:?} e {got:?}"),
            }
        }
    }
    assert!(compared > 250, "só {compared} tabelas chegaram a existir");
}

/// Um acervo pequeno, todo saudável: duas trajetórias de 40 passos.
fn small() -> (World, EpochId, [TrajectoryId; 2]) {
    let mut w = World::default();
    let epoch = w.active_epoch(1, 4);
    let s = w.source("camera");
    let ts = ["a", "b"].map(|n| w.trajectory(s, n));
    for t in ts {
        for first in [0, 16, 32] {
            let n = if first == 32 { 8 } else { 16 };
            w.commit(epoch, t, first, n).unwrap();
        }
        w.apply(decision(
            Health::Healthy,
            watchdog(),
            track(epoch, t),
            0..40,
        ))
        .unwrap();
    }
    (w, epoch, ts)
}

#[test]
fn jepa_0007_r5_reabrir_o_banco_da_a_mesma_tabela() {
    let (mut w, epoch, [a, _]) = small();
    let policy = ReplayPolicy::jepadb(2, 1);
    let build = |s: &Snapshot, w: &World| {
        ReplayTable::from_catalog(s, &w.log, space(epoch), policy, None, &[]).unwrap()
    };
    let before = build(&w.snap, &w);

    // Registrar a entrega anda o log, e não pode mudar a tabela: senão o próprio
    // registro faria o treino recomeçar depois de uma queda.
    let sent = [before.draw(Seed::from(9), 0, 64).unwrap()];
    let delivery = before.delivery([1; 16], &sent).unwrap();
    w.apply(Event::ReplayDelivered(delivery)).unwrap();
    assert!(w.snap.lsn() > before.snapshot());
    assert_eq!(build(&w.snap, &w).id(), before.id());

    // Passo novo só muda a tabela quando o vigia o aprova. A antiga ainda sai igual,
    // do log cortado ali.
    w.commit(epoch, a, 40, 16).unwrap();
    assert_eq!(build(&w.snap, &w).id(), before.id());
    let at = w.snap.lsn();
    let steps = track(epoch, a);
    w.apply(decision(Health::Healthy, watchdog(), steps, 40..56))
        .unwrap();
    let (then, _) = Snapshot::open(None, &w.log.cut(at.0 as usize)).unwrap();
    assert_eq!(build(&then, &w).id(), before.id());
    assert_ne!(build(&w.snap, &w).id(), before.id());

    let draw = |t: &ReplayTable| t.draw(Seed::from(9), 4, 64).unwrap();
    assert_eq!(draw(&build(&then, &w)), draw(&before));
}

#[test]
fn jepa_0007_r11_a_entrega_registrada_acha_quem_treinou_com_o_trecho() {
    let (mut w, epoch, ts) = small();
    let policy = ReplayPolicy::jepadb(3, 1);
    let table =
        ReplayTable::from_catalog(&w.snap, &w.log, space(epoch), policy, None, &[]).unwrap();
    let batches: Vec<Batch> = (5..8)
        .map(|i| table.draw(Seed::from(1), i, 4).unwrap())
        .collect();
    let d = table.delivery([1; 16], &batches).unwrap();
    assert_eq!((d.first_batch, d.batches, d.catalog), (5, 3, w.snap.lsn()));

    // Os trechos do registro são os passos das janelas, nem mais nem menos.
    let has = |t, step| {
        let in_range =
            |r: &&StepRange| r.track == track(epoch, t) && r.first <= step && step < r.end;
        d.ranges.iter().filter(in_range).count()
    };
    for t in ts {
        for step in 0..40 {
            let used = batches.iter().flat_map(|b| &b.draws).any(|x| {
                x.window.trajectory == t
                    && (x.window.first_step..x.window.first_step + 3).contains(&step)
            });
            assert_eq!(has(t, step), usize::from(used), "{t} passo {step}");
        }
    }

    w.apply(Event::ReplayDelivered(d.clone())).unwrap();
    for t in ts {
        for first in 0..40 {
            let r = StepRange {
                track: track(epoch, t),
                first,
                end: first + 1,
            };
            let found = w.snap.deliveries_using(&w.log, &r).unwrap();
            assert_eq!(found.len(), has(t, first), "{t} passo {first}");
        }
    }

    let pulo = [batches[0].clone(), batches[2].clone()];
    assert!(table.delivery([1; 16], &pulo).is_err());
    assert!(table.delivery([1; 16], &[]).is_err());
}

#[test]
fn jepa_0007_r12_o_custo_sai_ao_lado_do_trecho() {
    let (mut w, epoch, [a, b]) = small();
    let critics = [1, 2].map(|c| key(bundle(&mut w, epoch, c), 0));
    let mut cost = |t, k: &SignalKey, first, costs: &[f32]| {
        w.apply(Event::Annotated(Annotation {
            track: track(epoch, t),
            key: k.clone(),
            first_step: first,
            signals: costs
                .iter()
                .map(|c| Signal {
                    cost: *c,
                    ..Signal::NONE
                })
                .collect(),
        }))
        .unwrap();
    };
    cost(a, &critics[0], 10, &[1.0, 2.0, 3.0, 4.0]);
    cost(a, &critics[1], 10, &[-9.0; 4]);
    cost(a, &critics[0], 12, &[30.0, f32::NAN, 50.0]);
    cost(b, &critics[0], 8, &[7.0; 8]);

    let read = |t, k: &SignalKey, steps| {
        signals_in(&w.snap, &w.log, track(epoch, t), k, steps).map(|v| {
            v.iter()
                .map(|s| (!s.cost.is_nan()).then_some(s.cost))
                .collect::<Vec<_>>()
        })
    };
    // Onde as duas se cruzam vale a nova, também onde ela diz que não mediu.
    let want = vec![
        None,
        Some(1.0),
        Some(2.0),
        Some(30.0),
        None,
        Some(50.0),
        None,
    ];
    assert_eq!(read(a, &critics[0], 9..16).unwrap(), want);
    assert_eq!(read(a, &critics[1], 9..11).unwrap(), [None, Some(-9.0)]);
    assert_eq!(read(a, &critics[0], 20..20).unwrap(), []);
    // Fora do que foi gravado é erro, e não uma lista de "não medido".
    for bad in [0..41, 40..u32::MAX] {
        assert!(read(a, &critics[0], bad).is_err());
    }
    let nobody = TrackKey {
        role: Role::Target,
        ..track(epoch, a)
    };
    assert!(signals_in(&w.snap, &w.log, nobody, &critics[0], 0..1).is_err());
}
