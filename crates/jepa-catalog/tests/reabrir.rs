//! O catálogo é função só do log: reabrir dá o mesmo, com ou sem *checkpoint*.

mod comum;
use comum::*;
use jepa_catalog::*;
use jepa_types::*;
use proptest::prelude::*;

/// Um passo ao acaso em um mundo. Muitos pedidos não valem; o que interessa é que
/// os recusados não deixem rastro.
#[derive(Debug, Clone)]
struct Op {
    what: u8,
    who: u8,
    a: u32,
    b: u32,
}

fn ops() -> impl Strategy<Value = Vec<Op>> {
    let op =
        (0u8..16, 0u8..6, 0u32..24, 1u32..24).prop_map(|(what, who, a, b)| Op { what, who, a, b });
    prop::collection::vec(op, 1..120)
}

fn start() -> World {
    let mut w = World::default();
    w.active_epoch(1, 4);
    w.active_epoch(2, 4);
    let s = w.source("cam");
    for i in 0..3 {
        let t = w.trajectory(s, &format!("t{i}"));
        w.commit(EpochId(1), t, 0, 8).unwrap();
    }
    w
}

fn act(w: &mut World, op: &Op) -> Result<()> {
    let t = TrajectoryId(op.who as u64 / 2 + 1);
    let e = EpochId(op.who as u32 % 2 + 1);
    let k = track(e, t);
    let end = w.snap.track(&k).map_or(0, |t| t.end);
    let steps = op.a..op.a + op.b;
    let state = Health::ALL[op.b as usize % 6];
    match op.what {
        // O caso comum: o bloco seguinte. Às vezes o errado, para ser recusado.
        0..=5 => w.commit(e, t, end, op.b as u16).map(drop),
        6 => w.commit(e, t, op.a, op.b as u16).map(drop),
        7 | 8 => w.apply(decision(state, watchdog(), k, steps)).map(drop),
        9 => {
            let ana = Actor::Person("ana".into());
            w.apply(decision(state, ana, k, steps)).map(drop)
        }
        10 => {
            let old: Vec<BlockRef> = w.snap.blocks_in(k, steps).map(|b| b.block).collect();
            let (Some(a), Some(z)) = (old.first(), old.last()) else {
                return Ok(());
            };
            let n = z.steps().end - a.first_step;
            if n > 256 {
                return Ok(());
            }
            let new = w.block(e, t, a.first_step, n as u16);
            w.apply(Event::BlocksReplaced {
                track: k,
                remove: old.iter().map(|b| b.first_step).collect(),
                add: vec![new],
            })
            .map(drop)
        }
        11 => w
            .apply(Event::TrackRetired {
                track: k,
                covered_by: (EpochId(3 - e.0), Role::Shared),
            })
            .map(drop),
        12 if op.a == 0 => w
            .apply(Event::TrajectoryErased {
                trajectory: t,
                actor: Actor::Person("Ana".into()),
                at_us: 0,
            })
            .map(drop),
        12 => w.update(|d| d.writer(t)).map(drop),
        13 => {
            w.source("outra");
            w.update(|d| d.trajectory(&trajectory(SourceId(2), &format!("x{}", op.a))))
                .map(drop)
        }
        14 => w
            .apply(Event::BaselineSet {
                epoch: e,
                role: Role::Shared,
                source: op.a.is_multiple_of(2).then_some(SourceId(1)),
                baseline: Baseline {
                    metrics: Metrics {
                        norm_mean: op.a as f64,
                        ..Metrics::default()
                    },
                    windows: op.b,
                },
                actor: watchdog(),
            })
            .map(drop),
        _ => w
            .apply(Event::ReplayDelivered(Delivery {
                run: [op.who; 16],
                first_batch: op.a as u64,
                batches: op.b,
                catalog: Lsn(op.a as u64),
                ranges: vec![StepRange {
                    track: k,
                    first: op.a,
                    end: op.a + op.b,
                }],
            }))
            .map(drop),
    }
}

/// O que tem de valer em todo retrato.
fn check_invariants(s: &Snapshot) {
    let waits = |s: &Snapshot| -> Vec<_> { s.waiting().map(|g| g.range()).collect() };
    let all = [1, 2].map(|e| s.segments(EpochId(e), Role::Shared));
    let expected = all.into_iter().flatten().filter(|g| g.segment.is_waiting());
    assert!(expected.map(|g| g.range()).eq(waits(s)));
    let again = Snapshot::from_checkpoint(&s.to_checkpoint()).unwrap();
    assert_eq!(waits(&again), waits(s));
    let mut per_shard = std::collections::BTreeMap::<ShardId, (u64, u64)>::new();
    for b in s.blocks() {
        let e = per_shard.entry(b.block.addr.shard).or_default();
        *e = (e.0 + 1, e.1 + b.block.addr.len);
        assert!(b.first_lsn <= b.lsn);
    }
    let seen: Vec<_> = s.shards().map(|(k, x)| (k, (x.blocks, x.bytes))).collect();
    assert!(per_shard.into_iter().eq(seen));
    for (k, t) in s.tracks() {
        // JEPA-0001, invariante I3: cada passo está em um bloco, e em um segmento.
        let chain = |it: Vec<std::ops::Range<u32>>| {
            let mut at = t.first;
            for r in it {
                assert_eq!(r.start, at, "{k}");
                at = r.end;
            }
            assert_eq!(at, t.end, "{k}");
        };
        let all = t.first..t.end;
        chain(
            s.blocks_in(k, all.clone())
                .map(|b| b.block.steps())
                .collect(),
        );
        chain(
            s.segments_in(k, all.clone())
                .map(|g| g.segment.first..g.segment.end)
                .collect(),
        );
        for g in s.segments_in(k, all) {
            let (a, z) = (g.segment.first, g.segment.end - 1);
            // Um bloco que juntou outros fica com o LSN do mais antigo deles.
            assert!(g.segment.first_lsn >= s.block_at(k, a).unwrap().first_lsn);
            assert!(g.segment.last_lsn >= s.block_at(k, z).unwrap().first_lsn);
            assert_eq!(g.segment.health == Health::Unknown, {
                let moved = |at: &EventRef| s.decision(*at).is_some();
                g.segment.decisions.iter().filter(|a| moved(a)).count() == 0
                    || g.segment.health == Health::Unknown
            });
        }
    }
    assert_eq!(
        s.segments(EpochId(1), Role::Shared).count() + s.segments(EpochId(2), Role::Shared).count(),
        s.tracks()
            .map(|(k, t)| s.segments_in(k, t.first..t.end).count())
            .sum::<usize>()
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(192))]

    #[test]
    fn jepa_0001_r2_r3_mesmo_log_mesmo_catalogo(ops in ops(), cut in any::<prop::sample::Index>()) {
        let mut w = start();
        let mut kept = vec![(w.snap.clone(), w.snap.state_hash())];
        for op in &ops {
            let before = w.snap.state_hash();
            match act(&mut w, op) {
                Ok(()) => {
                    check_invariants(&w.snap);
                    kept.push((w.snap.clone(), w.snap.state_hash()));
                }
                // Um pedido recusado não muda nada, nem o log.
                Err(_) => prop_assert_eq!(w.snap.state_hash(), before),
            }
        }
        // Quem ficou com um retrato antigo continua vendo o que via.
        for (s, h) in &kept {
            prop_assert_eq!(s.state_hash(), *h);
        }
        let full = w.snap.state_hash();
        let (again, report) = Snapshot::open(None, &w.log).unwrap();
        prop_assert_eq!(again.state_hash(), full);
        prop_assert_eq!(report.replayed, w.log.head().0);

        // De qualquer *checkpoint*, com o resto do log, chega-se ao mesmo.
        let (old, _) = &kept[cut.index(kept.len())];
        let bytes = old.to_checkpoint();
        prop_assert_eq!(Snapshot::from_checkpoint(&bytes).unwrap().to_checkpoint(), &bytes[..]);
        let (again, report) = Snapshot::open(Some(&bytes), &w.log).unwrap();
        prop_assert_eq!(again.state_hash(), full);
        prop_assert_eq!(&report.rejected, &None);
        prop_assert_eq!(report.from_checkpoint, old.lsn());
        prop_assert_eq!(report.replayed, w.log.head().0 - old.lsn().0);
        // E o reaberto continua igual ao que não caiu, com os nomes abertos.
        let again = unlocked(again);
        prop_assert_eq!(again.state_hash(), full);
        let mut w2 = World { log: w.log.cut(w.log.head().0 as usize), snap: again, next_offset: w.next_offset };
        for op in &ops {
            prop_assert_eq!(act(&mut w, op).is_ok(), act(&mut w2, op).is_ok());
            prop_assert_eq!(w.snap.state_hash(), w2.snap.state_hash());
        }
    }
}

#[test]
fn checkpoint_estragado_ou_de_outro_log_so_custa_tempo() {
    let w = start();
    let good = w.snap.to_checkpoint();
    let full = w.snap.state_hash();
    let rebuilt = |bytes: &[u8], log: &MemLog| {
        let (s, r) = Snapshot::open(Some(bytes), log).unwrap();
        assert!(r.rejected.is_some() && r.from_checkpoint == Lsn::ZERO);
        assert_eq!(r.replayed, log.head().0);
        s.state_hash()
    };
    // Qualquer bit trocado é percebido.
    for i in (0..good.len()).step_by(good.len() / 200 + 1) {
        let mut bad = good.clone();
        bad[i] ^= 1 << (i % 8);
        assert_eq!(rebuilt(&bad, &w.log), full, "byte {i}");
    }
    for n in [0, 3, 47, 48, good.len() - 1] {
        assert_eq!(rebuilt(&good[..n], &w.log), full);
    }
    // À frente do log: a queda levou registros que o *checkpoint* já tinha.
    let short = w.log.cut(5);
    let (s, _) = Snapshot::open(None, &short).unwrap();
    assert_eq!(rebuilt(&good, &short), s.state_hash());
    // Mesmo tamanho, outro conteúdo no fim: é de outra história.
    let mut other = World::default();
    other.active_epoch(1, 4);
    other.active_epoch(2, 4);
    let s = other.source("cam");
    for i in 0..3 {
        let t = other.trajectory(s, &format!("t{i}"));
        other.commit(EpochId(1), t, 0, 7).unwrap();
    }
    assert_eq!(other.log.head(), w.log.head());
    assert_eq!(rebuilt(&good, &other.log), other.snap.state_hash());
}

#[test]
fn registro_que_nao_se_aplica_impede_abrir() {
    let mut w = start();
    // Alguém gravou por fora do catálogo um commit repetido.
    let (kind, last) = w.log.read_one(w.log.head()).unwrap();
    w.log.append(kind, &last).unwrap();
    let e = Snapshot::open(None, &w.log).unwrap_err();
    assert_eq!(e.code(), "JEPA_E_CORRUPT");
    assert!(e.to_string().contains(&w.log.head().to_string()), "{e}");
    // Um tipo de registro que o catálogo não conhece também.
    w = start();
    w.log.append(7, b"x").unwrap();
    assert_eq!(
        Snapshot::open(None, &w.log).unwrap_err().code(),
        "JEPA_E_CORRUPT"
    );
}

#[test]
fn a_transacao_vale_inteira_ou_nada() {
    let mut w = World::default();
    let e = w.active_epoch(1, 4);
    let head = w.log.head();
    // Mil trajetórias de um passo, como as imagens do I-JEPA-Agro: um registro só.
    w.update(|d| {
        let s = d.source(&source("folhas"))?;
        for i in 0..1000 {
            let t = d.trajectory(&trajectory(s, &format!("img-{i}")))?;
            d.writer(t)?;
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(w.log.head(), head.next());
    assert_eq!(w.snap.trajectories().count(), 1000);

    let hash = w.snap.state_hash();
    let good = w.block(e, TrajectoryId(1), 0, 1);
    let bad = w.block(e, TrajectoryId(2), 1, 1);
    let commit = |block| CommittedBlock {
        block,
        writer_token: 1,
        gaps: vec![],
        non_finite: 0,
    };
    let r = w.apply(Event::Commit {
        blocks: vec![commit(good), commit(bad)],
    });
    assert_eq!(r.unwrap_err().code(), "JEPA_E_INVALID");
    assert_eq!((w.snap.state_hash(), w.log.head()), (hash, head.next()));
    // No rascunho, o evento recusado sai e os outros ficam.
    w.update(|d| {
        d.push(Event::Commit {
            blocks: vec![commit(good)],
        })?;
        assert!(d
            .push(Event::Commit {
                blocks: vec![commit(bad)],
            })
            .is_err());
        Ok(())
    })
    .unwrap();
    assert_eq!(w.snap.blocks().count(), 1);
    // Pedir o que já existe não grava nada.
    let at = w.log.head();
    w.update(|d| d.source(&source("folhas"))).unwrap();
    assert_eq!(w.log.head(), at);
}
