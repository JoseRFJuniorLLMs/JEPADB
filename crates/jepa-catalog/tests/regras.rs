//! As regras do catálogo, uma a uma.

mod comum;
use comum::*;
use jepa_catalog::*;
use jepa_types::*;

fn code<T: std::fmt::Debug>(r: Result<T>) -> &'static str {
    r.unwrap_err().code()
}

#[test]
fn jepa_0005_r1_r2_pesos_iguais_sao_a_mesma_epoca_e_diferentes_sao_outra() {
    let mut w = World::default();
    let a = w.update(|d| d.epoch("vit", &epoch(1, 8))).unwrap();
    let again = w.update(|d| d.epoch("outro nome", &epoch(1, 8)));
    assert_eq!(again.unwrap(), a);
    assert_eq!(w.snap.lsn(), Lsn(1), "nada novo foi gravado");
    let b = w.update(|d| d.epoch("vit", &epoch(2, 8))).unwrap();
    assert_ne!(a, b);
    assert_eq!(w.snap.epoch_of(&epoch(2, 8)).unwrap().id, b);

    // Os mesmos pesos com outra licença: alguém errou, e não se escolhe sozinho.
    let mut other = epoch(1, 8);
    other.context_encoder.license = "CC-BY-NC-4.0".into();
    assert_eq!(code(w.update(|d| d.epoch("x", &other))), "JEPA_E_CONFLICT");
}

#[test]
fn jepa_0006_r3_epoca_so_recebe_escrita_depois_da_referencia() {
    let mut w = World::default();
    let e = w.update(|d| d.epoch("vit", &epoch(1, 8))).unwrap();
    let s = w.source("cam");
    let t = w.trajectory(s, "a");
    assert_eq!(code(w.commit(e, t, 0, 4)), "JEPA_E_INVALID");

    w.apply(check(e, false)).unwrap();
    assert_eq!(w.snap.epoch(e).unwrap().state, EpochState::Registered);
    assert_eq!(code(w.commit(e, t, 0, 4)), "JEPA_E_INVALID");
    assert!(w.snap.baseline(e, Role::Shared, None).is_none());

    w.apply(check(e, true)).unwrap();
    w.commit(e, t, 0, 4).unwrap();
    assert!(w.snap.baseline(e, Role::Shared, None).is_some());
    assert_eq!(w.snap.epoch(e).unwrap().checks.len(), 2);

    let retire = Event::EpochRetired {
        id: e,
        actor: Actor::Person("ana".into()),
        note: String::new(),
    };
    w.apply(retire).unwrap();
    assert_eq!(code(w.commit(e, t, 4, 4)), "JEPA_E_INVALID");
    assert!(
        w.snap.block_at(track(e, t), 3).is_some(),
        "continua legível"
    );
}

#[test]
fn com_dois_encoders_os_papeis_sao_contexto_e_alvo() {
    let mut w = World::default();
    let mut spec = epoch(1, 8);
    spec.target_encoder = encoder(2);
    let e = w.update(|d| d.epoch("ema", &spec)).unwrap();
    assert_eq!(
        code(w.apply(check(e, true))),
        "JEPA_E_INVALID",
        "não há shared"
    );
    let Event::EpochChecked(mut c) = check(e, true) else {
        unreachable!()
    };
    c.references[0].0 = Role::Target;
    w.apply(Event::EpochChecked(c)).unwrap();
    assert!(w.snap.writable(e, Role::Target).is_ok());
    assert_eq!(code(w.snap.writable(e, Role::Context)), "JEPA_E_INVALID");
}

#[test]
fn jepa_0001_r6_so_o_ultimo_escritor_grava() {
    let mut w = World::default();
    let e = w.active_epoch(1, 8);
    let s = w.source("cam");
    let t = w.trajectory(s, "a");
    w.commit(e, t, 0, 4).unwrap();
    let old = w.snap.trajectory(t).unwrap().writer_token;
    let new = w.update(|d| d.writer(t)).unwrap();
    assert!(new > old);

    let block = w.block(e, t, 4, 4);
    let mut c = CommittedBlock {
        block,
        writer_token: old,
        gaps: vec![],
        non_finite: 0,
    };
    let late = w.apply(Event::Commit {
        blocks: vec![c.clone()],
    });
    assert_eq!(
        late.unwrap_err(),
        Error::Fenced {
            trajectory: t,
            token: old,
            current: new
        }
    );
    c.writer_token = new;
    w.apply(Event::Commit { blocks: vec![c] }).unwrap();
}

#[test]
fn jepa_0001_r7_passo_continuo_e_buraco_declarado() {
    let mut w = World::default();
    let e = w.active_epoch(1, 8);
    let s = w.source("cam");
    let t = w.trajectory(s, "a");
    assert_eq!(code(w.commit(e, t, 1, 4)), "JEPA_E_INVALID", "falta o 0");
    w.commit(e, t, 0, 4).unwrap();
    assert_eq!(code(w.commit(e, t, 5, 4)), "JEPA_E_INVALID", "falta o 4");
    assert_eq!(code(w.commit(e, t, 3, 4)), "JEPA_E_CONFLICT", "já tem o 3");

    let token = w.snap.trajectory(t).unwrap().writer_token;
    let mut with_gap = |first, gap_steps, gaps: Vec<(u32, u32)>| {
        let mut block = w.block(e, t, first, 4);
        block.gap_steps = gap_steps;
        w.apply(Event::Commit {
            blocks: vec![CommittedBlock {
                block,
                writer_token: token,
                gaps,
                non_finite: 0,
            }],
        })
    };
    assert_eq!(code(with_gap(4, 2, vec![(4, 1)])), "JEPA_E_INVALID");
    assert_eq!(code(with_gap(4, 2, vec![(7, 2)])), "JEPA_E_INVALID");
    assert_eq!(code(with_gap(4, 2, vec![(6, 1), (5, 1)])), "JEPA_E_INVALID");
    with_gap(4, 2, vec![(4, 1), (7, 1)]).unwrap();
    with_gap(8, 1, vec![(8, 1)]).unwrap();
    let k = track(e, t);
    assert_eq!(w.snap.gaps_in(k, 0..12), [4..5, 7..9], "vizinhos viram um");
    assert_eq!(format!("{:?}", w.snap.gaps_in(k, 8..12)), "[8..9]");
    assert_eq!(w.snap.gaps_in(k, 5..7), []);
}

#[test]
fn trajetoria_aberta_ja_se_le_e_fechada_nao_cresce() {
    let mut w = World::default();
    let (e1, e2) = (w.active_epoch(1, 8), w.active_epoch(2, 8));
    let s = w.source("cam");
    let t = w.trajectory(s, "a");
    w.commit(e1, t, 0, 4).unwrap();
    // Ainda aberta, e já aparece inteira para quem lê.
    assert_eq!(w.snap.blocks_in(track(e1, t), 0..4).count(), 1);
    // Troca de modelo no meio do fluxo ao vivo: a trilha nova continua a conta.
    w.commit(e2, t, 4, 4).unwrap();
    assert_eq!(
        w.snap.track(&track(e2, t)),
        Some(Track { first: 4, end: 8 })
    );
    w.apply(Event::TrajectoryClosed { trajectory: t }).unwrap();
    assert_eq!(code(w.commit(e2, t, 8, 1)), "JEPA_E_INVALID");
    // Recodificar o que já existe continua valendo.
    w.commit(e1, t, 4, 4).unwrap();
}

#[test]
fn jepa_0005_r9_recodificar_retoma_e_so_entao_tira_o_antigo() {
    let mut w = World::default();
    let (e1, e2) = (w.active_epoch(1, 8), w.active_epoch(2, 8));
    let s = w.source("cam");
    let t = w.trajectory(s, "a");
    for i in 0..3 {
        w.commit(e1, t, i * 4, 4).unwrap();
    }
    let (old, retire) = (
        track(e1, t),
        Event::TrackRetired {
            track: track(e1, t),
            covered_by: (e2, Role::Shared),
        },
    );
    assert_eq!(w.snap.missing_in(old, e2, Role::Shared).unwrap(), 0..12);
    w.commit(e2, t, 0, 8).unwrap();
    // Queda aqui: reabrindo do log, os antigos estão todos lá e sabe-se o que falta.
    let (again, _) = Snapshot::open(None, &w.log).unwrap();
    assert_eq!(again.missing_in(old, e2, Role::Shared).unwrap(), 8..12);
    assert_eq!(again.blocks_in(old, 0..12).count(), 3);
    assert_eq!(code(w.apply(retire.clone())), "JEPA_E_INVALID");

    w.commit(e2, t, 8, 4).unwrap();
    w.apply(retire).unwrap();
    assert!(w.snap.track(&old).is_none());
    assert_eq!(w.snap.blocks().count(), 2);
    assert!(w.snap.shard(shard(e1)).is_none(), "arquivo sem dono");
    for step in 0..12 {
        assert!(w.snap.block_at(track(e2, t), step).is_some());
    }
}

#[test]
fn a_troca_de_blocos_mantem_os_passos_e_o_retrato_antigo() {
    let mut w = World::default();
    let e = w.active_epoch(1, 8);
    let s = w.source("cam");
    let t = w.trajectory(s, "a");
    let first_commit = w.commit(e, t, 0, 4).unwrap();
    w.commit(e, t, 4, 4).unwrap();
    w.commit(e, t, 8, 4).unwrap();
    let k = track(e, t);
    let before = w.snap.clone();

    let swap = |w: &mut World, remove: Vec<u32>, first, n| {
        let b = w.block(e, t, first, n);
        w.apply(Event::BlocksReplaced {
            track: k,
            remove,
            add: vec![b],
        })
    };
    assert_eq!(code(swap(&mut w, vec![0, 4], 0, 7)), "JEPA_E_INVALID");
    assert_eq!(code(swap(&mut w, vec![0, 8], 0, 12)), "JEPA_E_INVALID");
    assert_eq!(code(swap(&mut w, vec![0, 5], 0, 8)), "JEPA_E_CONFLICT");
    swap(&mut w, vec![0, 4], 0, 8).unwrap();

    let steps = |s: &Snapshot| -> Vec<_> { s.blocks().map(|b| b.block.steps()).collect() };
    assert_eq!(steps(&w.snap), [0..8, 8..12]);
    assert_eq!(steps(&before), [0..4, 4..8, 8..12], "quem já lia continua");
    assert_eq!(w.snap.block_at(k, 5).unwrap().first_lsn, first_commit.lsn);
    assert_eq!(w.snap.track(&k), before.track(&k));
    let seg = w.snap.segments(e, Role::Shared).next().unwrap();
    assert_eq!(seg.segment.first_lsn, first_commit.lsn);
}

#[test]
fn jepa_0006_r4_r7_a_decisao_parte_o_segmento_e_o_historico_fica() {
    let mut w = World::default();
    let e = w.active_epoch(1, 8);
    let s = w.source("cam");
    let t = w.trajectory(s, "a");
    for i in 0..5 {
        w.commit(e, t, i * 4, 4).unwrap();
    }
    let k = track(e, t);
    let map = |w: &World| -> Vec<_> {
        w.snap
            .segments(e, Role::Shared)
            .map(|g| (g.segment.first, g.segment.end, g.segment.health.name()))
            .collect()
    };
    assert_eq!(map(&w), [(0, 20, "unknown")]);
    w.apply(decision(Health::Healthy, watchdog(), k, 0..8))
        .unwrap();
    assert_eq!(map(&w), [(0, 8, "healthy"), (8, 20, "unknown")]);
    // O que chega depois não herda a avaliação de ninguém.
    w.commit(e, t, 20, 4).unwrap();
    assert_eq!(map(&w), [(0, 8, "healthy"), (8, 24, "unknown")]);

    let q = w
        .apply(decision(Health::Quarantined, watchdog(), k, 4..12))
        .unwrap();
    assert_eq!(
        map(&w),
        [
            (0, 4, "healthy"),
            (4, 8, "quarantined"),
            (8, 12, "quarantined"),
            (12, 24, "unknown")
        ]
    );
    // O vigia não tira da quarentena direto, mas a tentativa fica registrada.
    let try_ = w
        .apply(decision(Health::Healthy, watchdog(), k, 4..8))
        .unwrap();
    let seg = w.snap.segments_in(k, 5..6).next().unwrap();
    assert_eq!(seg.segment.health, Health::Quarantined);
    assert_eq!(seg.segment.decisions.len(), 3);
    assert_eq!(seg.segment.decisions[1..], [q, try_]);
    assert!(!seg.is_eligible());

    // Uma pessoa também não, e ela fica sabendo.
    let ana = || Actor::Person("ana".into());
    let direct = w.apply(decision(Health::Healthy, ana(), k, 4..8));
    assert_eq!(code(direct), "JEPA_E_INVALID");
    w.apply(decision(Health::Recovering, ana(), k, 4..8))
        .unwrap();
    let ok = w.apply(decision(Health::Healthy, ana(), k, 4..8)).unwrap();
    let seg = w.snap.segments_in(k, 5..6).next().unwrap();
    assert!(seg.is_eligible());
    assert_eq!(seg.segment.decisions.len(), 5, "nenhuma se apaga");
    assert_eq!(w.snap.decision(ok).unwrap().actor, ana());
}

#[test]
fn jepa_0003_r8_imaginada_fica_fora_do_replay() {
    let mut w = World::default();
    let e = w.active_epoch(1, 8);
    let s = w.source("modelo");
    let real = w.trajectory(s, "real");
    w.commit(e, real, 0, 4).unwrap();
    let mut spec = trajectory(s, "sonho");
    spec.origin = Origin::Imagined {
        from: Some((real, 9)),
    };
    assert_eq!(code(w.update(|d| d.trajectory(&spec))), "JEPA_E_INVALID");
    spec.origin = Origin::Imagined {
        from: Some((real, 3)),
    };
    let t = w.update(|d| d.trajectory(&spec)).unwrap();
    w.update(|d| d.writer(t)).unwrap();
    w.commit(e, t, 0, 4).unwrap();
    for id in [real, t] {
        w.apply(decision(Health::Healthy, watchdog(), track(e, id), 0..4))
            .unwrap();
    }
    let ok: Vec<_> = w
        .snap
        .segments(e, Role::Shared)
        .filter(SegmentView::is_eligible)
        .map(|g| g.track.trajectory)
        .collect();
    assert_eq!(ok, [real]);
}

#[test]
fn abrir_de_novo_devolve_o_mesmo_e_diferente_e_conflito() {
    let mut w = World::default();
    let s = w.source("cam");
    let t = w.update(|d| d.trajectory(&trajectory(s, "a"))).unwrap();
    let at = w.snap.lsn();
    assert_eq!(w.update(|d| d.trajectory(&trajectory(s, "a"))).unwrap(), t);
    assert_eq!(w.source("cam"), s);
    assert_eq!(w.snap.lsn(), at);
    let mut other = trajectory(s, "a");
    other.origin = Origin::Simulated;
    assert_eq!(code(w.update(|d| d.trajectory(&other))), "JEPA_E_CONFLICT");
    let mut other = source("cam");
    other.without_people = !other.without_people;
    assert_eq!(code(w.update(|d| d.source(&other))), "JEPA_E_CONFLICT");
    // Dois pedidos ao mesmo tempo planejam sobre o mesmo retrato: o segundo não
    // se aplica mais.
    let late = Event::TrajectoryOpened {
        id: t,
        spec: trajectory(s, "b"),
    };
    assert_eq!(code(w.apply(late)), "JEPA_E_CONFLICT");
}

/// O que o log e o *checkpoint* guardam de uma trajetória de fonte com pessoas.
#[test]
fn jepa_0008_r17_o_nome_so_vai_em_claro_se_a_fonte_nao_tem_pessoas() {
    for (cam, people) in [("com gente", true), ("deserto!", false)] {
        let mut w = World::default();
        let s = w.source(cam);
        assert_eq!(!w.snap.source(s).unwrap().without_people, people);
        let mut spec = trajectory(s, "consulta da Ana");
        spec.media = Some(Media {
            uri: "file:///ana.mp4".into(),
            sha256: Some([0x5A; 32]),
        });
        let t = w.update(|d| d.trajectory(&spec)).unwrap();
        // Quem está com o banco aberto vê tudo.
        assert_eq!(w.snap.trajectory(t).unwrap().spec, spec);
        assert_eq!(w.snap.trajectory_named(s, &spec.key).unwrap().id, t);
        assert!(w.snap.trajectory(t).unwrap().has_media());

        let (_, log) = w.log.read_one(w.snap.lsn()).unwrap();
        let saved = w.snap.to_checkpoint();
        for clear in [&b"Ana"[..], b"ana.mp4", &[0x5A; 32]] {
            for (place, bytes) in [("log", &log), ("checkpoint", &saved)] {
                let there = bytes.windows(clear.len()).any(|b| b == clear);
                assert_eq!(there, !people, "{place}, {cam}");
            }
        }

        // Reaberto sem a chave: o mesmo catálogo, e a trajetória só com o número.
        for checkpoint in [None, Some(&saved[..])] {
            let (mut again, _) = Snapshot::open(checkpoint, &w.log).unwrap();
            assert_eq!(again.state_hash(), w.snap.state_hash());
            let x = again.trajectory_or(t).unwrap().clone();
            assert_eq!((x.is_locked(), x.name().is_none()), (people, people));
            assert!(x.has_media());
            assert_eq!(again.trajectory_named(s, &spec.key).is_none(), people);
            let left = again.unlock(|_, _| Ok(None)).unwrap();
            assert_eq!(left.no_key.len(), people as usize);
            // Com uma chave que não serve, é estrago, e o banco abre do mesmo jeito.
            let left = again.unlock(|_, b| Ok(Some(b.to_vec()))).unwrap();
            assert_eq!(left.damaged.len(), people as usize);
            // E com a certa volta tudo, sem mudar o catálogo.
            let again = unlocked(again);
            assert_eq!(again.trajectory(t), w.snap.trajectory(t));
            assert_eq!(again.trajectory_named(s, &spec.key).unwrap().id, t);
            assert_eq!(again.to_checkpoint(), saved);
        }
    }
}

/// Sem passar pela cifra, a transação não sai.
#[test]
fn jepa_0008_r17_nome_em_claro_de_fonte_com_pessoas_nao_se_grava() {
    let mut w = World::default();
    let s = w.source("com gente");
    let mut d = Draft::new(&w.snap);
    d.trajectory(&trajectory(s, "Ana")).unwrap();
    assert_eq!(d.finish().unwrap_err().code(), "JEPA_E_INVALID");
}

/// Quem reabre sem a chave não sabe que o nome já existe, e abre outra. Com a chave de
/// volta ficam as duas: o nome leva à mais nova, e apagar uma não esconde a outra.
#[test]
fn o_mesmo_nome_em_duas_depois_de_perder_a_chave() {
    let mut w = World::default();
    let s = w.source("com gente");
    let old = w.trajectory(s, "a");
    let (locked, _) = Snapshot::open(None, &w.log).unwrap();
    w.snap = locked;
    let new = w.trajectory(s, "a");
    assert!(new > old);
    for checkpoint in [None, Some(w.snap.to_checkpoint())] {
        let (again, _) = Snapshot::open(checkpoint.as_deref(), &w.log).unwrap();
        let mut w = World {
            log: w.log.cut(w.log.head().0 as usize),
            snap: unlocked(again),
            next_offset: 0,
        };
        assert_eq!(w.snap.trajectory_named(s, "a").unwrap().id, new);
        assert_eq!(w.snap.trajectory(old).unwrap().name(), Some("a"));
        for (gone, left) in [(new, Some(old)), (old, None)] {
            w.apply(Event::TrajectoryErased {
                trajectory: gone,
                actor: Actor::Person("Ana".into()),
                at_us: 0,
            })
            .unwrap();
            assert_eq!(w.snap.trajectory_named(s, "a").map(|t| t.id), left);
            let (again, _) = Snapshot::open(None, &w.log).unwrap();
            let again = unlocked(again);
            assert_eq!(again.trajectory_named(s, "a").map(|t| t.id), left);
        }
    }
}

#[test]
fn apagar_uma_trajetoria_leva_tudo_dela() {
    let mut w = World::default();
    let e = w.active_epoch(1, 8);
    let s = w.source("cam");
    let (a, b) = (w.trajectory(s, "a"), w.trajectory(s, "b"));
    w.commit(e, a, 0, 4).unwrap();
    w.commit(e, b, 0, 4).unwrap();
    w.apply(Event::TrajectoryErased {
        trajectory: a,
        actor: Actor::Person("Ana".into()),
        at_us: 0,
    })
    .unwrap();
    assert!(w.snap.blocks().all(|x| x.block.trajectory == b));
    assert_eq!(w.snap.segments(e, Role::Shared).count(), 1);
    assert_eq!(w.snap.trajectory(a).unwrap().spec.key, "");
    assert_eq!(code(w.commit(e, a, 4, 4)), "JEPA_E_SHREDDED");
    // O nome volta a ficar livre, com outro número.
    assert!(w.trajectory(s, "a") > b);
}

#[test]
fn anotacao_nova_cobre_a_velha_da_mesma_chave() {
    let mut w = World::default();
    let e = w.active_epoch(1, 8);
    let s = w.source("cam");
    let t = w.trajectory(s, "a");
    w.commit(e, t, 0, 16).unwrap();
    let spec = BundleSpec {
        predictor_sha256: Some([1; 32]),
        runtime_sha256: None,
        action_schema_sha256: None,
        critic_sha256: None,
        max_horizon: 4,
    };
    let bundle = w.update(|d| d.bundle(e, &spec)).unwrap();
    assert_eq!(w.update(|d| d.bundle(e, &spec)).unwrap(), bundle);
    let note = |horizon, first_step, n: usize, surprise| {
        Event::Annotated(Annotation {
            track: track(e, t),
            key: SignalKey {
                bundle,
                horizon,
                mask_policy: "nenhuma".into(),
            },
            first_step,
            signals: vec![
                Signal {
                    surprise,
                    ..Signal::NONE
                };
                n
            ],
        })
    };
    w.apply(note(1, 0, 8, 0.5)).unwrap();
    w.apply(note(2, 0, 8, 0.5)).unwrap();
    let last = w.apply(note(1, 0, 16, 0.25)).unwrap();
    let seen: Vec<_> = w.snap.annotations(track(e, t)).collect();
    assert_eq!(seen.len(), 2, "a de horizonte 1 foi trocada");
    let Event::Annotated(a) = read_event(&w.log, last).unwrap() else {
        panic!()
    };
    assert_eq!(a.signals.len(), 16);
    assert_eq!(a.signals[3].surprise, 0.25);

    // O custo do próprio passo, dado por um crítico, mora ao lado e não troca a
    // surpresa de ninguém.
    let Event::Annotated(mut cost) = note(0, 0, 16, f32::NAN) else {
        unreachable!()
    };
    cost.signals.iter_mut().for_each(|s| s.cost = -1.5);
    w.apply(Event::Annotated(cost)).unwrap();
    assert_eq!(w.snap.annotations(track(e, t)).count(), 3);

    assert_eq!(code(w.apply(note(5, 0, 8, 0.5))), "JEPA_E_INVALID");
    assert_eq!(code(w.apply(note(1, 10, 8, 0.5))), "JEPA_E_INVALID");
    assert_eq!(code(w.apply(note(1, 0, 8, -0.5))), "JEPA_E_INVALID");
    assert_eq!(
        code(read_event(
            &w.log,
            EventRef {
                lsn: Lsn(999),
                index: 0
            }
        )),
        "JEPA_E_NOT_FOUND"
    );
}

#[test]
fn jepa_0005_r7_ancora_guarda_midia_e_cobre_cada_assunto() {
    let mut w = World::default();
    let id = w.snap.next_anchor_set();
    let anchor = |i: u8, domain, split| Anchor {
        media: Media {
            uri: format!("m/{i}"),
            sha256: Some([i; 32]),
        },
        domain,
        split,
    };
    let full: Vec<_> = (0..2)
        .flat_map(|d| Split::ALL.map(|s| anchor(d as u8 * 3 + s as u8, d, s)))
        .collect();
    let set = |version, anchors: Vec<Anchor>| {
        Event::AnchorSetPublished(AnchorSet {
            id,
            version,
            name: "base".into(),
            domains: vec!["rua".into(), "casa".into()],
            anchors,
        })
    };
    let mut without = full.clone();
    without[0].media.uri.clear();
    assert_eq!(code(w.apply(set(1, without))), "JEPA_E_INVALID");
    let mut without = full.clone();
    without[0].media.sha256 = None;
    assert_eq!(code(w.apply(set(1, without))), "JEPA_E_INVALID");
    let partial = full[..5].to_vec();
    assert_eq!(
        code(w.apply(set(1, partial))),
        "JEPA_E_INVALID",
        "falta teste"
    );
    w.apply(set(1, full.clone())).unwrap();
    assert_eq!(code(w.apply(set(3, full.clone()))), "JEPA_E_CONFLICT");
    let lsn = w.apply(set(2, full)).unwrap();
    assert_eq!(w.snap.anchor_set(id).unwrap().version, 2);
    assert_eq!(w.snap.anchor_set(id).unwrap().counts, [[1; 3]; 2]);
    assert!(matches!(
        read_event(&w.log, lsn).unwrap(),
        Event::AnchorSetPublished(a) if a.anchors.len() == 6
    ));
}

#[test]
fn jepa_0005_r8_a_licenca_sai_junto() {
    let mut w = World::default();
    let mut spec = epoch(1, 8);
    spec.target_encoder = encoder(2);
    spec.target_encoder.license = "CC-BY-NC-4.0".into();
    let a = w.update(|d| d.epoch("ema", &spec)).unwrap();
    let b = w.update(|d| d.epoch("um só", &epoch(3, 8))).unwrap();
    let l = w.snap.licenses([a, b]).unwrap();
    let seen: Vec<_> = l.iter().map(|x| (x.epoch, x.role, &*x.license)).collect();
    assert_eq!(
        seen,
        [
            (a, Role::Context, "MIT"),
            (a, Role::Target, "CC-BY-NC-4.0"),
            (b, Role::Shared, "MIT")
        ]
    );
    assert_eq!(code(w.snap.licenses([EpochId(9)])), "JEPA_E_NOT_FOUND");
}

/// Um treino usou o trecho, e depois ele saiu do catálogo: recodificado, ou
/// apagado. Quem pergunta que lotes o usaram não pode ouvir "nenhum".
#[test]
fn jepa_0006_r9_lote_entregue_e_achado_depois_que_o_trecho_saiu() {
    let mut w = World::default();
    let (e1, e2) = (w.active_epoch(1, 8), w.active_epoch(2, 8));
    let s = w.source("cam");
    let (a, b) = (w.trajectory(s, "a"), w.trajectory(s, "b"));
    w.commit(e1, a, 0, 8).unwrap();
    w.commit(e1, b, 0, 8).unwrap();
    let range = |t, first, end| StepRange {
        track: track(e1, t),
        first,
        end,
    };
    for (first_batch, ranges) in [(0, vec![range(a, 0, 4)]), (1, vec![range(b, 2, 6)])] {
        let d = Delivery {
            run: [7; 16],
            first_batch,
            batches: 1,
            catalog: w.snap.lsn(),
            ranges,
        };
        w.apply(Event::ReplayDelivered(d)).unwrap();
    }
    let lotes = |w: &World, r| -> Vec<u64> {
        let found = w.snap.deliveries_using(&w.log, &r).unwrap();
        found.iter().map(|d| d.first_batch).collect()
    };
    assert_eq!(lotes(&w, range(a, 0, 8)), [0]);

    let retire = Event::TrackRetired {
        track: track(e1, a),
        covered_by: (e2, Role::Shared),
    };
    w.commit(e2, a, 0, 8).unwrap();
    w.apply(retire.clone()).unwrap();
    assert_eq!(lotes(&w, range(a, 0, 8)), [0], "recodificado");
    // De volta à época antiga: os passos de agora são mais novos que a entrega.
    w.commit(e1, a, 0, 8).unwrap();
    assert_eq!(lotes(&w, range(a, 0, 8)), [0], "recodificado de volta");
    w.apply(Event::TrajectoryErased {
        trajectory: b,
        actor: Actor::Person("ana".into()),
        at_us: 0,
    })
    .unwrap();
    assert_eq!(lotes(&w, range(b, 0, 8)), [1], "apagado");
    assert_eq!(lotes(&w, range(b, 6, 8)), [0u64; 0]);
}

/// Quem trocou de modelo ao vivo tem a trilha nova a partir da troca. O começo
/// falta nela, e dizer que não falta nada faria o recodificador parar contente.
#[test]
fn jepa_0005_r9_o_que_falta_antes_da_troca_ao_vivo_nao_some() {
    let mut w = World::default();
    let (e1, e2) = (w.active_epoch(1, 8), w.active_epoch(2, 8));
    let s = w.source("cam");
    let t = w.trajectory(s, "a");
    w.commit(e1, t, 0, 8).unwrap();
    w.commit(e2, t, 8, 4).unwrap();
    let falta = w.snap.missing_in(track(e1, t), e2, Role::Shared);
    assert_eq!(code(falta), "JEPA_E_CONFLICT");
}

#[test]
fn jepa_0005_r1_a_mesma_epoca_nao_muda_de_permissao_em_silencio() {
    let mut w = World::default();
    w.update(|d| d.epoch("vit", &epoch(1, 8))).unwrap();
    let mut other = epoch(1, 8);
    other.lossy_allowed = !other.lossy_allowed;
    assert_eq!(
        code(w.update(|d| d.epoch("vit", &other))),
        "JEPA_E_CONFLICT"
    );
}
