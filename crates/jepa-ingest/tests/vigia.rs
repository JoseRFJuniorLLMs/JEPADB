//! O banco de casos do vigia. A resposta certa de cada caso foi escrita antes.

mod comum;
use comum::*;
use jepa_catalog::*;
use jepa_ingest::watchdog::*;
use jepa_ingest::Store;
use jepa_testkit::Rng;
use jepa_types::*;

/// Passos por janela de fonte, e quantas janelas boas antes do defeito.
const WINDOW: usize = 128;
const GOOD: usize = 6 * WINDOW;
const ALL: usize = GOOD + 4 * WINDOW;

/// O que se espera dos passos gravados depois do defeito, em todas as câmeras.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Expect {
    /// Nada é acusado.
    Passes,
    /// Marcado, e continua a servir.
    Suspect(Reason),
    /// Sai do replay.
    Quarantined(Reason),
}

fn expect(b: &Bench, camera: usize, what: Expect) {
    let (health, why) = b.health(camera, GOOD as u32);
    let share = |h| b.share(camera, GOOD as u32, h);
    let ok = match what {
        Expect::Passes => share(Health::Healthy) == 1.0,
        // A janela que pega o começo do defeito pode ainda passar.
        Expect::Suspect(r) => {
            share(Health::Suspect) >= 0.7 && share(Health::Quarantined) == 0.0 && why.has(r)
        }
        Expect::Quarantined(r) => share(Health::Quarantined) >= 0.7 && why.has(r),
    };
    assert!(ok, "câmera {camera}: {health:?} {why:?}, esperado {what:?}");
    // O que veio antes do defeito não paga por ele.
    let (before, _) = b.health(camera, 0);
    let good = before.iter().filter(|(h, _)| h.is_eligible());
    let good: u32 = good.map(|(_, n)| n).sum();
    assert!(good as usize >= GOOD - 2 * WINDOW, "{before:?}");
}

/// O *encoder* passa a dar outra coisa em todas as câmeras de uma vez.
fn collapse(seed: u64, what: Expect, spoil: impl Fn(&mut Rng, &mut Vec<f32>)) {
    let mut b = Bench::new(5, seed);
    b.run(ALL, |_, step, rng, z| {
        if step >= GOOD {
            spoil(rng, z)
        }
    });
    let r = b.watch();
    assert_eq!(r.pending_steps, 0);
    for c in 0..5 {
        expect(&b, c, what);
    }
    b.store.check_rebuild();
}

#[test]
fn encoder_bom_nao_e_acusado() {
    for seed in 0..6 {
        collapse(seed, Expect::Passes, |_, _| {});
    }
}

#[test]
fn jepa_0006_r1_colapso_total() {
    let same: Vec<f32> = (0..DIM).map(|i| (i as f32).sin()).collect();
    collapse(10, Expect::Quarantined(Reason::ConstantOutput), |rng, z| {
        let all = z.iter_mut().zip(same.iter().cycle());
        all.for_each(|(z, s)| *z = s + 1e-3 * rng.normal() as f32);
    });
}

#[test]
fn jepa_0006_r1_colapso_de_posto_girado() {
    for (rank, what) in [
        (1, Expect::Quarantined(Reason::LowRank)),
        (2, Expect::Quarantined(Reason::LowRank)),
        (8, Expect::Quarantined(Reason::LowRank)),
        (16, Expect::Quarantined(Reason::LowRank)),
        (32, Expect::Suspect(Reason::LowRank)),
    ] {
        let squeeze = squeeze(DIM, rank, &mut Rng::new(rank as u64));
        collapse(20 + rank as u64, what, |_, z| squeeze(z));
    }
}

#[test]
fn dimensoes_copiadas() {
    let copy = |n: usize| {
        move |_: &mut Rng, z: &mut Vec<f32>| {
            for v in z.chunks_exact_mut(DIM) {
                let from: Vec<f32> = v[..n].to_vec();
                v[DIM - n..].copy_from_slice(&from);
            }
        }
    };
    collapse(40, Expect::Passes, copy(DIM / 16));
    collapse(41, Expect::Suspect(Reason::LowRank), copy(DIM / 2));
}

/// Ruído tem posto alto. O vigia não o percebe, e a spec diz isso: saúde
/// estatística não é qualidade. Se um dia passar a perceber, este teste avisa.
#[test]
fn ruido_puro_passa() {
    collapse(50, Expect::Passes, |rng, z| {
        for v in z.iter_mut() {
            *v = 1.4 * rng.normal() as f32;
        }
    });
}

#[test]
fn jepa_0006_r2_cena_parada_nunca_vai_para_a_quarentena() {
    // Uma câmera para; depois, de noite, todas param.
    for stopped in [1, 5] {
        let mut b = Bench::new(5, 60 + stopped as u64);
        b.run(GOOD, |_, _, _, _| {});
        let encoder = b.encoder.clone();
        let mut frames: Vec<Scene> = b.cameras.iter().map(|c| c.1.clone()).collect();
        b.run(8 * WINDOW, |c, _, _, z| {
            if c < stopped {
                *z = encoder.encode(&frames[c].still());
            }
        });
        b.watch();
        for c in 0..5 {
            let want = match c < stopped {
                true => Expect::Suspect(Reason::StillScene),
                false => Expect::Passes,
            };
            expect(&b, c, want);
        }
    }
}

#[test]
fn uma_fonte_estranha_nao_leva_as_outras() {
    // 1 % dos vetores cinquenta vezes maior, em uma câmera.
    let mut b = Bench::new(5, 70);
    b.run(ALL, |c, step, rng, z| {
        if c == 2 && step >= GOOD {
            for v in z.chunks_exact_mut(DIM) {
                if rng.chance(0.01) {
                    v.iter_mut().for_each(|x| *x *= 50.0);
                }
            }
        }
    });
    b.watch();
    for c in 0..5 {
        let want = match c {
            2 => Expect::Quarantined(Reason::NormShift),
            _ => Expect::Passes,
        };
        expect(&b, c, want);
    }
}

#[test]
fn nao_finito() {
    // Um vetor em mil é demais; um em dez mil é aviso.
    let mut b = Bench::new(3, 80);
    let mut n = [0u32; 3];
    b.run(ALL, |c, step, _, z| {
        if step < GOOD {
            return;
        }
        for v in z.chunks_exact_mut(DIM) {
            n[c] += 1;
            if (c == 0 && n[c] % 200 == 0) || (c == 1 && n[c] % 4000 == 0) {
                v[7] = f32::NAN;
            }
        }
    });
    b.watch();
    expect(&b, 0, Expect::Quarantined(Reason::NonFinite));
    assert!(b.health(1, 0).1.has(Reason::NonFinite));
    assert_eq!(b.share(1, 0, Health::Quarantined), 0.0);
    assert!(b.share(1, 0, Health::Suspect) > 0.0);
    expect(&b, 2, Expect::Passes);
}

#[test]
fn jepa_0006_r3_encoder_com_camada_zerada_nao_vira_epoca_ativa() {
    let mut rng = Rng::new(90);
    let good = Encoder::new(DIM, &mut rng);
    let c = config();
    // Uma camada zerada no meio deixa só os desvios do fim: a saída não depende
    // da entrada. Outra, quase toda zerada, deixa passar duas direções.
    let constant = vec![0.3f32; PATCHES * DIM];
    let narrow = squeeze(DIM, 2, &mut rng);
    let mut check = |spoil: &dyn Fn(&mut Vec<f32>), n: u8| {
        let b = MemStore::default();
        let e = b.with(|d| d.epoch("e", &epoch_spec(n, DIM))).unwrap();
        let steps: Vec<StepInput> = reference(&good, 4 * DIM, &mut rng)
            .into_iter()
            .map(|mut z| {
                spoil(&mut z);
                input(&z)
            })
            .collect();
        let snap = b.snapshot();
        let check = check_reference(&c, snap.epoch(e).unwrap(), &[(Role::Shared, steps)]).unwrap();
        b.with(|d| d.push(Event::EpochChecked(check.clone())))
            .unwrap();
        let state = b.snapshot().epoch(e).unwrap().state;
        assert_eq!(state == EpochState::Active, check.passed);
        check
    };
    assert!(check(&|_| {}, 1).passed);
    let c1 = check(&|z| z.clone_from(&constant), 2);
    assert!(
        !c1.passed && c1.reasons.has(Reason::ConstantOutput),
        "{c1:?}"
    );
    let c2 = check(&|z| narrow(z), 3);
    assert!(!c2.passed && c2.reasons.has(Reason::LowRank), "{c2:?}");
    let c3 = check(&|z| z[5] = f32::INFINITY, 4);
    assert!(!c3.passed && c3.reasons.has(Reason::NonFinite), "{c3:?}");
}

#[test]
fn jepa_0006_r8_com_pouca_amostra_continua_desconhecido() {
    // O mínimo são 4 × 64 = 256 vetores: 64 passos de 4 patches.
    let mut b = Bench::new(1, 100);
    b.run(48, |_, _, _, _| {});
    let r = b.watch();
    assert_eq!((r.pending_steps, r.decisions), (48, 0));
    assert_eq!(b.share(0, 0, Health::Unknown), 1.0);
    // Chegou o que faltava: agora se avalia tudo.
    b.run(32, |_, _, _, _| {});
    assert_eq!(b.watch().pending_steps, 0);
    assert_eq!(b.share(0, 0, Health::Unknown), 0.0);
}

#[test]
fn jepa_0006_r8_a_fonte_que_para_sem_encher_a_janela_e_avaliada() {
    // Cada quadro se repete 4 vezes: 300 passos têm 75 quadros diferentes, que dão
    // para medir e não enchem a janela.
    let mut b = Bench::new(1, 105);
    let mut last = Vec::new();
    b.run(300, |_, step, _, z| match step % 4 {
        0 => last.clone_from(z),
        _ => z.clone_from(&last),
    });
    // Com a fonte viva, tenta e espera por mais.
    assert_eq!(b.watchdog.run_once(&*b.store).unwrap().pending_steps, 300);
    // Ela parou: não vem mais nada, e avalia com o que há.
    assert_eq!(b.watch().pending_steps, 0);
    assert_eq!(b.share(0, 0, Health::Unknown), 0.0);
}

#[test]
fn jepa_0006_r8_a_sobra_do_fim_e_avaliada_quando_a_fonte_para() {
    let mut b = Bench::new(2, 110);
    b.run(3 * WINDOW + 16, |_, _, _, _| {});
    // Enquanto a fonte pode continuar, a sobra espera.
    b.watchdog.run_once(&*b.store).unwrap();
    assert_eq!(b.share(0, 3 * WINDOW as u32, Health::Unknown), 1.0);
    // O vigia recomeça sem lembrar de nada, e a fonte parou.
    b.watchdog = Watchdog::new(config(), std::sync::Arc::new(b.clock.clone()));
    assert_eq!(b.watch().pending_steps, 0);
    for c in 0..2 {
        assert_eq!(b.share(c, 0, Health::Healthy), 1.0);
    }
}

#[test]
fn jepa_0006_r4_a_decisao_traz_tudo_e_se_repete_igual() {
    let run = || {
        let mut b = Bench::new(3, 120);
        b.run(5 * WINDOW, |_, _, _, _| {});
        b.watch();
        b
    };
    let b = run();
    let snap = b.store.snapshot();
    let track = b.cameras[1].0.track(b.epoch);
    let g = snap.segments_in(track, 0..1).next().unwrap();
    let d = snap.decision(g.segment.decisions[0]).unwrap();
    let m = d.metrics.unwrap();
    assert_eq!(d.actor, Actor::Watchdog(WATCHDOG_VERSION));
    assert!(d.reasons.has(Reason::Passed) && d.baseline.is_some());
    assert_eq!((m.steps, m.sampled), (WINDOW as u64, 8 * DIM as u32));
    assert!(m.effective_rank.unwrap() > 0.5 * DIM as f64, "{m:?}");
    assert!(d.confidence == 1.0 && d.score > 0.5, "{d:?}");
    // A janela está no evento, no log.
    let Event::Health(full) = read_event(&*b.store, g.segment.decisions[0]).unwrap() else {
        panic!("não é decisão")
    };
    let want = StepRange {
        track,
        first: 0,
        end: WINDOW as u32,
    };
    assert_eq!(full.ranges, vec![want]);
    // A amostra é sorteada com semente: outra vez dá o mesmo.
    assert_eq!(run().store.snapshot().state_hash(), snap.state_hash());
    // Quatro janelas boas formaram a linha de base da fonte.
    let base = snap.baseline(b.epoch, Role::Shared, Some(g.source()));
    assert_eq!(base.unwrap().baseline.windows, 4);
}

#[test]
fn jepa_0006_r7_a_palavra_da_pessoa_fica() {
    let squeeze = squeeze(DIM, 4, &mut Rng::new(5));
    let mut b = Bench::new(4, 130);
    b.run(ALL, |_, step, _, z| {
        if step >= GOOD {
            squeeze(z)
        }
    });
    b.watch();
    let track = b.cameras[0].0.track(b.epoch);
    let some = StepRange {
        track,
        first: GOOD as u32 + 256,
        end: GOOD as u32 + 356,
    };
    let set = |to, who: &str, why: &str| set_health(&*b.store, &b.clock, vec![some], to, who, why);
    assert!(set(Health::Recovering, "", "olhei").is_err());
    assert!(set(Health::Recovering, "Ana", " ").is_err());
    // Direto da quarentena para saudável o diagrama não deixa.
    assert!(set(Health::Healthy, "Ana", "olhei e está certo").is_err());

    // Devolvido ao vigia, que mede de novo e discorda.
    set(Health::Recovering, "Ana", "parece bom").unwrap();
    assert_eq!(b.share(0, GOOD as u32, Health::Recovering), 100.0 / 512.0);
    b.watch();
    assert_eq!(b.share(0, GOOD as u32, Health::Recovering), 0.0);

    // A pessoa insiste, e daí o vigia não mexe mais.
    set(Health::Recovering, "Ana", "de novo").unwrap();
    set(Health::Healthy, "Ana", "é assim mesmo").unwrap();
    b.run(2 * WINDOW, |_, _, _, z| squeeze(z));
    b.watch();
    let snap = b.store.snapshot();
    let g = snap
        .segments_in(track, some.first..some.end)
        .next()
        .unwrap();
    assert_eq!(g.range(), some);
    assert_eq!(g.segment.health, Health::Healthy);
    // E a história inteira está lá, com quem e por quê.
    let history: Vec<(Health, bool)> = g
        .segment
        .decisions
        .iter()
        .map(|at| snap.decision(*at).unwrap())
        .map(|d| (d.to, matches!(d.actor, Actor::Person(_))))
        .collect();
    let want = [
        (Health::Quarantined, false),
        (Health::Recovering, true),
        (Health::Quarantined, false),
        (Health::Recovering, true),
        (Health::Healthy, true),
    ];
    assert!(history.ends_with(&want), "{history:?}");
    b.store.check_rebuild();
}

#[test]
fn trecho_curto_demais_espera_uma_pessoa() {
    let squeeze = squeeze(DIM, 4, &mut Rng::new(7));
    let mut b = Bench::new(4, 135);
    b.run(ALL, |_, step, _, z| {
        if step >= GOOD {
            squeeze(z)
        }
    });
    b.watch();
    // Medido junto com os bons de antes, o trecho pareceria bom. Não se mede.
    let some = StepRange {
        track: b.cameras[0].0.track(b.epoch),
        first: GOOD as u32 + 256,
        end: GOOD as u32 + 276,
    };
    let to = Health::Recovering;
    set_health(&*b.store, &b.clock, vec![some], to, "Ana", "será?").unwrap();
    assert_eq!(b.watch().pending_steps, 20);
    assert_eq!(b.share(0, GOOD as u32, Health::Recovering), 20.0 / 512.0);
}

#[test]
fn linha_de_base_errada_se_troca_e_se_reavalia() {
    // A linha de base de uma época saiu de um conjunto de referência variado, e a
    // câmera vê bem menos que ele.
    let squeeze = squeeze(DIM, 16, &mut Rng::new(6));
    let mut b = Bench::new(1, 140);
    b.run(4 * WINDOW, |_, _, _, z| squeeze(z));
    b.watch();
    assert!(
        b.share(0, 0, Health::Suspect) == 1.0,
        "{:?}",
        b.health(0, 0)
    );
    let source = b.cameras[0].0.source;
    let snap = b.store.snapshot();
    let g = snap.segments(b.epoch, Role::Shared).next().unwrap();
    let seen = snap.decision(g.segment.decisions[0]).unwrap().metrics;
    let baseline = Baseline {
        metrics: seen.unwrap(),
        windows: 1,
    };
    let space = (b.epoch, Role::Shared);
    set_baseline(&*b.store, space, Some(source), baseline, "Ana").unwrap();
    let why = "a câmera é fixa";
    reassess(&b.watchdog, &*b.store, &b.clock, space, source, "Ana", why).unwrap();
    assert_eq!(b.share(0, 0, Health::Healthy), 1.0, "{:?}", b.health(0, 0));
}

#[test]
fn bloco_ilegivel_vai_para_a_quarentena_e_nao_segura_os_outros() {
    let mut b = Bench::new(1, 150);
    b.run(3 * WINDOW, |_, _, _, _| {});
    let track = b.cameras[0].0.track(b.epoch);
    let snap = b.store.snapshot();
    let bad = *snap.block_at(track, 160).unwrap();
    b.store.corrupt(bad.block.addr.block);
    assert_eq!(b.watch().pending_steps, 0);
    let (health, why) = b.health(0, 0);
    assert!(why.has(Reason::Unreadable));
    let want = [
        (Health::Healthy, 3 * WINDOW as u32 - 16),
        (Health::Quarantined, 16),
    ];
    assert_eq!(health, want);
}

/// A chave de uma trajetória se perdeu, um bloco é de versão que não se conhece, e o
/// disco falhou em outra: nenhuma pode parar a avaliação das demais, nem ser dada por
/// estragada. Um programa antigo em um banco novo não condena dado bom.
#[test]
fn jepa_0006_r12_sem_chave_ou_de_outra_versao_nao_e_estragado() {
    let mut b = Bench::new(4, 151);
    b.run(3 * WINDOW, |_, _, _, _| {});
    let snap = b.store.snapshot();
    let block = |c: usize| {
        let track = b.cameras[c].0.track(b.epoch);
        snap.block_at(track, 0).unwrap().block.addr.block
    };
    let (lost, failing, newer) = (block(0), block(1), block(3));
    let key = Error::KeyMissing(b.cameras[0].0.trajectory);
    b.store.refuse_reads(lost, Some(key));
    let io = Error::io("ler o shard", &std::io::Error::other("setor ruim"));
    b.store.refuse_reads(failing, Some(io));
    let format = Error::Format("bloco da versão 9".into());
    b.store.refuse_reads(newer, Some(format));

    b.clock.advance_us(10_000_000);
    for _ in 0..2 {
        let e = b.watchdog.run_once(&*b.store).unwrap_err();
        assert_eq!(e.code(), "JEPA_E_IO");
        b.clock.advance_us(10_000_000);
    }
    let all = 3 * WINDOW as u32;
    let want = [(Health::Unknown, 16), (Health::Healthy, all - 16)];
    assert_eq!(b.health(0, 0).0, want, "só o bloco sem chave fica de fora");
    assert_eq!(
        b.health(3, 0).0,
        want,
        "só o bloco de outra versão fica de fora"
    );
    assert_eq!(b.health(1, 0).0, [(Health::Unknown, all)]);
    assert_eq!(b.health(2, 0).0, [(Health::Healthy, all)]);

    // O disco voltou: nada se perdeu, só atrasou.
    b.store.refuse_reads(failing, None);
    let waiting: Vec<_> = b
        .watch()
        .waiting
        .iter()
        .map(|w| (w.source, w.steps, w.why))
        .collect();
    assert_eq!(b.health(1, 0).0, [(Health::Healthy, all)]);
    let unread = |c: usize| (b.cameras[c].0.source, 16, Wait::Unreadable);
    assert_eq!(waiting, [unread(0), unread(3)]);

    // Voltou a chave, e o programa novo: o vigia que recomeça avalia o que faltava.
    b.store.refuse_reads(lost, None);
    b.store.refuse_reads(newer, None);
    b.watchdog = Watchdog::new(config(), std::sync::Arc::new(b.clock.clone()));
    assert_eq!(b.watch().pending_steps, 0);
    assert_eq!(b.share(0, 0, Health::Healthy), 1.0);
    assert_eq!(b.share(3, 0, Health::Healthy), 1.0);
}

/// A janela global guarda vetores de cada fonte por um tempo. Os de trajetória
/// apagada saem na ronda seguinte.
#[test]
fn apagar_tira_os_vetores_da_memoria_do_vigia() {
    const MARK: f32 = 12_345.678;
    let mut b = Bench::new(2, 152);
    b.run(2 * WINDOW, |c, _, _, z| {
        if c == 0 {
            z.chunks_exact_mut(DIM).for_each(|v| v[0] = MARK);
        }
    });
    b.watch();
    let memory = |b: &Bench| format!("{:?}", b.watchdog).contains(&format!("{MARK:?}"));
    assert!(memory(&b), "o teste precisa achar a marca antes");
    b.store.erase(b.cameras[0].0.trajectory);
    b.watchdog.run_once(&*b.store).unwrap();
    assert!(!memory(&b));
}

/// Apagada no meio de uma ronda, depois de o vigia já ter visto que havia o que
/// avaliar: a ronda segue com as outras e nada é decidido sobre ela.
#[test]
fn apagar_no_meio_da_ronda() {
    let mut b = Bench::new(2, 153);
    b.run(3 * WINDOW, |_, _, _, _| {});
    b.store.stick(true);
    std::thread::scope(|s| {
        let round = s.spawn(|| b.watchdog.run_once(&*b.store));
        // A leitura do primeiro bloco está presa, e o retrato da ronda já foi tirado.
        std::thread::sleep(std::time::Duration::from_millis(50));
        b.store.erase(b.cameras[0].0.trajectory);
        b.store.stick(false);
        round.join().unwrap().unwrap();
    });
    b.watch();
    let all = 3 * WINDOW as u32;
    assert_eq!(b.health(1, 0).0, [(Health::Healthy, all)]);
    assert_eq!(b.health(0, 0).0, []);
    b.store.check_rebuild();
}

#[test]
fn jepa_0006_r6_vigia_travado_nao_segura_a_gravacao() {
    let mut b = Bench::new(2, 160);
    b.run(2 * WINDOW, |_, _, _, _| {});
    b.store.stick(true);
    let idle = Watchdog::new(config(), std::sync::Arc::new(b.clock.clone()));
    let pause = std::time::Duration::from_millis(1);
    let watchdog = std::mem::replace(&mut b.watchdog, idle);
    let worker = WatchdogWorker::start(watchdog.into(), b.store.clone(), pause).unwrap();
    // O vigia está preso em uma leitura, e as câmeras continuam gravando.
    b.run(4 * WINDOW, |_, _, _, _| {});
    assert_eq!(worker.status().rounds, 0);
    assert_eq!(b.share(0, 0, Health::Unknown), 1.0);
    b.store.stick(false);
    while b.share(0, 0, Health::Unknown) > 0.0 || b.share(1, 0, Health::Unknown) > 0.0 {
        assert!(worker.status().error.is_none());
        std::thread::sleep(pause);
    }
    worker.join();
    assert_eq!(b.share(0, 0, Health::Healthy), 1.0);
}

#[test]
fn jepa_0006_r9_os_lotes_que_usaram_o_trecho_sao_achados() {
    let mut b = Bench::new(2, 170);
    b.run(2 * WINDOW, |_, _, _, _| {});
    b.watch();
    let of = |c: usize, first, end| StepRange {
        track: b.cameras[c].0.track(b.epoch),
        first,
        end,
    };
    for (batch, ranges) in [
        (0, vec![of(0, 0, 16), of(1, 32, 48)]),
        (1, vec![of(1, 100, 116)]),
        (2, vec![of(0, 90, 106)]),
    ] {
        let d = Delivery {
            run: [7; 16],
            first_batch: batch,
            batches: 1,
            catalog: b.store.snapshot().lsn(),
            ranges,
        };
        b.store
            .with(|x| x.push(Event::ReplayDelivered(d.clone())))
            .unwrap();
    }
    let late = vec![of(0, 96, 128)];
    let to = Health::Quarantined;
    set_health(&*b.store, &b.clock, late, to, "Ana", "lente suja").unwrap();
    let snap = b.store.snapshot();
    let batches = |r| -> Vec<u64> {
        let found = snap.deliveries_using(&*b.store, &r).unwrap();
        found.iter().map(|d| d.first_batch).collect()
    };
    assert_eq!(batches(of(0, 96, 128)), [2]);
    assert_eq!(batches(of(0, 0, 200)), [0, 2]);
    assert_eq!(batches(of(1, 48, 100)), [0u64; 0]);
}

#[test]
fn jepa_0006_r10_a_segunda_janela_nao_passa_por_cima_da_pessoa() {
    let squeeze = squeeze(DIM, 4, &mut Rng::new(8));
    let mut b = Bench::new(4, 180);
    b.run(GOOD, |_, _, _, _| {});
    b.run(WINDOW, |_, _, _, z| squeeze(z));
    b.watchdog.run_once(&*b.store).unwrap();
    // A primeira janela ruim só levanta suspeita, e a pessoa olha uma câmera.
    let range = |c: usize| StepRange {
        track: b.cameras[c].0.track(b.epoch),
        first: GOOD as u32,
        end: (GOOD + WINDOW) as u32,
    };
    let of = |b: &Bench, r: StepRange| -> Vec<Health> {
        let snap = b.store.snapshot();
        let all = snap.segments_in(r.track, r.first..r.end);
        all.map(|g| g.segment.health).collect()
    };
    let (mine, other) = (range(0), range(1));
    assert_eq!(of(&b, mine), [Health::Suspect]);
    let to = Health::Healthy;
    set_health(&*b.store, &b.clock, vec![mine], to, "Ana", "é neblina").unwrap();
    // A segunda põe as duas em quarentena, menos o que ela já decidiu.
    b.run(WINDOW, |_, _, _, z| squeeze(z));
    b.watchdog.run_once(&*b.store).unwrap();
    assert_eq!(of(&b, mine), [Health::Healthy]);
    assert_eq!(of(&b, other), [Health::Quarantined]);
}
