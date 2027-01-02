//! Fontes que param cedo: um vídeo curto em cada uma. Têm de chegar ao treino, e não
//! podem ser a porta por onde um colapso entra.

mod comum;
use comum::*;
use jepa_catalog::*;
use jepa_ingest::watchdog::*;
use jepa_testkit::Rng;
use jepa_types::*;

/// O mínimo para medir sozinho são 4 × 64 vetores: 64 passos.
const ALONE: usize = 64;

fn settle(b: &Bench) -> WatchdogReport {
    let mut r = b.watchdog.run_once(&*b.store).unwrap();
    for _ in 0..4 {
        b.clock.advance_us(6_000_000);
        r = b.watchdog.run_once(&*b.store).unwrap();
    }
    r
}

/// Põe mais `n` câmeras, cada uma com um vídeo de `steps` passos, e devolve o número da
/// primeira.
fn videos(b: &mut Bench, n: usize, steps: usize, spoil: impl Fn(&mut Rng, &mut Vec<f32>)) -> usize {
    let first = b.cameras.len();
    for i in first..first + n {
        let mut c = b.store.camera(&format!("vídeo {i}"));
        let mut scene = Scene::new(b.encoder.dim, b.rng.fork());
        let all: Vec<StepInput> = (0..steps)
            .map(|_| {
                let mut z = b.encoder.encode(&scene.next());
                spoil(&mut b.rng, &mut z);
                input(&z)
            })
            .collect();
        b.store.record(b.epoch, &mut c, &all);
        b.cameras.push((c, scene));
    }
    first
}

/// Passos dos vídeos `which`, por estado.
fn steps_in(b: &Bench, which: std::ops::Range<usize>, h: Health) -> u32 {
    which
        .flat_map(|c| b.health(c, 0).0)
        .filter(|(x, _)| *x == h)
        .map(|(_, n)| n)
        .sum()
}

#[test]
fn jepa_0006_r11_videos_curtos_de_fontes_diferentes_chegam_ao_treino() {
    for (n, steps) in [(40, 10), (7, 16), (100, 5), (3, 60)] {
        let mut b = Bench::new(0, 200 + n as u64);
        videos(&mut b, n, steps, |_, _| {});
        let r = settle(&b);
        assert_eq!((r.pending_steps, r.waiting.len()), (0, 0), "{n} de {steps}");
        for c in 0..n {
            assert_eq!(b.share(c, 0, Health::Healthy), 1.0, "{n} de {steps}: {c}");
        }
        b.store.check_rebuild();
    }
}

#[test]
fn jepa_0006_r11_colapso_em_videos_curtos_nao_passa() {
    for rank in [1, 2, 4, 8, 16] {
        // Todos depois do colapso, e nada bom no banco.
        let bad = squeeze(DIM, rank, &mut Rng::new(rank as u64));
        let mut b = Bench::new(0, 300 + rank as u64);
        videos(&mut b, 40, 10, |_, z| bad(z));
        settle(&b);
        let out = steps_in(&b, 0..40, Health::Quarantined);
        assert_eq!(out, 400, "posto {rank}");
        assert!(b.health(3, 0).1.has(Reason::LowRank));
    }
    let same: Vec<f32> = (0..DIM).map(|i| (i as f32).sin()).collect();
    let mut b = Bench::new(0, 310);
    videos(&mut b, 40, 10, |rng, z| {
        let all = z.iter_mut().zip(same.iter().cycle());
        all.for_each(|(z, s)| *z = s + 1e-3 * rng.normal() as f32);
    });
    settle(&b);
    assert_eq!(steps_in(&b, 0..40, Health::Quarantined), 400);
    assert!(b.health(3, 0).1.has(Reason::ConstantOutput));
}

/// O colapso começa quando já há muita coisa boa no banco, e só chegam poucos passos
/// dele. Somados aos bons, pareceriam bons.
#[test]
fn jepa_0006_r11_o_que_ja_foi_aprovado_nao_esconde_o_colapso() {
    for rank in [1, 2, 4] {
        let bad = squeeze(DIM, rank, &mut Rng::new(rank as u64));
        for n in [1, 2, 4] {
            let mut b = Bench::new(3, 320 + (rank * n) as u64);
            b.run(6 * 128, |_, _, _, _| {});
            settle(&b);
            let first = videos(&mut b, n, 12, |_, z| bad(z));
            let r = settle(&b);
            assert_eq!(r.pending_steps, 0);
            let out = steps_in(&b, first..first + n, Health::Quarantined);
            assert_eq!(out, 12 * n as u32, "posto {rank}, {n} vídeos");
            assert_eq!(steps_in(&b, 0..3, Health::Quarantined), 0);

            // Com o *encoder* consertado, voltam a passar.
            let first = videos(&mut b, n, 16, |_, _| {});
            assert_eq!(settle(&b).pending_steps, 0);
            let out = steps_in(&b, first..first + n, Health::Quarantined);
            assert_eq!(out, 0, "{n} vídeos bons");
        }
    }
}

/// Um vídeo só, num banco vazio: não há com que comparar, e o vigia diz quanto falta.
/// O que falta pode vir de outra fonte.
#[test]
fn jepa_0006_r11_sem_comparacao_espera_e_diz_quanto_falta() {
    let mut b = Bench::new(0, 330);
    videos(&mut b, 1, 20, |_, _| {});
    let r = settle(&b);
    let source = b.cameras[0].0.source;
    let want = Waiting {
        space: (b.epoch, Role::Shared),
        source,
        steps: 20,
        vectors: 80,
        missing: ALONE as u64 - 20,
        why: Wait::Short,
    };
    assert_eq!((r.waiting, r.pending_steps), (vec![want], 20));
    assert_eq!(b.share(0, 0, Health::Unknown), 1.0);

    videos(&mut b, 1, ALONE - 20, |_, _| {});
    let r = settle(&b);
    assert_eq!(r.pending_steps, 0, "{r:?}");
    assert_eq!(steps_in(&b, 0..2, Health::Healthy), ALONE as u32);

    // Agora há com que comparar: um vídeo sozinho já não espera.
    videos(&mut b, 1, 20, |_, _| {});
    assert_eq!(settle(&b).pending_steps, 0);
    assert_eq!(b.share(2, 0, Health::Healthy), 1.0);
    // Dois passos dizem pouco do *encoder*: passam com a marca.
    videos(&mut b, 1, 2, |_, _| {});
    assert_eq!(settle(&b).pending_steps, 0);
    let (health, why) = b.health(3, 0);
    assert_eq!(health, [(Health::Suspect, 2)]);
    assert!(why.has(Reason::FewDistinct));
    b.store.check_rebuild();
}

/// O *encoder* estraga no fim de uma gravação longa, e ela para logo depois. Medido
/// junto com os passos de antes, o fim pareceria bom.
#[test]
fn jepa_0006_r11_fim_estragado_de_gravacao_longa_nao_passa() {
    for rank in [1, 2, 4] {
        for (tail, cameras) in [(2, 1), (3, 1), (12, 1), (12, 4), (40, 2)] {
            let bad = squeeze(DIM, rank, &mut Rng::new(rank as u64));
            let good = 6 * 128;
            let mut b = Bench::new(cameras, 350 + tail as u64);
            b.run(good + tail, |_, step, _, z| {
                if step >= good {
                    bad(z)
                }
            });
            assert_eq!(settle(&b).pending_steps, 0);
            let name = format!("posto {rank}, {tail} passos de {cameras}");
            for c in 0..cameras {
                let out = b.share(c, good as u32, Health::Quarantined);
                assert_eq!(out, 1.0, "{name}: {:?}", b.health(c, good as u32));
                assert_eq!(
                    b.health(c, 0).0.last(),
                    Some(&(Health::Quarantined, tail as u32)),
                    "{name}"
                );
            }
        }
    }
}

/// Um vídeo curto por vez, com um colapso que poucos vetores não mostram: cada um passa
/// com a marca, e quando somam o bastante saem todos. Se o *encoder* é bom, ficam todos
/// bons.
#[test]
fn jepa_0006_r11_o_que_passou_com_a_marca_volta_a_ser_julgado() {
    for rank in [DIM, 16, 8] {
        let bad = squeeze(DIM, rank, &mut Rng::new(rank as u64));
        let mut b = Bench::new(3, 370 + rank as u64);
        b.run(6 * 128, |_, _, _, _| {});
        settle(&b);
        let mut passed = 0;
        for i in 0..40 {
            let c = videos(&mut b, 1, 3, |_, z| {
                if rank < DIM {
                    bad(z)
                }
            });
            let r = settle(&b);
            let (health, why) = b.health(c, 0);
            if rank == DIM {
                assert_eq!(r.pending_steps, 0);
            }
            // Nunca sai `healthy` por conta própria.
            if health == [(Health::Healthy, 3)] {
                assert!(i >= 5, "{i}: {why:?}");
            }
            passed += u32::from(health == [(Health::Suspect, 3)]);
        }
        let of = |h| steps_in(&b, 3..43, h);
        let (good, marked) = (of(Health::Healthy), of(Health::Suspect));
        if rank == DIM {
            assert!(good >= 90 && good + marked == 120, "{good} e {marked}");
        } else {
            assert_eq!(good, 0, "posto {rank}");
            // Entram com a marca, no máximo, os primeiros, até somarem 64 vetores.
            assert!(
                passed <= 6 && marked == 0,
                "posto {rank}: {passed} e {marked}"
            );
        }
        b.store.check_rebuild();
    }
}

/// O que entrou com a marca é julgado junto com o que chega depois, ainda que o novo já
/// baste sozinho: não fica para trás.
#[test]
fn jepa_0006_r11_o_marcado_sai_com_os_que_mostram_o_colapso() {
    let bad = squeeze(DIM, 16, &mut Rng::new(16));
    for collapsed in [true, false] {
        let mut b = Bench::new(3, 380);
        b.run(6 * 128, |_, _, _, _| {});
        settle(&b);
        let spoil = |_: &mut Rng, z: &mut Vec<f32>| {
            if collapsed {
                bad(z)
            }
        };
        let one = videos(&mut b, 1, 3, spoil);
        settle(&b);
        assert_eq!(b.health(one, 0).0, [(Health::Suspect, 3)]);
        videos(&mut b, 20, 10, spoil);
        settle(&b);
        let want = if collapsed {
            Health::Quarantined
        } else {
            Health::Healthy
        };
        assert_eq!(steps_in(&b, one..one + 21, want), 203);
    }
}

/// Cena parada não é colapso, nem curta. E fonte só com buracos de captura não
/// espera para sempre.
#[test]
fn cena_parada_curta_nao_vai_para_a_quarentena() {
    for (n, steps) in [(1, 10), (5, 30), (40, 12)] {
        let mut b = Bench::new(3, 360 + n as u64);
        b.run(6 * 128, |_, _, _, _| {});
        settle(&b);
        let first = b.cameras.len();
        for i in 0..n {
            let mut c = b.store.camera(&format!("parada {i}"));
            let mut scene = Scene::new(b.encoder.dim, b.rng.fork());
            let all: Vec<StepInput> = (0..steps)
                .map(|_| input(&b.encoder.encode(&scene.still())))
                .collect();
            b.store.record(b.epoch, &mut c, &all);
            b.cameras.push((c, scene));
        }
        assert_eq!(settle(&b).pending_steps, 0);
        let out = steps_in(&b, first..first + n, Health::Quarantined);
        assert_eq!(out, 0, "{n} de {steps}: {:?}", b.health(first, 0));
        assert!(b.health(first, 0).1.has(Reason::StillScene));
    }
}

/// Um vídeo estranho no meio de bons não leva os outros.
#[test]
fn cada_curta_responde_pelo_que_e_so_dela() {
    let mut b = Bench::new(0, 340);
    videos(&mut b, 30, 10, |_, _| {});
    let loud = videos(&mut b, 1, 10, |_, z| z.iter_mut().for_each(|x| *x *= 50.0));
    let broken = videos(&mut b, 1, 10, |_, z| z[3] = f32::NAN);
    settle(&b);
    assert_eq!(b.health(loud, 0).0, [(Health::Quarantined, 10)]);
    assert!(b.health(loud, 0).1.has(Reason::NormShift));
    assert_eq!(b.health(broken, 0).0, [(Health::Quarantined, 10)]);
    assert!(b.health(broken, 0).1.has(Reason::NonFinite));
    assert_eq!(steps_in(&b, 0..30, Health::Healthy), 300);
}

/// Muitos bancos bons, com vídeos de todo tamanho: quantos passos bons ficam de fora?
#[test]
fn videos_bons_quase_nunca_sao_barrados() {
    let (mut all, mut out, mut marked) = (0, 0, 0);
    for seed in 0..60 {
        let mut b = Bench::new(0, 1000 + seed);
        let mut rng = Rng::new(seed);
        for _ in 0..3 {
            let (n, steps) = (1 + rng.index(30), 2 + rng.index(40));
            videos(&mut b, n, steps, |_, _| {});
            settle(&b);
        }
        let n = b.cameras.len();
        out += steps_in(&b, 0..n, Health::Quarantined);
        marked += steps_in(&b, 0..n, Health::Suspect);
        all += b.cameras.iter().map(|c| c.0.next).sum::<u32>();
    }
    println!("{all} passos bons: {out} barrados, {marked} marcados");
    assert_eq!(out, 0);
    assert!(marked * 50 < all, "{marked} de {all}");
}

/// Quantos passos bastam para separar um *encoder* bom de um ruim, comparando com
/// trechos bons do mesmo tamanho.
#[test]
#[ignore = "medida, não teste"]
fn medir_o_piso() {
    for steps in [1, 2, 3, 5, 7, 8, 12] {
        let mut line = format!("{steps:3} passos:");
        for rank in [64, 1, 2, 4, 8, 16] {
            let mut n = [0; 4];
            for seed in 0..100 {
                let mut b = Bench::new(3, 5000 + seed);
                b.run(6 * 128, |_, _, _, _| {});
                settle(&b);
                let bad = squeeze(DIM, rank, &mut Rng::new(seed));
                let v = videos(&mut b, 1, steps, |_, z| {
                    if rank < 64 {
                        bad(z)
                    }
                });
                settle(&b);
                n[match b.health(v, 0).0[0].0 {
                    Health::Healthy => 0,
                    Health::Suspect => 1,
                    Health::Quarantined => 2,
                    _ => 3,
                }] += 1;
            }
            line += &format!("  posto {rank}: {n:?}");
        }
        println!("{line}");
    }
}

/// Com vetores de tamanho de verdade: o que acontece com vídeos de 10 passos, e quanto
/// o vigia demora.
#[test]
#[ignore = "medida, não teste"]
fn medir_em_tamanho_real() {
    const REAL: usize = 384;
    for rank in [REAL, 4, 12, 32, 64, 128] {
        let bad = squeeze(REAL, rank, &mut Rng::new(rank as u64));
        let mut b = Bench::sized(0, 400, REAL, WatchdogConfig::default());
        let bad = |_: &mut Rng, z: &mut Vec<f32>| {
            if rank < REAL {
                bad(z)
            }
        };
        let good = |_: &mut Rng, _: &mut Vec<f32>| {};
        let count = |b: &Bench, from: usize, to: usize| {
            let all = [
                Health::Healthy,
                Health::Suspect,
                Health::Quarantined,
                Health::Unknown,
            ];
            all.map(|h| steps_in(b, from..to, h))
        };
        videos(&mut b, 120, 10, bad);
        settle(&b);
        let first = count(&b, 0, 120);
        // E em um banco que já tem coisa boa: um vídeo só, e vinte.
        let mut b = Bench::sized(0, 401, REAL, WatchdogConfig::default());
        videos(&mut b, 60, 10, good);
        settle(&b);
        let t = std::time::Instant::now();
        let one = videos(&mut b, 1, 10, bad);
        settle(&b);
        let twenty = videos(&mut b, 20, 10, bad);
        settle(&b);
        println!(
            "posto {rank}: 120 vídeos em banco vazio {first:?}; em banco com dado bom, um {:?}, vinte {:?}, em {:?}",
            count(&b, one, twenty),
            count(&b, twenty, twenty + 20),
            t.elapsed()
        );
    }
}
