//! Os quatro casos da simulação S6 da SPEC-005, e as regras de uso.

mod comum;
use comum::*;
use jepa_catalog::adapter::*;
use jepa_catalog::*;
use jepa_types::*;

/// Acaso com semente, só para os testes.
struct Rng(u64);

impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let r = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        r * (std::f64::consts::TAU * self.uniform()).cos()
    }
    fn matrix(&mut self, n: usize) -> algebra::Mat {
        let v: Vec<f32> = (0..n * n).map(|_| self.normal() as f32).collect();
        algebra::Mat::from_f32(n, n, &v)
    }
}

const D: usize = 32;

/// Espaço com grupos e espectro decrescente, como no `simulacoes.py`.
fn world(rng: &mut Rng, n: usize) -> Vec<f64> {
    let mut centers = Rng(99);
    let centers: Vec<f64> = (0..40 * D).map(|_| centers.normal() * 2.0).collect();
    let mut out = Vec::with_capacity(n * D);
    for _ in 0..n {
        let c = (rng.u64() % 40) as usize;
        for j in 0..D {
            let spread = 3.0 / ((j + 1) as f64).sqrt();
            out.push(centers[c * D + j] + spread * rng.normal());
        }
    }
    out
}

fn through(x: &[f64], m: &algebra::Mat) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for r in x.chunks_exact(D) {
        let mut o = vec![0.0; D];
        for (v, row) in r.iter().zip((0..D).map(|i| m.row(i))) {
            algebra::axpy(&mut o, *v, row);
        }
        out.extend(o);
    }
    out
}

fn f32s(x: &[f64]) -> Vec<f32> {
    x.iter().map(|v| *v as f32).collect()
}

/// Ajusta e mede: devolve a avaliação de Procrustes e a de ridge.
fn measure(change: &dyn Fn(&[f64], &mut Rng) -> Vec<f64>) -> [AdapterEvaluation; 2] {
    let mut rng = Rng(7);
    let fit1 = world(&mut rng, 1500);
    let fit2 = change(&fit1, &mut rng);
    let test1 = world(&mut rng, 2000);
    let test2 = change(&test1, &mut rng);
    let (fit1, fit2, test1, test2) = (f32s(&fit1), f32s(&fit2), f32s(&test1), f32s(&test2));
    let v = |x| Vectors::new(D, x).unwrap();
    [AdapterKind::Procrustes, AdapterKind::Ridge { lambda: 1e-3 }].map(|kind| {
        let map = LinearMap::fit(kind, Metric::Cosine, v(&fit2), v(&fit1)).unwrap();
        let set = TestSet {
            domain: "rua".into(),
            new: v(&test2),
            old: v(&test1),
            queries: (0..100).collect(),
        };
        evaluate(&map, 10, 0.90, 0.70, &[set]).unwrap()
    })
}

#[test]
fn jepa_0005_r4_so_a_rotacao_pura_e_aceita() {
    let q = algebra::orthogonal_factor(&Rng(1).matrix(D));
    let stretch = {
        let mut r = Rng(2);
        let mut m = algebra::orthogonal_factor(&r.matrix(D));
        for i in 0..D {
            let s = (r.normal() * 0.5).exp();
            m.row_mut(i).iter_mut().for_each(|x| *x *= s);
        }
        q.t_mul(&m)
    };
    let h = Rng(3).matrix(D);
    let normalized = |x: &[f64]| -> Vec<f64> {
        x.chunks_exact(D)
            .flat_map(|r| {
                let n = algebra::dot(r, r).sqrt();
                r.iter().map(move |v| v / n).collect::<Vec<_>>()
            })
            .collect()
    };

    let pure = measure(&|x, _| through(x, &q));
    for e in &pure {
        assert_eq!(e.status(), AdapterStatus::Accepted, "{e:?}");
        assert!(e.domains[0].recall > 0.99);
    }
    let noisy = measure(&|x, rng| {
        let mut y = through(&normalized(x), &q);
        y.iter_mut()
            .for_each(|v| *v += 0.3 * rng.normal() / (D as f64).sqrt());
        y
    });
    let linear = measure(&|x, _| through(x, &stretch));
    let bent = measure(&|x, _| {
        let y: Vec<f64> = through(&normalized(x), &h)
            .iter()
            .map(|v| (v * 0.5).tanh())
            .collect();
        through(&y, &q)
    });
    for (name, two) in [("ruído", noisy), ("linear", linear), ("não linear", bent)] {
        for e in two {
            assert_ne!(e.status(), AdapterStatus::Accepted, "{name}: {e:?}");
            // O limiar antigo, só de cosseno, teria aprovado quase todos.
            assert!(e.cosine_p05 > 0.80, "{name}: {e:?}");
        }
    }
}

fn registered(w: &mut World, recalls: [f64; 2]) -> Result<AdapterId> {
    let (new, old) = (EpochId(2), EpochId(1));
    let set = w.snap.next_anchor_set();
    if w.snap.anchor_set(AnchorSetId(1)).is_none() {
        let anchors = (0..2u16)
            .flat_map(|d| {
                Split::ALL.map(|split| Anchor {
                    media: Media {
                        uri: format!("m/{d}/{split:?}"),
                        sha256: Some([d as u8; 32]),
                    },
                    domain: d,
                    split,
                })
            })
            .collect();
        w.apply(Event::AnchorSetPublished(AnchorSet {
            id: set,
            version: 1,
            name: "base".into(),
            domains: vec!["rua".into(), "casa".into()],
            anchors,
        }))?;
    }
    let id = w.snap.next_adapter();
    let domain = |name: &str, recall| DomainRecall {
        domain: name.into(),
        queries: 100,
        recall,
    };
    w.apply(Event::AdapterRegistered {
        id,
        spec: AdapterSpec {
            query: (new, Role::Shared),
            index: (old, Role::Shared),
            kind: AdapterKind::Procrustes,
            anchors: (AnchorSetId(1), 1),
            evaluation: AdapterEvaluation {
                k: 10,
                domains: vec![domain("rua", recalls[0]), domain("casa", recalls[1])],
                cosine_p05: 0.99,
                min_recall: 0.90,
                degraded_recall: 0.70,
            },
        },
        matrix: vec![0.0, 1.0, 1.0, 0.0],
    })?;
    Ok(id)
}

#[test]
fn jepa_0005_r3_r6_sem_adaptador_e_erro_e_dois_nao_se_compoem() {
    let mut w = World::default();
    let (e1, e2) = (w.active_epoch(1, 2), w.active_epoch(2, 2));
    let (new, old) = ((e2, Role::Shared), (e1, Role::Shared));
    let go = |w: &World, p| w.snap.route(new, old, p).map(|r| format!("{r:?}"));
    for p in [
        CrossEpoch::Refuse,
        CrossEpoch::Accepted,
        CrossEpoch::Degraded,
    ] {
        assert_eq!(go(&w, p).unwrap_err().code(), "JEPA_E_SPACE_MISMATCH");
        assert!(matches!(w.snap.route(new, new, p), Ok(Route::SameSpace)));
    }
    // Um assunto ruim basta: a média de 0,99 e 0,75 esconderia o segundo.
    registered(&mut w, [0.99, 0.75]).unwrap();
    assert!(go(&w, CrossEpoch::Accepted).is_err());
    assert!(go(&w, CrossEpoch::Degraded).unwrap().contains("Degraded"));
    registered(&mut w, [0.99, 0.10]).unwrap();
    let id = registered(&mut w, [0.95, 0.91]).unwrap();
    assert!(go(&w, CrossEpoch::Refuse).is_err(), "o padrão continua");
    let Ok(Route::Adapted {
        adapter, outdated, ..
    }) = w.snap.route(new, old, CrossEpoch::Accepted)
    else {
        panic!()
    };
    assert_eq!((adapter.id, outdated), (id, false));
    assert!(
        w.snap.route(old, new, CrossEpoch::Accepted).is_err(),
        "só de ida"
    );

    let Event::AdapterRegistered { matrix, .. } = read_event(&w.log, adapter.at).unwrap() else {
        panic!()
    };
    let map = LinearMap::new(2, 2, Metric::Cosine, matrix).unwrap();
    let q = Query {
        space: new,
        via: None,
        vector: vec![3.0, 4.0],
    };
    let a = adapter.adapt(&map, &q).unwrap();
    assert_eq!((a.space, a.via), (old, Some(id)));
    assert!((a.vector[0] - 0.8).abs() < 1e-6 && (a.vector[1] - 0.6).abs() < 1e-6);
    for bad in [
        a.clone(),
        Query {
            space: old,
            ..q.clone()
        },
    ] {
        let e = adapter.adapt(&map, &bad).unwrap_err();
        assert_eq!(e.code(), "JEPA_E_SPACE_MISMATCH");
    }
}

#[test]
fn medida_sem_todos_os_assuntos_nao_registra() {
    let mut w = World::default();
    w.active_epoch(1, 2);
    w.active_epoch(2, 2);
    registered(&mut w, [0.95, 0.95]).unwrap();
    let Event::AdapterRegistered {
        mut spec, matrix, ..
    } = read_event(
        &w.log,
        EventRef {
            lsn: w.snap.lsn(),
            index: 0,
        },
    )
    .unwrap()
    else {
        panic!()
    };
    let id = w.snap.next_adapter();
    let full = spec.evaluation.domains.clone();
    for domains in [vec![], full[..1].to_vec(), vec![full[0].clone(); 2]] {
        spec.evaluation.domains = domains;
        let ev = Event::AdapterRegistered {
            id,
            spec: spec.clone(),
            matrix: matrix.clone(),
        };
        assert_eq!(w.apply(ev).unwrap_err().code(), "JEPA_E_INVALID");
    }
}
