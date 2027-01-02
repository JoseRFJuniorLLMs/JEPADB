//! Requisitos que só se provam com o banco inteiro na mão.

use jepa_catalog::*;
use jepa_engine::{Engine, NewBlock, Options};
use jepa_format::{BlockBuilder, BlockSpec};
use jepa_testkit::{Machine, World, WorldSpec};
use jepa_types::*;
use std::path::{Path, PathBuf};

const DIR: &str = "/banco";

fn spec() -> EpochSpec {
    let encoder = EncoderId {
        weights_sha256: [1; 32],
        license: "MIT".into(),
        ema_of: None,
    };
    EpochSpec {
        context_encoder: encoder.clone(),
        target_encoder: encoder,
        preprocess_sha256: [2; 32],
        normalization: Normalization::None,
        latent_dim: 8,
        grid: (4, 4),
        tubelet: (1, 16, 16),
        dtype: Dtype::F16,
        metric: Metric::Cosine,
        lossy_allowed: false,
    }
}

fn open(m: &Machine) -> Result<Engine> {
    let options = Options {
        background: false,
        checkpoint_every: 3,
        ..Options::default()
    };
    Engine::open(m.env(), Path::new(DIR), options).map(|(e, _)| e)
}

/// Um banco com 12 blocos de 4 passos, em claro e cifrados, e o que ele responde a
/// cada um.
fn bank(m: &Machine) -> Vec<(BlockRef, Vec<StepData>)> {
    let db = open(m).unwrap();
    let (epoch, tracks) = db
        .update(|d| {
            let epoch = d.epoch("congelada", &spec())?;
            d.push(Event::EpochChecked(EpochCheck {
                epoch,
                passed: true,
                reasons: Reasons::default(),
                references: vec![(Role::Shared, Metrics::default())],
                actor: Actor::Person("teste".into()),
                note: String::new(),
            }))?;
            let mut tracks = Vec::new();
            for without_people in [true, false] {
                let source = d.source(&SourceSpec {
                    name: format!("fonte {without_people}"),
                    domain: "teste".into(),
                    without_people,
                })?;
                let t = d.trajectory(&TrajectorySpec {
                    source,
                    key: "a".into(),
                    origin: Origin::Observed,
                    media: None,
                })?;
                tracks.push((t, d.writer(t)?));
            }
            Ok((epoch, tracks))
        })
        .unwrap();
    let world = World::new(
        WorldSpec {
            latent_dim: 8,
            trajectories: 2,
            steps: (24, 24),
            ..WorldSpec::default()
        },
        3,
    );
    let mut out = Vec::new();
    for (i, (t, token)) in tracks.into_iter().enumerate() {
        for group in world.trajectory(i).steps.chunks(4).enumerate() {
            let mut b = BlockBuilder::new(BlockSpec {
                block: BlockId::new(1, [(i * 10 + group.0) as u8; 10]),
                trajectory: t,
                first_step: group.0 as u32 * 4,
                action_dim: jepa_testkit::ACTION_DIM as u16,
                ..BlockSpec::new(epoch, &spec(), Role::Shared)
            })
            .unwrap();
            group
                .1
                .iter()
                .for_each(|s| b.push(&s.to_input(Dtype::F16)).unwrap());
            let block = match db.cipher(t).unwrap() {
                Some(c) => b.finish_sealed(&*c, &*m.env().entropy),
                None => b.finish(),
            };
            let new = NewBlock {
                block: block.unwrap(),
                writer_token: token,
            };
            let done = db.commit(vec![new]).remove(0).unwrap();
            let steps = db.read_steps(&done.block, done.block.steps(), Want::ALL);
            out.push((done.block, steps.unwrap()));
        }
    }
    db.close().unwrap();
    out
}

fn same(db: &Engine, all: &[(BlockRef, Vec<StepData>)]) {
    for (b, want) in all {
        assert_eq!(&db.read_steps(b, b.steps(), Want::ALL).unwrap(), want);
    }
}

fn of(m: &Machine, folder: &str) -> Vec<PathBuf> {
    let all = m.disk.files().into_iter().map(|f| f.0);
    all.filter(|p| p.starts_with(Path::new(DIR).join(folder)))
        .collect()
}

/// Só o log decide o que existe. Sem nada do que se deriva dele, o banco volta
/// igual. E arquivos de blocos com dado bom, que nenhum evento nomeia, não existem.
#[test]
fn jepa_0000_r1_so_o_log_decide_o_que_existe() {
    let m = Machine::new(1);
    let all = bank(&m);
    let state = open(&m).unwrap().snapshot().state_hash();
    let derived = of(&m, "catalogo");
    assert!(!derived.is_empty());
    for p in &derived {
        m.env().fs.remove_file(p).unwrap();
    }
    let db = open(&m).unwrap();
    assert_eq!(db.snapshot().state_hash(), state);
    same(&db, &all);

    let other = Machine::new(2);
    drop(open(&other).unwrap());
    for p in of(&m, "shards") {
        let bytes = m.disk.peek(&p).unwrap();
        if !bytes.is_empty() {
            other.env().publish(&p, &bytes).unwrap();
        }
    }
    let db = open(&other).unwrap();
    assert_eq!(db.snapshot().blocks().count(), 0);
    for (b, _) in &all {
        assert!(db.read_steps(b, b.steps(), Want::ALL).is_err());
    }
}

/// Cada bloco se lê sozinho: com todos os outros apagados do arquivo, ele responde
/// igual, a começar do primeiro passo dele.
#[test]
fn jepa_0003_r4_cada_bloco_se_le_sem_os_outros() {
    let m = Machine::new(3);
    let all = bank(&m);
    let shards = of(&m, "shards");
    for (alone, want) in &all {
        let copy = Machine::new(4);
        for (p, _) in m.disk.files() {
            let mut bytes = m.disk.peek(&p).unwrap();
            for (b, _) in all.iter().filter(|(b, _)| b != alone) {
                if shards.contains(&p) && p.to_string_lossy().contains(&b.addr.shard.to_string()) {
                    let at = b.addr.offset as usize;
                    bytes[at..at + b.addr.len as usize].fill(0);
                }
            }
            copy.env().create_dir(p.parent().unwrap()).unwrap();
            copy.env().publish(&p, &bytes).unwrap();
        }
        let db = open(&copy).unwrap();
        for (b, _) in &all {
            let got = db.read_steps(b, b.steps(), Want::ALL);
            match b == alone {
                true => assert_eq!(&got.unwrap(), want),
                false => assert!(got.is_err(), "{b:?}"),
            }
        }
        // E passo a passo, de qualquer ponto.
        for (k, step) in alone.steps().zip(want) {
            let one = db.read_steps(alone, k..k + 1, Want::ALL).unwrap();
            assert_eq!(&one[..], std::slice::from_ref(step));
        }
    }
}

/// Um arquivo do HeraclitusDB na pasta do log não é lido, nem confundido com um
/// nosso: o banco recusa abrir, e não toca nele.
#[test]
fn jepa_0011_r2_arquivo_do_heraclitusdb_nao_abre() {
    let m = Machine::new(5);
    bank(&m);
    let logs = of(&m, "log");
    let first = logs
        .iter()
        .filter(|p| !p.to_string_lossy().contains("durable"))
        .min()
        .unwrap();
    // O cabeçalho de um segmento de lá começa com estas quatro letras.
    let mut theirs = b"HRKL".to_vec();
    theirs.resize(m.disk.peek(first).unwrap().len(), 7);
    m.env().publish(first, &theirs).unwrap();
    let e = open(&m).unwrap_err();
    let refused = ["JEPA_E_CORRUPT", "JEPA_E_FORMAT", "JEPA_E_UNSUPPORTED"];
    assert!(refused.contains(&e.code()), "{e}");
    assert_eq!(m.disk.peek(first).unwrap(), theirs);
}
