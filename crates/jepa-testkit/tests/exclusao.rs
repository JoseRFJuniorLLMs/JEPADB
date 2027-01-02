//! Depois de apagar uma trajetória, nada dela sai: nem pela leitura, nem pela busca,
//! nem pelo replay, nem por uma troca de blocos, nem dos bytes que ficaram no disco,
//! nem do banco reaberto. E uma queda no meio não deixa meio apagado.

use jepa_catalog::*;
use jepa_engine::{Engine, Options};
use jepa_index_vector::{Allowed, IndexOptions, Query, Scope, VectorIndex};
use jepa_ingest::watchdog::set_health;
use jepa_ingest::{Ingest, IngestConfig, TrackSpec};
use jepa_replay::{ReplayPolicy, ReplayTable, Seed, SpaceKey};
use jepa_testkit::{crash_everywhere, CrashPlan, Fault, Machine, World, WorldSpec};
use jepa_testkit::{WorldTrajectory, ACTION_DIM};
use jepa_types::*;
use jepa_wal::{LogOptions, MasterKey};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

type Checked<T = ()> = std::result::Result<T, String>;

const DIR: &str = "/banco";
const STEPS: u32 = 24;
const WEIGHTS: [u8; 32] = [1; 32];

/// As quatro trajetórias: de gente (cifrada) ou não (em claro), a apagar ou não.
const PEOPLE: [bool; 4] = [true, true, false, false];
const GONE: [usize; 2] = [0, 2];
const STAYS: [usize; 2] = [1, 3];

fn world() -> &'static [WorldTrajectory] {
    static W: OnceLock<Vec<WorldTrajectory>> = OnceLock::new();
    W.get_or_init(|| {
        let spec = WorldSpec {
            latent_dim: 8,
            trajectories: 4,
            steps: (STEPS as usize, STEPS as usize),
            ..WorldSpec::default()
        };
        World::new(spec, 31).all()
    })
}

fn spec() -> EpochSpec {
    let encoder = EncoderId {
        weights_sha256: WEIGHTS,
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
        dtype: Dtype::F32,
        metric: Metric::Cosine,
        lossy_allowed: false,
    }
}

fn open(m: &Machine, master: bool) -> Result<Arc<Engine>> {
    let options = Options {
        master_key: master.then(|| MasterKey::new([3; 32])),
        log: LogOptions {
            segment_max_bytes: 6_000,
        },
        storage: jepa_storage::Options {
            shard_max_bytes: 20_000,
            ..jepa_storage::Options::default()
        },
        checkpoint_every: 4,
        background: false,
        ..Options::default()
    };
    Engine::open(m.env(), Path::new(DIR), options).map(|(e, _)| Arc::new(e))
}

/// O que o teste sabe do banco sem perguntar a ele.
#[derive(Debug, Clone, Copy)]
struct Scene {
    epoch: EpochId,
    tracks: [TrajectoryId; 4],
}

impl Scene {
    fn track(&self, i: usize) -> TrackKey {
        TrackKey {
            epoch: self.epoch,
            role: Role::Shared,
            trajectory: self.tracks[i],
        }
    }
    fn space(&self) -> SpaceKey {
        SpaceKey {
            epoch: self.epoch,
            role: Role::Shared,
        }
    }
}

fn media(i: usize) -> String {
    format!("file:///gravacoes/consulta-{i}.mp4")
}

/// Repetir acha os mesmos.
fn setup(db: &Engine) -> Result<Scene> {
    db.update(|d| {
        let epoch = d.epoch("encoder congelado", &spec())?;
        if d.snapshot().writable(epoch, Role::Shared).is_err() {
            d.push(Event::EpochChecked(EpochCheck {
                epoch,
                passed: true,
                reasons: Reasons::default().with(Reason::Passed),
                references: vec![(Role::Shared, Metrics::default())],
                actor: Actor::Person("teste".into()),
                note: String::new(),
            }))?;
        }
        let mut tracks = [TrajectoryId(0); 4];
        for (i, t) in tracks.iter_mut().enumerate() {
            let source = d.source(&SourceSpec {
                name: if PEOPLE[i] { "sala" } else { "bancada" }.into(),
                domain: "teste".into(),
                without_people: !PEOPLE[i],
            })?;
            *t = d.trajectory(&TrajectorySpec {
                source,
                key: format!("consulta-{i}"),
                origin: Origin::Observed,
                media: Some(Media {
                    uri: media(i),
                    sha256: None,
                }),
            })?;
        }
        Ok(Scene { epoch, tracks })
    })
}

fn key(bundle: BundleId) -> SignalKey {
    SignalKey {
        bundle,
        horizon: 1,
        mask_policy: "nenhuma".into(),
    }
}

/// Grava as quatro, aprova, anota e treina com elas.
fn fill(db: &Arc<Engine>, m: &Machine) -> Result<Scene> {
    let s = setup(db)?;
    let config = IngestConfig {
        max_block_steps: 5,
        ..IngestConfig::default()
    };
    let ingest = Ingest::new(db.clone(), m.env(), config)?;
    for (i, t) in s.tracks.iter().enumerate() {
        let out = ingest.writer(*t)?.track(&TrackSpec {
            action_dim: ACTION_DIM as u16,
            ..TrackSpec::new(s.epoch, Role::Shared, WEIGHTS)
        })?;
        let all = world()[i].steps.iter().map(|s| s.to_input(Dtype::F32));
        let ticket = out.submit(0, &all.collect::<Vec<_>>())?;
        ingest.flush();
        ticket.poll().expect("depois do flush há resposta")?;
    }
    let all = |i: usize| StepRange {
        track: s.track(i),
        first: 0,
        end: STEPS,
    };
    let ranges = (0..4).map(all).collect();
    set_health(&**db, &m.clock, ranges, Health::Healthy, "Ana", "teste")?;
    let bundle = db.update(|d| {
        let models = BundleSpec {
            predictor_sha256: Some([7; 32]),
            runtime_sha256: None,
            action_schema_sha256: None,
            critic_sha256: None,
            max_horizon: 1,
        };
        let b = d.bundle(s.epoch, &models)?;
        for i in 0..4 {
            d.push(Event::Annotated(Annotation {
                track: s.track(i),
                key: key(b),
                first_step: 0,
                signals: vec![Signal::NONE; STEPS as usize],
            }))?;
        }
        Ok(b)
    })?;
    let table = table(db, &s, Some(&key(bundle)))?;
    let batch = table.draw(Seed::from(1), 0, 64)?;
    db.update(|d| d.push(Event::ReplayDelivered(table.delivery([9; 16], &[batch])?)))?;
    Ok(s)
}

fn table(db: &Engine, s: &Scene, signals: Option<&SignalKey>) -> Result<ReplayTable> {
    let policy = ReplayPolicy::uniform(4, 1);
    ReplayTable::from_catalog(&db.snapshot(), db.log(), s.space(), policy, signals, &[])
}

fn index() -> VectorIndex {
    VectorIndex::new(IndexOptions {
        step_stride: 1,
        threads: 1,
    })
    .unwrap()
}

/// As trajetórias que a busca acha com o vetor de um passo de `i`, sem filtro
/// nenhum e com o filtro de sempre.
fn found(db: &Engine, ix: &mut VectorIndex, s: &Scene, i: usize) -> Checked<Vec<TrajectoryId>> {
    let e = |e: Error| e.to_string();
    let snap = db.snapshot();
    ix.catch_up(&snap, db.log(), db).map_err(e)?;
    let scene = &world()[i].steps[7].latents;
    let mean: Vec<f32> = (0..8)
        .map(|k| scene.iter().skip(k).step_by(8).sum::<f32>() / 16.0)
        .collect();
    let healthy = Allowed::healthy(&snap, s.epoch, Role::Shared, |_| true);
    let only = |x| healthy.contains(x);
    let mut out = Vec::new();
    for scope in [Scope::Diagnostic, Scope::Only(&only)] {
        let r = ix.search(&Query {
            epoch: s.epoch,
            role: Role::Shared,
            vector: &mean,
            k: 1000,
            min_gap: 0,
            snapshot: snap.lsn(),
            allow_stale: false,
            scope,
        });
        let r = r.map_err(e)?;
        if !r.complete {
            return Err(format!("busca incompleta: {:?}", ix.unread()));
        }
        out.extend(r.hits.iter().map(|h| h.at.trajectory));
    }
    Ok(out)
}

/// Todos os blocos de uma trajetória leem, e são o que o mundo tinha.
fn reads(db: &Engine, s: &Scene, i: usize) -> Checked {
    let snap = db.snapshot();
    let mut at = 0;
    for b in snap.blocks_in(s.track(i), 0..STEPS) {
        let got = db.read_steps(&b.block, b.block.steps(), Want::ALL);
        for d in got.map_err(|e| e.to_string())? {
            if d.patches != world()[i].steps[at].to_input(Dtype::F32).patches {
                return Err(format!("trajetória {i}, passo {at}: outro conteúdo"));
            }
            at += 1;
        }
    }
    (at == STEPS as usize)
        .then_some(())
        .ok_or_else(|| format!("trajetória {i}: só {at} passos"))
}

/// Nada da trajetória `i` sai deste banco aberto. `old`: blocos dela que alguém
/// guardou de antes.
fn nothing_left(db: &Engine, s: &Scene, i: usize, old: &[BlockRef]) -> Checked {
    let e = |e: Error| e.to_string();
    let t = s.tracks[i];
    let snap = db.snapshot();
    let say = |what: &str| Err(format!("trajetória {i}: {what}"));

    // Catálogo: fica só o número.
    let Some(x) = snap.trajectory(t) else {
        return say("o número sumiu, e poderia ser usado por outra");
    };
    if !x.erased || !x.spec.key.is_empty() || x.spec.media.is_some() {
        return say(&format!("{x:?}"));
    }
    if snap
        .trajectory_named(x.spec.source, &format!("consulta-{i}"))
        .is_some()
    {
        return say("ainda se acha pelo nome");
    }
    let track = s.track(i);
    if snap.tracks_of(t).next().is_some()
        || snap.blocks().any(|b| b.block.trajectory == t)
        || snap
            .segments(s.epoch, Role::Shared)
            .any(|g| g.track == track)
        || snap.waiting().any(|g| g.track == track)
        || snap.annotations(track).next().is_some()
    {
        return say("há bloco, segmento ou anotação no catálogo");
    }
    let image = snap.to_checkpoint();
    for text in [format!("consulta-{i}"), media(i)] {
        if contains(&image, text.as_bytes()) {
            return say("o checkpoint ainda diz o nome ou a mídia");
        }
    }

    // Leitura, com referências de antes, e a chave.
    for b in old {
        for want in [Want::ALL, Want::default()] {
            match db.read_steps(b, b.steps(), want) {
                Err(Error::Shredded(_)) => {}
                r => return say(&format!("{b:?} respondeu {r:?}")),
            }
        }
    }
    if !matches!(db.cipher(t), Err(Error::Shredded(_))) {
        return say("a chave ainda sai");
    }

    // Uma troca de blocos, como a compactação faz, não a traz de volta.
    if let (Some(first), Some(last)) = (old.first(), old.last()) {
        let add = BlockRef {
            step_count: (last.steps().end - first.first_step) as u16,
            ..*first
        };
        let back = [
            Event::BlocksReplaced {
                track,
                remove: old.iter().map(|b| b.first_step).collect(),
                add: vec![add],
            },
            Event::Commit {
                blocks: vec![CommittedBlock {
                    block: *first,
                    writer_token: x.writer_token,
                    gaps: vec![],
                    non_finite: 0,
                }],
            },
        ];
        for ev in back {
            if Draft::new(&snap).push(ev.clone()).is_ok() {
                return say(&format!("o catálogo aceitou {ev:?}"));
            }
        }
    }

    // Busca e replay, montados agora.
    if found(db, &mut index(), s, i)?.contains(&t) {
        return say("a busca achou");
    }
    let again = table(db, s, None).map_err(e)?;
    if (0..again.windows()).any(|k| again.window(k).is_some_and(|w| w.trajectory == t)) {
        return say("está na tabela do replay");
    }
    Ok(())
}

fn contains(all: &[u8], part: &[u8]) -> bool {
    all.windows(part.len()).any(|w| w == part)
}

/// Cada arquivo do banco, com o que tem dentro.
fn files(m: &Machine) -> Vec<(PathBuf, Vec<u8>)> {
    let all = m.disk.files().into_iter();
    all.map(|(p, _)| (p.clone(), m.disk.peek(&p).unwrap()))
        .collect()
}

/// Em quantos arquivos aparece algum destes pedaços.
fn on_disk(m: &Machine, parts: &[Vec<u8>]) -> usize {
    let all = files(m);
    let has = |f: &&(PathBuf, Vec<u8>)| parts.iter().any(|p| contains(&f.1, p));
    all.iter().filter(has).count()
}

/// Um pedaço do meio de cada bloco, como está no disco agora.
fn pieces(m: &Machine, blocks: &[BlockRef]) -> Vec<Vec<u8>> {
    let all = files(m);
    let of = |b: &BlockRef| {
        let name = b.addr.shard.to_string();
        let mut named = all.iter().filter(|f| f.0.to_string_lossy().contains(&name));
        let bytes = &named.next().expect("o shard do bloco").1;
        let at = (b.addr.offset + b.addr.len / 2) as usize;
        bytes[at..at + 64].to_vec()
    };
    blocks.iter().map(of).collect()
}

fn erase(db: &Engine, s: &Scene, i: usize) -> Result<()> {
    db.erase(s.tracks[i], &Actor::Person("Ana".into()))
}

fn refs(db: &Engine, s: &Scene, i: usize) -> Vec<BlockRef> {
    let snap = db.snapshot();
    let all = snap.blocks_in(s.track(i), 0..STEPS);
    all.map(|b| b.block).collect()
}

fn erased_end_to_end(master: bool) {
    let m = Machine::new(61 + u64::from(master));
    let db = open(&m, master).unwrap();
    let s = fill(&db, &m).unwrap();
    db.checkpoint().unwrap();

    // Antes: sai por todo lado. Sem isto, o resto não prova nada.
    let old: Vec<Vec<BlockRef>> = (0..4).map(|i| refs(&db, &s, i)).collect();
    let mut kept_index = index();
    let kept_table = table(&db, &s, None).unwrap();
    for (i, old) in old.iter().enumerate() {
        reads(&db, &s, i).unwrap();
        assert!(old.len() > 3);
        assert!(found(&db, &mut kept_index, &s, i)
            .unwrap()
            .contains(&s.tracks[i]));
        assert!(nothing_left(&db, &s, i, old).is_err());
    }
    let clear: Vec<Vec<u8>> = pieces(&m, &old[2]);
    let all_clear = [clear.clone(), pieces(&m, &old[3])].concat();
    assert!(clear
        .iter()
        .all(|p| on_disk(&m, std::slice::from_ref(p)) == 1));
    for (i, people) in PEOPLE.into_iter().enumerate() {
        assert_eq!(names_on_disk(&m, i) > 0, !people, "consulta-{i}");
    }
    let keys: Vec<Vec<u8>> = (0..2).map(|i| key_on_disk(&m, s.tracks[i])).collect();
    assert_eq!(on_disk(&m, &keys[..1]), 1);

    for i in GONE {
        erase(&db, &s, i).unwrap();
    }
    for i in GONE {
        nothing_left(&db, &s, i, &old[i]).unwrap();
        // O índice e a tabela de quem já estava usando o banco.
        assert!(!found(&db, &mut kept_index, &s, i)
            .unwrap()
            .contains(&s.tracks[i]));
    }
    let snap = db.snapshot();
    let gone = kept_table.revoked(&snap);
    let both = GONE.map(|i| (s.tracks[i], 0..STEPS));
    assert_eq!(gone, both);
    drop(snap);
    let now = kept_table.without(&gone).unwrap();
    for b in 0..50 {
        let batch = now.draw(Seed::from(3), b, 32).unwrap();
        let of = |t: TrajectoryId| STAYS.iter().any(|i| s.tracks[*i] == t);
        assert!(batch.draws.iter().all(|d| of(d.window.trajectory)));
    }

    // A chave não está em arquivo nenhum, e a da vizinha continua.
    assert_eq!(on_disk(&m, &keys[..1]), 0, "a chave apagada ficou no disco");
    assert_eq!(on_disk(&m, &keys[1..]), 1);

    // A em claro sai com a coleta, menos o que divide arquivo com outra.
    m.clock.advance_us(3_600_000_000);
    let shared: Vec<ShardId> = {
        let others = STAYS.iter().chain(&[0]).flat_map(|i| &old[*i]);
        others.map(|b| b.addr.shard).collect()
    };
    let removed = db.collect().unwrap().removed;
    let (left, out): (Vec<BlockRef>, Vec<BlockRef>) = {
        let all = old[2].iter().copied();
        all.partition(|b| !removed.contains(&b.addr.shard))
    };
    assert!(out.len() >= 2, "{} blocos saíram do disco", out.len());
    assert!(left.iter().all(|b| shared.contains(&b.addr.shard)));
    for (b, piece) in old[2].iter().zip(&clear) {
        let there = on_disk(&m, std::slice::from_ref(piece)) > 0;
        assert_eq!(there, left.contains(b), "{b:?}");
    }

    // A compactação copia os vizinhos e tira o resto: não fica um byte em claro dela,
    // e as cifradas apagadas não voltam.
    let moved = db.compact(1e-6).unwrap();
    assert!(moved.unreadable.is_empty() && (left.is_empty() || moved.moved_blocks > 0));
    assert_eq!(on_disk(&m, &clear), 0);
    for i in GONE {
        nothing_left(&db, &s, i, &old[i]).unwrap();
    }
    for i in STAYS {
        reads(&db, &s, i).unwrap();
    }

    // Reaberto: com o checkpoint, e só com o log.
    Arc::try_unwrap(db).unwrap().close().unwrap();
    for only_log in [false, true] {
        if only_log {
            let all = files(&m).into_iter().map(|f| f.0);
            for p in all.filter(|p| p.starts_with(Path::new(DIR).join("catalogo"))) {
                m.env().fs.remove_file(&p).unwrap();
            }
        }
        let db = open(&m, master).unwrap();
        assert!(db.verify().unwrap().is_ok());
        for i in GONE {
            nothing_left(&db, &s, i, &old[i]).unwrap();
        }
        for i in STAYS {
            reads(&db, &s, i).unwrap();
            assert!(found(&db, &mut index(), &s, i)
                .unwrap()
                .contains(&s.tracks[i]));
        }
        Arc::try_unwrap(db).unwrap().close().unwrap();
    }

    // Apagadas as outras duas, não fica nenhum byte em claro de nenhuma.
    let db = open(&m, master).unwrap();
    for i in STAYS {
        erase(&db, &s, i).unwrap();
    }
    db.collect().unwrap();
    assert_eq!(on_disk(&m, &all_clear), 0);

    // O limite conhecido: o nome e o endereço da mídia de fonte sem pessoas ficam no
    // log, em claro. Se um dia saírem, este teste avisa, e a SPEC-008 muda junto.
    for (i, people) in PEOPLE.into_iter().enumerate() {
        assert_eq!(names_on_disk(&m, i) > 0, !people, "consulta-{i}");
    }
}

/// Em quantos arquivos do banco está, em claro, o nome da trajetória ou a mídia.
fn names_on_disk(m: &Machine, i: usize) -> usize {
    on_disk(m, &[format!("consulta-{i}").into(), media(i).into()])
}

/// Os 48 bytes da vaga de uma chave, como estão no disco (ver `jepa-wal`, `keys.rs`).
fn key_on_disk(m: &Machine, t: TrajectoryId) -> Vec<u8> {
    let all = files(m).into_iter();
    let all = all.filter(|(p, _)| p.starts_with(Path::new(DIR).join("chaves")));
    let slots: Vec<Vec<u8>> = all
        .flat_map(|(_, b)| {
            let slots = b.get(64..).unwrap_or_default().chunks_exact(96);
            slots.map(<[u8]>::to_vec).collect::<Vec<_>>()
        })
        .filter(|v| v[..8] == t.0.to_le_bytes() && v[8] == 1)
        .collect();
    assert_eq!(slots.len(), 1, "a chave da trajetória {t}");
    slots[0][24..56].to_vec()
}

#[test]
fn jepa_0008_r12_apagada_nao_sai_por_lado_nenhum() {
    erased_end_to_end(true);
}

#[test]
fn jepa_0008_r12_apagada_nao_sai_por_lado_nenhum_sem_chave_mestra() {
    erased_end_to_end(false);
}

/// Alguém guardou uma cópia dos arquivos de antes, menos a pasta das chaves. Com as
/// chaves de hoje, e até com a chave mestra, a trajetória apagada não abre. Com as
/// chaves **de antes** abre: apagar de verdade inclui as cópias.
#[test]
fn copia_antiga_so_abre_com_as_chaves_antigas() {
    let m = Machine::new(71);
    let db = open(&m, true).unwrap();
    let s = fill(&db, &m).unwrap();
    Arc::try_unwrap(db).unwrap().close().unwrap();
    let before = files(&m);
    let db = open(&m, true).unwrap();
    erase(&db, &s, 0).unwrap();
    Arc::try_unwrap(db).unwrap().close().unwrap();
    let after = files(&m);

    let keys = Path::new(DIR).join("chaves");
    for old_keys in [false, true] {
        let copy = Machine::new(72);
        let from = before
            .iter()
            .filter(|(p, _)| old_keys || !p.starts_with(&keys));
        let today = after
            .iter()
            .filter(|(p, _)| !old_keys && p.starts_with(&keys));
        for (p, bytes) in from.chain(today) {
            copy.env().create_dir(p.parent().unwrap()).unwrap();
            copy.env().publish(p, bytes).unwrap();
        }
        let db = open(&copy, true).unwrap();
        for i in 1..4 {
            reads(&db, &s, i).unwrap();
        }
        let r = reads(&db, &s, 0);
        assert_eq!(r.is_ok(), old_keys, "{r:?}");
        if !old_keys {
            let b = refs(&db, &s, 0)[0];
            let e = db.read_steps(&b, b.steps(), Want::ALL).unwrap_err();
            assert_eq!(e.code(), "JEPA_E_SHREDDED");
        }
    }
}

/// O disco falha em cada operação da exclusão, e o banco continua aberto. Pedir de
/// novo termina: a chave sai do disco sem esperar a próxima abertura.
#[test]
fn pedir_de_novo_termina_o_que_o_disco_recusou() {
    let (mut refused, mut by_repeating) = (0, 0);
    for fault in [Fault::Full, Fault::Error] {
        for n in 1.. {
            let m = Machine::new(81);
            let db = open(&m, false).unwrap();
            let s = fill(&db, &m).unwrap();
            let old = refs(&db, &s, 0);
            let key = [key_on_disk(&m, s.tracks[0])];
            let start = m.disk.ops();
            m.disk.plan(n, fault);
            let first = erase(&db, &s, 0);
            let hit = m.disk.ops() - start >= n;
            m.disk.heal();
            if first.is_ok() {
                assert_eq!(on_disk(&m, &key), 0, "{fault:?} na operação {n}");
                nothing_left(&db, &s, 0, &old).unwrap();
                if hit {
                    continue;
                }
                // A falha caiu depois do fim: já se passou por todas as operações.
                assert!(n > 4);
                break;
            }
            refused += 1;
            if db.read_only().is_some() {
                // O log não sabe o que ficou no disco. Quem termina é a abertura.
                continue;
            }
            by_repeating += u32::from(on_disk(&m, &key) > 0);
            erase(&db, &s, 0).unwrap();
            assert_eq!(on_disk(&m, &key), 0, "{fault:?} na operação {n}");
            nothing_left(&db, &s, 0, &old).unwrap();
        }
    }
    println!("{refused} recusadas, {by_repeating} terminadas ao repetir");
    assert!(by_repeating >= 4, "{by_repeating} de {refused}");
}

/// O que se ouviu do banco antes de ele cair.
#[derive(Debug, Default)]
struct Told {
    scene: Option<Scene>,
    old: Vec<Vec<BlockRef>>,
    filled: bool,
    erased: [bool; 4],
}

fn with_crashes(faults: Vec<Fault>, stride: u64) {
    let work = |m: &Machine| {
        let mut told = Told::default();
        let Ok(db) = open(m, true) else { return told };
        let Ok(s) = fill(&db, m) else { return told };
        told.scene = Some(s);
        told.filled = true;
        told.old = (0..4).map(|i| refs(&db, &s, i)).collect();
        for i in GONE {
            told.erased[i] = erase(&db, &s, i).is_ok();
        }
        let _ = db.compact(1e-6);
        told
    };
    let check = |m: &Machine, told: &Told| -> Checked {
        let e = |e: Error| e.to_string();
        let db = open(m, true).map_err(|e| format!("não reabriu: {e}"))?;
        let r = db.verify().map_err(e)?;
        if !r.is_ok() {
            return Err(format!("{:?}", r.problems));
        }
        // Quem caiu antes de acabar de gravar é assunto de `cadeia.rs`.
        let (true, Some(s)) = (told.filled, told.scene) else {
            return Ok(());
        };
        for i in STAYS {
            reads(&db, &s, i)?;
        }
        for i in GONE {
            let gone = db.snapshot().trajectory_or(s.tracks[i]).is_err();
            if told.erased[i] && !gone {
                return Err(format!("a trajetória {i} foi dada por apagada e voltou"));
            }
            // Ou inteira, ou nada dela.
            match gone {
                true => nothing_left(&db, &s, i, &told.old[i])?,
                false => reads(&db, &s, i)?,
            }
        }
        // Pedir de novo termina o que faltou.
        for i in GONE {
            erase(&db, &s, i).map_err(e)?;
            nothing_left(&db, &s, i, &told.old[i])?;
        }
        db.verify()
            .map_err(e)?
            .is_ok()
            .then_some(())
            .ok_or_else(|| "a conferência acusou defeito depois de repetir".into())
    };
    let plan = CrashPlan {
        faults,
        variants: 2,
        stride,
        ..CrashPlan::default()
    };
    let r = crash_everywhere(&plan, work, check).unwrap_or_else(|f| panic!("{f}"));
    println!("{r:?}");
    assert!(r.ops > 150, "{r:?}");
}

#[test]
fn jepa_0008_r8_queda_no_meio_nao_deixa_meio_apagado() {
    with_crashes(vec![Fault::Crash], 1);
}

#[test]
fn jepa_0008_r8_erro_de_disco_no_meio_tambem_nao() {
    with_crashes(vec![Fault::Error, Fault::Full], 1);
}
