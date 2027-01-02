//! O nome da trajetória e o endereço da mídia: cifrados no disco, e o que o banco faz
//! quando a chave não está (JEPA-0008-R17 e JEPA-0008-R18).

mod comum;

use comum::*;
use jepa_catalog::{Media, Origin, Snapshot, SourceSpec, TrajectorySpec};
use jepa_engine::{Engine, OpenReport, Options};
use jepa_testkit::{crash_everywhere, CrashPlan, Fault, Machine};
use jepa_types::{BlockReader, Env, Error, EventLog, Lsn, Result, TrajectoryId, Want};
use jepa_wal::MasterKey;
use std::path::{Path, PathBuf};

fn open(env: Env, master: Option<u8>) -> Result<(Engine, OpenReport)> {
    let master_key = master.map(|k| MasterKey::new([k; 32]));
    let options = Options {
        master_key,
        ..opcoes()
    };
    Engine::open(env, Path::new(DIR), options)
}

fn spec(db: &Engine, people: bool, key: &str) -> Result<TrajectorySpec> {
    let source = db.update(|d| {
        d.source(&SourceSpec {
            name: if people { "sala" } else { "simulador" }.into(),
            domain: "teste".into(),
            without_people: !people,
        })
    })?;
    Ok(TrajectorySpec {
        source,
        key: key.into(),
        origin: Origin::Observed,
        media: Some(Media {
            uri: format!("file:///{key}.mp4"),
            sha256: Some([0xC7; 32]),
        }),
    })
}

fn files(m: &Machine, folder: &str) -> Vec<PathBuf> {
    let all = m.disk.files().into_iter().map(|(p, _)| p);
    all.filter(|p| p.starts_with(Path::new(DIR).join(folder)))
        .collect()
}

/// Em que arquivos está este pedaço.
fn with(m: &Machine, part: &[u8]) -> Vec<PathBuf> {
    let mut all = files(m, "");
    all.retain(|p| {
        let b = m.disk.peek(p).unwrap();
        b.windows(part.len()).any(|w| w == part)
    });
    all
}

fn move_all(m: &Machine, from: &str, to: &str) {
    let env = m.env();
    env.create_dir(&Path::new(DIR).join(to)).unwrap();
    for p in files(m, from) {
        let b = m.disk.peek(&p).unwrap();
        let name = p.file_name().unwrap();
        env.publish(&Path::new(DIR).join(to).join(name), &b)
            .unwrap();
        env.fs.remove_file(&p).unwrap();
    }
}

#[test]
fn jepa_0008_r17_o_nome_nao_esta_em_claro_em_arquivo_nenhum_e_some_com_a_chave() {
    for master in [Some(1), None] {
        let m = Machine::new(5);
        let (db, _) = open(m.env(), master).unwrap();
        let ana = spec(&db, true, "consulta-da-ana").unwrap();
        let robo = spec(&db, false, "braco-7").unwrap();
        let a = db.update(|d| d.trajectory(&ana)).unwrap();
        let r = db.update(|d| d.trajectory(&robo)).unwrap();
        let before = db.snapshot().lsn();
        // Vários *checkpoints* passam, com ela viva.
        for _ in 0..8 {
            db.update(|d| d.writer(a)).unwrap();
        }
        assert!(!files(&m, "catalogo").is_empty());
        for part in [&b"consulta-da-ana"[..], b"ana.mp4"] {
            assert_eq!(with(&m, part), Vec::<PathBuf>::new());
        }
        assert!(!with(&m, b"braco-7").is_empty(), "sem pessoas, em claro");
        assert_eq!(db.snapshot().trajectory(a).unwrap().spec, ana);

        // O log de antes, com a chave de agora: abre. Depois de apagar, não.
        let old = |db: &Engine| {
            let (mut s, _) = Snapshot::open(None, &Until(db.log(), before)).unwrap();
            let left = db.unlock(&mut s).unwrap();
            assert!(left.damaged.is_empty());
            (s.trajectory(a).unwrap().spec.clone(), left.no_key)
        };
        assert_eq!(old(&db), (ana.clone(), vec![]));
        db.erase(a, &quem()).unwrap();
        let (gone, no_key) = old(&db);
        assert!(gone.key.is_empty() && gone.media.is_none());
        assert_eq!(no_key, [a]);
        assert_eq!(db.snapshot().trajectory(r).unwrap().spec, robo);
        sem_problemas(&db).unwrap();
        db.close().unwrap();

        // Reaberto pelo *checkpoint* e só pelo log.
        for only_log in [false, true] {
            if only_log {
                for p in files(&m, "catalogo") {
                    m.env().fs.remove_file(&p).unwrap();
                }
            }
            let (db, report) = open(m.env(), master).unwrap();
            assert_eq!(report.locked_names, Default::default());
            let s = db.snapshot();
            assert!(s.trajectory(a).unwrap().erased);
            assert!(s.trajectory_named(ana.source, &ana.key).is_none());
            assert_eq!(s.trajectory_named(robo.source, &robo.key).unwrap().id, r);
        }
    }
}

/// O log até um registro.
#[derive(Debug)]
struct Until<'a>(&'a dyn EventLog, Lsn);

impl EventLog for Until<'_> {
    fn append(&self, _: u16, _: &[u8]) -> Result<Lsn> {
        Err(Error::ReadOnly("só leitura".into()))
    }
    fn sync(&self, _: Lsn) -> Result<()> {
        Ok(())
    }
    fn durable(&self) -> Lsn {
        self.1
    }
    fn head(&self) -> Lsn {
        self.1
    }
    fn read_from(
        &self,
        from: Lsn,
        f: &mut dyn FnMut(jepa_types::LogRecord<'_>) -> Result<()>,
    ) -> Result<()> {
        let end = Error::Invalid("fim".into());
        let r = self.0.read_from(from, &mut |r| match r.lsn > self.1 {
            true => Err(end.clone()),
            false => f(r),
        });
        r.or_else(|e| if e == end { Ok(()) } else { Err(e) })
    }
    fn read_one(&self, lsn: Lsn) -> Result<(u16, Vec<u8>)> {
        self.0.read_one(lsn)
    }
}

/// Sem a pasta das chaves, ou com a chave mestra errada, ou sem ela: o banco abre, e a
/// trajetória aparece pelo número. Não é estrago, e com a chave de volta tudo volta.
#[test]
fn jepa_0008_r18_sem_a_chave_abre_e_mostra_so_o_numero() {
    for how in ["sem a pasta", "mestra errada", "sem a mestra"] {
        let m = Machine::new(6);
        let (db, _) = open(m.env(), Some(1)).unwrap();
        let x = trilha(&db, "consulta", false).unwrap();
        let y = trilha(&db, "braço", true).unwrap();
        let (cb, yb) = (grava(&db, &x, 0..8).unwrap(), grava(&db, &y, 0..8).unwrap());
        let source = db.snapshot().trajectory(x.t).unwrap().spec.source;
        let hash = db.snapshot().state_hash();
        db.close().unwrap();

        let master = match how {
            "sem a pasta" => {
                move_all(&m, "chaves", "guardadas");
                Some(1)
            }
            "mestra errada" => Some(2),
            _ => None,
        };
        let (db, report) = open(m.env(), master).unwrap();
        assert_eq!(report.locked_names.no_key, [x.t], "{how}");
        assert!(report.locked_names.damaged.is_empty());
        assert!(report.rejected_checkpoints.is_empty(), "{report:?}");
        let s = db.snapshot();
        assert_eq!(s.state_hash(), hash, "o catálogo é o mesmo");
        let t = s.trajectory_or(x.t).unwrap();
        assert!(t.name().is_none() && t.is_locked() && t.next_step == 8);
        assert!(s.trajectory_named(source, "consulta").is_none());
        // A que não é cifrada segue inteira; a outra diz o que falta, e não que
        // estragou.
        confere(&db, &yb.block).unwrap();
        let e = db.read_steps(&cb.block, 0..8, Want::ALL).unwrap_err();
        assert!(matches!(e, Error::KeyMissing(_) | Error::Invalid(_)), "{e}");
        let bad = db.verify().unwrap().problems;
        assert!(
            bad.iter().all(|p| p.error.code() != "JEPA_E_CORRUPT"),
            "{bad:?}"
        );
        assert_eq!(bad.len(), 1);
        // Gravar um *checkpoint* assim não perde o nome.
        db.checkpoint().unwrap();
        db.close().unwrap();

        if how == "sem a pasta" {
            for p in files(&m, "chaves") {
                m.env().fs.remove_file(&p).unwrap();
            }
            move_all(&m, "guardadas", "chaves");
        }
        let (db, report) = open(m.env(), Some(1)).unwrap();
        assert_eq!(report.locked_names, Default::default());
        let s = db.snapshot();
        assert_eq!(s.trajectory_named(source, "consulta").unwrap().id, x.t);
        assert_eq!(s.state_hash(), hash);
        confere(&db, &cb.block).unwrap();
        sem_problemas(&db).unwrap();
    }
}

/// Queda ou erro em cada operação de abrir e apagar: o nome confirmado volta, nunca
/// aparece em claro, e o de uma apagada não volta.
#[test]
fn jepa_0008_r17_queda_em_cada_operacao() {
    const NAMES: usize = 6;
    let name = |i: usize| format!("consulta-da-ana-{i}");
    // Quantas abertas, e quantas apagadas, com resposta.
    type Told = (usize, usize);
    let work = |m: &Machine| -> Told {
        let mut told = (0, 0);
        let _ = (|| -> Result<()> {
            let db = abre(m.env())?;
            for i in 0..NAMES {
                let x = spec(&db, true, &name(i))?;
                let t = db.update(|d| d.trajectory(&x))?;
                told.0 = i + 1;
                if i % 2 == 1 {
                    db.erase(t, &quem())?;
                    told.1 += 1;
                }
            }
            db.close()
        })();
        told
    };
    let check = |m: &Machine, told: &Told| -> std::result::Result<(), String> {
        let found = with(m, b"consulta-da-ana");
        if !found.is_empty() {
            return Err(format!("em claro em {found:?}"));
        }
        let (db, report) = open(m.env(), Some(0x5a)).map_err(|e| e.to_string())?;
        if report.locked_names != Default::default() {
            return Err(format!("{:?}", report.locked_names));
        }
        let s = db.snapshot();
        for i in 0..told.0 {
            let t = s.trajectory(TrajectoryId(i as u64 + 1));
            let t = t.ok_or(format!("sumiu a {i}"))?;
            let erased = i % 2 == 1 && i / 2 < told.1;
            let named = t.name() == Some(&name(i));
            // Apagada sem resposta também vale; pela metade, não.
            if t.erased == named || (erased && named) {
                return Err(format!("{i}: {t:?}"));
            }
        }
        sem_problemas(&db)
    };
    let plan = CrashPlan {
        faults: vec![Fault::Crash, Fault::Error],
        ..CrashPlan::default()
    };
    let r = crash_everywhere(&plan, work, check).unwrap_or_else(|f| panic!("{f}"));
    println!("{r:?}");
    assert!(r.ops > 60, "{r:?}");
}
