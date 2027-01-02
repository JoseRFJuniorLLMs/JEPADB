//! A compactação: libera o espaço do que foi apagado sem mudar o que se lê.
//! A queda em cada operação dela está em `queda.rs`, junto com o resto da vida do
//! banco.

mod comum;

use comum::*;
use jepa_catalog::TrackKey;
use jepa_engine::{Engine, Options};
use jepa_testkit::Machine;
use jepa_types::io::{DirEntry, File, Fs, OpenMode};
use jepa_types::{BlockRef, Env, Result};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn no_disco(m: &Machine) -> u64 {
    let pasta = Path::new(DIR).join("shards");
    let todos = m.disk.files();
    todos
        .iter()
        .filter(|(p, _)| p.starts_with(&pasta))
        .map(|(_, n)| n)
        .sum()
}

fn blocos(db: &Engine) -> Vec<BlockRef> {
    db.snapshot().blocks().map(|b| b.block).collect()
}

/// Várias trajetórias em claro e cifradas, intercaladas nos mesmos arquivos.
fn acervo(db: &Engine, nomes: &[&str], rodadas: u32) -> Vec<Trilha> {
    let t: Vec<Trilha> = nomes
        .iter()
        .enumerate()
        .map(|(i, n)| trilha(db, n, i % 2 == 0).unwrap())
        .collect();
    for r in 0..rodadas {
        for x in &t {
            grava(db, x, r * 4..r * 4 + 4).unwrap();
        }
    }
    t
}

#[test]
fn jepa_0003_r11_compactar_libera_o_espaco_e_nao_muda_o_que_se_le() {
    let m = Machine::new(1);
    let db = abre(m.env()).unwrap();
    let t = acervo(&db, &["a", "b", "c", "d"], 12);
    db.close().unwrap();
    let db = abre(m.env()).unwrap();
    let cheio = no_disco(&m);

    // Sem nada apagado, não há o que fazer.
    let nada = db.compact(0.2).unwrap();
    assert_eq!((nada.moved_blocks, nada.shards.len()), (0, 0), "{nada:?}");

    // Três de quatro saem; e alguém continua lendo o retrato de antes.
    let antes = db.snapshot();
    let d = t[3];
    for x in &t[..3] {
        db.erase(x.t, &quem()).unwrap();
    }
    let c = db.compact(0.5).unwrap();
    assert_eq!(c.moved_blocks, 12, "{c:?}");
    assert!(c.collected.removed.is_empty() && c.unreadable.is_empty());
    for b in antes.blocks().filter(|b| b.block.trajectory == d.t) {
        confere(&db, &b.block).unwrap();
    }
    assert!(no_disco(&m) > cheio);

    // Ninguém mais lê: os arquivos antigos saem.
    drop(antes);
    let c = db.collect().unwrap();
    assert!(!c.removed.is_empty() && no_disco(&m) < cheio / 2, "{c:?}");
    for b in blocos(&db) {
        confere(&db, &b).unwrap();
    }
    sem_problemas(&db).unwrap();

    // Repetir não copia de novo, e reabrir acha tudo no lugar novo.
    assert_eq!(db.compact(0.5).unwrap().moved_blocks, 0);
    let depois = blocos(&db);
    db.close().unwrap();
    let db = abre(m.env()).unwrap();
    assert_eq!(blocos(&db), depois);
    for b in &depois {
        confere(&db, b).unwrap();
    }
    // E quem gravava continua do mesmo passo.
    grava(&db, &d, 48..52).unwrap();
}

/// Uma leitura longa: o mesmo retrato, enquanto o banco se compacta cem vezes.
#[test]
fn jepa_0001_r3_o_retrato_antigo_le_os_mesmos_bytes_durante_cem_compactacoes() {
    let m = Machine::new(2);
    let db = abre(m.env()).unwrap();
    acervo(&db, &["fica", "fica cifrada"], 6);
    let cresce = trilha(&db, "cresce", false).unwrap();
    let antigo = db.snapshot();
    let meus: Vec<BlockRef> = antigo.blocks().map(|b| b.block).collect();
    let mut mudados = 0;
    for vez in 0..100 {
        // Em cada arquivo, pouco do que fica e muito do que sai.
        let x = trilha(&db, &format!("passa {vez}"), true).unwrap();
        for r in 0..3 {
            grava(&db, &x, r * 4..r * 4 + 4).unwrap();
        }
        grava(&db, &cresce, vez * 4..vez * 4 + 4).unwrap();
        db.erase(x.t, &quem()).unwrap();
        m.clock.advance_us(11_000_000);
        mudados += db.compact(0.5).unwrap().moved_blocks;
        for b in &meus {
            confere(&db, b).unwrap();
        }
    }
    assert!(mudados >= 40, "só {mudados} blocos mudaram de lugar");
    drop(antigo);
    m.clock.advance_us(11_000_000);
    db.collect().unwrap();
    // Foram 412 blocos de 4 KiB, e 112 estão vivos.
    let n = blocos(&db).len() as u64;
    assert_eq!(n, 112);
    assert!(no_disco(&m) < 2 * 4096 * n, "{} bytes", no_disco(&m));
    for b in blocos(&db) {
        confere(&db, &b).unwrap();
    }
    sem_problemas(&db).unwrap();
}

/// Onde a compactação para no meio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Onde {
    CriaCopia,
    ApagaAntigo,
    /// Ao fechar o arquivo que já saiu da pasta, que é quando o espaço volta.
    FechaAntigo,
}

/// Um disco que para uma vez, em `onde`, até o teste mandar seguir.
#[derive(Debug, Clone)]
struct Para(Arc<Estado>);

#[derive(Debug)]
struct Estado {
    disco: Arc<dyn Fs>,
    onde: Mutex<Option<Onde>>,
    parou: Sender<()>,
    segue: Mutex<Receiver<()>>,
}

impl Para {
    fn passa(&self, aqui: Onde, arquivo: &Path) {
        let bloco = arquivo.extension().is_some_and(|e| e == "jps");
        let onde = || self.0.onde.lock().unwrap().take_if(|o| *o == aqui);
        if !bloco || onde().is_none() {
            return;
        }
        self.0.parou.send(()).unwrap();
        // Se ninguém mandar, quem está do outro lado ficou preso numa tranca: seguir
        // é o que deixa o teste acabar, e dizer o que houve.
        let segue = self.0.segue.lock().unwrap();
        let _ = segue.recv_timeout(Duration::from_secs(20));
    }
}

#[derive(Debug)]
struct Arquivo {
    dentro: Box<dyn File>,
    nome: PathBuf,
    disco: Para,
}

impl Drop for Arquivo {
    fn drop(&mut self) {
        if !self.disco.0.disco.exists(&self.nome).unwrap() {
            self.disco.passa(Onde::FechaAntigo, &self.nome);
        }
    }
}

impl File for Arquivo {
    fn read_at(&self, pos: u64, b: &mut [u8]) -> io::Result<usize> {
        self.dentro.read_at(pos, b)
    }
    fn write_at(&self, pos: u64, b: &[u8]) -> io::Result<usize> {
        self.dentro.write_at(pos, b)
    }
    fn len(&self) -> io::Result<u64> {
        self.dentro.len()
    }
    fn set_len(&self, n: u64) -> io::Result<()> {
        self.dentro.set_len(n)
    }
    fn sync(&self) -> io::Result<()> {
        self.dentro.sync()
    }
    fn try_lock(&self) -> io::Result<bool> {
        self.dentro.try_lock()
    }
}

impl Fs for Para {
    fn open(&self, p: &Path, m: OpenMode) -> io::Result<Box<dyn File>> {
        if m == OpenMode::CreateNew {
            self.passa(Onde::CriaCopia, p);
        }
        Ok(Box::new(Arquivo {
            dentro: self.0.disco.open(p, m)?,
            nome: p.to_owned(),
            disco: self.clone(),
        }))
    }
    fn remove_file(&self, p: &Path) -> io::Result<()> {
        self.passa(Onde::ApagaAntigo, p);
        self.0.disco.remove_file(p)
    }
    fn create_dir_all(&self, p: &Path) -> io::Result<()> {
        self.0.disco.create_dir_all(p)
    }
    fn read_dir(&self, p: &Path) -> io::Result<Vec<DirEntry>> {
        self.0.disco.read_dir(p)
    }
    fn exists(&self, p: &Path) -> io::Result<bool> {
        self.0.disco.exists(p)
    }
    fn rename(&self, a: &Path, b: &Path) -> io::Result<()> {
        self.0.disco.rename(a, b)
    }
    fn sync_dir(&self, p: &Path) -> io::Result<()> {
        self.0.disco.sync_dir(p)
    }
}

/// Medido com robôs de verdade: apagar arquivos de um giga com a tranca da gravação
/// fazia a resposta demorar 1,6 s.
#[test]
fn jepa_0003_r13_quem_grava_nao_espera_pela_compactacao() {
    for onde in [Onde::CriaCopia, Onde::ApagaAntigo, Onde::FechaAntigo] {
        let m = Machine::new(5);
        let db = abre(m.env()).unwrap();
        acervo(&db, &["sai", "sai também", "fica", "sai mais tarde"], 12);
        db.close().unwrap();

        let (parou, espera) = channel();
        let (manda, segue) = channel();
        let env = m.env();
        let disco = Para(Arc::new(Estado {
            disco: env.fs.clone(),
            onde: Mutex::new(None),
            parou,
            segue: Mutex::new(segue),
        }));
        let db = abre(Env {
            fs: Arc::new(disco.clone()),
            ..env
        })
        .unwrap();
        // O arquivo aberto de quem grava já existe antes.
        let nova = trilha(&db, "nova", false).unwrap();
        grava(&db, &nova, 0..4).unwrap();
        let t = |nome, limpa| trilha(&db, nome, limpa).unwrap();
        let (fica, depois) = (t("fica", true), t("sai mais tarde", false));
        for x in [t("sai", true), t("sai também", false)] {
            db.erase(x.t, &quem()).unwrap();
        }
        *disco.0.onde.lock().unwrap() = Some(onde);
        std::thread::scope(|s| {
            let compacta = s.spawn(|| db.compact(0.2).unwrap());
            espera.recv_timeout(Duration::from_secs(20)).unwrap();

            // Bastante para encher o arquivo aberto e criar outro.
            for p in 1..6 {
                grava(&db, &nova, p * 4..p * 4 + 4).unwrap();
            }
            db.erase(depois.t, &quem()).unwrap();
            let snap = db.snapshot();
            for b in snap.blocks().filter(|b| b.block.trajectory == fica.t) {
                confere(&db, &b.block).unwrap();
            }
            drop(snap);
            // Presos um no outro, a compactação só anda depois dos 20 s do disco.
            assert!(!compacta.is_finished(), "{onde:?}: gravar esperou por ela");
            manda.send(()).unwrap();
            let c = compacta.join().unwrap();
            assert!(
                c.moved_blocks >= 12 && !c.collected.removed.is_empty(),
                "{c:?}"
            );
        });
        // O que foi apagado no meio da cópia não voltou.
        let snap = db.snapshot();
        assert!(snap.blocks().all(|b| b.block.trajectory != depois.t));
        assert_eq!(snap.blocks().count(), 12 + 6);
        drop(snap);
        for b in blocos(&db) {
            confere(&db, &b).unwrap();
        }
        sem_problemas(&db).unwrap();
    }
}

/// Um bloco estragado não para a compactação nem é copiado adiante.
#[test]
fn bloco_ilegivel_fica_onde_esta_e_e_dito() {
    let m = Machine::new(3);
    let db = abre(m.env()).unwrap();
    let t = acervo(&db, &["a", "b"], 8);
    db.erase(t[0].t, &quem()).unwrap();
    db.close().unwrap();
    let db = abre(m.env()).unwrap();
    let ruim = blocos(&db)[2];
    let arquivo = Path::new(DIR)
        .join("shards")
        .join(format!("{}.jps", ruim.addr.shard));
    m.disk
        .flip_bit(&arquivo, ruim.addr.offset + 200, 3)
        .unwrap();
    let c = db.compact(0.3).unwrap();
    assert_eq!(c.unreadable.len(), 1, "{c:?}");
    assert_eq!(c.unreadable[0].0, ruim);
    assert!(c.moved_blocks > 0 && !c.collected.removed.contains(&ruim.addr.shard));
    for b in blocos(&db) {
        assert_eq!(confere(&db, &b).is_err(), b == ruim);
    }
}

/// Gravar, apagar e ler ao mesmo tempo que se compacta.
#[test]
fn compactar_nao_atrapalha_quem_grava_apaga_e_le() {
    let pasta = tempfile::tempdir().unwrap();
    let opcoes = Options {
        background: true,
        ..opcoes()
    };
    let db = Engine::open(jepa_types::Env::os(), pasta.path(), opcoes)
        .unwrap()
        .0;
    let fim = AtomicBool::new(false);
    let mudados = std::thread::scope(|s| {
        let quem_grava: Vec<_> = (0..3)
            .map(|n| {
                let db = &db;
                s.spawn(move || -> Result<()> {
                    for v in 0..12 {
                        let x = trilha(db, &format!("{n}/{v}"), v % 2 == 0)?;
                        for r in 0..6 {
                            grava(db, &x, r * 4..r * 4 + 4)?;
                        }
                        if v % 3 != 0 {
                            db.erase(x.t, &quem())?;
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        let quem_le = s.spawn(|| {
            while !fim.load(Relaxed) {
                let snap = db.snapshot();
                for b in snap.blocks() {
                    let agora = db.snapshot();
                    // A apagada no meio da leitura responde que foi apagada.
                    let viva = |t| !agora.trajectory(t).is_some_and(|t| t.erased);
                    if let Err(e) = confere(&db, &b.block) {
                        let t = b.block.trajectory;
                        let depois = db.snapshot();
                        let apagada = depois.trajectory(t).is_some_and(|t| t.erased);
                        assert!(apagada || !viva(t), "{e}");
                    }
                }
            }
        });
        let mut mudados = 0;
        while !quem_grava.iter().all(|h| h.is_finished()) {
            let c = db.compact(0.2).unwrap();
            assert!(c.unreadable.is_empty(), "{c:?}");
            mudados += c.moved_blocks;
        }
        for h in quem_grava {
            h.join().unwrap().unwrap();
        }
        fim.store(true, Relaxed);
        quem_le.join().unwrap();
        mudados
    });
    assert!(mudados > 0);
    db.compact(0.2).unwrap();
    let vivos = blocos(&db);
    assert_eq!(vivos.len(), 3 * 4 * 6);
    for b in &vivos {
        confere(&db, b).unwrap();
        assert_eq!(b.first_step % 4, 0);
    }
    let s = db.snapshot();
    assert!(vivos.iter().all(|b| s.track(&TrackKey::of(b)).is_some()));
    sem_problemas(&db).unwrap();
}

#[test]
fn a_parte_morta_tem_de_fazer_sentido() {
    let m = Machine::new(4);
    let db = abre(m.env()).unwrap();
    for ruim in [0.0, -1.0, 1.1, f64::NAN] {
        assert_eq!(codigo(db.compact(ruim)), "JEPA_E_INVALID");
    }
}
