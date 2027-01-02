//! Gravar, ler inteiro e por trecho, trocar de arquivo, copiar e coletar.

mod comum;

use comum::*;
use jepa_format::{Block, BlockSpec};
use jepa_storage::{Options, Storage};
use jepa_testkit::{Crash, Machine};
use jepa_types::io::{DirEntry, File, Fs, OpenMode};
use jepa_types::{BlockCipher, BlockRef, Env, ShardId, StepInput, Want};
use std::collections::HashSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex};

/// Uma pasta de verdade, que some no fim.
struct Pasta(PathBuf);

impl Pasta {
    fn nova(nome: &str) -> Self {
        let p = std::env::temp_dir().join(format!("jepa-storage-{nome}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        Self(p)
    }
}

impl Drop for Pasta {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn roda(env: Env, dir: &Path) {
    let s = Storage::open(env.clone(), dir, opcoes()).unwrap();
    assert_eq!(s.recover([]).unwrap(), Default::default());
    let mut w = s.writer().unwrap();
    let mut log: Vec<BlockRef> = Vec::new();
    for g in 0..12u32 {
        log.extend(grupo(&mut w, g * 5..g * 5 + 5).unwrap());
        confere(&s, &log).unwrap();
    }
    // Cada shard é de uma época e um papel, e os blocos começam em 4 KiB.
    let shards: HashSet<ShardId> = log.iter().map(|r| r.addr.shard).collect();
    assert!(shards.len() > 6, "{} shards", shards.len());
    for i in &shards {
        let tipos: HashSet<_> = log
            .iter()
            .filter(|r| r.addr.shard == *i)
            .map(|r| (r.epoch, r.role))
            .collect();
        assert_eq!(tipos.len(), 1);
    }
    assert!(log.iter().all(|r| r.addr.offset.is_multiple_of(4096)));
    sem_problemas(&s, &log).unwrap();
    w.close().unwrap();

    // Selado: o arquivo se explica sozinho.
    for i in s.shards().unwrap() {
        let f = s.footer(i.shard).unwrap().unwrap();
        let mut daqui: Vec<_> = log
            .iter()
            .filter(|r| r.addr.shard == i.shard)
            .copied()
            .collect();
        daqui.sort_by_key(|r| r.addr.offset);
        assert_eq!(f.blocks, daqui);
    }
    drop(s);

    let s = Storage::open(env, dir, opcoes()).unwrap();
    assert_eq!(
        s.recover(log.clone()).unwrap(),
        Default::default(),
        "nada a fazer"
    );
    confere(&s, &log).unwrap();
}

#[test]
fn grupos_em_varios_shards_no_disco_simulado() {
    roda(Machine::new(1).env(), Path::new(DIR));
}

#[test]
fn grupos_em_varios_shards_no_disco_de_verdade() {
    let p = Pasta::nova("grupos");
    roda(Env::os(), &p.0);
}

/// Conta os bytes lidos.
#[derive(Debug)]
struct Contado<T>(T, Arc<AtomicU64>);

impl Fs for Contado<Arc<dyn Fs>> {
    fn open(&self, p: &Path, m: OpenMode) -> io::Result<Box<dyn File>> {
        Ok(Box::new(Contado(self.0.open(p, m)?, self.1.clone())))
    }
    fn create_dir_all(&self, p: &Path) -> io::Result<()> {
        self.0.create_dir_all(p)
    }
    fn read_dir(&self, p: &Path) -> io::Result<Vec<DirEntry>> {
        self.0.read_dir(p)
    }
    fn exists(&self, p: &Path) -> io::Result<bool> {
        self.0.exists(p)
    }
    fn rename(&self, a: &Path, b: &Path) -> io::Result<()> {
        self.0.rename(a, b)
    }
    fn remove_file(&self, p: &Path) -> io::Result<()> {
        self.0.remove_file(p)
    }
    fn sync_dir(&self, p: &Path) -> io::Result<()> {
        self.0.sync_dir(p)
    }
}

impl File for Contado<Box<dyn File>> {
    fn read_at(&self, pos: u64, b: &mut [u8]) -> io::Result<usize> {
        let n = self.0.read_at(pos, b)?;
        self.1.fetch_add(n as u64, SeqCst);
        Ok(n)
    }
    fn write_at(&self, pos: u64, b: &[u8]) -> io::Result<usize> {
        self.0.write_at(pos, b)
    }
    fn len(&self) -> io::Result<u64> {
        self.0.len()
    }
    fn set_len(&self, n: u64) -> io::Result<()> {
        self.0.set_len(n)
    }
    fn sync(&self) -> io::Result<()> {
        self.0.sync()
    }
    fn try_lock(&self) -> io::Result<bool> {
        self.0.try_lock()
    }
}

/// A leitura por trecho devolve o mesmo que a inteira, lendo só o preciso.
#[test]
fn jepa_0003_r10_trecho_le_so_os_bytes_do_trecho() {
    let lidos = Arc::new(AtomicU64::new(0));
    let mut env = Machine::new(2).env();
    env.fs = Arc::new(Contado(env.fs.clone(), lidos.clone()));
    let s = abre(env).unwrap();
    let mut w = s.writer().unwrap();

    for cifrar in [false, true] {
        // O bloco de referência: 16 passos de 512 KiB.
        let epoca = jepa_testkit_epoca();
        let mut b = jepa_format::BlockBuilder::new(epoca).unwrap();
        for t in 0..16u32 {
            let patches: Vec<u8> = (0..256 * 1024u32)
                .flat_map(|i| ((i * 31 + t) as u16 & 0x3fff).to_le_bytes())
                .collect();
            b.push(&StepInput {
                ts_capture_us: t as i64,
                patches,
                ..StepInput::default()
            })
            .unwrap();
        }
        let b = match cifrar {
            true => cifra(b, 3),
            false => b.finish().unwrap(),
        };
        w.append(&b).unwrap();
        let a = w.sync().unwrap()[0];

        let cifra = Some(chave(epoca.trajectory) as &dyn BlockCipher);
        let inteiro = s.read_block(&a, cifra).unwrap();
        for (faixa, want, teto) in [
            (3..4, Want::ALL, 600_000),
            (0..16, Want::ALL, 8_600_000),
            (
                5..7,
                Want {
                    patches: true,
                    ..Want::default()
                },
                1_200_000,
            ),
            (0..16, Want::SUMMARY, 70_000),
        ] {
            lidos.store(0, SeqCst);
            let t = s.read_steps(&a, faixa.clone(), want, cifra).unwrap();
            let n = lidos.load(SeqCst);
            assert!(n <= teto, "leu {n} bytes para {faixa:?}, {want:?}");
            for i in faixa {
                assert!(t.step_data(i, want).unwrap() == inteiro.step_data(i, want).unwrap());
            }
        }
        for ruim in [0..0, 15..17, 16..17] {
            assert_eq!(
                s.read_steps(&a, ruim, Want::ALL, cifra).unwrap_err().code(),
                "JEPA_E_INVALID"
            );
        }
    }
}

fn jepa_testkit_epoca() -> BlockSpec {
    BlockSpec {
        block: jepa_types::BlockId([1; 16]),
        trajectory: jepa_types::TrajectoryId(1),
        first_step: 0,
        epoch: jepa_types::EpochId(1),
        bundle: jepa_types::BundleId(0),
        role: jepa_types::Role::Shared,
        dtype: jepa_types::Dtype::F16,
        latent_dim: 1024,
        grid: (16, 16),
        scene_count: 1,
        action_dim: 0,
        proprio_dim: 0,
        non_finite: Default::default(),
        gap_before: false,
    }
}

/// Todo bloco variado, todo trecho, toda escolha de colunas: igual à leitura
/// inteira.
#[test]
fn jepa_0003_r10_todo_trecho_de_todo_bloco_e_igual_ao_inteiro() {
    let s = abre(Machine::new(3).env()).unwrap();
    let mut w = s.writer().unwrap();
    let log = grupo(&mut w, 0..40).unwrap();
    for r in &log {
        let cifra = Some(chave(r.trajectory) as &dyn BlockCipher);
        let inteiro = Block::open(bloco(numero(r)).bytes().to_vec(), cifra).unwrap();
        let n = r.step_count as usize;
        for a in 0..n {
            for z in a + 1..=n {
                for k in 0..16 {
                    let want = Want {
                        patches: k & 1 != 0,
                        summary: k & 2 != 0,
                        action: k & 4 != 0,
                        proprio: k & 8 != 0,
                    };
                    let t = s.read_steps(&r.addr, a..z, want, cifra).unwrap();
                    for i in a..z {
                        assert_eq!(
                            t.step_data(i, want).unwrap(),
                            inteiro.step_data(i, want).unwrap()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn desistir_do_grupo_nao_deixa_rastro() {
    let s = abre(Machine::new(4).env()).unwrap();
    let mut w = s.writer().unwrap();
    let mut log = grupo(&mut w, 0..4).unwrap();
    let antes = s.shards().unwrap();
    (4..8).for_each(|i| w.append(&bloco(i)).unwrap());
    assert_eq!(w.pending(), 4);
    w.rollback().unwrap();
    assert_eq!(w.pending(), 0);
    let depois = s.shards().unwrap();
    for (a, d) in antes.iter().zip(&depois) {
        assert!(a.shard == d.shard && d.bytes < a.bytes + 4096);
    }
    assert!(w.sync().unwrap().is_empty());
    log.extend(grupo(&mut w, 8..20).unwrap());
    confere(&s, &log).unwrap();
    sem_problemas(&s, &log).unwrap();
}

#[test]
fn jepa_0008_r11_um_banco_um_processo_um_escritor() {
    let m = Machine::new(5);
    let s = abre(m.env()).unwrap();
    assert_eq!(abre(m.env()).unwrap_err().code(), "JEPA_E_LOCKED");
    let w = s.writer().unwrap();
    assert_eq!(s.writer().unwrap_err().code(), "JEPA_E_CONFLICT");
    assert_eq!(s.recover([]).unwrap_err().code(), "JEPA_E_CONFLICT");
    drop(w);
    let mut w = s.writer().unwrap();
    w.append(&bloco(0)).unwrap();
    drop(w);
    // Já escreveu: recuperar agora cortaria o que é deste processo.
    assert_eq!(s.recover([]).unwrap_err().code(), "JEPA_E_CONFLICT");
}

/// Compactação: copiar os vivos para outro shard, trocar no log, e só então o
/// arquivo antigo pode sair.
#[test]
fn jepa_0003_r11_copiar_e_coletar_liberam_espaco_sem_perder_bloco() {
    let m = Machine::new(6);
    let s = abre(m.env()).unwrap();
    let mut w = s.writer().unwrap();
    let mut log: Vec<BlockRef> = Vec::new();
    for g in 0..8u32 {
        log.extend(grupo(&mut w, g * 5..g * 5 + 5).unwrap());
    }
    // Metade dos blocos deixou de valer.
    log.retain(|r| numero(r).is_multiple_of(2));
    let vivos = |log: &[BlockRef]| log.iter().map(|r| r.addr.shard).collect::<HashSet<_>>();
    let velhos = vivos(&log);
    w.close().unwrap();

    let mut w = s.writer().unwrap();
    let antigo = log.clone();
    log.iter().for_each(|r| w.copy(r).unwrap());
    let novos = w.sync().unwrap();
    // Um retrato velho ainda em uso, e os shards recém-escritos: nada sai.
    let todos: HashSet<_> = velhos
        .iter()
        .copied()
        .chain(novos.iter().map(|a| a.shard))
        .collect();
    m.clock.advance_us(60_000_000);
    let c = s.collect(|| todos).unwrap();
    assert_eq!(c.removed.iter().filter(|s| velhos.contains(s)).count(), 0);

    for (r, a) in log.iter_mut().zip(novos) {
        r.addr = a;
    }
    confere(&s, &antigo).unwrap();
    // Quem já abriu o arquivo continua lendo depois de ele sair da pasta.
    let c = s.collect(|| vivos(&log)).unwrap();
    assert_eq!(
        c.removed.iter().collect::<HashSet<_>>(),
        velhos.iter().collect()
    );
    assert!(c.freed_bytes > 0);
    confere(&s, &log).unwrap();
    sem_problemas(&s, &log).unwrap();
    assert_eq!(s.shards().unwrap().len(), vivos(&log).len());
}

/// O bloco está gravado e o retrato que o nomeia ainda não saiu: a coleta não
/// pode tocá-lo, nem com o shard já selado.
#[test]
fn jepa_0003_r11_coleta_espera_o_que_acabou_de_ser_escrito() {
    let m = Machine::new(7);
    let s = abre(m.env()).unwrap();
    let mut w = s.writer().unwrap();
    let log = grupo(&mut w, (0..30).filter(|i| i % 6 == 0)).unwrap();
    let n = s.shards().unwrap().len();
    let c = s.collect(HashSet::new).unwrap();
    assert!(c.removed.is_empty(), "aberto");
    w.close().unwrap();
    let c = s.collect(HashSet::new).unwrap();
    assert!(c.removed.is_empty() && c.waiting.len() == n, "selado agora");
    m.clock.advance_us(11_000_000);
    let c = s
        .collect(|| log.iter().map(|r| r.addr.shard).collect())
        .unwrap();
    assert!(c.removed.is_empty() && c.waiting.is_empty(), "em uso");
    let c = s.collect(HashSet::new).unwrap();
    assert_eq!(c.removed.len(), n);
    assert!(s.shards().unwrap().is_empty());
}

/// O que sobrou de uma queda sem dono nenhum sai na primeira coleta.
#[test]
fn orfao_de_outra_execucao_e_relatado_e_coletado() {
    let m = Machine::new(8);
    {
        let s = abre(m.env()).unwrap();
        let mut w = s.writer().unwrap();
        grupo(&mut w, 0..3).unwrap();
    }
    m.disk.reboot(Crash::Process);
    let s = abre(m.env()).unwrap();
    let r = s.recover([]).unwrap();
    assert!(!r.orphans.is_empty() && r.damaged.is_empty());
    assert_eq!(
        s.shards().unwrap().len(),
        r.orphans.len(),
        "recuperar não apaga"
    );
    let c = s.collect(HashSet::new).unwrap();
    assert_eq!(c.removed, r.orphans);
}

/// Nome que não é nosso fica onde está.
#[test]
fn arquivo_estranho_na_pasta_nao_e_tocado() {
    let p = Pasta::nova("estranho");
    std::fs::create_dir_all(&p.0).unwrap();
    for nome in [
        "leia-me.txt",
        "zz.jps",
        "00000000000000000000000000000000.jps.bak",
    ] {
        std::fs::write(p.0.join(nome), b"meu").unwrap();
    }
    let s = Storage::open(Env::os(), &p.0, Options::default()).unwrap();
    assert_eq!(s.recover([]).unwrap(), Default::default());
    assert!(s.collect(HashSet::new).unwrap().removed.is_empty());
    for nome in [
        "leia-me.txt",
        "zz.jps",
        "00000000000000000000000000000000.jps.bak",
    ] {
        assert_eq!(std::fs::read(p.0.join(nome)).unwrap(), b"meu");
    }
}

/// Três leitores, cada um com o retrato que pegou, enquanto um escritor grava,
/// compacta e coleta sem parar. Nenhum retrato em uso perde um bloco.
#[test]
fn jepa_0003_r11_ler_enquanto_grava_compacta_e_coleta() {
    type Retrato = Arc<Vec<BlockRef>>;
    let p = Pasta::nova("juntos");
    let opts = Options {
        // Sem carência: aqui quem protege é só o retrato em uso.
        gc_grace_s: 0,
        ..opcoes()
    };
    let s = Storage::open(Env::os(), &p.0, opts).unwrap();
    // O último é o atual; os outros ficam enquanto alguém os segura.
    let retratos: Mutex<Vec<Retrato>> = Mutex::new(vec![Arc::default()]);
    let acabou = AtomicBool::new(false);
    let lidos = AtomicU64::new(0);
    std::thread::scope(|t| {
        for _ in 0..3 {
            t.spawn(|| {
                while !acabou.load(SeqCst) {
                    let r = retratos.lock().unwrap().last().unwrap().clone();
                    confere(&s, &r).unwrap();
                    lidos.fetch_add(r.len() as u64, SeqCst);
                }
            });
        }
        // Se o escritor falhar, os leitores param em vez de esperar para sempre.
        let feito = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut w = s.writer().unwrap();
            let mut apagados = 0;
            for g in 0..60u32 {
                let mut log = retratos.lock().unwrap().last().unwrap().to_vec();
                log.extend(grupo(&mut w, g * 4..g * 4 + 4).unwrap());
                if g % 4 == 3 {
                    log.iter().for_each(|r| w.copy(r).unwrap());
                    for (r, a) in log.iter_mut().zip(w.sync().unwrap()) {
                        r.addr = a;
                    }
                    // O que é velho demais deixa de valer.
                    log.drain(..log.len().saturating_sub(24));
                }
                retratos.lock().unwrap().push(Arc::new(log));
                let c = s.collect(|| {
                    let mut rs = retratos.lock().unwrap();
                    let atual = rs.len() - 1;
                    let mut i = 0;
                    rs.retain(|r| {
                        i += 1;
                        i > atual || Arc::strong_count(r) > 1
                    });
                    rs.iter()
                        .flat_map(|r| r.iter())
                        .map(|b| b.addr.shard)
                        .collect()
                });
                apagados += c.unwrap().removed.len();
            }
            apagados
        }));
        acabou.store(true, SeqCst);
        assert!(feito.unwrap() > 10, "a coleta quase não trabalhou");
    });
    assert!(lidos.load(SeqCst) > 100);
}

/// Disco cheio no sistema de arquivos de verdade, e não no simulado. Como
/// administrador, numa pasta vazia qualquer:
///
/// ```sh
/// mount -t tmpfs -o size=300k nada /mnt/pequeno
/// JEPA_DISCO_PEQUENO=/mnt/pequeno cargo test -p jepa-storage -- --ignored
/// ```
#[test]
#[ignore = "precisa de um disco pequeno montado"]
fn jepa_0008_r5_disco_cheio_de_verdade() {
    let raiz = std::env::var_os("JEPA_DISCO_PEQUENO").expect("JEPA_DISCO_PEQUENO");
    let p = Pasta(std::path::Path::new(&raiz).join("shards"));
    let s = Storage::open(Env::os(), &p.0, opcoes()).unwrap();
    let mut w = s.writer().unwrap();
    let mut log: Vec<BlockRef> = Vec::new();
    for _ in 0..3 {
        // Grava até não caber, e insiste: um bloco menor ainda pode caber.
        let mut recusas = 0;
        for g in 0..20_000u32 {
            match grupo(&mut w, g * 3..g * 3 + 3) {
                Ok(r) => log.extend(r),
                Err(e) => {
                    assert_eq!(e.code(), "JEPA_E_DISK_FULL", "{e}");
                    recusas += 1;
                    w.rollback().unwrap();
                }
            }
            if recusas == 20 {
                break;
            }
        }
        assert_eq!(recusas, 20, "o disco é grande demais para este teste");
        assert_eq!(s.broken(), None);
        confere(&s, &log).unwrap();
        // Abre espaço: o shard mais antigo sai, com os blocos dele.
        let ultimo = log.last().unwrap().addr.shard;
        let sai = log[0].addr.shard;
        assert_ne!(sai, ultimo);
        std::fs::remove_file(p.0.join(format!("{sai}.jps"))).unwrap();
        log.retain(|r| r.addr.shard != sai);
    }
    drop((w, s));
    let s = Storage::open(Env::os(), &p.0, opcoes()).unwrap();
    let r = s.recover(log.clone()).unwrap();
    assert!(r.damaged.is_empty(), "{r:?}");
    confere(&s, &log).unwrap();
}
