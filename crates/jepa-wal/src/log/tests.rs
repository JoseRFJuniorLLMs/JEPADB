use super::*;
use jepa_types::io::{Clock, DirEntry, Entropy, Fs, OsClock, OsEntropy, OsFs};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};

const ID: [u8; 16] = [9; 16];

/// O disco de verdade, com defeitos marcados para acontecer.
#[derive(Debug, Default)]
struct Plan {
    /// A próxima escrita grava só estes bytes e falha.
    short_write: AtomicU64,
    fail_sync: AtomicBool,
    fail_set_len: AtomicBool,
    fail_rename: AtomicBool,
    syncs: AtomicU64,
    /// Um disco que demora, como os de verdade.
    slow_sync: AtomicBool,
}

#[derive(Debug)]
struct BadFs(Arc<Plan>);
#[derive(Debug)]
struct BadFile(Box<dyn File>, Arc<Plan>);

fn cheio() -> io::Error {
    io::ErrorKind::StorageFull.into()
}

impl Fs for BadFs {
    fn open(&self, p: &Path, m: OpenMode) -> io::Result<Box<dyn File>> {
        Ok(Box::new(BadFile(OsFs.open(p, m)?, self.0.clone())))
    }
    fn create_dir_all(&self, p: &Path) -> io::Result<()> {
        OsFs.create_dir_all(p)
    }
    fn read_dir(&self, p: &Path) -> io::Result<Vec<DirEntry>> {
        OsFs.read_dir(p)
    }
    fn exists(&self, p: &Path) -> io::Result<bool> {
        OsFs.exists(p)
    }
    fn rename(&self, a: &Path, b: &Path) -> io::Result<()> {
        if self.0.fail_rename.swap(false, SeqCst) {
            return Err(cheio());
        }
        OsFs.rename(a, b)
    }
    fn remove_file(&self, p: &Path) -> io::Result<()> {
        OsFs.remove_file(p)
    }
    fn sync_dir(&self, p: &Path) -> io::Result<()> {
        OsFs.sync_dir(p)
    }
}

impl File for BadFile {
    fn read_at(&self, pos: u64, buf: &mut [u8]) -> io::Result<usize> {
        // Leituras curtas são permitidas, e muito código esquece.
        let n = buf.len().min(1000);
        self.0.read_at(pos, &mut buf[..n])
    }
    fn write_at(&self, pos: u64, buf: &[u8]) -> io::Result<usize> {
        let n = self.1.short_write.swap(0, SeqCst) as usize;
        if n > 0 {
            self.0.write_all_at(pos, &buf[..(n - 1).min(buf.len())])?;
            return Err(cheio());
        }
        self.0.write_at(pos, buf)
    }
    fn len(&self) -> io::Result<u64> {
        self.0.len()
    }
    fn set_len(&self, n: u64) -> io::Result<()> {
        if self.1.fail_set_len.swap(false, SeqCst) {
            return Err(cheio());
        }
        self.0.set_len(n)
    }
    fn sync(&self) -> io::Result<()> {
        self.1.syncs.fetch_add(1, SeqCst);
        if self.1.fail_sync.swap(false, SeqCst) {
            return Err(io::Error::other("defeito no disco"));
        }
        if self.1.slow_sync.load(SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        self.0.sync()
    }
    fn try_lock(&self) -> io::Result<bool> {
        self.0.try_lock()
    }
}

fn env() -> (Env, Arc<Plan>) {
    let plan = Arc::new(Plan::default());
    let clock: Arc<dyn Clock> = Arc::new(OsClock::default());
    let entropy: Arc<dyn Entropy> = Arc::new(OsEntropy);
    let fs = Arc::new(BadFs(plan.clone()));
    (Env { fs, clock, entropy }, plan)
}

fn open(dir: &Path, max: u64) -> Result<(Log, OpenReport)> {
    let opts = LogOptions {
        segment_max_bytes: max,
    };
    Log::open(env().0, dir, ID, opts)
}

fn put(log: &Log, kind: u16, p: &[u8]) -> Lsn {
    let l = log.append(kind, p).unwrap();
    log.sync(l).unwrap();
    l
}

fn all(log: &Log, from: u64) -> Result<Vec<(u64, u16, Vec<u8>)>> {
    let mut v = Vec::new();
    log.read_from(Lsn(from), &mut |r| {
        v.push((r.lsn.0, r.kind, r.payload.to_vec()));
        Ok(())
    })?;
    Ok(v)
}

fn body(i: u64) -> Vec<u8> {
    vec![i as u8; (i * 7 % 90) as usize]
}

fn copy(de: &Path) -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    for e in std::fs::read_dir(de).unwrap() {
        let e = e.unwrap();
        if e.file_type().unwrap().is_file() {
            std::fs::copy(e.path(), d.path().join(e.file_name())).unwrap();
        }
    }
    d
}

fn seg(dir: &Path, n: u64) -> PathBuf {
    dir.join(segment::file_name(n))
}

#[test]
fn grava_troca_de_segmento_reabre_e_le_de_qualquer_ponto() {
    let d = tempfile::tempdir().unwrap();
    let (log, r) = open(d.path(), 600).unwrap();
    assert!(r.created);
    assert_eq!((log.head(), log.durable()), (Lsn(0), Lsn(0)));
    assert_eq!(all(&log, 0).unwrap(), []);
    let mut chains = vec![log.chain_at(Lsn(0)).unwrap()];
    for i in 1..=50 {
        assert_eq!(put(&log, i as u16, &body(i)), Lsn(i));
        chains.push(log.chain_at(Lsn(i)).unwrap());
    }
    let antes = log.verify().unwrap();
    assert!(antes.segments > 5);
    assert_eq!((antes.records, antes.head), (50, Lsn(50)));
    drop(log);

    let (log, r) = open(d.path(), 600).unwrap();
    assert_eq!(r, OpenReport::default());
    assert_eq!(log.verify().unwrap(), antes);
    let esperado: Vec<_> = (1..=50).map(|i| (i, i as u16, body(i))).collect();
    for from in 0..=51u64 {
        let i = from.max(1) as usize - 1;
        assert_eq!(all(&log, from).unwrap(), esperado[i..], "desde {from}");
    }
    // Fora de ordem, sem nada lido antes nesta abertura.
    let outro = open(d.path(), 600).unwrap().0;
    for i in (1..=50).rev().chain([7, 50, 1]) {
        assert_eq!(outro.read_one(Lsn(i)).unwrap(), (i as u16, body(i)));
        assert_eq!(log.read_one(Lsn(i)).unwrap(), (i as u16, body(i)));
    }
    for i in [0, 51] {
        assert_eq!(log.read_one(Lsn(i)).unwrap_err().code(), "JEPA_E_NOT_FOUND");
    }
    for (i, c) in chains.iter().enumerate() {
        assert_eq!(&log.chain_at(Lsn(i as u64)).unwrap(), c);
    }
    assert_eq!(log.chain_at(Lsn(51)).unwrap_err().code(), "JEPA_E_STALE");
    assert_eq!(put(&log, 1, b"x"), Lsn(51));
}

/// A lição do HeraclitusDB: perto do tamanho máximo é onde as contas erram.
#[test]
fn perto_do_tamanho_maximo() {
    let d = tempfile::tempdir().unwrap();
    let (log, _) = open(d.path(), 1 << 20).unwrap();
    let mut certo = Vec::new();
    for (i, n) in [0, 1, MAX_RECORD_BYTES - 1, MAX_RECORD_BYTES]
        .into_iter()
        .enumerate()
    {
        let p = vec![i as u8 + 1; n];
        certo.push((put(&log, 3, &p).0, 3, p));
    }
    let e = log.append(3, &vec![0; MAX_RECORD_BYTES + 1]).unwrap_err();
    assert_eq!(e.code(), "JEPA_E_TOO_LARGE");
    certo.push((put(&log, 3, b"depois").0, 3, b"depois".to_vec()));
    drop(log);
    let (log, r) = open(d.path(), 1 << 20).unwrap();
    assert_eq!(r, OpenReport::default());
    assert!(all(&log, 0).unwrap() == certo);
}

/// Uma escrita não confirmada, cortada em qualquer byte, some inteira; o que foi
/// confirmado fica.
#[test]
fn jepa_0001_r1_cauda_nao_confirmada_cortada_em_qualquer_ponto() {
    let d = tempfile::tempdir().unwrap();
    let (log, _) = open(d.path(), 1 << 20).unwrap();
    put(&log, 1, b"um");
    put(&log, 2, b"dois");
    let confirmado = std::fs::metadata(seg(d.path(), 1)).unwrap().len();
    log.append(3, b"tres, sem sync").unwrap();
    log.append(4, b"quatro, sem sync").unwrap();
    let inteiro = std::fs::read(seg(d.path(), 1)).unwrap();
    drop(log);

    for corte in confirmado as usize..inteiro.len() {
        for estrago in [false, true] {
            let c = copy(d.path());
            let mut b = inteiro[..corte].to_vec();
            if estrago {
                // Páginas que não chegaram ao disco voltam em zeros.
                b.resize(inteiro.len(), 0);
            }
            std::fs::write(seg(c.path(), 1), &b).unwrap();
            let (log, r) = open(c.path(), 1 << 20).unwrap();
            let lido = all(&log, 0).unwrap();
            assert!(lido.len() >= 2 && lido[1].2 == b"dois", "corte em {corte}");
            assert!(lido.iter().skip(2).all(|x| x.2.ends_with(b"sem sync")));
            if let Some(t) = r.tail_cut {
                assert_eq!(std::fs::read(t.saved_to).unwrap(), b[t.offset as usize..]);
            }
            let l = put(&log, 9, b"novo");
            assert_eq!(l.0, lido.len() as u64 + 1);
            drop(log);
            let (log, r) = open(c.path(), 1 << 20).unwrap();
            assert_eq!(r.tail_cut, None);
            assert_eq!(all(&log, l.0).unwrap()[0].2, b"novo");
        }
    }
}

/// Um bit trocado, ou bytes em falta, no que foi confirmado: o log se recusa a
/// abrir, e não mexe no arquivo.
#[test]
fn estrago_no_confirmado_recusa_e_nao_corta() {
    let d = tempfile::tempdir().unwrap();
    let (log, _) = open(d.path(), 1 << 20).unwrap();
    for i in 1..=4 {
        put(&log, 0, &body(i));
    }
    drop(log);
    let bom = std::fs::read(seg(d.path(), 1)).unwrap();
    for com_marca in [true, false] {
        for i in 0..bom.len() {
            let mut b = bom.clone();
            b[i] ^= 0x10;
            std::fs::write(seg(d.path(), 1), &b).unwrap();
            // Sem a marca, um tamanho estragado no último quadro é indistinguível
            // de uma escrita interrompida; com ela, não.
            let c = copy(d.path());
            if !com_marca {
                std::fs::remove_file(c.path().join(mark::NAME)).unwrap();
            }
            match open(c.path(), 1 << 20) {
                Err(e) => {
                    assert!(
                        matches!(e.code(), "JEPA_E_CORRUPT" | "JEPA_E_FORMAT"),
                        "byte {i}: {e}"
                    );
                    assert_eq!(std::fs::read(seg(c.path(), 1)).unwrap(), b);
                }
                Ok((log, r)) => {
                    assert!(!com_marca, "byte {i} estragado e o log abriu");
                    assert!(r.tail_cut.is_some() && log.head() == Lsn(3), "byte {i}");
                }
            }
        }
    }
    for n in 0..bom.len() {
        std::fs::write(seg(d.path(), 1), &bom[..n]).unwrap();
        assert!(open(d.path(), 1 << 20).is_err(), "cortado em {n}");
    }
}

#[test]
fn estrago_em_segmento_fechado_aparece_na_leitura() {
    let d = tempfile::tempdir().unwrap();
    let (log, _) = open(d.path(), 400).unwrap();
    for i in 1..=30 {
        put(&log, 0, &body(i));
    }
    drop(log);
    let alvo = seg(d.path(), 2);
    let bom = std::fs::read(&alvo).unwrap();
    let dele = Lsn(SegmentHeader::decode(&bom, &alvo).unwrap().first_lsn);
    for i in segment::HEADER..bom.len() {
        let mut b = bom.clone();
        b[i] ^= 1;
        std::fs::write(&alvo, &b).unwrap();
        let (log, _) = open(d.path(), 400).unwrap();
        assert_eq!(log.verify().unwrap_err().code(), "JEPA_E_CORRUPT");
        assert_eq!(all(&log, 1).unwrap_err().code(), "JEPA_E_CORRUPT");
        assert_eq!(log.read_one(dele).unwrap_err().code(), "JEPA_E_CORRUPT");
    }
    // Cortado, ou sumido: nem abre.
    std::fs::write(&alvo, &bom[..bom.len() - 1]).unwrap();
    assert!(open(d.path(), 400).is_err());
    std::fs::remove_file(&alvo).unwrap();
    assert!(open(d.path(), 400).is_err());
    std::fs::write(&alvo, &bom).unwrap();
    open(d.path(), 400).unwrap().0.verify().unwrap();
}

/// Trocar um registro antigo e refazer o CRC engana o CRC, e não a corrente.
#[test]
fn registro_trocado_com_crc_refeito_e_visto() {
    let d = tempfile::tempdir().unwrap();
    let (log, _) = open(d.path(), 300).unwrap();
    for _ in 0..12 {
        put(&log, 1, b"aprovado: nao");
    }
    drop(log);
    let p = seg(d.path(), 1);
    let mut b = std::fs::read(&p).unwrap();
    let q = frame::decode(&b[segment::HEADER..]).unwrap();
    let falso = frame::encode(q.lsn, q.durable, q.hlc, q.kind, b"aprovado: sim");
    b[segment::HEADER..segment::HEADER + falso.len()].copy_from_slice(&falso);
    std::fs::write(&p, &b).unwrap();
    let (log, _) = open(d.path(), 300).unwrap();
    let e = log.verify().unwrap_err();
    assert!(e.to_string().contains("trocado"), "{e}");
}

#[test]
fn disco_cheio_desfaz_o_pedaco_e_continua() {
    let d = tempfile::tempdir().unwrap();
    let (env, plan) = env();
    let (log, _) = Log::open(env, d.path(), ID, LogOptions::default()).unwrap();
    put(&log, 1, b"um");
    for n in [1u64, 2, 20, 45] {
        plan.short_write.store(n, SeqCst);
        let e = log.append(1, b"nao cabe no disco").unwrap_err();
        assert_eq!(e.code(), "JEPA_E_DISK_FULL");
    }
    assert_eq!(put(&log, 1, b"dois"), Lsn(2));
    drop(log);
    let (log, r) = open(d.path(), 1 << 20).unwrap();
    assert_eq!(r, OpenReport::default());
    assert_eq!(all(&log, 1).unwrap().len(), 2);
}

#[test]
fn se_nao_da_para_desfazer_ou_o_fsync_falha_o_log_para() {
    for caso in 0..2 {
        let d = tempfile::tempdir().unwrap();
        let (env, plan) = env();
        let (log, _) = Log::open(env, d.path(), ID, LogOptions::default()).unwrap();
        put(&log, 1, b"um");
        if caso == 0 {
            plan.short_write.store(10, SeqCst);
            plan.fail_set_len.store(true, SeqCst);
            assert_eq!(log.append(1, b"x").unwrap_err().code(), "JEPA_E_READ_ONLY");
        } else {
            let l = log.append(1, b"x").unwrap();
            plan.fail_sync.store(true, SeqCst);
            assert_eq!(log.sync(l).unwrap_err().code(), "JEPA_E_READ_ONLY");
            // Repetir não conserta, mesmo que o disco agora responda que sim.
            assert_eq!(log.sync(l).unwrap_err().code(), "JEPA_E_READ_ONLY");
        }
        assert_eq!(log.append(1, b"y").unwrap_err().code(), "JEPA_E_READ_ONLY");
        assert_eq!(all(&log, 1).unwrap()[0].2, b"um");
        assert_eq!(log.durable(), Lsn(1));
        drop(log);
        let (log, _) = open(d.path(), 1 << 20).unwrap();
        assert_eq!(all(&log, 1).unwrap()[0].2, b"um");
        put(&log, 1, b"volta a gravar");
    }
}

#[test]
fn falha_na_troca_de_segmento_nao_deixa_dois_abertos() {
    let d = tempfile::tempdir().unwrap();
    let (env, plan) = env();
    let opts = LogOptions {
        segment_max_bytes: 350,
    };
    let (log, _) = Log::open(env, d.path(), ID, opts).unwrap();
    put(&log, 1, &[1; 120]);
    plan.fail_rename.store(true, SeqCst);
    assert_eq!(
        log.append(1, &[2; 120]).unwrap_err().code(),
        "JEPA_E_DISK_FULL"
    );
    put(&log, 1, b"cabe no antigo");
    put(&log, 1, &[3; 120]);
    assert_eq!(log.verify().unwrap().segments, 2);
    drop(log);
    let (log, _) = open(d.path(), 350).unwrap();
    assert_eq!(log.verify().unwrap().records, 3);
}

#[test]
fn um_fsync_serve_a_varios() {
    let d = tempfile::tempdir().unwrap();
    let (env, plan) = env();
    let opts = LogOptions {
        segment_max_bytes: 20_000,
    };
    let (log, _) = Log::open(env, d.path(), ID, opts).unwrap();
    plan.slow_sync.store(true, SeqCst);
    let antes = plan.syncs.load(SeqCst);
    std::thread::scope(|s| {
        for t in 0..16u8 {
            let log = &log;
            s.spawn(move || {
                for i in 0..50u8 {
                    let l = log.append(t as u16, &[t, i]).unwrap();
                    log.sync(l).unwrap();
                    assert!(log.durable() >= l);
                }
            });
        }
    });
    let gastos = plan.syncs.load(SeqCst) - antes;
    assert!(gastos < 800, "{gastos} fsync para 800 registros");
    let v = all(&log, 1).unwrap();
    assert_eq!(v.len(), 800);
    for t in 0..16u16 {
        let dele: Vec<u8> = v.iter().filter(|x| x.1 == t).map(|x| x.2[1]).collect();
        assert_eq!(dele, (0..50).collect::<Vec<u8>>());
    }
    log.verify().unwrap();
}

#[test]
fn log_sumido_ou_de_outro_banco() {
    let d = tempfile::tempdir().unwrap();
    put(&open(d.path(), 1 << 20).unwrap().0, 1, b"x");
    let e = Log::open(env().0, d.path(), [1; 16], LogOptions::default()).unwrap_err();
    assert!(e.to_string().contains("outro banco"));
    std::fs::remove_file(seg(d.path(), 1)).unwrap();
    let e = open(d.path(), 1 << 20).unwrap_err();
    assert!(e.to_string().contains("há 0 segmentos"), "{e}");
}

/// O último segmento tem o que foi confirmado por último, e nenhum cabeçalho
/// depois dele o denuncia. Quem sabe que ele existiu é a marca.
#[test]
fn ultimo_segmento_sumido_e_recusado() {
    for registros in 1..=12 {
        let d = tempfile::tempdir().unwrap();
        let (log, _) = open(d.path(), 300).unwrap();
        for _ in 0..registros {
            put(&log, 0, &[7; 60]);
        }
        let ultimo = log.verify().unwrap().segments;
        drop(log);
        std::fs::remove_file(seg(d.path(), ultimo)).unwrap();
        let e = open(d.path(), 300).map(|(l, _)| l.head()).unwrap_err();
        assert_eq!(e.code(), "JEPA_E_CORRUPT");
    }
}

/// Um registro do segmento aberto trocado, com o CRC refeito, enquanto o banco
/// está no ar: não há segmento seguinte para desmentir, mas há a corrente que o
/// banco tem na memória.
#[test]
fn registro_trocado_no_segmento_aberto_e_visto() {
    let d = tempfile::tempdir().unwrap();
    let (log, _) = open(d.path(), 1 << 20).unwrap();
    for _ in 0..3 {
        put(&log, 1, b"aprovado: nao");
    }
    log.verify().unwrap();
    let p = seg(d.path(), 1);
    let mut b = std::fs::read(&p).unwrap();
    let q = frame::decode(&b[segment::HEADER..]).unwrap();
    let falso = frame::encode(q.lsn, q.durable, q.hlc, q.kind, b"aprovado: sim");
    b[segment::HEADER..segment::HEADER + falso.len()].copy_from_slice(&falso);
    std::fs::write(&p, &b).unwrap();
    let e = log.verify().unwrap_err();
    assert!(e.to_string().contains("trocado"), "{e}");
    // A cópia de segurança não leva a troca adiante.
    let copia = tempfile::tempdir().unwrap();
    let e = log.copy_to(copia.path(), Lsn(3)).unwrap_err();
    assert!(e.to_string().contains("trocado"), "{e}");
}
