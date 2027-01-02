//! O log: abrir, acrescentar, confirmar e reler.

use crate::frame::{self, Tail};
use crate::mark::{self, Mark, Point};
use crate::segment::{self, first_chain, next_chain, Chain, SegmentHeader};
use jepa_types::error::IoContext;
use jepa_types::io::{Env, File, OpenMode};
use jepa_types::limits::MAX_RECORD_BYTES;
use jepa_types::{Error, EventLog, LogRecord, Lsn, Result};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

const QUARANTINE: &str = "quarentena";
/// De quantos segmentos fechados se guarda onde cada registro começa.
const OFFSET_TABLES: usize = 64;
/// Com isto a posição de um registro sempre cabe em 32 bits.
const SEGMENT_LIMIT: u64 = 1 << 30;

#[derive(Debug, Clone, Copy)]
pub struct LogOptions {
    /// Passou disto, o próximo registro abre outro segmento.
    pub segment_max_bytes: u64,
}

impl Default for LogOptions {
    fn default() -> Self {
        Self {
            segment_max_bytes: 32 << 20,
        }
    }
}

/// Uma cauda que foi cortada ao abrir: bytes que nenhuma marca de durabilidade
/// cobre, e por isso ninguém recebeu confirmação deles. Mesmo assim ficam
/// guardados. A única dúvida possível está em [`OpenReport::unproven_after`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TailCut {
    pub segment: PathBuf,
    pub offset: u64,
    pub bytes: u64,
    /// O LSN que o pedaço teria, e que será dado de novo.
    pub lsn: Lsn,
    pub why: &'static str,
    pub saved_to: PathBuf,
}

/// O que a abertura encontrou.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpenReport {
    pub created: bool,
    pub tail_cut: Option<TailCut>,
    /// A marca de durabilidade não estava inteira. Até este LSN está tudo aqui; se
    /// algo confirmado **depois** dele se perdeu, não há como saber. Uma queda no
    /// meio da escrita da marca deixa o mesmo sinal, e nesse caso nada se perdeu.
    pub unproven_after: Option<Lsn>,
}

/// O que uma conferência completa encontrou.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogReport {
    pub segments: u64,
    pub records: u64,
    pub bytes: u64,
    pub head: Lsn,
    /// A corrente até `head`. Guardada fora do banco, prova depois que nenhum
    /// registro até aqui mudou.
    pub chain: [u8; 32],
}

/// Um segmento já fechado, ou o aberto. Os fechados têm tamanho conhecido pelo
/// cabeçalho do seguinte.
#[derive(Debug, Clone)]
struct Segment {
    path: PathBuf,
    header: SegmentHeader,
}

#[derive(Debug)]
struct State {
    /// Em ordem; o último é o aberto.
    segments: Vec<Segment>,
    file: Arc<dyn File>,
    /// Bytes válidos no segmento aberto.
    len: u64,
    /// Onde cada registro do segmento aberto começa.
    offsets: Vec<u32>,
    next: u64,
    chain: Chain,
    hlc: u64,
}

/// O que existia em um instante.
struct View {
    segments: Vec<Segment>,
    /// Bytes do segmento aberto.
    len: u64,
    head: u64,
    chain: Chain,
}

/// Quem espera pelo disco.
#[derive(Debug, Default)]
struct Sync {
    durable: u64,
    running: bool,
    /// Depois de um `fsync` que falhou, o sistema pode dar por gravado o que não
    /// gravou. Repetir não conserta: só reabrir, que relê o disco.
    dead: Option<String>,
}

/// O log do JEPADB.
///
/// Abrir o mesmo log duas vezes ao mesmo tempo estraga os dois. Quem tranca a
/// pasta do banco é o motor.
#[derive(Debug)]
pub struct Log {
    env: Env,
    dir: PathBuf,
    db_id: [u8; 16],
    opts: LogOptions,
    state: Mutex<State>,
    sync: Mutex<Sync>,
    wake: Condvar,
    mark: Mutex<Mark>,
    /// Onde cada registro começa, nos segmentos fechados lidos há pouco.
    tables: Mutex<VecDeque<(u64, Arc<[u32]>)>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Lê um segmento inteiro para a memória.
fn load(env: &Env, path: &Path, len: Option<u64>) -> Result<Vec<u8>> {
    let what = || format!("ler {}", path.display());
    let f = env.fs.open(path, OpenMode::Read).ctx(what)?;
    let has = f.len().ctx(what)?;
    let want = len.unwrap_or(has);
    if has < want {
        return Err(Error::Corrupt(format!(
            "{}: o arquivo tem {has} bytes, e {want} tinham sido confirmados",
            path.display()
        )));
    }
    let mut v = vec![0u8; want as usize];
    f.read_exact_at(0, &mut v).ctx(what)?;
    Ok(v)
}

/// O fim de uma varredura.
struct Scan {
    /// Onde o próximo quadro começaria.
    at: usize,
    next: u64,
    chain: Chain,
    hlc: u64,
    offsets: Vec<u32>,
}

/// Percorre os quadros de um segmento. Para no primeiro ilegível. Um quadro que
/// confere e está fora de ordem nunca é cauda: é erro na hora.
fn scan(
    bytes: &[u8],
    header: &SegmentHeader,
    path: &Path,
    mut f: impl FnMut(LogRecord<'_>, &Chain) -> Result<()>,
) -> Result<Scan> {
    let mut s = Scan {
        at: segment::HEADER,
        next: header.first_lsn,
        chain: header.chain,
        hlc: header.created_hlc,
        offsets: Vec::new(),
    };
    while let Ok(q) = frame::decode(&bytes[s.at..]) {
        if q.lsn != s.next || q.hlc < s.hlc || q.durable >= q.lsn {
            return Err(Error::Corrupt(format!(
                "{}: no byte {} está o registro {} (hlc {}), e devia vir o {} (hlc {} ou mais)",
                path.display(),
                s.at,
                q.lsn,
                q.hlc,
                s.next,
                s.hlc
            )));
        }
        s.chain = next_chain(&s.chain, &bytes[s.at..s.at + q.len]);
        f(
            LogRecord {
                lsn: Lsn(q.lsn),
                hlc: q.hlc,
                kind: q.kind,
                payload: q.payload,
            },
            &s.chain,
        )?;
        s.offsets.push(s.at as u32);
        s.at += q.len;
        s.next += 1;
        s.hlc = q.hlc;
    }
    Ok(s)
}

/// Os segmentos da pasta, em ordem e sem falta, com os cabeçalhos conferidos.
fn list(env: &Env, dir: &Path, db_id: &[u8; 16]) -> Result<Vec<Segment>> {
    let entradas = env
        .fs
        .read_dir(dir)
        .ctx(|| format!("listar {}", dir.display()))?;
    let mut numeros: Vec<(u64, PathBuf)> = entradas
        .into_iter()
        .filter(|e| !e.is_dir)
        .filter_map(|e| Some((segment::parse_name(&e.path)?, e.path)))
        .collect();
    numeros.sort();
    let mut v: Vec<Segment> = Vec::with_capacity(numeros.len());
    for (i, (n, path)) in numeros.into_iter().enumerate() {
        if n != i as u64 + 1 {
            return Err(Error::Corrupt(format!(
                "falta o segmento {} do log: o seguinte que existe é {}",
                i + 1,
                path.display()
            )));
        }
        let what = || format!("ler {}", path.display());
        let f = env.fs.open(&path, OpenMode::Read).ctx(what)?;
        let mut b = vec![0u8; (f.len().ctx(what)? as usize).min(segment::HEADER)];
        f.read_exact_at(0, &mut b).ctx(what)?;
        let header = SegmentHeader::decode(&b, &path)?;
        if header.db_id != *db_id {
            return Err(Error::Corrupt(format!(
                "{} é de outro banco",
                path.display()
            )));
        }
        let certo = header.number == n
            && match v.last() {
                None => header.first_lsn == 1 && header.chain == first_chain(db_id),
                Some(a) => header.first_lsn > a.header.first_lsn,
            };
        if !certo {
            return Err(Error::Corrupt(format!(
                "{} não continua o segmento anterior",
                path.display()
            )));
        }
        v.push(Segment { path, header });
    }
    Ok(v)
}

impl Log {
    /// Abre o log em `dir`, criando-o se não existir.
    ///
    /// Recusa abrir se algo confirmado falta ou não confere. Corta, guardando uma
    /// cópia, só o que nenhum `fsync` tinha devolvido.
    pub fn open(
        env: Env,
        dir: &Path,
        db_id: [u8; 16],
        mut opts: LogOptions,
    ) -> Result<(Self, OpenReport)> {
        opts.segment_max_bytes = opts.segment_max_bytes.min(SEGMENT_LIMIT);
        env.create_dir(dir)
            .ctx(|| format!("criar {}", dir.display()))?;
        let mut report = OpenReport::default();
        let mut segments = list(&env, dir, &db_id)?;
        let mark::Reading { point, incomplete } = mark::read(&env, dir)?;
        // Sem marca nenhuma também não se sabe, a não ser em um log que nasce agora.
        let unproven = incomplete || point.is_none() && !segments.is_empty();
        // O segmento já estava no disco quando a marca passou a falar dele.
        let marcado = point.map_or(0, |p| p.segment);
        if marcado > segments.len() as u64 {
            return Err(Error::Corrupt(format!(
                "{}: há {} segmentos do log, e o {marcado} já tinha registro confirmado",
                dir.display(),
                segments.len()
            )));
        }
        let mut mark = Mark::open(&env, dir)?;

        if segments.is_empty() {
            let header = SegmentHeader {
                db_id,
                number: 1,
                first_lsn: 1,
                prev_len: 0,
                chain: first_chain(&db_id),
                created_hlc: hlc(&env, 0),
            };
            segments.push(create(&env, dir, header)?);
            report.created = true;
        }

        // Os fechados: o tamanho de cada um está no cabeçalho do seguinte.
        for par in segments.windows(2) {
            let has = env
                .fs
                .open(&par[0].path, OpenMode::Read)
                .and_then(|f| f.len())
                .ctx(|| format!("ler {}", par[0].path.display()))?;
            if has != par[1].header.prev_len {
                return Err(Error::Corrupt(format!(
                    "{} tem {has} bytes, e foi fechado com {}",
                    par[0].path.display(),
                    par[1].header.prev_len
                )));
            }
        }

        let Some(open) = segments.last().cloned() else {
            return Err(Error::Corrupt("o log está sem segmento aberto".into()));
        };
        let bytes = load(&env, &open.path, None)?;
        let s = scan(&bytes, &open.header, &open.path, |_, _| Ok(()))?;
        let confirmed = point
            .filter(|p| p.segment == open.header.number)
            .map(|p| p.bytes);
        if let Some(c) = confirmed {
            if (bytes.len() as u64) < c || (s.at as u64) < c {
                return Err(Error::Corrupt(format!(
                    "{}: só dá para ler até o byte {}, e até o {c} já tinha sido confirmado (o \
                     arquivo tem {})",
                    open.path.display(),
                    s.at,
                    bytes.len()
                )));
            }
        }
        let file: Arc<dyn File> = Arc::from(
            env.fs
                .open(&open.path, OpenMode::ReadWrite)
                .ctx(|| format!("abrir {}", open.path.display()))?,
        );
        if s.at < bytes.len() {
            let rest = &bytes[s.at..];
            match frame::classify(rest, s.next, confirmed.map(|_| true)) {
                Tail::Corrupt(why) => {
                    return Err(Error::Corrupt(format!(
                        "{}, byte {}: {why}",
                        open.path.display(),
                        s.at
                    )))
                }
                Tail::Cut(why) => {
                    let saved_to = quarantine(&env, dir, open.header.number, s.at as u64, rest)?;
                    file.set_len(s.at as u64)
                        .ctx(|| format!("cortar a cauda de {}", open.path.display()))?;
                    report.tail_cut = Some(TailCut {
                        segment: open.path.clone(),
                        offset: s.at as u64,
                        bytes: rest.len() as u64,
                        lsn: Lsn(s.next),
                        why,
                        saved_to,
                    });
                }
            }
        }
        // O que se leu pode estar só na memória do sistema. E sincronizar não basta:
        // se um `fsync` falhou antes de o processo anterior morrer, o sistema dá
        // aquelas páginas por gravadas, e o próximo responde que sim sem escrever
        // nada. Reescrever os mesmos bytes as torna pendentes outra vez.
        let garantido = confirmed.unwrap_or(0) as usize;
        file.write_all_at(garantido as u64, &bytes[garantido..s.at])
            .and_then(|()| file.sync())
            .ctx(|| format!("garantir {} no disco", open.path.display()))?;
        mark.advance(Point {
            segment: open.header.number,
            bytes: s.at as u64,
        })?;

        let durable = s.next - 1;
        report.unproven_after = unproven.then_some(Lsn(durable));
        Ok((
            Self {
                env,
                dir: dir.to_owned(),
                db_id,
                opts,
                state: Mutex::new(State {
                    segments,
                    file,
                    len: s.at as u64,
                    offsets: s.offsets,
                    next: s.next,
                    chain: s.chain,
                    hlc: s.hlc,
                }),
                sync: Mutex::new(Sync {
                    durable,
                    ..Default::default()
                }),
                wake: Condvar::new(),
                mark: Mutex::new(mark),
                tables: Mutex::default(),
            },
            report,
        ))
    }

    /// Confere todos os registros e a corrente inteira, sem escrever nada.
    pub fn verify(&self) -> Result<LogReport> {
        let v = self.view();
        let mut report = LogReport {
            segments: v.segments.len() as u64,
            records: 0,
            bytes: 0,
            head: Lsn(v.head),
            chain: v.chain,
        };
        self.walk(&v, 0..v.segments.len(), 0, |_, _| {
            report.records += 1;
            Ok(())
        })?;
        let fechados = v.segments.iter().skip(1).map(|s| s.header.prev_len);
        report.bytes = fechados.sum::<u64>() + v.len;
        Ok(report)
    }

    /// A corrente até `lsn`, incluído; a inicial, para o LSN zero. Um *checkpoint*
    /// que guardou outra é de outra história.
    pub fn chain_at(&self, lsn: Lsn) -> Result<[u8; 32]> {
        if lsn == Lsn::ZERO {
            return Ok(first_chain(&self.db_id));
        }
        let v = self.view();
        if lsn.0 == v.head {
            return Ok(v.chain);
        }
        if lsn.0 > v.head {
            return Err(Error::Stale {
                at: Lsn(v.head),
                wanted: lsn,
            });
        }
        let i = v.segments.partition_point(|s| s.header.first_lsn <= lsn.0);
        if let Some(s) = v.segments.get(i) {
            if s.header.first_lsn == lsn.0 + 1 {
                return Ok(s.header.chain);
            }
        }
        let mut achada = None;
        self.walk(&v, i - 1..i, lsn.0, |r, c| {
            if r.lsn == lsn {
                achada = Some(*c);
            }
            Ok(())
        })?;
        achada.ok_or_else(|| Error::Corrupt(format!("o registro {lsn} sumiu do log")))
    }

    /// Copia para `dir`, que não pode ter log, tudo até `upto`, que tem de estar
    /// confirmado. São os mesmos bytes, conferidos na leitura, e por isso a mesma
    /// corrente: a cópia é prova de que é a mesma história.
    pub fn copy_to(&self, dir: &Path, upto: Lsn) -> Result<()> {
        if upto > self.durable() {
            return Err(Error::Invalid(format!(
                "copiar o log até o registro {upto}, que ainda não está confirmado"
            )));
        }
        let what = || format!("copiar o log para {}", dir.display());
        self.env.create_dir(dir).ctx(what)?;
        if !list(&self.env, dir, &self.db_id)?.is_empty() {
            return Err(Error::Conflict(format!(
                "já há um log em {}",
                dir.display()
            )));
        }
        let v = self.view();
        // O primeiro segmento vai sempre: um log vazio também é um log.
        let n = v
            .segments
            .partition_point(|s| s.header.first_lsn <= upto.0)
            .max(1);
        let mut end = Point::default();
        for (i, s) in v.segments[..n].iter().enumerate() {
            let seguinte = v.segments.get(i + 1).map(|s| s.header);
            let len = seguinte.map_or(v.len, |h| h.prev_len);
            let bytes = load(&self.env, &s.path, Some(len))?;
            if SegmentHeader::decode(&bytes, &s.path)? != s.header {
                return Err(Error::Corrupt(format!(
                    "{}: o cabeçalho mudou desde que o banco abriu",
                    s.path.display()
                )));
            }
            let seen = scan(&bytes, &s.header, &s.path, |_, _| Ok(()))?;
            let last = upto.0.min(seguinte.map_or(upto.0, |h| h.first_lsn - 1));
            if seen.next <= last {
                return Err(Error::Corrupt(format!(
                    "{}: falta o registro {}",
                    s.path.display(),
                    seen.next
                )));
            }
            if seen.chain != seguinte.map_or(v.chain, |h| h.chain) {
                return Err(Error::Corrupt(format!(
                    "{}: algum registro foi trocado desde que foi gravado",
                    s.path.display()
                )));
            }
            // O registro depois do último fica de fora, e com ele todos os outros.
            let after = (upto.0 + 1 - s.header.first_lsn) as usize;
            let cut = seen.offsets.get(after).map_or(seen.at, |o| *o as usize);
            let path = dir.join(segment::file_name(s.header.number));
            self.env.publish(&path, &bytes[..cut]).ctx(what)?;
            end = Point {
                segment: s.header.number,
                bytes: cut as u64,
            };
        }
        Mark::open(&self.env, dir)?.advance(end)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn view(&self) -> View {
        let st = lock(&self.state);
        View {
            segments: st.segments.clone(),
            len: st.len,
            head: st.next - 1,
            chain: st.chain,
        }
    }

    /// Lê os segmentos `quais`, conferindo cada um contra o seguinte, e o aberto
    /// contra o que está na memória. Entrega os registros a partir de `from`.
    fn walk(
        &self,
        v: &View,
        quais: std::ops::Range<usize>,
        from: u64,
        mut f: impl FnMut(LogRecord<'_>, &Chain) -> Result<()>,
    ) -> Result<()> {
        for i in quais {
            let s = &v.segments[i];
            let seguinte = v.segments.get(i + 1);
            let len = seguinte.map_or(v.len, |n| n.header.prev_len);
            let bytes = load(&self.env, &s.path, Some(len))?;
            // O cabeçalho que está no arquivo, e não o que se leu ao abrir.
            if SegmentHeader::decode(&bytes, &s.path)? != s.header {
                return Err(Error::Corrupt(format!(
                    "{}: o cabeçalho mudou desde que o banco abriu",
                    s.path.display()
                )));
            }
            let fim = scan(&bytes, &s.header, &s.path, |r, c| {
                if r.lsn.0 >= from {
                    f(r, c)?;
                }
                Ok(())
            })?;
            if fim.at != bytes.len() {
                return Err(Error::Corrupt(format!(
                    "{}, byte {}: o registro {} não confere",
                    s.path.display(),
                    fim.at,
                    fim.next
                )));
            }
            if seguinte.is_none() && fim.chain != v.chain {
                return Err(Error::Corrupt(format!(
                    "{}: algum registro foi trocado desde que foi gravado",
                    s.path.display()
                )));
            }
            if let Some(n) = seguinte {
                self.remember(s.header.number, fim.offsets.into());
                if n.header.first_lsn != fim.next || n.header.chain != fim.chain {
                    return Err(Error::Corrupt(format!(
                        "{} não é a continuação de {}: algum registro foi trocado",
                        n.path.display(),
                        s.path.display()
                    )));
                }
            }
        }
        Ok(())
    }

    fn remember(&self, segment: u64, offsets: Arc<[u32]>) {
        let mut t = lock(&self.tables);
        if t.iter().all(|(n, _)| *n != segment) {
            t.truncate(OFFSET_TABLES - 1);
            t.push_front((segment, offsets));
        }
    }

    /// Onde o registro começa, se já se sabe.
    fn offset(&self, lsn: Lsn) -> Result<Option<(PathBuf, u64)>> {
        let st = lock(&self.state);
        if lsn == Lsn::ZERO || lsn.0 >= st.next {
            return Err(Error::NotFound(format!("registro {lsn} do log")));
        }
        let i = st.segments.partition_point(|s| s.header.first_lsn <= lsn.0) - 1;
        let s = &st.segments[i];
        let k = (lsn.0 - s.header.first_lsn) as usize;
        let achado = if i + 1 == st.segments.len() {
            st.offsets.get(k).copied()
        } else {
            let t = lock(&self.tables);
            let t = t.iter().find(|(n, _)| *n == s.header.number);
            t.and_then(|(_, o)| o.get(k).copied())
        };
        Ok(achado.map(|o| (s.path.clone(), o as u64)))
    }

    fn die(&self, why: String) -> Error {
        let mut s = lock(&self.sync);
        let why = s.dead.get_or_insert(why).clone();
        s.running = false;
        drop(s);
        self.wake.notify_all();
        Error::ReadOnly(why)
    }

    fn alive(&self) -> Result<u64> {
        let s = lock(&self.sync);
        match &s.dead {
            Some(why) => Err(Error::ReadOnly(why.clone())),
            None => Ok(s.durable),
        }
    }

    /// Fecha o segmento aberto e começa outro.
    fn rotate(&self, st: &mut State) -> Result<()> {
        if let Err(e) = st.file.sync() {
            return Err(self.die(format!("o fsync do log falhou: {e}")));
        }
        let Some(atual) = st.segments.last() else {
            return Err(Error::Corrupt("o log está sem segmento aberto".into()));
        };
        let header = SegmentHeader {
            db_id: self.db_id,
            number: atual.header.number + 1,
            first_lsn: st.next,
            prev_len: st.len,
            chain: st.chain,
            created_hlc: st.hlc,
        };
        let novo = match create(&self.env, &self.dir, header) {
            Ok(n) => n,
            Err(e) => {
                // Se o arquivo novo chegou a existir, o antigo já está fechado por
                // ele, e acrescentar mais ao antigo estragaria os dois.
                let path = self.dir.join(segment::file_name(header.number));
                return Err(match self.env.fs.exists(&path) {
                    Ok(false) => e,
                    _ => self.die(format!("a troca de segmento do log falhou: {e}")),
                });
            }
        };
        let file = self
            .env
            .fs
            .open(&novo.path, OpenMode::ReadWrite)
            .ctx(|| format!("abrir {}", novo.path.display()));
        // Daqui em diante não há volta, pelo mesmo motivo.
        let pronto = file.and_then(|f| {
            lock(&self.mark).advance(Point {
                segment: header.number,
                bytes: segment::HEADER as u64,
            })?;
            Ok(f)
        });
        match pronto {
            Ok(f) => st.file = Arc::from(f),
            Err(e) => return Err(self.die(format!("a troca de segmento do log falhou: {e}"))),
        }
        let antigo = std::mem::take(&mut st.offsets);
        self.remember(header.number - 1, antigo.into());
        st.segments.push(novo);
        st.len = segment::HEADER as u64;
        let mut s = lock(&self.sync);
        s.durable = s.durable.max(st.next - 1);
        drop(s);
        self.wake.notify_all();
        Ok(())
    }

    /// Um `fsync` que serve a todos os registros já acrescentados.
    fn flush(&self) -> Result<u64> {
        let (file, upto, point) = {
            let st = lock(&self.state);
            let segment = st.segments.last().map_or(0, |s| s.header.number);
            (
                st.file.clone(),
                st.next - 1,
                Point {
                    segment,
                    bytes: st.len,
                },
            )
        };
        // Sem a tranca: quem chega agora grava e espera pelo próximo.
        if let Err(e) = file.sync() {
            return Err(self.die(format!("o fsync do log falhou: {e}")));
        }
        // Antes da resposta: é a marca que impede de cortar o que se vai confirmar.
        if let Err(e) = lock(&self.mark).advance(point) {
            return Err(self.die(format!("a marca de durabilidade falhou: {e}")));
        }
        Ok(upto)
    }
}

/// O instante de agora em HLC, sempre maior que `last`.
fn hlc(env: &Env, last: u64) -> u64 {
    let ms = (env.clock.wall_us().max(0) / 1000) as u64;
    (ms << 16).max(last + 1)
}

fn create(env: &Env, dir: &Path, header: SegmentHeader) -> Result<Segment> {
    let path = dir.join(segment::file_name(header.number));
    env.publish(&path, &header.encode())
        .ctx(|| format!("criar {}", path.display()))?;
    Ok(Segment { path, header })
}

/// Guarda os bytes de uma cauda antes de ela ser cortada.
fn quarantine(env: &Env, dir: &Path, segment: u64, at: u64, rest: &[u8]) -> Result<PathBuf> {
    let pasta = dir.join(QUARANTINE);
    let what = || format!("guardar a cauda cortada em {}", pasta.display());
    env.create_dir(&pasta).ctx(what)?;
    let mut n = 0;
    loop {
        let p = pasta.join(format!("{segment:020}-{at}-{n}.bin"));
        if !env.fs.exists(&p).ctx(what)? {
            env.publish(&p, rest).ctx(what)?;
            return Ok(p);
        }
        n += 1;
    }
}

impl EventLog for Log {
    fn append(&self, kind: u16, payload: &[u8]) -> Result<Lsn> {
        if payload.len() > MAX_RECORD_BYTES {
            return Err(Error::too_large(
                "registro do log",
                payload.len() as u64,
                MAX_RECORD_BYTES as u64,
            ));
        }
        let mut st = lock(&self.state);
        self.alive()?;
        let total = (frame::HEADER + payload.len()) as u64;
        if st.len > segment::HEADER as u64 && st.len + total > self.opts.segment_max_bytes {
            self.rotate(&mut st)?;
        }
        let durable = self.alive()?;
        let now = hlc(&self.env, st.hlc);
        let lsn = st.next;
        let quadro = frame::encode(lsn, durable, now, kind, payload);
        if let Err(e) = st.file.write_all_at(st.len, &quadro) {
            // Um pedaço pode ter ficado. Se não sair dali, o registro seguinte
            // cairia depois de lixo, seria confirmado e ficaria ilegível.
            if let Err(e2) = st.file.set_len(st.len) {
                return Err(self.die(format!(
                    "a escrita no log falhou ({e}) e não deu para desfazer ({e2})"
                )));
            }
            return Err(Error::io("escrever no log", &e));
        }
        st.chain = next_chain(&st.chain, &quadro);
        let at = st.len as u32;
        st.offsets.push(at);
        st.len += total;
        st.next += 1;
        st.hlc = now;
        Ok(Lsn(lsn))
    }

    fn sync(&self, upto: Lsn) -> Result<()> {
        let mut s = lock(&self.sync);
        loop {
            if let Some(why) = &s.dead {
                return Err(Error::ReadOnly(why.clone()));
            }
            if upto.0 <= s.durable {
                return Ok(());
            }
            if !s.running {
                break;
            }
            s = self.wake.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.running = true;
        drop(s);
        let feito = self.flush();
        let mut s = lock(&self.sync);
        s.running = false;
        if let Ok(d) = feito {
            s.durable = s.durable.max(d);
        }
        drop(s);
        self.wake.notify_all();
        let d = feito?;
        if d < upto.0 {
            return Err(Error::Invalid(format!(
                "o registro {upto} ainda não existe: o último é o {d}"
            )));
        }
        Ok(())
    }

    fn head(&self) -> Lsn {
        Lsn(lock(&self.state).next - 1)
    }

    fn durable(&self) -> Lsn {
        Lsn(lock(&self.sync).durable)
    }

    fn read_from(&self, from: Lsn, f: &mut dyn FnMut(LogRecord<'_>) -> Result<()>) -> Result<()> {
        let v = self.view();
        if from.0 > v.head {
            return Ok(());
        }
        let i = v.segments.partition_point(|s| s.header.first_lsn <= from.0);
        let i = i.max(1) - 1;
        self.walk(&v, i..v.segments.len(), from.0, |r, _| f(r))
    }

    fn read_one(&self, lsn: Lsn) -> Result<(u16, Vec<u8>)> {
        let (path, at) = match self.offset(lsn)? {
            Some(x) => x,
            None => {
                let v = self.view();
                let i = v.segments.partition_point(|s| s.header.first_lsn <= lsn.0);
                self.walk(&v, i - 1..i, u64::MAX, |_, _| Ok(()))?;
                self.offset(lsn)?
                    .ok_or_else(|| Error::Corrupt(format!("o registro {lsn} sumiu do log")))?
            }
        };
        let what = || format!("ler {}", path.display());
        let f = self.env.fs.open(&path, OpenMode::Read).ctx(what)?;
        let mut b = vec![0u8; frame::HEADER];
        f.read_exact_at(at, &mut b).ctx(what)?;
        let ruim = || {
            Error::Corrupt(format!(
                "{}, byte {at}: o registro {lsn} não confere",
                path.display()
            ))
        };
        if let Err(frame::Bad::Short { need }) = frame::decode(&b) {
            b.resize(need, 0);
            f.read_exact_at(at + frame::HEADER as u64, &mut b[frame::HEADER..])
                .ctx(what)?;
        }
        let q = frame::decode(&b).map_err(|_| ruim())?;
        if q.lsn != lsn.0 {
            return Err(ruim());
        }
        Ok((q.kind, q.payload.to_vec()))
    }
}

#[cfg(test)]
mod tests;
