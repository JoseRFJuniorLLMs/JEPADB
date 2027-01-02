//! A pasta de shards, os arquivos abertos e a leitura.

use crate::writer::{Copier, Writer};
use crate::Options;
use jepa_format::shard::{Footer, ShardHeader, Trailer, SHARD_HEADER_LEN, TRAILER_LEN};
use jepa_format::{Block, BlockHead, BlockHeader};
use jepa_types::error::IoContext;
use jepa_types::io::{File, OpenMode};
use jepa_types::limits::MAX_BLOCK_BYTES;
use jepa_types::{BlockAddr, BlockCipher, Env, EpochId, Error, Result, Role, ShardId, Want};
use std::collections::HashMap;
use std::io::ErrorKind;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

const LOCK: &str = "LOCK";
const SUFFIX: &str = ".jps";

/// A primeira leitura de um bloco por trecho. Cobre o cabeçalho, a tabela e as
/// colunas do bloco de referência (16 passos, 34 kB); em bloco maior há outra.
const FIRST_READ: u64 = 64 * 1024;

/// Os shards de um banco. Clonar dá outro punho para os mesmos arquivos.
#[derive(Debug, Clone)]
pub struct Storage(pub(crate) Arc<Inner>);

#[derive(Debug)]
pub(crate) struct Inner {
    pub env: Env,
    pub dir: PathBuf,
    pub opts: Options,
    open: Mutex<OpenFiles>,
    /// Shards que este processo escreveu: `None` enquanto recebe blocos, depois o
    /// instante em que deixou de receber. É o que impede a coleta de apagar um
    /// bloco gravado cujo retrato ainda não saiu.
    pub written: Mutex<HashMap<ShardId, Option<u64>>>,
    pub has_writer: AtomicBool,
    /// Por que não se escreve mais. Só se limpa reabrindo.
    broken: OnceLock<String>,
    /// Memória de leituras que já acabaram, para as próximas. Pedir 8 MB novos ao
    /// sistema a cada leitura custa quase o mesmo que ler.
    spare: Mutex<Vec<Vec<u8>>>,
    _lock: Box<dyn File>,
}

#[derive(Debug, Default)]
struct OpenFiles {
    files: HashMap<ShardId, (Arc<dyn File>, u64)>,
    clock: u64,
}

/// Um arquivo da pasta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardInfo {
    pub shard: ShardId,
    pub bytes: u64,
}

/// Quanta memória de leitura fica guardada, no máximo: 8 blocos.
const SPARE_BUFFERS: usize = 8;
const SPARE_BYTES: usize = 16 << 20;

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // Nenhum mapa daqui fica pela metade num pânico.
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Storage {
    /// Abre a pasta, criando-a se preciso, e fica com a trava dela. Não muda
    /// nenhum shard: reaplique o log e chame [`Self::recover`] antes de escrever.
    pub fn open(env: Env, dir: &Path, opts: Options) -> Result<Self> {
        let what = || dir.display().to_string();
        // Garante também a pasta que um processo morto criou e não garantiu.
        env.create_dir(dir).ctx(what)?;
        let trava = env.fs.open(&dir.join(LOCK), OpenMode::Create).ctx(what)?;
        if !trava.try_lock().ctx(what)? {
            return Err(Error::Locked(format!(
                "{} está aberta por outro processo",
                dir.display()
            )));
        }
        Ok(Self(Arc::new(Inner {
            env,
            dir: dir.to_owned(),
            opts,
            open: Mutex::default(),
            written: Mutex::default(),
            has_writer: AtomicBool::new(false),
            broken: OnceLock::new(),
            spare: Mutex::default(),
            _lock: trava,
        })))
    }

    pub fn options(&self) -> &Options {
        &self.0.opts
    }

    /// Quem escreve. Um por vez.
    pub fn writer(&self) -> Result<Writer> {
        if self.0.has_writer.swap(true, Ordering::AcqRel) {
            return Err(Error::Conflict("os shards já têm quem escreva".into()));
        }
        Ok(Writer::new(self.0.clone()))
    }

    /// Quem copia blocos para liberar os arquivos em que eles estão. Trabalha ao lado
    /// de quem escreve, e pode haver vários. Enquanto um evento não cita o que ele
    /// fez, quem chama não pode deixar a [coleta](Self::garbage) escolher.
    pub fn copier(&self, epoch: EpochId, role: Role) -> Result<Copier> {
        Copier::new(self.0.clone(), (epoch, role))
    }

    /// Por que a escrita parou, se parou.
    pub fn broken(&self) -> Option<&str> {
        self.0.broken.get().map(String::as_str)
    }

    /// Os shards da pasta, em ordem de criação.
    pub fn shards(&self) -> Result<Vec<ShardInfo>> {
        self.0.list()
    }

    /// Os bytes de um bloco como gravados, com o BLAKE3 conferido.
    pub fn read_raw(&self, addr: &BlockAddr) -> Result<Vec<u8>> {
        let bytes = self.0.read(addr, 0..addr.len)?;
        if *blake3::hash(&bytes).as_bytes() != addr.hash {
            return Err(damaged(addr, "o BLAKE3 não confere"));
        }
        Ok(bytes)
    }

    /// Um bloco inteiro, conferido pelo BLAKE3 e decifrado.
    pub fn read_block(&self, addr: &BlockAddr, cipher: Option<&dyn BlockCipher>) -> Result<Block> {
        let b = Block::open(self.read_raw(addr)?, cipher)?;
        same_block(addr, b.header())?;
        Ok(b)
    }

    /// Só os passos `steps`, contados do começo do bloco, lendo só os bytes deles.
    /// Cada parte lida é conferida pela própria soma, ou pela etiqueta se cifrada.
    /// Sem `want.patches` os vetores não são lidos, a não ser que o passo tenha só
    /// parte dos *patches*.
    pub fn read_steps(
        &self,
        addr: &BlockAddr,
        steps: Range<usize>,
        want: Want,
        cipher: Option<&dyn BlockCipher>,
    ) -> Result<Block> {
        let mut head = self.0.read(addr, 0..addr.len.min(FIRST_READ))?;
        let h = BlockHeader::decode(&head).map_err(|e| in_block(addr, e))?;
        same_block(addr, &h)?;
        if steps.is_empty() || steps.end > h.step_count as usize {
            return Err(Error::Invalid(format!(
                "passos {steps:?} de um bloco com {}",
                h.step_count
            )));
        }
        let head_len = h.head_len()?;
        if head_len > head.len() as u64 {
            head.extend(self.0.read(addr, head.len() as u64..head_len)?);
        }
        let head = BlockHead::open(head, cipher).map_err(|e| in_block(addr, e))?;
        let precisa = head.entries()[steps.clone()]
            .iter()
            .any(|e| Block::needs_payload(e, want));
        let (steps, payloads) = match precisa {
            true => {
                let faixa = head.payload_range(steps.clone())?;
                let spare = lock(&self.0.spare).pop().unwrap_or_default();
                (steps, self.0.read_into(addr, faixa, spare)?)
            }
            false => (0..0, Vec::new()),
        };
        head.load(steps, payloads, cipher)
            .map_err(|e| in_block(addr, e))
    }

    /// Devolve a memória de um bloco que já se leu, para a próxima leitura.
    pub fn recycle(&self, b: Block) {
        let b = b.into_buffer();
        let mut spare = lock(&self.0.spare);
        if spare.len() < SPARE_BUFFERS && (1..=SPARE_BYTES).contains(&b.capacity()) {
            spare.push(b);
        }
    }

    /// A lista de blocos de um shard selado, lida do próprio arquivo. `None` se
    /// ainda está aberto. Serve para conferir, e para resgate sem o catálogo.
    pub fn footer(&self, shard: ShardId) -> Result<Option<Footer>> {
        read_footer(&*self.0.file(shard)?, shard)
    }
}

impl Inner {
    pub fn path(&self, shard: ShardId) -> PathBuf {
        self.dir.join(format!("{shard}{SUFFIX}"))
    }

    pub fn list(&self) -> Result<Vec<ShardInfo>> {
        let todos = self.env.fs.read_dir(&self.dir);
        let mut v: Vec<ShardInfo> = todos
            .ctx(|| self.dir.display().to_string())?
            .into_iter()
            .filter(|e| !e.is_dir)
            .filter_map(|e| {
                let nome = e.path.file_name()?.to_str()?.strip_suffix(SUFFIX)?;
                Some(ShardInfo {
                    shard: ShardId::parse(nome)?,
                    bytes: e.len,
                })
            })
            .collect();
        v.sort_by_key(|i| i.shard);
        Ok(v)
    }

    /// Para de aceitar escrita. Vale o primeiro motivo.
    pub fn break_writes(&self, why: &str, e: &Error) {
        let _ = self.broken.set(format!("{why}: {e}"));
    }

    pub fn check_writable(&self) -> Result<()> {
        match self.broken.get() {
            None => Ok(()),
            Some(w) => Err(Error::ReadOnly(w.clone())),
        }
    }

    /// O arquivo, aberto para leitura e guardado para a próxima vez.
    pub fn file(&self, shard: ShardId) -> Result<Arc<dyn File>> {
        {
            let mut o = lock(&self.open);
            o.clock += 1;
            let agora = o.clock;
            if let Some((f, uso)) = o.files.get_mut(&shard) {
                *uso = agora;
                return Ok(f.clone());
            }
        }
        let f: Arc<dyn File> = match self.env.fs.open(&self.path(shard), OpenMode::Read) {
            Ok(f) => f.into(),
            Err(e) if e.kind() == ErrorKind::NotFound => {
                return Err(Error::Corrupt(format!("o shard {shard} não está na pasta")));
            }
            Err(e) => return Err(Error::io(format!("shard {shard}"), &e)),
        };
        self.remember(shard, f.clone());
        Ok(f)
    }

    /// Guarda o arquivo aberto, e solta os menos usados se passou do teto.
    pub fn remember(&self, shard: ShardId, f: Arc<dyn File>) {
        // Soltos só depois da tranca, como em [`Self::forget`].
        let mut soltos = Vec::new();
        let mut o = lock(&self.open);
        o.clock += 1;
        let agora = o.clock;
        soltos.extend(o.files.insert(shard, (f, agora)));
        while o.files.len() > self.opts.max_open_files.max(1) {
            let velho = o.files.iter().min_by_key(|(_, (_, uso))| *uso);
            let Some(velho) = velho.map(|(s, _)| *s) else {
                break;
            };
            soltos.extend(o.files.remove(&velho));
        }
        drop(o);
    }

    /// Larga o arquivo de um shard que saiu da pasta. É ao fechar o último punho que o
    /// sistema devolve o espaço, e com um giga isso leva 0,2 s: ninguém pode esperar
    /// por isso para abrir ou criar outro arquivo.
    pub fn forget(&self, shard: ShardId) {
        let solto = lock(&self.open).files.remove(&shard);
        drop(solto);
    }

    /// Lê `part`, contada do começo do bloco. Confere que o arquivo tem o bloco
    /// **antes** de alocar.
    pub fn read(&self, addr: &BlockAddr, part: Range<u64>) -> Result<Vec<u8>> {
        self.read_into(addr, part, Vec::new())
    }

    /// Lê para a memória de `b`, que volta com o tamanho de `part`.
    fn read_into(&self, addr: &BlockAddr, part: Range<u64>, mut b: Vec<u8>) -> Result<Vec<u8>> {
        if addr.len > MAX_BLOCK_BYTES || part.end > addr.len {
            return Err(damaged(addr, "o tamanho não é possível"));
        }
        let what = || format!("bloco {} no shard {}", addr.block, addr.shard);
        let f = self.file(addr.shard)?;
        let len = f.len().ctx(what)?;
        if addr
            .offset
            .checked_add(addr.len)
            .is_none_or(|fim| fim > len)
        {
            return Err(damaged(addr, "o arquivo acaba antes do fim do bloco"));
        }
        let n = (part.end - part.start) as usize;
        match b.capacity() < n {
            true => b = vec![0u8; n],
            false => b.resize(n, 0),
        }
        f.read_exact_at(addr.offset + part.start, &mut b)
            .ctx(what)?;
        Ok(b)
    }
}

pub(crate) fn read_shard_header(f: &dyn File, shard: ShardId) -> Result<ShardHeader> {
    let what = || format!("cabeçalho do shard {shard}");
    if f.len().ctx(what)? < SHARD_HEADER_LEN as u64 {
        return Err(Error::Corrupt(format!("{}: cortado", what())));
    }
    let mut b = [0u8; SHARD_HEADER_LEN];
    f.read_exact_at(0, &mut b).ctx(what)?;
    let h = ShardHeader::decode(&b)?;
    if h.shard != shard {
        let d = format!("o arquivo do shard {shard} diz ser o {}", h.shard);
        return Err(Error::Corrupt(d));
    }
    Ok(h)
}

/// O rodapé, conferido. `None`: o arquivo não tem fecho, e não está selado.
pub(crate) fn read_footer(f: &dyn File, shard: ShardId) -> Result<Option<Footer>> {
    let what = || format!("rodapé do shard {shard}");
    let len = f.len().ctx(what)?;
    let Some(at) = len.checked_sub(TRAILER_LEN as u64) else {
        return Ok(None);
    };
    let mut b = [0u8; TRAILER_LEN];
    f.read_exact_at(at, &mut b).ctx(what)?;
    let Some(t) = Trailer::decode(&b, len)? else {
        return Ok(None);
    };
    // O fecho já foi conferido contra `len`: isto cabe no arquivo.
    let mut b = vec![0u8; t.footer_len() as usize];
    f.read_exact_at(t.footer_offset, &mut b).ctx(what)?;
    Footer::decode(&read_shard_header(f, shard)?, &t, &b).map(Some)
}

fn damaged(addr: &BlockAddr, d: &str) -> Error {
    Error::Corrupt(format!("bloco {} no shard {}: {d}", addr.block, addr.shard))
}

/// Diz em que bloco foi, sem mudar o código do erro.
fn in_block(addr: &BlockAddr, e: Error) -> Error {
    match e {
        Error::Corrupt(d) => damaged(addr, &d),
        e => e,
    }
}

/// Os bytes íntegros de **outro** bloco também são erro: uma escrita que o disco
/// pôs no lugar errado passa em toda soma.
fn same_block(addr: &BlockAddr, h: &BlockHeader) -> Result<()> {
    if h.block != addr.block || h.total_len() != addr.len {
        return Err(damaged(addr, "neste endereço há outro bloco"));
    }
    Ok(())
}
