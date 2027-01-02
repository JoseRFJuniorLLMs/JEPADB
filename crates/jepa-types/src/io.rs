//! O que o banco pede à máquina: arquivos, pastas e relógio.
//!
//! O código de produção recebe um [`Env`] na abertura, e não chama `std::fs`,
//! `SystemTime::now`, `Instant::now` nem o acaso do sistema direto. Em produção
//! entram [`OsFs`], [`OsClock`] e [`OsEntropy`]. Nos testes entra a máquina
//! simulada do `jepa-testkit`, que derruba o processo em qualquer operação,
//! enche o disco, escreve pela metade, falha o `fsync` e troca bits, sempre a
//! partir de uma semente. O que não passar por aqui fica fora do alcance dela.
//!
//! A ideia vem do módulo `mundo` do HeraclitusDB. Lá a troca é por *feature* de
//! compilação; aqui é por interface, e o teste roda o mesmo binário que se
//! entrega.

use std::fmt::Debug;
use std::fs;
use std::io::{self, ErrorKind};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Como abrir um arquivo. Ler é sempre permitido.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenMode {
    /// Só leitura. Erro se não existir.
    Read,
    /// Leitura e escrita. Erro se não existir.
    ReadWrite,
    /// Leitura e escrita. Cria vazio se não existir; não apaga o que houver.
    Create,
    /// Leitura e escrita. Erro se já existir.
    CreateNew,
}

/// Uma entrada de pasta.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirEntry {
    pub path: PathBuf,
    pub is_dir: bool,
    /// Tamanho em bytes; zero para pasta.
    pub len: u64,
}

/// O sistema de arquivos.
///
/// Criar, apagar e mudar o nome só ficam garantidos numa queda de energia depois
/// de [`Fs::sync_dir`] na pasta que contém o nome.
pub trait Fs: Send + Sync + Debug {
    fn open(&self, path: &Path, mode: OpenMode) -> io::Result<Box<dyn File>>;
    /// Cria a pasta e as que faltarem acima dela. Não é erro se já existir. O nome
    /// só fica garantido com [`Env::create_dir`].
    fn create_dir_all(&self, path: &Path) -> io::Result<()>;
    /// As entradas da pasta, **em qualquer ordem**: quem precisa de ordem ordena.
    fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>>;
    fn exists(&self, path: &Path) -> io::Result<bool>;
    /// Troca o nome. Se `to` já existir, é substituído de uma vez só.
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()>;
    fn remove_file(&self, path: &Path) -> io::Result<()>;
    /// Garante no disco os nomes desta pasta.
    fn sync_dir(&self, path: &Path) -> io::Result<()>;
}

/// Um arquivo aberto. Toda leitura e escrita diz a posição: não há cursor.
pub trait File: Send + Sync + Debug {
    /// Lê até `buf.len()` bytes a partir de `pos`. **Pode ler menos**; zero é fim.
    fn read_at(&self, pos: u64, buf: &mut [u8]) -> io::Result<usize>;
    /// Escreve em `pos`. **Pode escrever menos.**
    fn write_at(&self, pos: u64, buf: &[u8]) -> io::Result<usize>;
    fn len(&self) -> io::Result<u64>;
    fn set_len(&self, len: u64) -> io::Result<()>;
    /// Garante no disco o conteúdo e o tamanho.
    ///
    /// Depois de um erro daqui não se sabe o que foi gravado, e repetir pode
    /// responder que sim sem ter gravado: pare de escrever e releia o disco.
    fn sync(&self) -> io::Result<()>;
    /// Tenta ficar com a trava exclusiva. `false`: outro processo a tem.
    fn try_lock(&self) -> io::Result<bool>;

    fn is_empty(&self) -> io::Result<bool> {
        Ok(self.len()? == 0)
    }

    /// Enche `buf`, ou devolve `UnexpectedEof`.
    fn read_exact_at(&self, mut pos: u64, mut buf: &mut [u8]) -> io::Result<()> {
        while !buf.is_empty() {
            match self.read_at(pos, buf) {
                Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    buf = &mut buf[n..];
                    pos += n as u64;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Escreve tudo, ou devolve erro com um pedaço possivelmente já escrito.
    fn write_all_at(&self, mut pos: u64, mut buf: &[u8]) -> io::Result<()> {
        while !buf.is_empty() {
            match self.write_at(pos, buf) {
                Ok(0) => return Err(ErrorKind::WriteZero.into()),
                Ok(n) => {
                    buf = &buf[n..];
                    pos += n as u64;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

/// O relógio da máquina.
pub trait Clock: Send + Sync + Debug {
    /// Microssegundos desde 1970. Pode recuar.
    fn wall_us(&self) -> i64;
    /// Microssegundos desde um ponto qualquer. Nunca recua.
    fn mono_us(&self) -> u64;
}

/// De onde vêm chaves, *nonces* e a parte sorteada dos IDs.
pub trait Entropy: Send + Sync + Debug {
    fn fill(&self, buf: &mut [u8]) -> io::Result<()>;
}

/// A máquina inteira, como o banco a vê. Clonar é barato.
#[derive(Debug, Clone)]
pub struct Env {
    pub fs: Arc<dyn Fs>,
    pub clock: Arc<dyn Clock>,
    pub entropy: Arc<dyn Entropy>,
}

impl Env {
    pub fn os() -> Self {
        Self {
            fs: Arc::new(OsFs),
            clock: Arc::new(OsClock::default()),
            entropy: Arc::new(OsEntropy),
        }
    }

    pub fn random<const N: usize>(&self) -> io::Result<[u8; N]> {
        let mut b = [0u8; N];
        self.entropy.fill(&mut b)?;
        Ok(b)
    }

    /// Cria a pasta e garante no disco o nome dela **e os nomes que já estão
    /// dentro**: sem isto, uma queda de energia leva a pasta inteira, com o que já
    /// tinha sido confirmado.
    ///
    /// É o que toda abertura chama antes de listar a pasta. Um arquivo que aparece
    /// na lista pode ter sido criado por um processo que morreu antes de garantir
    /// o nome; quem o usa sem isto confirma dado em um arquivo que pode sumir.
    ///
    /// Nas pastas mais acima, falta de permissão não é erro: elas podem não ser
    /// nossas. Erro de disco é, porque uma delas pode ter nascido agora.
    pub fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.fs.create_dir_all(path)?;
        self.fs.sync_dir(path)?;
        let aqui = Path::new(".");
        let mut acima = path.ancestors().skip(1).map(|p| match p.as_os_str() {
            vazio if vazio.is_empty() => aqui,
            _ => p,
        });
        if let Some(p) = acima.next() {
            self.fs.sync_dir(p)?;
        }
        let alheia = |e: &io::Error| {
            use ErrorKind::{InvalidInput, PermissionDenied, ReadOnlyFilesystem, Unsupported};
            matches!(
                e.kind(),
                PermissionDenied | Unsupported | InvalidInput | ReadOnlyFilesystem
            )
        };
        for p in acima {
            match self.fs.sync_dir(p) {
                Err(e) if alheia(&e) => {}
                r => r?,
            }
        }
        Ok(())
    }

    /// Publica `bytes` em `path` de uma vez só: quem abrir vê o arquivo antigo ou
    /// o novo, nunca um pedaço, também depois de uma queda de energia.
    pub fn publish(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        let pasta = path.parent().ok_or(ErrorKind::InvalidInput)?;
        let nome = path.file_name().ok_or(ErrorKind::InvalidInput)?;
        let mut tmp = nome.to_os_string();
        tmp.push(".tmp");
        let tmp = pasta.join(tmp);
        if self.fs.exists(&tmp)? {
            self.fs.remove_file(&tmp)?;
        }
        let f = self.fs.open(&tmp, OpenMode::CreateNew)?;
        f.write_all_at(0, bytes)?;
        f.sync()?;
        drop(f);
        self.fs.rename(&tmp, path)?;
        self.fs.sync_dir(pasta)
    }

    /// O conteúdo inteiro de um arquivo, recusando os maiores que `max`.
    pub fn read(&self, path: &Path, max: u64) -> io::Result<Vec<u8>> {
        let f = self.fs.open(path, OpenMode::Read)?;
        let n = f.len()?;
        if n > max {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("{} tem {n} bytes, e o teto é {max}", path.display()),
            ));
        }
        let mut v = vec![0u8; n as usize];
        f.read_exact_at(0, &mut v)?;
        Ok(v)
    }
}

/// O acaso do sistema operacional.
#[derive(Debug, Clone, Copy, Default)]
pub struct OsEntropy;

impl Entropy for OsEntropy {
    fn fill(&self, buf: &mut [u8]) -> io::Result<()> {
        getrandom::fill(buf).map_err(io::Error::other)
    }
}

/// O sistema de arquivos do sistema operacional. O que ele cria só o dono lê
/// (arquivo `0600`, pasta `0700`).
#[derive(Debug, Clone, Copy, Default)]
pub struct OsFs;

#[derive(Debug)]
struct OsFile(fs::File);

impl Fs for OsFs {
    fn open(&self, path: &Path, mode: OpenMode) -> io::Result<Box<dyn File>> {
        let mut o = fs::OpenOptions::new();
        o.read(true).mode(0o600);
        match mode {
            OpenMode::Read => {}
            OpenMode::ReadWrite => {
                o.write(true);
            }
            OpenMode::Create => {
                o.write(true).create(true).truncate(false);
            }
            OpenMode::CreateNew => {
                o.write(true).create_new(true);
            }
        }
        Ok(Box::new(OsFile(o.open(path)?)))
    }

    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(path)
    }

    fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        let mut v = Vec::new();
        for e in fs::read_dir(path)? {
            let e = e?;
            let m = e.metadata()?;
            v.push(DirEntry {
                path: e.path(),
                is_dir: m.is_dir(),
                len: if m.is_dir() { 0 } else { m.len() },
            });
        }
        Ok(v)
    }

    fn exists(&self, path: &Path) -> io::Result<bool> {
        path.try_exists()
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        fs::rename(from, to)
    }

    fn remove_file(&self, path: &Path) -> io::Result<()> {
        fs::remove_file(path)
    }

    fn sync_dir(&self, path: &Path) -> io::Result<()> {
        fs::File::open(path)?.sync_all()
    }
}

impl File for OsFile {
    fn read_at(&self, pos: u64, buf: &mut [u8]) -> io::Result<usize> {
        std::os::unix::fs::FileExt::read_at(&self.0, buf, pos)
    }

    fn write_at(&self, pos: u64, buf: &[u8]) -> io::Result<usize> {
        std::os::unix::fs::FileExt::write_at(&self.0, buf, pos)
    }

    fn len(&self) -> io::Result<u64> {
        Ok(self.0.metadata()?.len())
    }

    fn set_len(&self, len: u64) -> io::Result<()> {
        self.0.set_len(len)
    }

    fn sync(&self) -> io::Result<()> {
        self.0.sync_data()
    }

    fn try_lock(&self) -> io::Result<bool> {
        match self.0.try_lock() {
            Ok(()) => Ok(true),
            Err(fs::TryLockError::WouldBlock) => Ok(false),
            Err(fs::TryLockError::Error(e)) => Err(e),
        }
    }
}

/// O relógio do sistema operacional.
#[derive(Debug, Clone, Copy)]
pub struct OsClock(Instant);

impl Default for OsClock {
    fn default() -> Self {
        Self(Instant::now())
    }
}

impl Clock for OsClock {
    fn wall_us(&self) -> i64 {
        match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_micros() as i64,
            Err(e) => -(e.duration().as_micros() as i64),
        }
    }

    fn mono_us(&self) -> u64 {
        self.0.elapsed().as_micros() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lição do HeraclitusDB: uma cópia restaurada deixou a chave legível a outras
    /// contas da máquina.
    #[test]
    fn arquivo_e_pasta_nascem_fechados_para_outras_contas() {
        use std::os::unix::fs::PermissionsExt;
        let a = std::env::temp_dir().join(format!("jepa-modo-{}", std::process::id()));
        let b = a.join("b");
        let env = Env::os();
        env.create_dir(&b).unwrap();
        env.publish(&b.join("publicado"), b"x").unwrap();
        drop(env.fs.open(&b.join("criado"), OpenMode::Create).unwrap());
        drop(env.fs.open(&b.join("novo"), OpenMode::CreateNew).unwrap());
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!((mode(&a), mode(&b)), (0o700, 0o700));
        for f in ["publicado", "criado", "novo"] {
            assert_eq!(mode(&b.join(f)), 0o600, "{f}");
        }
        std::fs::remove_dir_all(&a).unwrap();
    }

    #[test]
    fn arquivo_real_vai_e_volta() {
        let pasta = std::env::temp_dir().join(format!("jepa-io-{}", std::process::id()));
        let fs = OsFs;
        fs.create_dir_all(&pasta).unwrap();
        let p = pasta.join("a");
        let f = fs.open(&p, OpenMode::Create).unwrap();
        f.write_all_at(3, b"abc").unwrap();
        f.sync().unwrap();
        fs.sync_dir(&pasta).unwrap();
        let mut b = [9u8; 6];
        f.read_exact_at(0, &mut b).unwrap();
        assert_eq!(&b, b"\0\0\0abc");
        assert!(f.try_lock().unwrap());
        let outro = fs.open(&p, OpenMode::ReadWrite).unwrap();
        assert!(!outro.try_lock().unwrap());
        assert_eq!(
            fs.open(&p, OpenMode::CreateNew).unwrap_err().kind(),
            ErrorKind::AlreadyExists
        );
        let e = f.read_exact_at(4, &mut b).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UnexpectedEof);
        assert_eq!(fs.read_dir(&pasta).unwrap().len(), 1);
        fs.remove_file(&p).unwrap();
        assert!(!fs.exists(&p).unwrap());
        std::fs::remove_dir(&pasta).unwrap();
    }
}
