//! Um disco que para no meio de uma operação, para se ver o que os outros conseguem
//! fazer enquanto isso.

use jepa_types::io::{DirEntry, File, Fs, OpenMode};
use jepa_types::Env;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Onde parar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Onde {
    CriaCopia,
    ApagaAntigo,
    /// Ao fechar o arquivo que já saiu da pasta, que é quando o espaço volta.
    FechaAntigo,
}

/// Um disco que para uma vez, em `onde`, até o teste mandar seguir.
#[derive(Debug, Clone)]
pub struct Para(Arc<Estado>);

#[derive(Debug)]
struct Estado {
    disco: Arc<dyn Fs>,
    onde: Mutex<Option<Onde>>,
    parou: Sender<()>,
    chegou: Mutex<Receiver<()>>,
    manda: Sender<()>,
    segue: Mutex<Receiver<()>>,
}

impl Para {
    /// A mesma máquina, com o disco que para.
    pub fn novo(env: Env) -> (Env, Self) {
        let (parou, chegou) = channel();
        let (manda, segue) = channel();
        let disco = Self(Arc::new(Estado {
            disco: env.fs.clone(),
            onde: Mutex::new(None),
            parou,
            chegou: Mutex::new(chegou),
            manda,
            segue: Mutex::new(segue),
        }));
        let fs = Arc::new(disco.clone());
        (Env { fs, ..env }, disco)
    }

    /// Para da próxima vez que passar por `onde`.
    pub fn arma(&self, onde: Onde) {
        *self.0.onde.lock().unwrap() = Some(onde);
    }

    /// Espera alguém parar lá.
    pub fn espera(&self) {
        let chegou = self.0.chegou.lock().unwrap();
        chegou
            .recv_timeout(Duration::from_secs(20))
            .expect("ninguém chegou ao ponto armado");
    }

    pub fn segue(&self) {
        self.0.manda.send(()).unwrap();
    }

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
        // Com a máquina desligada não há resposta, e ninguém para aqui.
        if matches!(self.disco.0.disco.exists(&self.nome), Ok(false)) {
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
