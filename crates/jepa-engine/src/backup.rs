//! A cópia de segurança, com o banco no ar.
//!
//! A cópia é um banco inteiro em outra pasta: restaurar é abri-la. Ela tem o que estava
//! confirmado perto do **fim** da cópia, e nunca um meio-termo: ou o arquivo de
//! identidade, que é o último a entrar, está lá e tudo está no disco, ou a pasta se
//! recusa a abrir.
//!
//! A ordem é o que a faz valer:
//!
//! 1. os blocos do retrato de agora, que é o grosso e demora;
//! 2. um retrato novo e as chaves, com a exclusão parada: quem foi apagado até aqui não
//!    leva chave para a cópia, e quem não foi, leva;
//! 3. os blocos que chegaram enquanto isso, e o rodapé de cada arquivo;
//! 4. o log até o retrato novo, com os mesmos bytes e a mesma corrente;
//! 5. um *checkpoint*, para abrir depressa, e por fim a identidade.

use crate::checkpoint::Checkpoints;
use crate::engine::{lock, Db};
use crate::identity::Identity;
use jepa_types::error::IoContext;
use jepa_types::io::{DirEntry, Env, OpenMode};
use jepa_types::{BlockRef, Error, Lsn, Result};
use std::path::Path;

/// Onde está cada parte de um banco.
pub(crate) const LOG: &str = "log";
pub(crate) const KEYS: &str = "chaves";
pub(crate) const CATALOG: &str = "catalogo";
pub(crate) const SHARDS: &str = "shards";
pub(crate) const LOCK: &str = "LOCK";

/// O que a cópia levou.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Backup {
    /// A cópia tem tudo o que foi confirmado até aqui.
    pub lsn: Lsn,
    pub shards: u64,
    pub blocks: u64,
    pub bytes: u64,
    /// Blocos que já estavam estragados no banco, e por isso estão na cópia. **É perda
    /// de dado confirmado**: quem chama tem de mostrar.
    pub damaged: Vec<(BlockRef, Error)>,
}

pub(crate) fn run(db: &Db, to: &Path) -> Result<Backup> {
    let env = &db.env;
    if db.log.dir().parent().is_some_and(|d| to.starts_with(d)) {
        return Err(Error::Invalid(
            "a cópia não pode ficar dentro da pasta do banco".into(),
        ));
    }
    let what = || format!("preparar {}", to.display());
    env.create_dir(to).ctx(what)?;
    // Antes da trava, para não deixar nada em pasta de outra pessoa.
    receives(env, to)?;
    let guard = env.fs.open(&to.join(LOCK), OpenMode::Create).ctx(what)?;
    if !guard.try_lock().ctx(what)? {
        return Err(Error::Locked(format!(
            "outra cópia, ou um banco, está usando {}",
            to.display()
        )));
    }
    // E depois dela: outra cópia pode ter acabado agora mesmo.
    receives(env, to)?;
    Identity::mark_unfinished(env, to)?;
    clean(env, to)?;
    let done = copy(db, to);
    // Com a identidade lá, ela acabou, e o erro foi só o de garantir o nome. Sem ela, o
    // que foi até aqui não serve a ninguém, e o disco pode estar cheio por causa disso.
    if done.is_err() && Identity::exists(env, to).is_ok_and(|there| !there) {
        let _ = clean(env, to);
    }
    done
}

/// A pasta pode receber uma cópia: está vazia, ou tem uma nossa que não terminou.
fn receives(env: &Env, to: &Path) -> Result<()> {
    if Identity::exists(env, to)? {
        return Err(Error::Conflict(format!(
            "já há um banco em {}",
            to.display()
        )));
    }
    let all = env.fs.read_dir(to);
    let all = all.ctx(|| format!("listar {}", to.display()))?;
    let lock = |e: &DirEntry| e.path.file_name().is_some_and(|n| n == LOCK);
    if all.iter().all(lock) || Identity::is_unfinished(env, to)? {
        return Ok(());
    }
    Err(Error::Invalid(format!("{} não está vazia", to.display())))
}

/// Tira o que uma cópia que parou deixou.
fn clean(env: &Env, to: &Path) -> Result<()> {
    for part in [LOG, KEYS, CATALOG, SHARDS] {
        let dir = to.join(part);
        let what = || format!("limpar {}", dir.display());
        if !env.fs.exists(&dir).ctx(what)? {
            continue;
        }
        for e in env.fs.read_dir(&dir).ctx(what)? {
            if !e.is_dir {
                env.fs.remove_file(&e.path).ctx(what)?;
            }
        }
    }
    Ok(())
}

fn copy(db: &Db, to: &Path) -> Result<Backup> {
    let env = &db.env;
    // Cada retrato fica na mão até o fim do uso: a coleta não apaga o que ele cita.
    let mut shards = db.storage.export(&to.join(SHARDS))?;
    let first = db.published();
    shards.add(first.blocks().map(|b| b.block))?;
    drop(first);
    let last = {
        let _g = lock(&db.erasing);
        let last = db.published();
        db.keys.copy_to(&to.join(KEYS))?;
        last
    };
    let out = shards.finish(last.blocks().map(|b| b.block))?;
    db.log.copy_to(&to.join(LOG), last.lsn())?;
    let id = db.identity();
    Checkpoints::open(env.clone(), &to.join(CATALOG), id.db_id, 1)?
        // A corrente até aqui é a mesma nos dois logs.
        .write(&last, &db.log)?;
    id.finish_copy(env, to)?;
    Ok(Backup {
        lsn: last.lsn(),
        shards: out.shards,
        blocks: out.blocks,
        bytes: out.bytes,
        damaged: out.damaged,
    })
}
