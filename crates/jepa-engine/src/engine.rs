//! A escrita, a leitura e a abertura.

use crate::backup::{CATALOG, KEYS, LOCK, LOG, SHARDS};
use crate::checkpoint::Checkpoints;
use crate::identity::Identity;
use jepa_catalog::{Actor, CommittedBlock, Draft, Event, Locked, Snapshot, TrackKey, RECORD_KIND};
use jepa_format::{Block, BlockHeader, EncodedBlock};
use jepa_storage::{Storage, Writer};
use jepa_types::error::IoContext;
use jepa_types::io::{Env, File, OpenMode};
use jepa_types::limits::MAX_BLOCKS_PER_COMMIT;
use jepa_types::{
    BlockAddr, BlockCipher, BlockReader, BlockRef, Error, EventLog, Lsn, Result, ShardId, StepData,
    TrajectoryId, Want,
};
use jepa_wal::{KeyStore, KeyStoreReport, Log, LogOptions, MasterKey, TailCut};
use std::collections::HashSet;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, RwLock, Weak};
use std::thread::JoinHandle;

/// Como abrir o banco.
#[derive(Debug)]
pub struct Options {
    /// Cifra as chaves das trajetórias. Fica fora da pasta do banco: uma cópia da
    /// pasta sem ela não abre nenhum bloco cifrado.
    pub master_key: Option<MasterKey>,
    pub log: LogOptions,
    pub storage: jepa_storage::Options,
    /// Registros do log entre dois *checkpoints*. Zero: só quando se pede.
    pub checkpoint_every: u64,
    /// Quantos *checkpoints* guardar.
    pub checkpoints_kept: usize,
    /// Gravar *checkpoint* em outra linha de execução. Sem isto, quem completa a
    /// conta espera a gravação: serve para os testes, que precisam da mesma ordem
    /// de operações toda vez.
    pub background: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            master_key: None,
            log: LogOptions::default(),
            storage: jepa_storage::Options::default(),
            checkpoint_every: 10_000,
            checkpoints_kept: 2,
            background: true,
        }
    }
}

/// O que a abertura encontrou e fez.
#[derive(Debug)]
pub struct OpenReport {
    /// A pasta não tinha banco, e agora tem.
    pub created: bool,
    /// O pedaço de escrita não confirmada que foi cortado do log, se havia.
    pub tail_cut: Option<TailCut>,
    /// A marca de durabilidade do log não estava inteira: se algo confirmado depois
    /// deste LSN se perdeu, não há como saber. Veja [`jepa_wal::OpenReport`].
    pub unproven_after: Option<Lsn>,
    /// *Checkpoints* que não serviram, e por quê.
    pub rejected_checkpoints: Vec<String>,
    pub catalog: jepa_catalog::OpenReport,
    pub keys: KeyStoreReport,
    /// Trajetórias cifradas cuja chave não está aqui. Os blocos delas não se leem.
    pub missing_keys: Vec<TrajectoryId>,
    /// Trajetórias que só se conhecem pelo número: o nome está cifrado, e a chave não
    /// está aqui, ou a chave mestra não é a deste banco. Devolva as chaves e reabra.
    pub locked_names: Locked,
    /// Chaves cuja destruição uma queda tinha interrompido.
    pub erasures_finished: Vec<TrajectoryId>,
    pub storage: jepa_storage::Recovery,
}

/// Um bloco codificado, e quem o escreveu.
#[derive(Debug, Clone)]
pub struct NewBlock {
    pub block: EncodedBlock,
    /// O número que [`Draft::writer`] deu. Se outro escritor já assumiu a
    /// trajetória, o bloco é recusado.
    pub writer_token: u64,
}

/// Um bloco confirmado.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Committed {
    pub lsn: Lsn,
    pub block: BlockRef,
}

/// Um pedido de gravação na fila.
struct Request {
    blocks: Vec<NewBlock>,
    reply: Arc<Mutex<Option<Reply>>>,
}

struct Reply {
    results: Vec<Result<Committed>>,
    /// O retrato que tem de estar no disco antes de responder.
    after: Arc<Snapshot>,
}

/// O banco aberto. Todos os métodos podem ser chamados de muitas linhas ao mesmo
/// tempo.
#[derive(Debug)]
pub struct Engine {
    db: Arc<Db>,
    worker: Option<JoinHandle<()>>,
}

pub(crate) struct Db {
    pub(crate) log: Log,
    pub(crate) keys: KeyStore,
    pub(crate) storage: Storage,
    pub(crate) checkpoints: Mutex<Checkpoints>,
    checkpoint_every: u64,
    /// O LSN do último *checkpoint*, pedido ou gravado.
    checkpointed: AtomicU64,
    wake: Mutex<Option<SyncSender<()>>>,

    /// Quem está com isto libera espaço: compacta ou apaga arquivos. Demora, e por
    /// isso não é a tranca de quem grava. Vem sempre **antes** de `writer`.
    pub(crate) tidying: Mutex<()>,
    /// Quem está com isto grava blocos. Vem sempre **antes** de `newest`.
    writer: Mutex<Option<Writer>>,
    /// Pedidos à espera de quem está gravando: o próximo leva todos de uma vez.
    queue: Mutex<Vec<Request>>,
    /// O retrato mais novo, talvez ainda não confirmado. Quem está com isto
    /// escreve no log.
    pub(crate) newest: Mutex<Arc<Snapshot>>,
    /// O retrato que se mostra: sempre já confirmado (JEPA-0008-R7).
    published: RwLock<Arc<Snapshot>>,
    /// Todo retrato que alguém ainda pode estar lendo. A coleta não apaga o que
    /// eles citam.
    living: Mutex<Vec<Weak<Snapshot>>>,
    /// Quem está com isto está entre confirmar uma exclusão e destruir a chave.
    pub(crate) erasing: Mutex<()>,
    /// Por que a escrita parou, se parou.
    broken: OnceLock<String>,

    created_us: i64,
    db_id: [u8; 16],
    pub(crate) env: Env,
    /// A trava do banco: vale enquanto o arquivo estiver aberto.
    _lock: Box<dyn File>,
}

impl std::fmt::Debug for Db {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Db")
            .field("log", &self.log)
            .field("published", &self.published().lsn())
            .field("broken", &self.broken.get())
            .finish_non_exhaustive()
    }
}

/// A tranca, mesmo que alguém tenha entrado em pânico com ela. Só para o que
/// fica inteiro de qualquer jeito: quem o muda troca um ponteiro ou uma lista.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Engine {
    /// Abre o banco em `dir`, ou cria um se a pasta não existe ou está vazia.
    ///
    /// Depois de uma queda, corta o que nunca foi confirmado, termina o que ficou
    /// no meio e diz tudo no [`OpenReport`]. Estrago no que foi confirmado é erro.
    pub fn open(env: Env, dir: &Path, options: Options) -> Result<(Self, OpenReport)> {
        env.create_dir(dir)
            .ctx(|| format!("criar {}", dir.display()))?;
        let trava = dir.join(LOCK);
        let what = || format!("travar {}", trava.display());
        let guard = env.fs.open(&trava, OpenMode::Create).ctx(what)?;
        if !guard.try_lock().ctx(what)? {
            return Err(Error::Locked(format!(
                "outro processo está com o banco {} aberto",
                dir.display()
            )));
        }

        let log_dir = dir.join(LOG);
        let (id, created) = Identity::open(&env, dir, &log_dir)?;
        let (keys, keys_report) =
            KeyStore::open(env.clone(), &dir.join(KEYS), id.db_id, options.master_key)?;
        let (log, log_report) = Log::open(env.clone(), &log_dir, id.db_id, options.log)?;

        let checkpoints = Checkpoints::open(
            env.clone(),
            &dir.join(CATALOG),
            id.db_id,
            options.checkpoints_kept,
        )?;
        let (found, mut rejected_checkpoints) = checkpoints.newest(&log)?;
        let (mut snapshot, catalog) = Snapshot::open(found.as_deref(), &log)?;
        rejected_checkpoints.extend(catalog.rejected.clone());

        // Uma trajetória apagada cuja chave continua viva: a queda foi entre o
        // evento e a destruição (JEPA-0008-R8).
        let mut erasures_finished = Vec::new();
        let mut missing_keys = Vec::new();
        for t in snapshot.trajectories() {
            match (t.erased, keys.is_live(t.id)) {
                (true, true) => {
                    keys.destroy(t.id)?;
                    erasures_finished.push(t.id);
                }
                (false, false) if snapshot.is_encrypted(t) => missing_keys.push(t.id),
                _ => {}
            }
        }

        let locked_names = unlock(&keys, &mut snapshot)?;

        let storage = Storage::open(env.clone(), &dir.join(SHARDS), options.storage)?;
        let recovery = storage.recover(snapshot.blocks().map(|b| b.block))?;
        let writer = storage.writer()?;

        let snapshot = Arc::new(snapshot);
        let report = OpenReport {
            created,
            tail_cut: log_report.tail_cut,
            unproven_after: log_report.unproven_after,
            rejected_checkpoints,
            keys: keys_report,
            missing_keys,
            locked_names,
            erasures_finished,
            storage: recovery,
            catalog,
        };
        let db = Arc::new(Db {
            log,
            keys,
            storage,
            checkpoints: Mutex::new(checkpoints),
            checkpoint_every: options.checkpoint_every,
            checkpointed: AtomicU64::new(report.catalog.from_checkpoint.0),
            wake: Mutex::new(None),
            tidying: Mutex::default(),
            writer: Mutex::new(Some(writer)),
            queue: Mutex::default(),
            newest: Mutex::new(snapshot.clone()),
            living: Mutex::new(vec![Arc::downgrade(&snapshot)]),
            published: RwLock::new(snapshot),
            erasing: Mutex::default(),
            broken: OnceLock::new(),
            created_us: id.created_us,
            db_id: id.db_id,
            env,
            _lock: guard,
        });
        let worker = options.background.then(|| {
            let (tx, rx) = sync_channel(1);
            *lock(&db.wake) = Some(tx);
            let db = db.clone();
            std::thread::spawn(move || {
                while rx.recv().is_ok() {
                    db.due_checkpoint();
                }
            })
        });
        db.maybe_checkpoint();
        Ok((Self { db, worker }, report))
    }

    /// O número deste banco, sorteado quando ele foi criado.
    pub fn id(&self) -> [u8; 16] {
        self.db.db_id
    }

    /// Quando este banco foi criado, em microssegundos desde 1970.
    pub fn created_us(&self) -> i64 {
        self.db.created_us
    }

    /// O catálogo confirmado mais novo. Não muda: peça outro para ver o que veio
    /// depois.
    ///
    /// Enquanto o `Arc` existir, nenhum bloco que ele cita é apagado. Um
    /// [`Snapshot`] clonado para fora do `Arc` não tem essa garantia.
    pub fn snapshot(&self) -> Arc<Snapshot> {
        self.db.published()
    }

    /// O log, para seguir os eventos.
    pub fn log(&self) -> &dyn EventLog {
        &self.db.log
    }

    /// Por que o banco parou de aceitar escrita, se parou. As leituras continuam,
    /// e reabrir resolve (JEPA-0008-R4).
    pub fn read_only(&self) -> Option<&str> {
        self.db.broken.get().map(String::as_str)
    }

    /// Muda o catálogo: época, fonte, trajetória, saúde, anotação.
    ///
    /// `f` recebe um rascunho sobre o catálogo mais novo, e roda sozinha: o que
    /// ela vê não muda até o fim. Tudo o que ela põe no rascunho entra junto, ou
    /// nada entra. Volta quando o resultado está garantido no disco, também se
    /// `f` só achou o que já existia, porque o que existe pode ainda não estar.
    ///
    /// Blocos entram por [`Engine::commit`], e não por aqui.
    pub fn update<T>(&self, f: impl FnOnce(&mut Draft) -> Result<T>) -> Result<T> {
        self.db.update(f)
    }

    /// Grava blocos e os confirma. Um resultado para cada um, na ordem.
    ///
    /// Um bloco recusado não atrapalha os outros, a não ser os seguintes da mesma
    /// trajetória, que ficariam com uma falha antes deles. Os que foram aceitos
    /// entram em um só registro do log. Pedidos simultâneos dividem os `fsync`.
    ///
    /// Repetir um bloco já confirmado, byte por byte, devolve a confirmação dele.
    pub fn commit(&self, blocks: Vec<NewBlock>) -> Vec<Result<Committed>> {
        self.db.commit(blocks)
    }

    /// Apaga uma trajetória: os blocos saem do catálogo, e a chave dela é
    /// destruída. Repetir termina o que tiver falhado.
    ///
    /// Trajetória em claro (de fonte sem pessoas) não tem chave: os bytes ficam
    /// no arquivo até [`Engine::compact`], ou até o arquivo inteiro morrer e a coleta
    /// passar.
    ///
    /// `actor` é quem mandou apagar, e fica no log com a hora. O nome e o endereço da
    /// mídia vão cifrados para o log, com a chave que se destrói aqui. Em fonte sem
    /// pessoas eles estão em claro, e ficam.
    pub fn erase(&self, trajectory: TrajectoryId, actor: &Actor) -> Result<()> {
        self.db
            .update(|d| match d.snapshot().trajectory(trajectory) {
                Some(t) if t.erased => Ok(()),
                _ => d.push(Event::TrajectoryErased {
                    trajectory,
                    actor: actor.clone(),
                    at_us: self.db.env.clock.wall_us(),
                }),
            })?;
        // Da primeira vez já foi; aqui é para quem repete.
        let _g = lock(&self.db.erasing);
        self.db.destroy_key(trajectory)
    }

    /// Abre os nomes de um retrato refeito do log: veja [`Snapshot::unlock`]. Os que
    /// [`Engine::snapshot`] devolve já vêm abertos.
    pub fn unlock(&self, s: &mut Snapshot) -> Result<Locked> {
        unlock(&self.db.keys, s)
    }

    /// A cifra dos blocos de uma trajetória. `None`: ela é gravada em claro.
    pub fn cipher(&self, t: TrajectoryId) -> Result<Option<Arc<dyn BlockCipher>>> {
        let c = self.db.cipher(&self.db.published(), t)?;
        Ok(c.map(|c| Arc::new(c) as Arc<dyn BlockCipher>))
    }

    /// Grava um *checkpoint* do catálogo confirmado. Ninguém espera por isto: o
    /// retrato não muda enquanto é gravado.
    pub fn checkpoint(&self) -> Result<()> {
        self.db.checkpoint()
    }

    /// Apaga os shards que nenhum retrato cita mais.
    pub fn collect(&self) -> Result<jepa_storage::Collected> {
        let _t = lock(&self.db.tidying);
        self.db.collect()
    }

    /// Libera o espaço de blocos apagados: copia o que resta de vivo nos arquivos
    /// em que ao menos `min_dead` dos bytes está morto, e coleta. Com 0,5, cada byte
    /// copiado libera ao menos outro.
    ///
    /// Precisa de espaço para as cópias antes de liberar o dos arquivos antigos.
    /// Gravação e leitura continuam enquanto isto roda, e não esperam por ele.
    pub fn compact(&self, min_dead: f64) -> Result<crate::Compacted> {
        crate::compact::run(&self.db, min_dead)
    }

    /// Copia o banco inteiro para `to`, uma pasta que não existe ou está vazia, com
    /// tudo o que estava confirmado perto do fim da cópia. Gravação e leitura continuam.
    ///
    /// **Restaurar é abrir a cópia.** Se uma queda interrompe a cópia, a pasta se recusa
    /// a abrir, e copiar de novo para ela recomeça do zero. As chaves vão junto: com
    /// chave mestra, a cópia também precisa dela; sem ela, quem tem a cópia lê tudo.
    ///
    /// O que for apagado depois continua na cópia: apagar de verdade inclui as cópias.
    pub fn backup(&self, to: &Path) -> Result<crate::Backup> {
        crate::backup::run(&self.db, to)
    }

    /// Confere tudo: o log inteiro, o catálogo contra o log, cada bloco e cada
    /// chave. Não escreve nada.
    pub fn verify(&self) -> Result<crate::VerifyReport> {
        crate::verify::run(&self.db)
    }

    /// Fecha: termina os shards abertos e grava um *checkpoint*. Sair sem fechar
    /// não perde nada, só deixa a próxima abertura mais demorada.
    pub fn close(mut self) -> Result<()> {
        self.stop();
        if self.db.broken.get().is_none() {
            if let Some(w) = self.db.writer()?.take() {
                w.close()?;
            }
        }
        self.db.checkpoint()
    }

    fn stop(&mut self) {
        lock(&self.db.wake).take();
        if let Some(w) = self.worker.take() {
            // Um pânico ali já foi impresso, e não há o que fazer com ele aqui.
            let _ = w.join();
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Engine {
    /// Como [`BlockReader::read_steps`], com os *patches* escritos em `out`, um passo
    /// atrás do outro, e vazios no que volta. Cada passo sai todo escrito, com zeros
    /// no que falta. Se der erro, o que está em `out` não serve.
    pub fn read_steps_into(
        &self,
        block: &BlockRef,
        steps: Range<u32>,
        want: Want,
        out: &mut [u8],
    ) -> Result<Vec<StepData>> {
        self.db.read_steps_into(block, steps, want, out)
    }
}

impl BlockReader for Engine {
    fn read_steps(&self, block: &BlockRef, steps: Range<u32>, want: Want) -> Result<Vec<StepData>> {
        self.db.read_steps(block, steps, want)
    }
}

impl Db {
    pub(crate) fn identity(&self) -> Identity {
        Identity {
            db_id: self.db_id,
            created_us: self.created_us,
        }
    }

    pub(crate) fn published(&self) -> Arc<Snapshot> {
        self.published
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Recusa se a escrita já parou.
    pub(crate) fn writable(&self) -> Result<()> {
        match self.broken.get() {
            None => Ok(()),
            Some(why) => Err(Error::ReadOnly(format!("{why}; reabra o banco"))),
        }
    }

    /// Para a escrita. Depois disto não se sabe o que ficou no disco.
    pub(crate) fn stop_writing(&self, what: &str, e: Error) -> Error {
        let _ = self.broken.set(format!("{what}: {e}"));
        e
    }

    pub(crate) fn writer(&self) -> Result<MutexGuard<'_, Option<Writer>>> {
        self.writer.lock().map_err(|_| {
            let e = Error::ReadOnly("um pedido de escrita parou no meio".into());
            self.stop_writing("gravar blocos", e)
        })
    }

    fn update<T>(&self, f: impl FnOnce(&mut Draft) -> Result<T>) -> Result<T> {
        self.writable()?;
        let (value, after, erased) = {
            let mut newest = lock(&self.newest);
            let mut d = Draft::new(&newest);
            let value = f(&mut d)?;
            if d.events()
                .iter()
                .any(|e| matches!(e, Event::Commit { .. } | Event::BlocksReplaced { .. }))
            {
                return Err(Error::Invalid(
                    "blocos entram por `commit`, que os grava antes".into(),
                ));
            }
            let mut erased = Vec::new();
            let mut opened = Vec::new();
            for e in d.events() {
                match e {
                    Event::TrajectoryOpened { id, .. } => opened.push(*id),
                    Event::TrajectoryErased { trajectory, .. } => erased.push(*trajectory),
                    _ => {}
                }
            }
            // A chave vai ao disco antes do evento: uma queda no meio deixa uma
            // chave sem dono, que a próxima trajetória com este número aproveita.
            opened.retain(|t| {
                let s = d.snapshot();
                s.trajectory(*t).is_some_and(|t| s.is_encrypted(t))
            });
            if !opened.is_empty() {
                self.keys
                    .create(&opened)
                    .map_err(|e| match self.keys.is_broken() {
                        true => self.stop_writing("gravar chaves", e),
                        false => e,
                    })?;
                d.seal(|t, name| self.keys.seal_name(t, name))?;
            }
            (value, self.append(&mut newest, d)?, erased)
        };
        if erased.is_empty() {
            self.settle(after)?;
        } else {
            let _g = lock(&self.erasing);
            self.settle(after)?;
            for t in erased {
                self.destroy_key(t)?;
            }
        }
        Ok(value)
    }

    /// Escreve a transação no log, sem esperar o disco. Devolve o retrato que
    /// vale depois dela.
    pub(crate) fn append(&self, newest: &mut Arc<Snapshot>, d: Draft) -> Result<Arc<Snapshot>> {
        if let Some(p) = d.finish()? {
            self.writable()?;
            let lsn = self.log.append(RECORD_KIND, &p.record).map_err(|e| {
                // Disco cheio o log desfaz, e dá para continuar. O resto não.
                match e {
                    Error::ReadOnly(_) => self.stop_writing("gravar no log", e),
                    e => e,
                }
            })?;
            if lsn != p.snapshot.lsn() {
                let e = Error::ReadOnly(format!(
                    "o log deu o número {lsn}, e o catálogo esperava o {}",
                    p.snapshot.lsn()
                ));
                return Err(self.stop_writing("gravar no log", e));
            }
            *newest = Arc::new(p.snapshot);
        }
        Ok(newest.clone())
    }

    /// Espera o disco confirmar `snap`, e só então o mostra.
    pub(crate) fn settle(&self, snap: Arc<Snapshot>) -> Result<()> {
        self.log
            .sync(snap.lsn())
            .map_err(|e| self.stop_writing("confirmar no log", e))?;
        {
            let mut p = self
                .published
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            if snap.lsn() > p.lsn() {
                let mut living = lock(&self.living);
                living.retain(|w| w.strong_count() > 0);
                living.push(Arc::downgrade(&snap));
                *p = snap;
            }
        }
        self.maybe_checkpoint();
        Ok(())
    }

    fn destroy_key(&self, t: TrajectoryId) -> Result<()> {
        if self.keys.is_live(t) {
            self.keys.destroy(t)?;
        }
        Ok(())
    }

    fn commit(&self, blocks: Vec<NewBlock>) -> Vec<Result<Committed>> {
        let n = blocks.len();
        if n == 0 {
            return Vec::new();
        }
        let reply = Arc::new(Mutex::new(None));
        lock(&self.queue).push(Request {
            blocks,
            reply: reply.clone(),
        });
        let all = |e: Error| -> Vec<Result<Committed>> { vec![Err(e); n] };
        match self.writer() {
            Err(e) => return all(e),
            // Quem chega aqui depois de esperar pode já ter sido atendido.
            Ok(mut w) => {
                let Some(w) = w.as_mut() else {
                    return all(Error::ReadOnly("o banco está fechado".into()));
                };
                if lock(&reply).is_none() {
                    let requests = std::mem::take(&mut *lock(&self.queue));
                    self.serve(w, requests);
                }
            }
        }
        let Some(r) = lock(&reply).take() else {
            return all(Error::ReadOnly("o pedido ficou sem resposta".into()));
        };
        if r.results.iter().all(Result::is_err) {
            return r.results;
        }
        match self.settle(r.after) {
            Ok(()) => r.results,
            Err(e) => r
                .results
                .into_iter()
                .map(|r| r.and(Err(e.clone())))
                .collect(),
        }
    }

    /// Atende os pedidos da fila, em grupos que cabem em um registro do log.
    fn serve(&self, w: &mut Writer, requests: Vec<Request>) {
        let mut results = Vec::with_capacity(requests.len());
        let blocks: Vec<&NewBlock> = requests.iter().flat_map(|r| &r.blocks).collect();
        let mut after = lock(&self.newest).clone();
        for group in blocks.chunks(MAX_BLOCKS_PER_COMMIT) {
            let (r, s) = self.write_group(w, group);
            results.extend(r);
            after = s;
        }
        let mut results = results.into_iter();
        for r in &requests {
            *lock(&r.reply) = Some(Reply {
                results: results.by_ref().take(r.blocks.len()).collect(),
                after: after.clone(),
            });
        }
    }

    /// Um grupo: grava os blocos, sincroniza os arquivos, e escreve o registro que
    /// os nomeia. Falta só o `fsync` do log, que se espera sem tranca.
    fn write_group(
        &self,
        w: &mut Writer,
        group: &[&NewBlock],
    ) -> (Vec<Result<Committed>>, Arc<Snapshot>) {
        let base = lock(&self.newest).clone();
        let mut out: Vec<Option<Result<Committed>>> = vec![None; group.len()];
        if let Err(e) = self.writable() {
            return (vec![Err(e); group.len()], base);
        }

        // Ensaio, para não gravar o que vai ser recusado. O endereço é de
        // mentira; cada bloco tem o seu, porque endereço não se repete.
        let mut rehearsal = Draft::new(&base);
        for (i, n) in group.iter().enumerate() {
            let fake = BlockAddr {
                shard: ShardId((i as u128 + 1).to_be_bytes()),
                offset: 0,
                len: 1,
                block: n.block.header().block,
                hash: n.block.hash(),
            };
            out[i] = match already(&base, n) {
                Some(c) => Some(Ok(c)),
                None => check(&base, n)
                    .and_then(|()| rehearsal.push(event(n, fake)))
                    .err()
                    .map(Err),
            };
        }

        let mut written = Vec::new();
        for (i, n) in group.iter().enumerate() {
            if out[i].is_none() {
                match w.append(&n.block) {
                    Ok(()) => written.push(i),
                    Err(e) => out[i] = Some(Err(e)),
                }
            }
        }
        let answer = |mut out: Vec<Option<Result<Committed>>>, e: Error, s: Arc<Snapshot>| {
            let all = out.iter_mut().map(|o| o.take().unwrap_or(Err(e.clone())));
            (all.collect::<Vec<_>>(), s)
        };
        if written.is_empty() {
            // Todos já têm resposta: repetidos ou recusados.
            return answer(out, Error::Invalid("bloco sem resposta".into()), base);
        }
        let addrs = match w.sync() {
            Ok(a) if a.len() == written.len() => a,
            Ok(a) => {
                let e = Error::ReadOnly(format!(
                    "{} blocos gravados e {} endereços",
                    written.len(),
                    a.len()
                ));
                return answer(out, self.stop_writing("sincronizar blocos", e), base);
            }
            Err(e) => return answer(out, self.stop_writing("sincronizar blocos", e), base),
        };

        // Agora de verdade, sobre o catálogo mais novo: outra linha pode ter
        // fechado a trajetória enquanto o disco trabalhava. Um bloco recusado
        // aqui fica no arquivo sem nome, e a coleta o leva.
        let mut newest = lock(&self.newest);
        let mut d = Draft::new(&newest);
        let lsn = d.snapshot().lsn();
        for (&i, addr) in written.iter().zip(addrs) {
            let ev = event(group[i], addr);
            out[i] = Some(d.push(ev).map(|()| Committed {
                lsn,
                block: group[i].block.block_ref(addr),
            }));
        }
        match self.append(&mut newest, d) {
            Ok(s) => answer(out, Error::Invalid("bloco sem resposta".into()), s),
            Err(e) => {
                for i in written {
                    out[i] = Some(Err(e.clone()));
                }
                answer(out, e, base)
            }
        }
    }

    pub(crate) fn cipher(
        &self,
        s: &Snapshot,
        t: TrajectoryId,
    ) -> Result<Option<jepa_wal::TrajectoryCipher>> {
        // De uma apagada o catálogo já responde `Shredded`.
        let info = s.trajectory_or(t)?;
        s.is_encrypted(info)
            .then(|| self.keys.cipher(t))
            .transpose()
    }

    fn read_steps(&self, b: &BlockRef, steps: Range<u32>, want: Want) -> Result<Vec<StepData>> {
        self.read_with(b, steps, want, |block, i| block.step_data(i, want))
    }

    fn read_steps_into(
        &self,
        b: &BlockRef,
        steps: Range<u32>,
        want: Want,
        out: &mut [u8],
    ) -> Result<Vec<StepData>> {
        let want = Want {
            patches: true,
            ..want
        };
        let per_step = out.len() / steps.len().max(1);
        if per_step == 0 || !out.len().is_multiple_of(per_step) {
            return Err(Error::Invalid(format!(
                "{} bytes para {steps:?}",
                out.len()
            )));
        }
        let mut out = out.chunks_exact_mut(per_step);
        self.read_with(b, steps, want, |block, i| {
            block.step_data_into(i, want, out.next().unwrap_or_default())
        })
    }

    fn read_with(
        &self,
        b: &BlockRef,
        steps: Range<u32>,
        want: Want,
        mut step: impl FnMut(&Block, usize) -> Result<StepData>,
    ) -> Result<Vec<StepData>> {
        let all = b.steps();
        if steps.is_empty() || steps.start < all.start || steps.end > all.end {
            return Err(Error::Invalid(format!(
                "passos {steps:?} fora do bloco, que tem {all:?}"
            )));
        }
        let cipher = self.cipher(&self.published(), b.trajectory)?;
        let rel = (steps.start - all.start) as usize..(steps.end - all.start) as usize;
        let block = self.storage.read_steps(
            &b.addr,
            rel.clone(),
            want,
            cipher.as_ref().map(|c| c as &dyn BlockCipher),
        )?;
        same_block(block.header(), b)?;
        let out = rel.map(|i| step(&block, i)).collect();
        self.storage.recycle(block);
        out
    }

    /// Só com `tidying`.
    pub(crate) fn collect(&self) -> Result<jepa_storage::Collected> {
        let garbage = {
            // Com a tranca da escrita não há bloco a caminho, gravado e sem nome. O da
            // compactação também não: ela vem com `tidying`.
            let _w = self.writer()?;
            self.storage.garbage(|| self.cited_shards())?
        };
        // Apagar arquivos de um giga leva mais de um segundo. O que ninguém cita
        // agora ninguém volta a citar, então quem grava já pode continuar.
        self.storage.remove(garbage)
    }

    /// Os shards citados por algum retrato que alguém ainda tem na mão.
    fn cited_shards(&self) -> HashSet<ShardId> {
        let newest = lock(&self.newest).clone();
        let living: Vec<_> = lock(&self.living)
            .iter()
            .filter_map(Weak::upgrade)
            .collect();
        living
            .iter()
            .chain([&newest])
            .flat_map(|s| s.shards().map(|(id, _)| id))
            .collect()
    }

    fn checkpoint(&self) -> Result<()> {
        let c = lock(&self.checkpoints);
        // Depois da tranca: quem esperou grava o de agora, e não o de antes.
        let s = self.published();
        c.write(&s, &self.log)?;
        self.checkpointed.store(s.lsn().0, Relaxed);
        Ok(())
    }

    fn checkpoint_is_due(&self) -> bool {
        let behind = self
            .published()
            .lsn()
            .0
            .saturating_sub(self.checkpointed.load(Relaxed));
        self.checkpoint_every > 0 && behind >= self.checkpoint_every
    }

    fn due_checkpoint(&self) {
        // Não gravar só deixa a próxima abertura mais lenta. O erro que importa,
        // se o disco estiver ruim, aparece na próxima escrita.
        if self.checkpoint_is_due() && self.checkpoint().is_err() {
            // Sem isto, todo commit tentaria de novo.
            self.checkpointed.store(self.published().lsn().0, Relaxed);
        }
    }

    fn maybe_checkpoint(&self) {
        if self.checkpoint_is_due() {
            match &*lock(&self.wake) {
                // Cheio quer dizer que ele já foi chamado.
                Some(tx) => drop(tx.try_send(())),
                None => self.due_checkpoint(),
            }
        }
    }
}

/// Trajetórias que uma linha de execução abre sozinha. Abaixo disto é uma só, e os
/// testes veem as mesmas operações de disco toda vez.
const NAMES_PER_THREAD: usize = 20_000;

fn unlock(keys: &KeyStore, s: &mut Snapshot) -> Result<Locked> {
    let closed: Vec<_> = s
        .trajectories()
        .filter(|t| t.is_locked())
        .filter_map(|t| Some((t.id, t.sealed.as_ref()?.bytes.clone())))
        .collect();
    let open = |part: &[(TrajectoryId, Arc<[u8]>)]| -> Vec<Result<Option<Vec<u8>>>> {
        let mut names = keys.names();
        let all = part.iter().map(|(t, sealed)| match names.open(*t, sealed) {
            Ok(name) => Ok(Some(name)),
            // Sem a chave, ou sem a chave mestra que a abre.
            Err(Error::KeyMissing(_) | Error::Shredded(_) | Error::Invalid(_)) => Ok(None),
            Err(e) => Err(e),
        });
        all.collect()
    };
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let threads = closed.len().div_ceil(NAMES_PER_THREAD).clamp(1, cores);
    let opened = match threads {
        1 => open(&closed),
        _ => std::thread::scope(|scope| {
            let parts = closed.chunks(closed.len().div_ceil(threads));
            let parts: Vec<_> = parts.map(|p| scope.spawn(|| open(p))).collect();
            let joined = parts.into_iter().map(|p| {
                p.join()
                    .map_err(|_| Error::ReadOnly("abrir os nomes parou no meio".into()))
            });
            joined.collect::<Result<Vec<_>>>().map(|v| v.concat())
        })?,
    };
    // Na mesma ordem em que `Snapshot::unlock` pergunta.
    let mut opened = opened.into_iter();
    s.unlock(|_, _| opened.next().unwrap_or(Ok(None)))
}

fn event(n: &NewBlock, addr: BlockAddr) -> Event {
    let gaps = n.block.gaps().iter().map(|g| (g.start, g.len() as u32));
    Event::Commit {
        blocks: vec![CommittedBlock {
            block: n.block.block_ref(addr),
            writer_token: n.writer_token,
            gaps: gaps.collect(),
            non_finite: n.block.non_finite(),
        }],
    }
}

/// Este mesmo bloco já foi confirmado? Quem não recebeu a resposta manda de novo.
fn already(s: &Snapshot, n: &NewBlock) -> Option<Committed> {
    let h = n.block.header();
    let track = TrackKey {
        epoch: h.epoch,
        role: h.role,
        trajectory: h.trajectory,
    };
    let e = s.block_at(track, h.first_step)?;
    (e.block.addr.hash == n.block.hash()).then_some(Committed {
        lsn: e.first_lsn,
        block: e.block,
    })
}

/// O que o catálogo não tem como ver: se os bytes são do espaço que a época
/// declara, e se estão cifrados quando têm de estar.
fn check(s: &Snapshot, n: &NewBlock) -> Result<()> {
    let h = n.block.header();
    let spec = &s.epoch_or(h.epoch)?.spec;
    let (rows, cols) = spec.grid;
    let want = (spec.latent_dim, spec.dtype, rows as u32 * cols as u32, rows);
    let got = (h.latent_dim, h.dtype, h.num_patches as u32, h.grid_rows);
    if want != got {
        return Err(Error::SpaceMismatch(format!(
            "a época {} tem dimensão, tipo, patches e linhas {want:?}, e o bloco tem {got:?}",
            h.epoch
        )));
    }
    let t = s.trajectory_or(h.trajectory)?;
    match (s.is_encrypted(t), h.encrypted) {
        (true, false) => Err(Error::Invalid(format!(
            "a trajetória {} é cifrada, e o bloco veio em claro",
            h.trajectory
        ))),
        (false, true) => Err(Error::Invalid(format!(
            "a trajetória {} é gravada em claro, e o bloco veio cifrado",
            h.trajectory
        ))),
        _ => Ok(()),
    }
}

/// O bloco lido é o que o catálogo cita? Os bytes podem estar perfeitos e ser
/// de outro bloco.
pub(crate) fn same_block(h: &BlockHeader, b: &BlockRef) -> Result<()> {
    let got = (
        h.block,
        h.trajectory,
        h.epoch,
        h.role,
        h.first_step,
        h.step_count,
    );
    let want = (
        b.addr.block,
        b.trajectory,
        b.epoch,
        b.role,
        b.first_step,
        b.step_count,
    );
    if got == want {
        return Ok(());
    }
    Err(Error::Corrupt(format!(
        "no lugar do bloco {} da trajetória {} está o bloco {} da trajetória {}",
        b.addr.block, b.trajectory, h.block, h.trajectory
    )))
}
