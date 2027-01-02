//! Apagar uma trajetória, e devolver ao disco o que ninguém cita mais.

use crate::api;
use crate::db::{lock, Database};
use jepa_catalog::{Actor, Origin, Snapshot};
use jepa_engine::Engine;
use jepa_types::{Error, Result, TrajectoryId};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::sync::mpsc::{channel, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

impl Database {
    /// Apaga uma trajetória para sempre. Quando volta, os blocos saíram do
    /// catálogo, a chave deles foi destruída, e quem ainda gravava foi recusado.
    ///
    /// Repetir é seguro: termina o que tiver falhado no meio. A resposta diz o que
    /// foi imaginado a partir dela e continua no banco, e quantos bytes em claro
    /// ainda estão em arquivos que outras trajetórias usam.
    pub fn erase_trajectory(&self, o: &api::EraseTrajectory) -> Result<Value> {
        if o.person.trim().is_empty() {
            return Err(Error::Invalid("diga quem mandou apagar".into()));
        }
        let s = self.engine().snapshot();
        let id = which(&s, o)?;
        let imagined = imagined_from(&s, id);
        let again = s.trajectory_or(id).is_err();
        let clear: Vec<_> = {
            let ours = |t: &TrajectoryId| *t == id || (o.with_imagined && imagined.contains(t));
            s.blocks()
                .filter(|b| ours(&b.block.trajectory))
                .filter(|b| {
                    let t = s.trajectory(b.block.trajectory);
                    t.is_some_and(|t| !s.is_encrypted(t))
                })
                .map(|b| b.block.addr)
                .collect()
        };
        drop(s);

        let actor = Actor::Person(o.person.clone());
        // As imaginadas primeiro: se a máquina cair no meio, a de origem ainda existe
        // pelo nome, e repetir a ordem termina o serviço.
        let mut erased = Vec::new();
        let also = imagined.iter().filter(|_| o.with_imagined);
        for t in also.copied().chain([id]) {
            self.engine().erase(t, &actor)?;
            self.ingest.forget(t);
            lock(&self.writers).remove(&t);
            erased.push(t.0);
        }
        // A exclusão já está feita, e nenhuma busca devolve o que saiu. Aqui os vetores
        // saem também da memória; se falhar, saem na próxima busca.
        let _ = self.refresh_index();
        // Se a coleta falhar, a resposta diz quantos bytes ficaram, e o erro aparece na
        // situação.
        let freed = self.collector.collect(self.engine()).unwrap_or_default();
        let s = self.engine().snapshot();
        let still = clear.iter().filter(|a| !freed.removed.contains(&a.shard));
        Ok(json!({
            "trajectory": id.0,
            "erased": erased,
            "imagined_left": imagined
                .iter()
                .filter(|t| s.trajectory_or(**t).is_ok())
                .map(|t| t.0)
                .collect::<Vec<_>>(),
            // De uma que já estava apagada o catálogo não sabe mais.
            "clear_bytes_left": (!again).then(|| still.map(|a| a.len).sum::<u64>()),
            "lsn": s.lsn().0,
        }))
    }
}

fn which(s: &Snapshot, o: &api::EraseTrajectory) -> Result<TrajectoryId> {
    match (o.trajectory, &o.source, &o.key) {
        (Some(t), None, None) => {
            let id = TrajectoryId(t);
            // Apagada também serve: repetir termina o que falhou.
            match s.trajectory(id) {
                Some(_) => Ok(id),
                None => Err(s.trajectory_or(id).expect_err("não existe")),
            }
        }
        (None, Some(source), Some(key)) => {
            let source_id = s.sources().find(|(_, x)| x.name == *source).map(|x| x.0);
            let t = source_id.and_then(|x| s.trajectory_named(x, key));
            t.map(|t| t.id).ok_or_else(|| {
                let locked = s
                    .trajectories()
                    .filter(|t| t.is_locked() && Some(t.spec.source) == source_id)
                    .count();
                let why = match locked {
                    0 => "se já foi apagada, o nome dela também foi".into(),
                    n => format!(
                        "{n} trajetórias desta fonte estão sem a chave aqui, e o nome pode ser de uma \
                         delas: apague pelo número"
                    ),
                };
                Error::NotFound(format!("trajetória {key:?} da fonte {source:?}; {why}"))
            })
        }
        _ => Err(Error::Invalid(
            "diga o número da trajetória, ou a fonte e a chave dela".into(),
        )),
    }
}

/// Tudo o que foi imaginado a partir dela, ou a partir do que foi. Só o que ainda
/// está no banco.
fn imagined_from(s: &Snapshot, from: TrajectoryId) -> BTreeSet<TrajectoryId> {
    let mut all = BTreeSet::from([from]);
    // O número de quem foi imaginado é sempre maior que o de onde partiu.
    for t in s.trajectories() {
        if let Origin::Imagined {
            from: Some((of, _)),
        } = t.spec.origin
        {
            if all.contains(&of) {
                all.insert(t.id);
            }
        }
    }
    all.retain(|t| *t != from && s.trajectory_or(*t).is_ok());
    all
}

/// Devolve ao disco, de tempos em tempos, o espaço do que foi apagado. Logo depois
/// de uma exclusão nem tudo pode ir: há arquivo aberto para gravar, arquivo que
/// alguém ainda lê, e arquivo com blocos de outras trajetórias, que se copiam antes.
#[derive(Debug)]
pub(crate) struct Collector {
    state: Arc<Mutex<Collected>>,
    worker: Option<(Sender<()>, JoinHandle<()>)>,
}

#[derive(Debug, Default, Clone)]
pub(crate) struct Collected {
    pub freed_bytes: u64,
    /// Copiados de arquivos quase mortos, para poder apagá-los.
    pub moved_bytes: u64,
    /// Blocos que a cópia não conseguiu ler, na última passada: dado confirmado que
    /// se perdeu.
    pub unreadable: Vec<String>,
    /// Da última tentativa.
    pub error: Option<Error>,
}

impl Collector {
    /// Copia o que há de vivo nos arquivos com ao menos `min_dead` de bytes mortos, a
    /// cada `pause`. Sem ela, só recolhe quando alguém apaga, e não copia nada.
    pub fn start(
        engine: &Arc<Engine>,
        pause: Option<Duration>,
        min_dead: f64,
    ) -> std::io::Result<Self> {
        let state = Arc::<Mutex<Collected>>::default();
        let worker = match pause {
            None => None,
            Some(pause) => {
                let (stop, stopped) = channel();
                let (engine, state) = (engine.clone(), state.clone());
                let thread = std::thread::Builder::new()
                    .name("jepa-collect".into())
                    .spawn(move || {
                        while stopped.recv_timeout(pause) == Err(RecvTimeoutError::Timeout) {
                            compact(&engine, &state, min_dead);
                        }
                    })?;
                Some((stop, thread))
            }
        };
        Ok(Self { state, worker })
    }

    fn collect(&self, engine: &Engine) -> Result<jepa_storage::Collected> {
        collect(engine, &self.state)
    }

    pub fn status(&self) -> Collected {
        lock(&self.state).clone()
    }

    /// Para, e solta o motor.
    pub fn join(mut self) {
        self.stop();
    }

    fn stop(&mut self) {
        if let Some((stop, thread)) = self.worker.take() {
            drop(stop);
            let _ = thread.join();
        }
    }
}

impl Drop for Collector {
    fn drop(&mut self) {
        self.stop();
    }
}

fn compact(engine: &Engine, state: &Mutex<Collected>, min_dead: f64) {
    let r = engine.compact(min_dead);
    let mut st = lock(state);
    st.error = r.as_ref().err().cloned();
    if let Ok(c) = r {
        st.freed_bytes += c.collected.freed_bytes;
        st.moved_bytes += c.moved_bytes;
        let lost = c.unreadable.iter();
        st.unreadable = lost
            .map(|(b, e)| format!("trajetória {}, passos {:?}: {e}", b.trajectory, b.steps()))
            .collect();
    }
}

fn collect(engine: &Engine, state: &Mutex<Collected>) -> Result<jepa_storage::Collected> {
    let r = engine.collect();
    let mut st = lock(state);
    st.error = r.as_ref().err().cloned();
    st.freed_bytes += r.as_ref().map_or(0, |c| c.freed_bytes);
    r
}
