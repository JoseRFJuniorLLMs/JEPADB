//! A linha de execução que confirma os grupos.

use super::Ingest;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

/// Avisos de que há algo novo na fila. Aviso dado enquanto ninguém esperava não
/// se perde: o número mudou.
#[derive(Debug, Default)]
pub(super) struct Signal {
    state: Mutex<State>,
    wake: Condvar,
}

#[derive(Debug, Default, Clone, Copy)]
struct State {
    news: u64,
    stop: bool,
}

impl Signal {
    pub fn notify(&self) {
        self.change(|s| s.news += 1);
    }

    fn change(&self, f: impl FnOnce(&mut State)) {
        f(&mut self.state.lock().unwrap_or_else(PoisonError::into_inner));
        self.wake.notify_all();
    }

    fn now(&self) -> State {
        *self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Espera notícia diferente de `seen`, ou `timeout`.
    fn wait(&self, seen: u64, timeout: Duration) {
        let st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let same = |s: &mut State| s.news == seen && !s.stop;
        drop(self.wake.wait_timeout_while(st, timeout, same));
    }
}

/// Confirma os grupos até ser parada.
#[derive(Debug)]
pub struct IngestWorker {
    ingest: Arc<Ingest>,
    thread: Option<JoinHandle<()>>,
}

impl IngestWorker {
    pub fn start(ingest: Arc<Ingest>) -> std::io::Result<Self> {
        let i = ingest.clone();
        let thread = std::thread::Builder::new()
            .name("jepa-ingest".into())
            .spawn(move || loop {
                let seen = i.signal.now();
                if seen.stop {
                    return;
                }
                let next = i.pump();
                i.signal
                    .wait(seen.news, next.unwrap_or(Duration::from_secs(3600)));
            })?;
        Ok(Self {
            ingest,
            thread: Some(thread),
        })
    }

    /// Para de aceitar, confirma tudo o que foi aceito e termina.
    pub fn close(mut self) {
        self.ingest.close();
        self.end();
    }

    fn end(&mut self) {
        self.ingest.signal.change(|s| s.stop = true);
        if let Some(t) = self.thread.take() {
            drop(t.join());
        }
    }
}

impl Drop for IngestWorker {
    fn drop(&mut self) {
        self.end();
    }
}
