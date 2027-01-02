//! O vigia em uma linha de execução própria. Se ele travar, a gravação segue.

use super::patrol::{Watchdog, WatchdogReport};
use crate::store::Store;
use jepa_types::Error;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

/// O que se vê do vigia de fora.
#[derive(Debug, Clone, Default)]
pub struct WatchdogStatus {
    /// Rondas terminadas, com ou sem erro.
    pub rounds: u64,
    /// Janelas e decisões somadas; `pending_steps` e `waiting` são da última ronda.
    pub total: WatchdogReport,
    /// O erro da última ronda. Ele continua tentando.
    pub error: Option<Error>,
}

#[derive(Debug, Default)]
struct Shared {
    stop: Mutex<bool>,
    wake: Condvar,
    status: Mutex<WatchdogStatus>,
}

/// Faz rondas até ser parado.
#[derive(Debug)]
pub struct WatchdogWorker {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl WatchdogWorker {
    /// Começa as rondas, com `pause` entre uma e outra.
    pub fn start(
        watchdog: Arc<Watchdog>,
        store: Arc<dyn Store>,
        pause: Duration,
    ) -> std::io::Result<Self> {
        let shared = Arc::new(Shared::default());
        let s = shared.clone();
        let thread = std::thread::Builder::new()
            .name("jepa-watchdog".into())
            .spawn(move || loop {
                let done = watchdog.run_once(&*store);
                {
                    let mut st = s.status.lock().unwrap_or_else(|e| e.into_inner());
                    st.rounds += 1;
                    st.error = done.as_ref().err().cloned();
                    if let Ok(r) = done {
                        st.total.windows += r.windows;
                        st.total.global_windows += r.global_windows;
                        st.total.decisions += r.decisions;
                        st.total.pending_steps = r.pending_steps;
                        st.total.waiting = r.waiting;
                    }
                }
                let stop = s.stop.lock().unwrap_or_else(|e| e.into_inner());
                let wait = s.wake.wait_timeout_while(stop, pause, |stop| !*stop);
                if *wait.unwrap_or_else(|e| e.into_inner()).0 {
                    return;
                }
            })?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }

    pub fn status(&self) -> WatchdogStatus {
        let st = self.shared.status.lock();
        st.unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Pede para parar. A ronda em andamento termina sozinha; não se espera por
    /// ela, porque um vigia travado não pode segurar o fechamento do banco.
    pub fn stop(&self) {
        *self.shared.stop.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.shared.wake.notify_all();
    }

    /// Pede para parar e espera a ronda em andamento.
    pub fn join(mut self) {
        self.stop();
        if let Some(t) = self.thread.take() {
            drop(t.join());
        }
    }
}

impl Drop for WatchdogWorker {
    fn drop(&mut self) {
        self.stop();
    }
}
