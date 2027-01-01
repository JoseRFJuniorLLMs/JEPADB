//! A promessa de uma gravação.

use jepa_types::{Lsn, Result};
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Os passos estão no disco, e voltam depois de uma queda.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ack {
    pub steps: Range<u32>,
    /// O registro do log que confirmou o último deles.
    pub lsn: Lsn,
}

#[derive(Debug, Default)]
pub(crate) struct Slot {
    done: Mutex<Option<Result<Ack>>>,
    ready: Condvar,
}

impl Slot {
    pub fn set(&self, r: Result<Ack>) {
        *self.done.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
        self.ready.notify_all();
    }
}

/// O que [`TrackWriter::submit`](super::TrackWriter::submit) devolve: os passos foram aceitos,
/// e a resposta vem quando estiverem no disco. Jogar fora não cancela nada.
#[derive(Debug, Clone)]
#[must_use = "aceito ainda não é gravado: espere a resposta"]
pub struct Ticket(pub(crate) Arc<Slot>);

impl Ticket {
    /// A resposta, se já há.
    pub fn poll(&self) -> Option<Result<Ack>> {
        self.0
            .done
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Espera até `timeout`. `None`: ainda não se sabe.
    pub fn wait(&self, timeout: Duration) -> Option<Result<Ack>> {
        let done = self.0.done.lock().unwrap_or_else(|e| e.into_inner());
        let r = self
            .0
            .ready
            .wait_timeout_while(done, timeout, |d| d.is_none());
        r.unwrap_or_else(|e| e.into_inner()).0.clone()
    }
}
