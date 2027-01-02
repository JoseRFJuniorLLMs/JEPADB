//! Uma trilha sendo gravada: os passos aceitos e ainda não confirmados.
//!
//! ```text
//! 0 ......... durable ............. next
//!   no disco          aceitos, na fila    o próximo que se espera
//! ```
//!
//! Se um bloco falha, tudo o que vinha depois dele na trilha falha junto, `next`
//! volta para `durable`, e quem mandou fica sabendo. Nunca fica um passo faltando
//! no meio, e nunca um aceito some calado.

use super::step::{Checked, Shape};
use super::ticket::{Ack, Slot};
use jepa_catalog::TrackKey;
use jepa_format::{BlockBuilder, BlockSpec, EncodedBlock};
use jepa_types::io::Entropy;
use jepa_types::{BlockCipher, Error, Lsn, Result, StepInput};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard};

pub(crate) struct Lane {
    pub track: TrackKey,
    pub token: u64,
    pub shape: Shape,
    /// O que é igual em todos os blocos.
    pub template: BlockSpec,
    encrypted: bool,
    state: Mutex<LaneState>,
}

pub(crate) struct LaneState {
    pub next: u32,
    pub durable: u32,
    /// O último passo aceito, e o último confirmado, foram buracos de captura.
    pub next_after_gap: bool,
    pub durable_after_gap: bool,
    pub open: Option<Open>,
    /// Um por passo entre `durable` e `next`.
    pub digests: VecDeque<[u8; 32]>,
    tickets: VecDeque<(Range<u32>, Arc<Slot>)>,
    /// Sobe quando a fila da trilha é desfeita: o que era de antes não vale.
    pub generation: u64,
    /// Não aceita mais nada, e por quê.
    pub refuse: Option<Error>,
    /// Quem gravava foi embora: fecha o bloco aberto sem esperar.
    pub leaving: bool,
    /// Some quando a trajetória é apagada, para a chave não ficar na memória.
    cipher: Option<Arc<dyn BlockCipher>>,
}

/// O bloco que está juntando passos.
#[derive(Debug)]
pub(crate) struct Open {
    pub builder: BlockBuilder,
    pub since_us: u64,
    /// O que ocupa na fila.
    pub bytes: u64,
}

// A chave da trajetória não aparece em registro nem em mensagem.
impl std::fmt::Debug for Lane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lane")
            .field("track", &self.track)
            .field("token", &self.token)
            .field("encrypted", &self.encrypted)
            .finish_non_exhaustive()
    }
}

impl Lane {
    pub fn new(
        track: TrackKey,
        token: u64,
        shape: Shape,
        template: BlockSpec,
        cipher: Option<Arc<dyn BlockCipher>>,
        start: u32,
        after_gap: bool,
    ) -> Self {
        Self {
            track,
            token,
            shape,
            template,
            encrypted: cipher.is_some(),
            state: Mutex::new(LaneState {
                next: start,
                durable: start,
                next_after_gap: after_gap,
                durable_after_gap: after_gap,
                open: None,
                digests: VecDeque::new(),
                tickets: VecDeque::new(),
                generation: 0,
                refuse: None,
                leaving: false,
                cipher,
            }),
        }
    }

    pub fn lock(&self) -> MutexGuard<'_, LaneState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Termina o bloco, cifrado se a trajetória é.
    pub fn finish(
        &self,
        st: &LaneState,
        b: BlockBuilder,
        entropy: &dyn Entropy,
    ) -> Result<EncodedBlock> {
        match &st.cipher {
            Some(c) => b.finish_sealed(&**c, entropy),
            None if self.encrypted => Err(Error::Shredded(self.track.trajectory)),
            None => b.finish(),
        }
    }
}

impl LaneState {
    /// O pedido repete passos que estão na fila? Têm de ser iguais.
    pub fn check_queued(&self, first: u32, checked: &[Checked]) -> std::result::Result<(), u32> {
        let end = first + checked.len() as u32;
        for step in self.durable.max(first)..self.next.min(end) {
            let queued = &self.digests[(step - self.durable) as usize];
            if *queued != checked[(step - first) as usize].digest {
                return Err(step);
            }
        }
        Ok(())
    }

    pub fn push(&mut self, step: &StepInput, c: &Checked) -> Result<()> {
        let open = self.open.as_mut().expect("há bloco aberto");
        open.builder.push(step)?;
        open.bytes += c.bytes;
        self.next += 1;
        self.next_after_gap = c.absent.iter().all(|a| *a);
        self.digests.push_back(c.digest);
        Ok(())
    }

    /// Promete os passos. Já estando no disco, `stored` é o LSN deles.
    pub fn promise(&mut self, steps: Range<u32>, stored: Option<Lsn>) -> Arc<Slot> {
        let slot = Arc::new(Slot::default());
        match stored {
            Some(lsn) => slot.set(Ok(Ack { steps, lsn })),
            None => {
                // Um reenvio pode terminar antes de um pedido mais antigo.
                let at = self.tickets.partition_point(|(t, _)| t.end <= steps.end);
                self.tickets.insert(at, (steps, slot.clone()));
            }
        }
        slot
    }

    /// Um bloco foi confirmado, até `end`.
    pub fn confirm(&mut self, end: u32, after_gap: bool, lsn: Lsn) {
        for _ in self.durable..end {
            self.digests.pop_front();
        }
        self.durable = end;
        self.durable_after_gap = after_gap;
        if self.next < end {
            // Só se a fila tivesse sido desfeita: o que está no disco é o que vale.
            (self.next, self.next_after_gap) = (end, after_gap);
        }
        while let Some((steps, slot)) = self.tickets.pop_front() {
            if steps.end > end {
                self.tickets.push_front((steps, slot));
                break;
            }
            slot.set(Ok(Ack { steps, lsn }));
        }
    }

    /// Desfaz a fila da trilha e avisa todos os que esperavam. Devolve os bytes do
    /// bloco aberto; os dos blocos já fechados saem quando o grupo passar.
    pub fn undo(&mut self, why: &Error) -> u64 {
        self.generation += 1;
        self.next = self.durable;
        self.next_after_gap = self.durable_after_gap;
        self.digests.clear();
        if matches!(why, Error::Fenced { .. } | Error::Shredded(_)) {
            self.refuse = Some(why.clone());
            self.cipher = None;
        }
        for (_, slot) in self.tickets.drain(..) {
            slot.set(Err(why.clone()));
        }
        self.open.take().map_or(0, |o| o.bytes)
    }

    /// Nada à espera.
    pub fn is_settled(&self) -> bool {
        self.next == self.durable
    }
}
