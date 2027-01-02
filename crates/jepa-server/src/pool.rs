//! A memória dos lotes que vão para a rede.
//!
//! Um lote de treino tem dezenas de megabytes. Pedir essa memória nova a cada lote
//! faz o sistema zerar cada página antes de entregar, e isso custa tanto quanto ler
//! os dados. Aqui a memória de um lote volta para o próximo quando a rede termina
//! com ela. Cada resposta tem a sua, que acaba com a resposta.

use arrow_buffer::{Buffer, MutableBuffer};
use std::sync::{Arc, Mutex, PoisonError};
use tonic::codegen::Bytes;

#[derive(Debug, Clone, Default)]
pub(crate) struct Pool(Arc<Mutex<Vec<MutableBuffer>>>);

impl Pool {
    /// `n` bytes **sujos**: têm o que o lote anterior deixou. Quem pede escreve todos.
    pub fn take(&self, n: usize) -> Sheet {
        let spare = self.0.lock().unwrap_or_else(PoisonError::into_inner).pop();
        let mut bytes = spare.unwrap_or_default();
        if bytes.capacity() < n {
            bytes = MutableBuffer::from_len_zeroed(n);
        }
        bytes.resize(n, 0);
        Sheet {
            bytes,
            pool: self.clone(),
        }
    }
}

/// Um pedaço de memória emprestado.
#[derive(Debug)]
pub(crate) struct Sheet {
    bytes: MutableBuffer,
    pool: Pool,
}

impl Sheet {
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }

    /// Pronto: daqui em diante só se lê. Volta quando o último leitor soltar.
    pub fn freeze(self) -> Buffer {
        Bytes::from_owner(self).into()
    }
}

impl AsRef<[u8]> for Sheet {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for Sheet {
    fn drop(&mut self) {
        let bytes = std::mem::take(&mut self.bytes);
        self.pool
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_memoria_volta_quando_o_ultimo_solta() {
        let pool = Pool::default();
        let mut a = pool.take(1000);
        a.bytes_mut().fill(7);
        let at = a.as_ref().as_ptr();
        let sent = a.freeze();
        let part = sent.slice(500);
        drop(sent);
        // Ainda há quem leia: outro pedido não pode receber a mesma.
        assert_ne!(pool.take(1000).as_ref().as_ptr(), at);
        assert_eq!(part.as_slice(), [7; 500]);
        drop(part);
        let again = pool.take(900);
        assert_eq!((again.as_ref().as_ptr(), again.as_ref().len()), (at, 900));
    }
}
