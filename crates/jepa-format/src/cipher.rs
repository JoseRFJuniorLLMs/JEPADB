//! A cifra de um bloco, em partes: a parte 0 é a tabela de passos com as colunas, e
//! a parte `i + 1` é o payload do passo `i`. Quem quer o resumo abre a primeira, e
//! quem quer um passo abre a dele.
//!
//! Cada parte tem a sua etiqueta, e nenhuma serve no lugar de outra:
//!
//! - **O que vai autenticado junto** é o cabeçalho do bloco, sem a soma, e o número
//!   da parte. Trocar partes de lugar, ou entre blocos, não abre.
//! - **O *nonce*** é o do cabeçalho com o número da parte em XOR nos dois últimos
//!   bytes, como o TLS 1.3 faz com o número do registro (RFC 8446, 5.3). Dentro do
//!   bloco nunca se repete. Entre dois blocos da mesma chave, só se os sorteios
//!   deles diferirem apenas nos 9 bits que o número da parte alcança.

use crate::header::{BlockHeader, BLOCK_HEADER_LEN, HEADER_SUM_AT, TAG_LEN};
use jepa_types::{BlockCipher, Result};

pub(crate) struct Parts<'a> {
    cipher: &'a dyn BlockCipher,
    nonce: [u8; 12],
    aad: [u8; BLOCK_HEADER_LEN],
}

impl<'a> Parts<'a> {
    /// `h` tem de ser o cabeçalho como vai ao arquivo, já com o *nonce* e o tamanho.
    pub fn new(cipher: &'a dyn BlockCipher, h: &BlockHeader) -> Self {
        Self {
            cipher,
            nonce: h.nonce,
            aad: h.encode(),
        }
    }

    fn of(&mut self, part: usize) -> ([u8; 12], &[u8]) {
        // São no máximo 257: um bloco tem até 256 passos.
        let [a, b] = (part as u16).to_le_bytes();
        let mut nonce = self.nonce;
        nonce[10] ^= a;
        nonce[11] ^= b;
        // O número da parte entra no lugar da soma do cabeçalho.
        self.aad[HEADER_SUM_AT..].copy_from_slice(&(part as u32).to_le_bytes());
        (nonce, &self.aad)
    }

    /// Cifra no lugar. Os últimos [`TAG_LEN`] bytes recebem a etiqueta.
    pub fn seal(&mut self, part: usize, bytes: &mut [u8]) -> Result<()> {
        let cipher = self.cipher;
        let (nonce, aad) = self.of(part);
        cipher.seal(&nonce, aad, bytes)
    }

    /// Abre no lugar. Onde estava a etiqueta ficam zeros, como no resto do
    /// enchimento.
    pub fn open(&mut self, part: usize, bytes: &mut [u8]) -> Result<()> {
        let cipher = self.cipher;
        let (nonce, aad) = self.of(part);
        cipher.open(&nonce, aad, bytes)?;
        let fim = bytes.len() - TAG_LEN as usize;
        bytes[fim..].fill(0);
        Ok(())
    }
}
