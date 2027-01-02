//! Os arquivos de blocos do JEPADB.
//!
//! Um shard é um arquivo com blocos da mesma época e papel. Recebe blocos até
//! `shard_max_bytes`, é selado com um rodapé, e daí em diante não muda.
//!
//! **Quem decide o que existe é o log.** Esta crate grava o bloco e o sincroniza;
//! só então entrega o [`BlockAddr`], que o evento de commit nomeia. Uma queda no
//! meio deixa bytes que nenhum evento nomeia, e [`Storage::recover`] os corta.
//!
//! Regras, e de onde vêm:
//!
//! - **O endereço só sai depois do `fsync`** ([`Writer::sync`]). Não há como nomear
//!   no log um bloco que ainda não está no disco.
//! - **Escrita pela metade se desfaz** voltando o arquivo ao tamanho anterior. Se
//!   nem isso dá certo, ou se um `fsync` falha, a escrita para até reabrir, e a
//!   leitura continua. Repetir o `fsync` não conserta: o sistema pode já ter
//!   esquecido o que faltava gravar.
//! - **Quem grava não espera pela arrumação.** A compactação copia para um arquivo só
//!   dela ([`Copier`]), e a coleta escolhe o que sai antes de apagar ([`Garbage`]).
//! - **Dano em bloco confirmado nunca é cortado nem pulado**: é relatado. Só se
//!   corta depois do último byte confirmado. É a lição mais cara do HeraclitusDB,
//!   onde um bit trocado no meio do arquivo era tomado por cauda rasgada.
//! - **Leitura por `pread`, e não por `mmap`.** O HeraclitusDB mediu os dois, e o
//!   `mmap` perdeu em toda configuração. Além disso ele exige `unsafe`, e um
//!   arquivo cortado derruba o processo em vez de dar erro.

mod check;
mod export;
mod files;
mod recover;
mod writer;

pub use check::{Problem, ShardCheck};
pub use export::{Export, Exported};
pub use files::{ShardInfo, Storage};
pub use jepa_types::{BlockAddr, BlockRef};
pub use recover::{Collected, Garbage, Recovery};
pub use writer::{Copier, Writer};

/// Os parâmetros. Os valores iniciais são escolha, e não medida.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// `storage.shard_max_bytes`: a partir deste tamanho o shard é selado e o
    /// próximo grupo vai para outro. Shard grande custa mais para recuperar
    /// espaço; pequeno demais enche a pasta.
    pub shard_max_bytes: u64,
    /// `storage.max_open_files`: arquivos que a leitura mantém abertos.
    pub max_open_files: usize,
    /// `storage.gc_grace_s`: quanto um shard escrito por este processo espera,
    /// depois de selado, antes de poder ser apagado. Tem de ser bem maior que o
    /// tempo entre gravar o bloco e publicar o retrato que o nomeia.
    pub gc_grace_s: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            shard_max_bytes: 1 << 30,
            max_open_files: 256,
            gc_grace_s: 600,
        }
    }
}
