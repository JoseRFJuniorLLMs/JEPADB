//! Tetos do formato. Passar de um deles é [`crate::Error::TooLarge`], dado
//! **antes** de gravar qualquer coisa.

/// Passos em um bloco.
pub const MAX_STEPS_PER_BLOCK: usize = 256;
/// Números em um vetor.
pub const MAX_LATENT_DIM: u32 = 65_536;
/// *Patches* em um passo.
pub const MAX_PATCHES: u32 = 65_535;
/// Bytes de um bloco como fica no arquivo, com cabeçalho e cifra. A tabela de
/// passos guarda tamanhos em `u32`; com este teto eles nunca estouram.
pub const MAX_BLOCK_BYTES: u64 = 1 << 30;
/// Bytes do corpo de um registro do log.
pub const MAX_RECORD_BYTES: usize = 16 << 20;
/// Blocos em um registro de commit.
pub const MAX_BLOCKS_PER_COMMIT: usize = 4096;
/// Começo de todo bloco no arquivo.
pub const BLOCK_ALIGN: u64 = 4096;
/// Bytes de um nome ou endereço dado pelo cliente.
pub const MAX_NAME_BYTES: usize = 1024;
