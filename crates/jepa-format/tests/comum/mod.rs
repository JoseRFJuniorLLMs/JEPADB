//! O que os testes da crate dividem.
#![allow(dead_code)]

use chacha20poly1305::aead::{AeadInOut, KeyInit};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce, Tag};
use jepa_format::{Block, BlockBuilder, BlockHead, BlockSpec, EncodedBlock, BLOCK_HEADER_LEN};
use jepa_types::io::Entropy;
use jepa_types::{
    BlockCipher, BlockId, BundleId, Dtype, EpochId, Error, NonFinite, Result, Role, StepInput,
    TrajectoryId,
};

/// A cifra de verdade, com a chave dada. A do banco fica no `jepa-wal`.
pub struct Cifra(pub [u8; 32]);

impl BlockCipher for Cifra {
    fn overhead(&self) -> usize {
        16
    }
    fn seal(&self, nonce: &[u8; 12], aad: &[u8], part: &mut [u8]) -> Result<()> {
        let (texto, lugar) = part.split_last_chunk_mut::<16>().unwrap();
        let etiqueta = ChaCha20Poly1305::new(&Key::from(self.0))
            .encrypt_inout_detached(&Nonce::from(*nonce), aad, texto.into())
            .map_err(|_| Error::Invalid("cifra".into()))?;
        lugar.copy_from_slice(&etiqueta);
        Ok(())
    }
    fn open(&self, nonce: &[u8; 12], aad: &[u8], part: &mut [u8]) -> Result<()> {
        let (texto, etiqueta) = part.split_last_chunk_mut::<16>().unwrap();
        ChaCha20Poly1305::new(&Key::from(self.0))
            .decrypt_inout_detached(
                &Nonce::from(*nonce),
                aad,
                texto.into(),
                &Tag::from(*etiqueta),
            )
            .map_err(|_| Error::Corrupt("não abre com esta chave".into()))
    }
}

/// Acaso que se repete: o mesmo bloco cifrado sai igual em todo teste.
#[derive(Debug)]
pub struct Fixo(pub u8);

impl Entropy for Fixo {
    fn fill(&self, buf: &mut [u8]) -> std::io::Result<()> {
        buf.fill(self.0);
        Ok(())
    }
}

/// xorshift64*: o teste que falha, falha sempre igual.
pub struct Rng(pub u64);

impl Rng {
    pub fn u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.u64() % n.max(1) as u64) as usize
    }
    pub fn f32(&mut self) -> f32 {
        (self.u64() >> 40) as f32 / 4_194_304.0 - 2.0
    }
}

pub fn spec(dtype: Dtype, grid: (u16, u16), latent_dim: u32) -> BlockSpec {
    BlockSpec {
        block: BlockId::new(1_767_225_600_000_000, [7; 10]),
        trajectory: TrajectoryId(42),
        first_step: 1000,
        epoch: EpochId(3),
        bundle: BundleId(2),
        role: Role::Target,
        dtype,
        latent_dim,
        grid,
        scene_count: 1,
        action_dim: 0,
        proprio_dim: 0,
        non_finite: NonFinite::Reject,
        gap_before: false,
    }
}

/// `n` números finitos no tipo `dtype`.
pub fn numeros(rng: &mut Rng, n: usize, dtype: Dtype) -> Vec<u8> {
    let v: Vec<f32> = (0..n).map(|_| rng.f32()).collect();
    let mut out = Vec::new();
    jepa_format::num::push_f32(&mut out, &v, dtype, "teste").unwrap();
    out
}

/// Um passo de forma certa para `s`, com `ausentes` em cada mil *patches*.
pub fn passo(rng: &mut Rng, s: &BlockSpec, ts: i64, ausentes: usize) -> StepInput {
    let n = s.grid.0 as usize * s.grid.1 as usize;
    let d = s.latent_dim as usize;
    let floats = |rng: &mut Rng, n: u16| (0..n).map(|_| rng.f32()).collect::<Vec<_>>();
    StepInput {
        ts_capture_us: ts,
        patches: numeros(rng, n * d, s.dtype),
        absent: match ausentes {
            0 => Vec::new(),
            m => (0..n).map(|_| rng.below(1000) < m).collect(),
        },
        summary: (s.scene_count > 1).then(|| numeros(rng, s.scene_count as usize * d, s.dtype)),
        action_in: (s.action_dim > 0).then(|| floats(rng, s.action_dim)),
        proprio: (s.proprio_dim > 0).then(|| floats(rng, s.proprio_dim)),
    }
}

pub fn buraco(s: &BlockSpec, ts: i64) -> StepInput {
    StepInput {
        ts_capture_us: ts,
        absent: vec![true; s.grid.0 as usize * s.grid.1 as usize],
        ..StepInput::default()
    }
}

pub fn bloco(s: BlockSpec, passos: &[StepInput]) -> EncodedBlock {
    let mut b = BlockBuilder::new(s).unwrap();
    for p in passos {
        b.push(p).unwrap();
    }
    b.finish().unwrap()
}

pub fn bloco_cifrado(s: BlockSpec, passos: &[StepInput], chave: &Cifra, nonce: u8) -> EncodedBlock {
    let mut b = BlockBuilder::new(s).unwrap();
    for p in passos {
        b.push(p).unwrap();
    }
    b.finish_sealed(chave, &Fixo(nonce)).unwrap()
}

/// Lê só os passos `steps`, como quem lê do arquivo: a cabeça, e depois a faixa
/// deles.
pub fn por_trecho(
    bytes: &[u8],
    steps: std::ops::Range<usize>,
    chave: Option<&Cifra>,
) -> Result<Block> {
    let chave = chave.map(|c| c as &dyn BlockCipher);
    let head = BlockHead::open(bytes.to_vec(), chave)?;
    let faixa = head.payload_range(steps.clone())?;
    let lidos = bytes[faixa.start as usize..faixa.end as usize].to_vec();
    head.load(steps, lidos, chave)
}

/// Um bloco pequeno com um pouco de tudo: ausentes, buraco, ação, estado do
/// corpo, resumo por média e da fonte.
pub fn variado(dtype: Dtype) -> (BlockSpec, Vec<StepInput>) {
    let mut rng = Rng(0x1234_5678 + dtype.code() as u64);
    let mut s = spec(dtype, (2, 3), 5);
    s.action_dim = 2;
    s.proprio_dim = 3;
    let mut passos = vec![
        passo(&mut rng, &s, 100, 0),
        passo(&mut rng, &s, 200, 400),
        buraco(&s, 300),
        passo(&mut rng, &s, 250, 0),
    ];
    passos[1].absent = vec![false, true, false, false, true, false];
    passos[3].summary = Some(numeros(&mut rng, 5, dtype));
    passos[3].action_in = None;
    (s, passos)
}

/// Refaz todas as somas de um bloco em claro que alguém mexeu.
pub fn conserta_somas(b: &mut [u8], cabeca: usize, tabela: usize) {
    // Payload de cada passo, parte fixa e cabeçalho, nesta ordem.
    for t in 0..tabela {
        let e = BLOCK_HEADER_LEN + t * 64;
        let at = u64::from_le_bytes(b[e + 16..e + 24].try_into().unwrap()) as usize;
        let len = u32::from_le_bytes(b[e + 24..e + 28].try_into().unwrap()) as usize;
        let de = BLOCK_HEADER_LEN.saturating_add(at);
        if let Some(p) = b.get(de..de.saturating_add(len)) {
            let crc = crc32c::crc32c(p);
            b[e + 60..e + 64].copy_from_slice(&crc.to_le_bytes());
        }
    }
    let crc = crc32c::crc32c(&b[BLOCK_HEADER_LEN..cabeca]);
    b[104..108].copy_from_slice(&crc.to_le_bytes());
    let crc = crc32c::crc32c(&b[..124]);
    b[124..128].copy_from_slice(&crc.to_le_bytes());
}
