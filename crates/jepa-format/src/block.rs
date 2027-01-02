//! Leitura de um bloco, inteiro ou por trecho.
//!
//! Tudo se confere antes de usar (JEPA-0003-R2): somas, versão, campos
//! reservados, tamanhos contra os bytes que existem. Nenhum tamanho lido do
//! arquivo decide uma alocação maior que o próprio arquivo.

use crate::builder::{mean, recon_digest};
use crate::bytes::*;
use crate::cipher::Parts;
use crate::header::*;
use crate::levels::{self, levels_len, Level};
use crate::num::{check_finite, push_f32, to_f32};
use crate::order::PatchOrder;
use crate::{corrupt, invalid};
use jepa_types::{BlockCipher, Dtype, Error, Result, StepData, Want};
use std::ops::Range;
use std::sync::OnceLock;

/// O começo de um bloco, aberto e conferido: cabeçalho, tabela de passos, resumos,
/// ações e estado do corpo. Diz que bytes do arquivo cada passo ocupa.
#[derive(Debug, Clone)]
pub struct BlockHead {
    header: BlockHeader,
    layout: Layout,
    entries: Vec<StepEntry>,
    /// O cabeçalho e a parte fixa, decifrada.
    bytes: Vec<u8>,
}

impl BlockHead {
    /// `bytes` são os primeiros do bloco, ao menos [`BlockHeader::head_len`]; o que
    /// passar disso é ignorado. Um bloco cifrado precisa de `cipher`.
    pub fn open(mut bytes: Vec<u8>, cipher: Option<&dyn BlockCipher>) -> Result<Self> {
        let header = BlockHeader::decode(&bytes)?;
        let layout = header.layout()?;
        let fim = BLOCK_HEADER_LEN + layout.payloads as usize;
        if bytes.len() < fim {
            return Err(corrupt("bloco", "cortado antes do fim da parte fixa"));
        }
        bytes.truncate(fim);
        let meta = &mut bytes[BLOCK_HEADER_LEN..];
        if let Some(mut parts) = parts(&header, cipher)? {
            parts.open(0, meta)?;
        } else if crc32c::crc32c(meta) != header.meta_crc32c {
            return Err(corrupt("parte fixa do bloco", "crc32c não confere"));
        }
        Ok(Self {
            entries: read_steps(&header, &layout, meta)?,
            header,
            layout,
            bytes,
        })
    }

    pub fn header(&self) -> &BlockHeader {
        &self.header
    }

    pub fn entries(&self) -> &[StepEntry] {
        &self.entries
    }

    /// Os bytes dos payloads destes passos, contados do começo do bloco. É um
    /// trecho só, porque os payloads são seguidos.
    pub fn payload_range(&self, steps: Range<usize>) -> Result<Range<u64>> {
        let (Some(a), Some(b)) = (
            self.entries.get(steps.start),
            self.entries.get(steps.clone()).and_then(|v| v.last()),
        ) else {
            return Err(invalid("passos", format!("{steps:?} fora do bloco")));
        };
        let base = BLOCK_HEADER_LEN as u64;
        let ultimo = match self.header.encrypted {
            true => self.header.part_len(b.payload_len as u64),
            false => b.payload_len as u64,
        };
        Ok(base + a.payload_offset..base + b.payload_offset + ultimo)
    }

    /// Junta os payloads de `steps`, lidos da faixa que [`Self::payload_range`] deu,
    /// e os decifra. Com `steps` vazio ficam só as colunas: tempo, resumo, ação e
    /// estado do corpo.
    pub fn load(
        self,
        steps: Range<usize>,
        payloads: Vec<u8>,
        cipher: Option<&dyn BlockCipher>,
    ) -> Result<Block> {
        let esperado = match steps.is_empty() {
            true => 0,
            false => self.payload_range(steps.clone()).map(|r| r.end - r.start)?,
        };
        if payloads.len() as u64 != esperado {
            return Err(invalid(
                "trecho",
                format!("{} bytes, e não {esperado}", payloads.len()),
            ));
        }
        Block::new(self, steps, payloads, 0, cipher)
    }

    fn column(&self, start: u64, per_step: u64, i: usize) -> &[u8] {
        let at = BLOCK_HEADER_LEN + (start + per_step * i as u64) as usize;
        self.bytes
            .get(at..at + per_step as usize)
            .unwrap_or_default()
    }
}

/// As partes de um bloco cifrado. `None`: está em claro.
fn parts<'a>(h: &BlockHeader, cipher: Option<&'a dyn BlockCipher>) -> Result<Option<Parts<'a>>> {
    match (h.encrypted, cipher) {
        (false, _) => Ok(None),
        (true, Some(c)) => Ok(Some(Parts::new(c, h))),
        (true, None) => Err(Error::KeyMissing(h.trajectory)),
    }
}

/// Um bloco aberto, com os *patches* de todos os passos ou de um trecho deles.
#[derive(Debug, Clone)]
pub struct Block {
    head: BlockHead,
    /// Os payloads de `loaded`, decifrados, a partir de `base`.
    buf: Vec<u8>,
    base: usize,
    loaded: Range<usize>,
    order: OnceLock<PatchOrder>,
}

impl Block {
    /// Abre um bloco inteiro, decifrando se for o caso.
    ///
    /// Confere o cabeçalho, a parte fixa e, se cifrado, a autenticidade de cada
    /// parte. O payload de cada passo é conferido em [`Self::step`], ou todos em
    /// [`Self::verify`].
    pub fn open(bytes: Vec<u8>, cipher: Option<&dyn BlockCipher>) -> Result<Self> {
        let header = BlockHeader::decode(&bytes)?;
        if header.total_len() != bytes.len() as u64 {
            return Err(corrupt(
                "bloco",
                format!("tem {} bytes e declara {}", bytes.len(), header.total_len()),
            ));
        }
        let base = header.head_len()? as usize;
        let head = BlockHead::open(bytes[..base].to_vec(), cipher)?;
        let todos = 0..head.entries.len();
        Self::new(head, todos, bytes, base, cipher)
    }

    /// `buf` tem, a partir de `base`, exatamente os payloads de `loaded`.
    fn new(
        head: BlockHead,
        loaded: Range<usize>,
        mut buf: Vec<u8>,
        base: usize,
        cipher: Option<&dyn BlockCipher>,
    ) -> Result<Self> {
        // Só com as colunas não há o que abrir, nem com que chave.
        let parts = match loaded.is_empty() {
            true => None,
            false => parts(&head.header, cipher)?,
        };
        if let Some(mut parts) = parts {
            let mut resto = &mut buf[base..];
            for i in loaded.clone() {
                let e = &head.entries[i];
                let n = head.header.part_len(e.payload_len as u64) as usize;
                let Some((payload, depois)) = resto.split_at_mut_checked(n) else {
                    return Err(corrupt(
                        "payload",
                        format!("passo {}: cortado", e.step_index),
                    ));
                };
                parts.open(i + 1, payload)?;
                resto = depois;
            }
        }
        Ok(Self {
            head,
            buf,
            base,
            loaded,
            order: OnceLock::new(),
        })
    }

    pub fn header(&self) -> &BlockHeader {
        &self.head.header
    }

    pub fn entries(&self) -> &[StepEntry] {
        &self.head.entries
    }

    /// Quais passos, contados do começo do bloco, têm os *patches* na memória.
    pub fn loaded(&self) -> Range<usize> {
        self.loaded.clone()
    }

    /// Onde um payload está em `buf`.
    fn payload_at(&self, e: &StepEntry) -> usize {
        let primeiro = self.head.entries[self.loaded.start].payload_offset;
        self.base + (e.payload_offset - primeiro) as usize
    }

    /// Os *patches* do passo de posição `i` no bloco, com o payload conferido:
    /// soma, mapas e `recon_digest` (JEPA-0004-R4).
    pub fn step(&self, i: usize) -> Result<Step<'_>> {
        if !self.loaded.contains(&i) {
            return Err(invalid(
                "passos",
                format!("os patches do passo {i} não foram lidos"),
            ));
        }
        let (h, e) = (&self.head.header, &self.head.entries[i]);
        let passo = |d: &str| corrupt("payload", format!("passo {}: {d}", e.step_index));
        let at = self.payload_at(e);
        let Some(p) = self.buf.get(at..at + e.payload_len as usize) else {
            return Err(passo("cortado"));
        };
        if crc32c::crc32c(p) != e.payload_crc32c {
            return Err(passo("crc32c não confere"));
        }
        let n = h.num_patches as usize;
        let (map, resto) = p.split_at(levels_len(h.num_patches));
        let (enchimento, vectors) = resto.split_at(h.payload_len(0).1 as usize - map.len());
        if levels::count(map, n) != [0, 0, e.n_absolute as u32, e.n_absent as u32]
            || !levels::tail_is_zero(map, n)
            || !all_zero(enchimento)
        {
            return Err(passo("o mapa de níveis não fecha"));
        }
        if recon_digest(map, h.num_patches, vectors) != e.recon_digest {
            return Err(Error::ReconMismatch(format!(
                "passo {} do bloco {}",
                e.step_index, h.block
            )));
        }
        Ok(Step {
            header: h,
            entry: e,
            map,
            vectors,
        })
    }

    pub fn iter(&self) -> impl Iterator<Item = Result<Step<'_>>> {
        self.loaded.clone().map(|i| self.step(i))
    }

    /// Os `scene_count` vetores de resumo do passo `i`, no tipo da época. Zeros se
    /// o passo não tem ([`StepEntry::has_summary`]).
    pub fn summary_raw(&self, i: usize) -> &[u8] {
        let l = &self.head.layout;
        self.head.column(l.summaries, l.summary_step, i)
    }

    /// O vetor de resumo `k` do passo `i`. `None` se não há.
    pub fn summary(&self, i: usize, k: usize) -> Option<Vec<f32>> {
        let h = &self.head.header;
        if !self.head.entries.get(i)?.has_summary() {
            return None;
        }
        let len = h.vector_len();
        let mut v = vec![0f32; h.latent_dim as usize];
        to_f32(
            self.summary_raw(i).get(k * len..(k + 1) * len)?,
            h.dtype,
            &mut v,
        );
        Some(v)
    }

    /// A ação que chegou ao passo `i`.
    pub fn action_in(&self, i: usize) -> Option<Vec<f32>> {
        let tem = self.head.entries.get(i)?.has_action();
        tem.then(|| f32s(self.action_raw(i)))
    }

    /// O estado do corpo no passo `i`.
    pub fn proprio(&self, i: usize) -> Option<Vec<f32>> {
        let tem = self.head.entries.get(i)?.has_proprio();
        tem.then(|| f32s(self.proprio_raw(i)))
    }

    fn action_raw(&self, i: usize) -> &[u8] {
        let l = &self.head.layout;
        self.head.column(l.actions, l.action_step, i)
    }

    fn proprio_raw(&self, i: usize) -> &[u8] {
        let l = &self.head.layout;
        self.head.column(l.proprio, l.proprio_step, i)
    }

    /// Dá para responder `want` do passo `i` sem ler o payload dele? Os ausentes
    /// vêm sempre, e em passo com só parte deles é o payload que diz quais.
    pub fn needs_payload(e: &StepEntry, want: Want) -> bool {
        want.patches || e.n_absent != 0 && !e.is_gap()
    }

    /// O passo `i` como o banco o devolve, linha por linha da grade.
    pub fn step_data(&self, i: usize, want: Want) -> Result<StepData> {
        if !want.patches {
            return self.data_of(i, want, None);
        }
        let h = &self.head.header;
        let mut patches = vec![0; h.num_patches as usize * h.vector_len()];
        let d = self.data_of(i, want, Some(&mut patches))?;
        Ok(StepData { patches, ..d })
    }

    /// O mesmo, com os *patches* escritos em `out`, que é onde eles vão ficar, e
    /// `patches` vazio no que volta. `out` pode vir sujo: sai todo escrito, com zeros
    /// no que falta.
    pub fn step_data_into(&self, i: usize, want: Want, out: &mut [u8]) -> Result<StepData> {
        let h = &self.head.header;
        let cabe = h.num_patches as usize * h.vector_len();
        if out.len() != cabe {
            return Err(invalid(
                "destino",
                format!("{} bytes, e o passo tem {cabe}", out.len()),
            ));
        }
        self.data_of(i, want, Some(out))
    }

    fn data_of(&self, i: usize, want: Want, out: Option<&mut [u8]>) -> Result<StepData> {
        let Some(e) = self.head.entries.get(i) else {
            return Err(invalid("passos", format!("o passo {i} não está no bloco")));
        };
        let n = self.head.header.num_patches as usize;
        let mut d = StepData {
            step_index: e.step_index,
            ts_capture_us: e.ts_capture_us,
            absent: vec![e.is_gap(); n],
            err_rel_max: e.err_rel_max,
            ..StepData::default()
        };
        if out.is_some() || Self::needs_payload(e, want) {
            let order = self.order()?;
            let s = self.step(i)?;
            (0..n).for_each(|pos| d.absent[order.to_raster(pos)] = !s.is_present(pos));
            if let Some(out) = out {
                s.dense_into(order, out);
            }
        }
        if want.summary && e.has_summary() {
            d.summary = self.summary_raw(i).to_vec();
        }
        if want.action {
            d.action_in = self.action_in(i);
        }
        if want.proprio {
            d.proprio = self.proprio(i);
        }
        Ok(d)
    }

    /// Montar a ordem custa uma ordenação: uma vez por bloco, e não por passo.
    fn order(&self) -> Result<&PatchOrder> {
        if let Some(o) = self.order.get() {
            return Ok(o);
        }
        let o = self.head.header.patch_order()?;
        Ok(self.order.get_or_init(|| o))
    }

    /// A memória dos payloads, para quem lê o próximo bloco não pedir outra.
    pub fn into_buffer(self) -> Vec<u8> {
        self.buf
    }

    /// Confere tudo o que o bloco diz de si: cada passo lido, os enchimentos, que
    /// nenhum número é NaN ou infinito, e que o resumo por média é a média.
    pub fn verify(&self) -> Result<()> {
        let (h, l) = (&self.head.header, &self.head.layout);
        let s = h.step_count as u64;
        for (de, ate) in [
            (s * STEP_ENTRY_LEN as u64, l.summaries),
            (l.summaries + s * l.summary_step, l.actions),
            (l.actions + s * l.action_step, l.proprio),
            (l.proprio + s * l.proprio_step, l.payloads),
        ] {
            if !all_zero(&self.head.bytes[BLOCK_HEADER_LEN..][de as usize..ate as usize]) {
                return Err(corrupt("enchimento da parte fixa", "devia ser zero"));
            }
        }
        for (i, e) in self.head.entries.iter().enumerate() {
            for (b, t, tem, what) in [
                (self.summary_raw(i), h.dtype, e.has_summary(), "resumo"),
                (self.action_raw(i), Dtype::F32, e.has_action(), "ação"),
                (
                    self.proprio_raw(i),
                    Dtype::F32,
                    e.has_proprio(),
                    "estado do corpo",
                ),
            ] {
                check_finite(b, t, what)?;
                if !tem && !all_zero(b) {
                    return Err(corrupt(
                        what,
                        format!("passo {}: devia ser zero", e.step_index),
                    ));
                }
            }
        }
        for i in self.loaded.clone() {
            self.verify_step(i)?;
        }
        Ok(())
    }

    fn verify_step(&self, i: usize) -> Result<()> {
        let (h, e, s) = (&self.head.header, &self.head.entries[i], self.step(i)?);
        check_finite(s.vectors, h.dtype, "patch")?;
        if !e.summary_from_source() {
            if e.has_summary() == e.is_gap() || e.has_summary() && h.scene_count != 1 {
                return Err(corrupt(
                    "resumo",
                    format!("passo {}: marca errada", e.step_index),
                ));
            }
            if e.has_summary() {
                let m = mean(s.vectors, h.dtype, h.latent_dim as usize, e.n_absolute);
                let mut esperado = Vec::new();
                push_f32(&mut esperado, &m, h.dtype, "resumo")?;
                if esperado != self.summary_raw(i) {
                    return Err(corrupt(
                        "resumo",
                        format!("passo {}: não é a média", e.step_index),
                    ));
                }
            }
        }
        // O que há entre este payload e o próximo.
        let de = self.payload_at(e);
        let ate = (de + h.part_len(e.payload_len as u64) as usize).min(self.buf.len());
        if !all_zero(&self.buf[de + e.payload_len as usize..ate]) {
            return Err(corrupt("enchimento entre passos", "devia ser zero"));
        }
        Ok(())
    }
}

/// Os *patches* de um passo, já conferidos.
#[derive(Debug, Clone, Copy)]
pub struct Step<'a> {
    header: &'a BlockHeader,
    entry: &'a StepEntry,
    map: &'a [u8],
    vectors: &'a [u8],
}

impl<'a> Step<'a> {
    pub fn entry(&self) -> &'a StepEntry {
        self.entry
    }

    /// `pos` é a posição no bloco, em ordem de Morton; ver [`PatchOrder`].
    pub fn is_present(&self, pos: usize) -> bool {
        pos < self.header.num_patches as usize && levels::get(self.map, pos) == Level::Absolute
    }

    /// O vetor do *patch* na posição `pos` do bloco, no tipo da época. `None` se
    /// ausente.
    pub fn vector(&self, pos: usize) -> Option<&'a [u8]> {
        if !self.is_present(pos) {
            return None;
        }
        let len = self.header.vector_len();
        let antes = levels::count(self.map, pos)[Level::Absolute as usize] as usize;
        self.vectors.get(antes * len..(antes + 1) * len)
    }

    /// Os vetores presentes, um atrás do outro, em ordem do bloco.
    pub fn present_vectors(&self) -> &'a [u8] {
        self.vectors
    }

    /// A grade inteira, linha por linha, no tipo da época, com zeros nos ausentes.
    pub fn dense(&self, order: &PatchOrder) -> Vec<u8> {
        let mut out = vec![0u8; self.header.num_patches as usize * self.header.vector_len()];
        self.dense_into(order, &mut out);
        out
    }

    /// O mesmo em `out`, que sai todo escrito. Tem de ser do tamanho certo.
    pub fn dense_into(&self, order: &PatchOrder, out: &mut [u8]) {
        let len = self.header.vector_len();
        let mut vectors = self.vectors.chunks_exact(len);
        for pos in 0..self.header.num_patches as usize {
            let r = order.to_raster(pos);
            let to = &mut out[r * len..(r + 1) * len];
            match self.is_present(pos).then(|| vectors.next()).flatten() {
                Some(v) => to.copy_from_slice(v),
                None => to.fill(0),
            }
        }
    }
}

fn f32s(b: &[u8]) -> Vec<f32> {
    let mut v = vec![0f32; b.len() / 4];
    to_f32(b, Dtype::F32, &mut v);
    v
}
