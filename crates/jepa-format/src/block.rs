//! Leitura de um bloco, inteiro ou por trecho.
//!
//! Tudo se confere antes de usar (JEPA-0003-R2): somas, versão, campos
//! reservados, tamanhos contra os bytes que existem. Nenhum tamanho lido do
//! arquivo decide uma alocação maior que o próprio arquivo.

use crate::builder::{mean, recon_digest};
use crate::bytes::*;
use crate::header::*;
use crate::levels::{self, levels_len, Level};
use crate::num::{check_finite, push_f32, to_f32};
use crate::order::PatchOrder;
use crate::{corrupt, invalid};
use jepa_types::{BlockCipher, Dtype, Error, Result, StepData, Want};
use std::ops::Range;

/// Cabeçalho e tabela de passos conferidos: o bastante para saber quais bytes do
/// arquivo cada passo ocupa.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockIndex {
    header: BlockHeader,
    layout: Layout,
    entries: Vec<StepEntry>,
}

impl BlockIndex {
    /// Confere a parte fixa de um bloco **em claro**. `head` são os seus primeiros
    /// bytes, ao menos [`BlockHeader::head_len`]. Bloco cifrado só se abre
    /// inteiro, com [`Block::open`].
    pub fn parse(head: &[u8]) -> Result<Self> {
        let header = BlockHeader::decode(head)?;
        if header.encrypted {
            return Err(invalid("bloco", "cifrado, e só se lê inteiro"));
        }
        Self::with_body(header, head.get(BLOCK_HEADER_LEN..).unwrap_or_default())
    }

    fn with_body(header: BlockHeader, body: &[u8]) -> Result<Self> {
        let layout = header.layout()?;
        let Some(meta) = body.get(..layout.meta_len as usize) else {
            return Err(corrupt("bloco", "cortado antes do fim da parte fixa"));
        };
        if !header.encrypted && crc32c::crc32c(meta) != header.meta_crc32c {
            return Err(corrupt("parte fixa do bloco", "crc32c não confere"));
        }
        let entries = read_steps(&header, &layout, meta)?;
        Ok(Self {
            header,
            layout,
            entries,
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
        match self.entries.get(steps.clone()) {
            Some([a, .., b]) => Ok(a.in_block().start..b.in_block().end),
            Some([a]) => Ok(a.in_block()),
            _ => Err(invalid("passos", format!("{steps:?} fora do bloco"))),
        }
    }
}

/// Um bloco aberto, com todos os passos ou com um trecho deles.
#[derive(Debug, Clone)]
pub struct Block {
    index: BlockIndex,
    /// A parte fixa começa em `base`; os payloads de `loaded`, em `payloads`.
    buf: Vec<u8>,
    base: usize,
    payloads: usize,
    loaded: Range<usize>,
}

impl Block {
    /// Abre um bloco inteiro, decifrando se for o caso.
    ///
    /// Confere o cabeçalho, a parte fixa e, se cifrado, a autenticidade do corpo
    /// todo. O payload de cada passo é conferido em [`Self::step`], ou todos em
    /// [`Self::verify`].
    pub fn open(mut bytes: Vec<u8>, cipher: Option<&dyn BlockCipher>) -> Result<Self> {
        let header = BlockHeader::decode(&bytes)?;
        if header.total_len() != bytes.len() as u64 {
            return Err(corrupt(
                "bloco",
                format!("tem {} bytes e declara {}", bytes.len(), header.total_len()),
            ));
        }
        let mut base = BLOCK_HEADER_LEN;
        if header.encrypted {
            let Some(cipher) = cipher else {
                return Err(Error::KeyMissing(header.trajectory));
            };
            let mut body = bytes.split_off(BLOCK_HEADER_LEN);
            cipher.open(&header.nonce, &bytes[..HEADER_AAD_LEN], &mut body)?;
            if body.len() as u64 != header.plain_body_len() {
                return Err(corrupt("bloco", "a cifra devolveu um tamanho inesperado"));
            }
            (bytes, base) = (body, 0);
        }
        let index = BlockIndex::with_body(header, &bytes[base..])?;
        Ok(Self {
            loaded: 0..index.entries.len(),
            payloads: base + index.layout.meta_len as usize,
            index,
            buf: bytes,
            base,
        })
    }

    /// Junta a cabeça de um bloco em claro com os payloads de `steps`, lidos da
    /// faixa que [`BlockIndex::payload_range`] deu. Com `steps` vazio, ficam só as
    /// colunas: tempo, resumo, ação e estado do corpo.
    pub fn from_parts(mut head: Vec<u8>, steps: Range<usize>, payloads: &[u8]) -> Result<Self> {
        let index = BlockIndex::parse(&head)?;
        let esperado = match steps.is_empty() {
            true => 0,
            false => index
                .payload_range(steps.clone())
                .map(|r| r.end - r.start)?,
        };
        if payloads.len() as u64 != esperado {
            return Err(invalid(
                "trecho",
                format!("{} bytes, e não {esperado}", payloads.len()),
            ));
        }
        let base = BLOCK_HEADER_LEN;
        head.truncate(base + index.layout.meta_len as usize);
        let inicio = head.len();
        head.extend_from_slice(payloads);
        Ok(Self {
            index,
            buf: head,
            base,
            payloads: inicio,
            loaded: steps,
        })
    }

    pub fn header(&self) -> &BlockHeader {
        &self.index.header
    }

    pub fn entries(&self) -> &[StepEntry] {
        &self.index.entries
    }

    /// Quais passos, contados do começo do bloco, têm os *patches* na memória.
    pub fn loaded(&self) -> Range<usize> {
        self.loaded.clone()
    }

    /// Onde um payload está em `buf`.
    fn payload_at(&self, e: &StepEntry) -> usize {
        let primeiro = self.index.entries[self.loaded.start].payload_offset;
        self.payloads + (e.payload_offset - primeiro) as usize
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
        let (h, e) = (&self.index.header, &self.index.entries[i]);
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

    fn column(&self, start: u64, per_step: u64, i: usize) -> &[u8] {
        let at = self.base + (start + per_step * i as u64) as usize;
        self.buf.get(at..at + per_step as usize).unwrap_or_default()
    }

    /// Os `scene_count` vetores de resumo do passo `i`, no tipo da época. Zeros se
    /// o passo não tem ([`StepEntry::has_summary`]).
    pub fn summary_raw(&self, i: usize) -> &[u8] {
        let l = &self.index.layout;
        self.column(l.summaries, l.summary_step, i)
    }

    /// O vetor de resumo `k` do passo `i`. `None` se não há.
    pub fn summary(&self, i: usize, k: usize) -> Option<Vec<f32>> {
        let h = &self.index.header;
        if !self.index.entries.get(i)?.has_summary() {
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
        let tem = self.index.entries.get(i)?.has_action();
        tem.then(|| f32s(self.action_raw(i)))
    }

    /// O estado do corpo no passo `i`.
    pub fn proprio(&self, i: usize) -> Option<Vec<f32>> {
        let tem = self.index.entries.get(i)?.has_proprio();
        tem.then(|| f32s(self.proprio_raw(i)))
    }

    fn action_raw(&self, i: usize) -> &[u8] {
        let l = &self.index.layout;
        self.column(l.actions, l.action_step, i)
    }

    fn proprio_raw(&self, i: usize) -> &[u8] {
        let l = &self.index.layout;
        self.column(l.proprio, l.proprio_step, i)
    }

    /// Dá para responder `want` do passo `i` sem ler o payload dele? Os ausentes
    /// vêm sempre, e em passo com só parte deles é o payload que diz quais.
    pub fn needs_payload(e: &StepEntry, want: Want) -> bool {
        want.patches || e.n_absent != 0 && !e.is_gap()
    }

    /// O passo `i` como o banco o devolve, linha por linha da grade.
    pub fn step_data(&self, i: usize, want: Want) -> Result<StepData> {
        let Some(e) = self.index.entries.get(i) else {
            return Err(invalid("passos", format!("o passo {i} não está no bloco")));
        };
        let h = &self.index.header;
        let n = h.num_patches as usize;
        let mut d = StepData {
            step_index: e.step_index,
            ts_capture_us: e.ts_capture_us,
            absent: vec![e.is_gap(); n],
            err_rel_max: e.err_rel_max,
            ..StepData::default()
        };
        if Self::needs_payload(e, want) {
            let order = h.patch_order()?;
            let s = self.step(i)?;
            (0..n).for_each(|pos| d.absent[order.to_raster(pos)] = !s.is_present(pos));
            if want.patches {
                d.patches = s.dense(&order);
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

    /// Confere tudo o que o bloco diz de si: cada passo lido, os enchimentos, que
    /// nenhum número é NaN ou infinito, e que o resumo por média é a média.
    pub fn verify(&self) -> Result<()> {
        let (h, l) = (&self.index.header, &self.index.layout);
        let s = h.step_count as u64;
        for (de, ate) in [
            (s * STEP_ENTRY_LEN as u64, l.summaries),
            (l.summaries + s * l.summary_step, l.actions),
            (l.actions + s * l.action_step, l.proprio),
            (l.proprio + s * l.proprio_step, l.meta_len),
        ] {
            if !all_zero(&self.buf[self.base + de as usize..self.base + ate as usize]) {
                return Err(corrupt("enchimento da parte fixa", "devia ser zero"));
            }
        }
        for (i, e) in self.index.entries.iter().enumerate() {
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
        let (h, e, s) = (&self.index.header, &self.index.entries[i], self.step(i)?);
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
        // Entre este payload e o próximo.
        if i + 1 < self.loaded.end {
            let de = self.payload_at(e) + e.payload_len as usize;
            let ate = self.payload_at(&self.index.entries[i + 1]);
            if !all_zero(&self.buf[de..ate]) {
                return Err(corrupt("enchimento entre passos", "devia ser zero"));
            }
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
        let (n, len) = (self.header.num_patches as usize, self.header.vector_len());
        let mut out = vec![0u8; n * len];
        let presentes = (0..n).filter(|pos| self.is_present(*pos));
        for (pos, v) in presentes.zip(self.vectors.chunks_exact(len)) {
            let r = order.to_raster(pos);
            out[r * len..(r + 1) * len].copy_from_slice(v);
        }
        out
    }
}

fn f32s(b: &[u8]) -> Vec<f32> {
    let mut v = vec![0f32; b.len() / 4];
    to_f32(b, Dtype::F32, &mut v);
    v
}
