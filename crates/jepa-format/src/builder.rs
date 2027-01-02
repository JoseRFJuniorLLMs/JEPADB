//! Escrita de um bloco `ABS`: cada vetor inteiro, no tipo da época
//! (JEPA-0004-R9).

use crate::bytes::*;
use crate::cipher::Parts;
use crate::header::*;
use crate::invalid;
use crate::levels::{self, levels_len, Level};
use crate::num::{check_finite, push_f32, to_f32};
use crate::order::PatchOrder;
use jepa_types::io::Entropy;
use jepa_types::limits::{MAX_BLOCK_BYTES, MAX_STEPS_PER_BLOCK};
use jepa_types::{
    BlockAddr, BlockCipher, BlockId, BlockRef, BundleId, Dtype, EpochId, EpochSpec, Error,
    NonFinite, Result, Role, StepInput, TrajectoryId,
};
use std::ops::Range;

/// O que é igual em todos os passos do bloco.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSpec {
    pub block: BlockId,
    pub trajectory: TrajectoryId,
    pub first_step: u32,
    pub epoch: EpochId,
    pub bundle: BundleId,
    pub role: Role,
    pub dtype: Dtype,
    pub latent_dim: u32,
    /// Linhas e colunas.
    pub grid: (u16, u16),
    /// Vetores de resumo por passo.
    pub scene_count: u16,
    pub action_dim: u16,
    pub proprio_dim: u16,
    pub non_finite: NonFinite,
    /// O passo anterior ao primeiro deste bloco foi buraco de captura. Dos
    /// outros passos o próprio bloco sabe.
    pub gap_before: bool,
}

impl BlockSpec {
    /// Um vetor de resumo por passo, sem ação nem estado do corpo.
    pub fn new(epoch: EpochId, spec: &EpochSpec, role: Role) -> Self {
        Self {
            block: BlockId::default(),
            trajectory: TrajectoryId::default(),
            first_step: 0,
            epoch,
            bundle: BundleId::default(),
            role,
            dtype: spec.dtype,
            latent_dim: spec.latent_dim,
            grid: spec.grid,
            scene_count: 1,
            action_dim: 0,
            proprio_dim: 0,
            non_finite: NonFinite::Reject,
            gap_before: false,
        }
    }
}

/// Um bloco pronto para gravar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedBlock {
    bytes: Vec<u8>,
    header: BlockHeader,
    hash: [u8; 32],
    gaps: Vec<Range<u32>>,
    non_finite: u32,
}

impl EncodedBlock {
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn header(&self) -> &BlockHeader {
        &self.header
    }

    /// BLAKE3 de [`Self::bytes`] (JEPA-0003-R5).
    pub fn hash(&self) -> [u8; 32] {
        self.hash
    }

    /// Os buracos de captura: trechos de passos sem nenhum *patch*.
    pub fn gaps(&self) -> &[Range<u32>] {
        &self.gaps
    }

    /// Quantos vetores com NaN ou infinito viraram ausentes.
    pub fn non_finite(&self) -> u32 {
        self.non_finite
    }

    /// O que o evento de commit leva, com o endereço que o `jepa-storage` deu.
    pub fn block_ref(&self, addr: BlockAddr) -> BlockRef {
        let h = &self.header;
        BlockRef {
            addr,
            trajectory: h.trajectory,
            epoch: h.epoch,
            role: h.role,
            bundle: h.bundle,
            first_step: h.first_step,
            step_count: h.step_count,
            gap_steps: self.gaps.iter().map(|g| g.len() as u16).sum(),
            min_ts_capture_us: h.min_ts_capture_us,
            max_ts_capture_us: h.max_ts_capture_us,
        }
    }
}

/// Junta passos seguidos de uma trajetória e fecha o bloco.
#[derive(Debug)]
pub struct BlockBuilder {
    spec: BlockSpec,
    order: PatchOrder,
    entries: Vec<StepEntry>,
    summaries: Vec<u8>,
    actions: Vec<u8>,
    proprio: Vec<u8>,
    /// `payload_offset` das entradas conta daqui; a posição no corpo só se sabe
    /// no fim, quando o tamanho da tabela é conhecido.
    payloads: Vec<u8>,
    non_finite: u32,
}

impl BlockBuilder {
    pub fn new(spec: BlockSpec) -> Result<Self> {
        let Some(order) = PatchOrder::morton(spec.grid.0, spec.grid.1) else {
            return Err(invalid("grade", format!("{}x{}", spec.grid.0, spec.grid.1)));
        };
        let b = Self {
            spec,
            order,
            entries: Vec::new(),
            summaries: Vec::new(),
            actions: Vec::new(),
            proprio: Vec::new(),
            payloads: Vec::new(),
            non_finite: 0,
        };
        b.header(1).layout()?;
        Ok(b)
    }

    pub fn spec(&self) -> &BlockSpec {
        &self.spec
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Bytes de payload já juntados: serve para decidir quando fechar.
    pub fn payload_bytes(&self) -> usize {
        self.payloads.len()
    }

    /// Guarda lugar para mais `steps` passos cheios, para a memória não crescer aos
    /// pedaços, com uma cópia em cada um.
    pub fn reserve(&mut self, steps: usize) {
        let (step, _) = self.header(1).payload_len(self.order.patches());
        let max = MAX_BLOCK_BYTES as usize - self.payloads.len();
        let want = steps.saturating_mul(align_up(step, PART_ALIGN) as usize);
        self.payloads.reserve_exact(want.min(max));
    }

    /// O índice que o próximo passo terá.
    pub fn next_step(&self) -> u64 {
        self.spec.first_step as u64 + self.entries.len() as u64
    }

    fn header(&self, step_count: u16) -> BlockHeader {
        let s = &self.spec;
        BlockHeader {
            trajectory: s.trajectory,
            first_step: s.first_step,
            step_count,
            num_patches: self.order.patches(),
            latent_dim: s.latent_dim,
            epoch: s.epoch,
            bundle: s.bundle,
            role: s.role,
            dtype: s.dtype,
            encrypted: false,
            action_dim: s.action_dim,
            proprio_dim: s.proprio_dim,
            block: s.block,
            body_len: 0,
            min_ts_capture_us: 0,
            max_ts_capture_us: 0,
            nonce: [0; 12],
            scene_count: s.scene_count,
            grid_rows: s.grid.0,
            meta_crc32c: 0,
        }
    }

    /// Junta o próximo passo. Em caso de erro o bloco fica como estava: pode
    /// receber outro passo ou ser fechado.
    pub fn push(&mut self, step: &StepInput) -> Result<()> {
        let antes = (
            self.summaries.len(),
            self.actions.len(),
            self.proprio.len(),
            self.payloads.len(),
            self.non_finite,
        );
        let r = self.add(step);
        if r.is_err() {
            self.summaries.truncate(antes.0);
            self.actions.truncate(antes.1);
            self.proprio.truncate(antes.2);
            self.payloads.truncate(antes.3);
            self.non_finite = antes.4;
        }
        r
    }

    fn add(&mut self, step: &StepInput) -> Result<()> {
        let n_passos = self.entries.len() + 1;
        if n_passos > MAX_STEPS_PER_BLOCK {
            return Err(Error::too_large(
                "passos no bloco",
                n_passos as u64,
                MAX_STEPS_PER_BLOCK as u64,
            ));
        }
        let h = self.header(n_passos as u16);
        let layout = h.layout()?;
        let start = align_up(self.payloads.len() as u64, PART_ALIGN) as usize;
        // Cabe, com todos os patches presentes? Antes de copiar qualquer coisa.
        let (cheio, _) = h.payload_len(h.num_patches);
        // Cifrar pode acrescentar a cada parte a etiqueta e mais um enchimento.
        let cifra = TAG_LEN + PART_ALIGN * (n_passos as u64 + 1);
        let total = BLOCK_HEADER_LEN as u64 + layout.payloads + start as u64 + cheio + cifra;
        if total > MAX_BLOCK_BYTES {
            return Err(Error::too_large("bloco", total, MAX_BLOCK_BYTES));
        }

        self.payloads.resize(start, 0);
        let present = self.add_patches(&h, step)?;

        let mut flags = STEP_KEYFRAME;
        if self
            .entries
            .last()
            .map_or(self.spec.gap_before, StepEntry::is_gap)
        {
            flags |= STEP_GAP_BEFORE;
        }
        if add_column(
            &mut self.actions,
            step.action_in.as_deref(),
            h.action_dim,
            "action_in",
        )? {
            flags |= STEP_HAS_ACTION;
        }
        if add_column(
            &mut self.proprio,
            step.proprio.as_deref(),
            h.proprio_dim,
            "proprio",
        )? {
            flags |= STEP_HAS_PROPRIO;
        }
        flags |= self.add_summary(&h, step, start, present)?;

        let payload = &self.payloads[start..];
        let step_index = self.next_step() as u32;
        self.entries.push(StepEntry {
            step_index,
            keyframe_step: step_index,
            ts_capture_us: step.ts_capture_us,
            payload_offset: start as u64,
            payload_len: payload.len() as u32,
            flags,
            n_absolute: present,
            n_residual: 0,
            n_elided: 0,
            n_absent: h.num_patches - present,
            err_rel_max: 0.0,
            recon_digest: recon_digest(
                payload,
                h.num_patches,
                &payload[h.payload_len(0).1 as usize..],
            ),
            payload_crc32c: crc32c::crc32c(payload),
        });
        Ok(())
    }

    /// Escreve os mapas e os vetores no fim de `payloads`, e devolve quantos
    /// entraram.
    fn add_patches(&mut self, h: &BlockHeader, step: &StepInput) -> Result<u16> {
        let (n, len) = (h.num_patches as usize, h.vector_len());
        let (data, absent) = (&step.patches, &step.absent);
        if !(absent.is_empty() || absent.len() == n) {
            return Err(invalid(
                "absent",
                format!("{} marcas para {n} patches", absent.len()),
            ));
        }
        let gap = !absent.is_empty() && absent.iter().all(|a| *a);
        if data.len() != n * len && !(data.is_empty() && gap) {
            return Err(invalid(
                "patches",
                format!("{} bytes; {n} vetores de {len} dão {}", data.len(), n * len),
            ));
        }
        // Tudo ausente até prova em contrário. Os bits que sobram ficam zero.
        let start = self.payloads.len();
        let mut map = vec![0u8; levels_len(h.num_patches)];
        (0..n).for_each(|j| levels::set(&mut map, j, Level::Absent));
        self.payloads.resize(start + h.payload_len(0).1 as usize, 0);

        let mut present = 0;
        if !gap {
            self.payloads.reserve(n * len);
            for pos in 0..n {
                let r = self.order.to_raster(pos);
                if absent.get(r) == Some(&true) {
                    continue;
                }
                let v = &data[r * len..(r + 1) * len];
                match check_finite(v, h.dtype, "patch") {
                    Err(_) if self.spec.non_finite == NonFinite::MarkAbsent => {
                        self.non_finite += 1;
                        continue;
                    }
                    Err(e) => {
                        return Err(Error::NonFinite(format!(
                            "passo {}, patch {r}: {e}",
                            self.next_step()
                        )))
                    }
                    Ok(()) => {}
                }
                self.payloads.extend_from_slice(v);
                levels::set(&mut map, pos, Level::Absolute);
                present += 1;
            }
        }
        self.payloads[start..start + map.len()].copy_from_slice(&map);
        Ok(present)
    }

    /// Devolve as marcas do passo: sem resumo (a coluna leva zeros), ou resumo da
    /// fonte.
    fn add_summary(
        &mut self,
        h: &BlockHeader,
        step: &StepInput,
        payload: usize,
        present: u16,
    ) -> Result<u16> {
        let total = h.scene_count as usize * h.vector_len();
        if let Some(s) = &step.summary {
            if s.len() != total {
                return Err(invalid(
                    "summary",
                    format!("{} bytes, e não {total}", s.len()),
                ));
            }
            check_finite(s, h.dtype, "summary")?;
            self.summaries.extend_from_slice(s);
            return Ok(STEP_SOURCE_SUMMARY);
        }
        if present == 0 {
            self.summaries.resize(self.summaries.len() + total, 0);
            return Ok(STEP_NO_SUMMARY);
        }
        if h.scene_count != 1 {
            return Err(invalid(
                "summary",
                format!(
                    "o bloco tem {} resumos por passo, e só a fonte sabe todos",
                    h.scene_count
                ),
            ));
        }
        let vectors = &self.payloads[payload + h.payload_len(0).1 as usize..];
        let m = mean(vectors, h.dtype, h.latent_dim as usize, present);
        push_f32(&mut self.summaries, &m, h.dtype, "summary")?;
        Ok(0)
    }

    /// Fecha o bloco em claro.
    pub fn finish(self) -> Result<EncodedBlock> {
        self.close(None)
    }

    /// Fecha o bloco cifrado com a chave da trajetória, cada parte com a sua
    /// etiqueta, e com um *nonce* sorteado. Repetir um *nonce* com a mesma chave
    /// revela o conteúdo: com 2^28 blocos de 16 passos, que enchem uma trajetória,
    /// a chance de isso acontecer uma vez é perto de 2^-36.
    pub fn finish_sealed(
        self,
        cipher: &dyn BlockCipher,
        entropy: &dyn Entropy,
    ) -> Result<EncodedBlock> {
        let mut nonce = [0u8; 12];
        entropy
            .fill(&mut nonce)
            .map_err(|e| Error::io("acaso para o nonce", &e))?;
        if cipher.overhead() as u64 != TAG_LEN {
            return Err(invalid(
                "cifra",
                format!("etiqueta de {} bytes", cipher.overhead()),
            ));
        }
        self.close(Some((cipher, nonce)))
    }

    fn close(mut self, seal: Option<(&dyn BlockCipher, [u8; 12])>) -> Result<EncodedBlock> {
        let mut h = self.header(self.entries.len() as u16);
        h.encrypted = seal.is_some();
        let layout = h.layout()?;
        let ts = self.entries.iter().map(|e| e.ts_capture_us);
        h.min_ts_capture_us = ts.clone().min().unwrap_or_default();
        h.max_ts_capture_us = ts.max().unwrap_or_default();

        // Onde cada payload fica no corpo. Em claro, o último não leva enchimento.
        let mut de = Vec::with_capacity(self.entries.len());
        let mut livre = layout.payloads;
        for e in &mut self.entries {
            de.push(std::mem::replace(&mut e.payload_offset, livre) as usize);
            livre += h.part_len(e.payload_len as u64);
            h.body_len = match h.encrypted {
                true => livre,
                false => e.payload_offset + e.payload_len as u64,
            };
        }

        let mut bytes = vec![0u8; h.total_len() as usize];
        let (head, body) = bytes.split_at_mut(BLOCK_HEADER_LEN);
        let mut put = |at: u64, part: &[u8]| {
            body[at as usize..][..part.len()].copy_from_slice(part);
        };
        put(layout.summaries, &self.summaries);
        put(layout.actions, &self.actions);
        put(layout.proprio, &self.proprio);
        for (i, (e, de)) in self.entries.iter().zip(de).enumerate() {
            put((i * STEP_ENTRY_LEN) as u64, &e.encode());
            put(
                e.payload_offset,
                &self.payloads[de..de + e.payload_len as usize],
            );
        }
        match seal {
            None => h.meta_crc32c = crc32c::crc32c(&body[..layout.payloads as usize]),
            Some((cipher, nonce)) => {
                h.nonce = nonce;
                let mut parts = Parts::new(cipher, &h);
                let (fixa, mut resto) = body.split_at_mut(layout.payloads as usize);
                parts.seal(0, fixa)?;
                for (i, e) in self.entries.iter().enumerate() {
                    let n = h.part_len(e.payload_len as u64) as usize;
                    let (payload, depois) = resto.split_at_mut(n);
                    parts.seal(i + 1, payload)?;
                    resto = depois;
                }
            }
        }
        head.copy_from_slice(&h.encode());
        Ok(EncodedBlock {
            hash: *blake3::hash(&bytes).as_bytes(),
            gaps: gaps(&self.entries),
            non_finite: self.non_finite,
            header: h,
            bytes,
        })
    }
}

fn gaps(entries: &[StepEntry]) -> Vec<Range<u32>> {
    let mut v: Vec<Range<u32>> = Vec::new();
    for e in entries.iter().filter(|e| e.is_gap()) {
        match v.last_mut() {
            Some(g) if g.end == e.step_index => g.end += 1,
            _ => v.push(e.step_index..e.step_index + 1),
        }
    }
    v
}

/// Escreve uma linha de coluna `f32`; ausente vira zeros. Devolve se havia valor.
fn add_column(out: &mut Vec<u8>, v: Option<&[f32]>, dim: u16, what: &str) -> Result<bool> {
    match v {
        None => {
            out.resize(out.len() + dim as usize * 4, 0);
            Ok(false)
        }
        Some(v) if v.len() == dim as usize && dim > 0 => {
            push_f32(out, v, Dtype::F32, what)?;
            Ok(true)
        }
        Some(v) => Err(invalid(
            what,
            format!("{} números, e o bloco tem {dim}", v.len()),
        )),
    }
}

/// A média de `n` vetores gravados (JEPA-0003-R9), somada em `f64` na ordem do
/// bloco: quem tem o bloco refaz a conta e chega aos mesmos bits.
pub(crate) fn mean(vectors: &[u8], dtype: Dtype, dim: usize, n: u16) -> Vec<f32> {
    let mut sum = vec![0f64; dim];
    let mut v = vec![0f32; dim];
    for b in vectors.chunks_exact(dim * dtype.size()) {
        to_f32(b, dtype, &mut v);
        sum.iter_mut().zip(&v).for_each(|(s, x)| *s += *x as f64);
    }
    sum.iter().map(|s| (*s / n as f64) as f32).collect()
}

/// Identidade do passo reconstruído: os 16 primeiros bytes do BLAKE3 do mapa de
/// presença (1 bit por *patch*, 1 = presente) seguido dos vetores presentes, em
/// ordem do bloco e no tipo da época. Não depende de como o passo foi comprimido.
pub(crate) fn recon_digest(levels: &[u8], patches: u16, vectors: &[u8]) -> [u8; 16] {
    let mut present = vec![0u8; (patches as usize).div_ceil(8)];
    for j in 0..patches as usize {
        if levels::get(levels, j) != Level::Absent {
            present[j / 8] |= 1 << (j % 8);
        }
    }
    let mut h = blake3::Hasher::new();
    h.update(&present).update(vectors);
    arr(h.finalize().as_bytes(), 0)
}
