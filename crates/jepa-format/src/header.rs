//! O cabeçalho do bloco (128 bytes, sempre em claro), a tabela de passos e a
//! conta de onde fica cada parte do corpo. SPEC-003, "Bloco latente (formato 2)".

use crate::bytes::*;
use crate::levels::{levels_len, ref_mode_len};
use crate::order::PatchOrder;
use crate::{corrupt, invalid, unknown};
use jepa_types::limits::{MAX_BLOCK_BYTES, MAX_LATENT_DIM, MAX_STEPS_PER_BLOCK};
use jepa_types::{BlockId, BundleId, Dtype, EpochId, Error, Result, Role, TrajectoryId};

pub const BLOCK_MAGIC: [u8; 4] = *b"JPB1";
/// A 1 cifrava o corpo com uma etiqueta só. Nunca saiu em versão do banco, e não se lê.
pub const BLOCK_VERSION: u16 = 2;
pub const BLOCK_HEADER_LEN: usize = 128;
pub const STEP_ENTRY_LEN: usize = 64;
/// Bytes da etiqueta do Poly1305, no fim de cada parte cifrada.
pub const TAG_LEN: u64 = 16;

/// O que a soma do cabeçalho cobre, e a cifra autentica com cada parte: tudo
/// antes da própria soma.
pub const HEADER_SUM_AT: usize = 124;

const FLAG_ENCRYPTED: u8 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockHeader {
    pub trajectory: TrajectoryId,
    pub first_step: u32,
    pub step_count: u16,
    pub num_patches: u16,
    pub latent_dim: u32,
    pub epoch: EpochId,
    pub bundle: BundleId,
    pub role: Role,
    pub dtype: Dtype,
    pub encrypted: bool,
    pub action_dim: u16,
    pub proprio_dim: u16,
    pub block: BlockId,
    /// Como está no arquivo, com as etiquetas da cifra.
    pub body_len: u64,
    pub min_ts_capture_us: i64,
    pub max_ts_capture_us: i64,
    /// Sorteado por bloco. Cada parte usa o seu, derivado deste: ver `cipher.rs`.
    pub nonce: [u8; 12],
    /// Vetores de resumo por passo. O primeiro é o da cena.
    pub scene_count: u16,
    /// Linhas da grade. As colunas são `num_patches / grid_rows`: com isto o
    /// bloco se lê em ordem de linha sem consultar a época.
    pub grid_rows: u16,
    /// Da parte fixa do corpo (tudo antes do primeiro payload), em bloco em
    /// claro. Zero em bloco cifrado: a etiqueta da parte já a cobre, e a soma
    /// revelaria algo do conteúdo.
    pub meta_crc32c: u32,
}

impl BlockHeader {
    pub fn encode(&self) -> [u8; BLOCK_HEADER_LEN] {
        let mut b = [0u8; BLOCK_HEADER_LEN];
        b[..4].copy_from_slice(&BLOCK_MAGIC);
        put_u16(&mut b, 4, BLOCK_VERSION);
        put_u16(&mut b, 6, BLOCK_HEADER_LEN as u16);
        put_u64(&mut b, 8, self.trajectory.0);
        put_u32(&mut b, 16, self.first_step);
        put_u16(&mut b, 20, self.step_count);
        put_u16(&mut b, 22, self.num_patches);
        put_u32(&mut b, 24, self.latent_dim);
        put_u32(&mut b, 28, self.epoch.0);
        put_u32(&mut b, 32, self.bundle.0);
        // 36: codec_bundle_id, zero em ABS. 41: codec_id, 0 = ABS.
        b[40] = self.role.code();
        b[42] = self.dtype.code();
        b[43] = if self.encrypted { FLAG_ENCRYPTED } else { 0 };
        put_u16(&mut b, 44, self.action_dim);
        put_u16(&mut b, 46, self.proprio_dim);
        b[48..64].copy_from_slice(&self.block.0);
        put_u64(&mut b, 64, self.body_len);
        put_i64(&mut b, 72, self.min_ts_capture_us);
        put_i64(&mut b, 80, self.max_ts_capture_us);
        b[88..100].copy_from_slice(&self.nonce);
        put_u16(&mut b, 100, self.scene_count);
        put_u16(&mut b, 102, self.grid_rows);
        put_u32(&mut b, 104, self.meta_crc32c);
        let crc = crc32c::crc32c(&b[..HEADER_SUM_AT]);
        put_u32(&mut b, HEADER_SUM_AT, crc);
        b
    }

    /// Confere soma, versão, campos reservados, faixas e a coerência entre os
    /// tamanhos. Quem recebe um `BlockHeader` daqui pode alocar `total_len()`,
    /// desde que antes o compare com o que o arquivo tem.
    pub fn decode(b: &[u8]) -> Result<Self> {
        const W: &str = "cabeçalho do bloco";
        let Some(b) = b.get(..BLOCK_HEADER_LEN) else {
            return Err(corrupt(W, format!("{} bytes, menos que 128", b.len())));
        };
        if b[..4] != BLOCK_MAGIC {
            return Err(corrupt(W, "não começa com JPB1"));
        }
        // A soma vem antes da versão: um bit trocado na versão é corrupção, e
        // não um formato novo.
        if crc32c::crc32c(&b[..HEADER_SUM_AT]) != u32_at(b, HEADER_SUM_AT) {
            return Err(corrupt(W, "crc32c não confere"));
        }
        let (versao, tamanho) = (u16_at(b, 4), u16_at(b, 6));
        if versao != BLOCK_VERSION || tamanho as usize != BLOCK_HEADER_LEN {
            return Err(unknown(
                W,
                format!("versão {versao}, cabeçalho de {tamanho} bytes"),
            ));
        }
        if matches!(b[41], 1 | 2) {
            return Err(Error::Unsupported(format!(
                "{W}: codec {} (com previsão); só há ABS por enquanto",
                b[41]
            )));
        }
        if b[41] != 0 || u32_at(b, 36) != 0 {
            return Err(unknown(W, format!("codec {}", b[41])));
        }
        if b[43] & !FLAG_ENCRYPTED != 0 || !all_zero(&b[108..HEADER_SUM_AT]) {
            return Err(unknown(W, "campo reservado em uso"));
        }
        let h = Self {
            trajectory: TrajectoryId(u64_at(b, 8)),
            first_step: u32_at(b, 16),
            step_count: u16_at(b, 20),
            num_patches: u16_at(b, 22),
            latent_dim: u32_at(b, 24),
            epoch: EpochId(u32_at(b, 28)),
            bundle: BundleId(u32_at(b, 32)),
            role: Role::from_code(b[40])?,
            dtype: Dtype::from_code(b[42])?,
            encrypted: b[43] & FLAG_ENCRYPTED != 0,
            action_dim: u16_at(b, 44),
            proprio_dim: u16_at(b, 46),
            block: BlockId(arr(b, 48)),
            body_len: u64_at(b, 64),
            min_ts_capture_us: i64_at(b, 72),
            max_ts_capture_us: i64_at(b, 80),
            nonce: arr(b, 88),
            scene_count: u16_at(b, 100),
            grid_rows: u16_at(b, 102),
            meta_crc32c: u32_at(b, 104),
        };
        let layout = h.layout().map_err(|e| corrupt(W, e))?;
        if h.body_len < layout.payloads || h.body_len > MAX_BLOCK_BYTES - BLOCK_HEADER_LEN as u64 {
            return Err(corrupt(W, format!("body_len {} impossível", h.body_len)));
        }
        if h.min_ts_capture_us > h.max_ts_capture_us {
            return Err(corrupt(W, "tempo mínimo maior que o máximo"));
        }
        if !h.encrypted && h.nonce != [0; 12] || h.encrypted && h.meta_crc32c != 0 {
            return Err(corrupt(W, "nonce ou soma não combinam com a cifra"));
        }
        Ok(h)
    }

    /// Cabeçalho mais corpo, como gravados.
    pub fn total_len(&self) -> u64 {
        BLOCK_HEADER_LEN as u64 + self.body_len
    }

    /// Cabeçalho mais parte fixa: o que se lê para saber onde está cada passo.
    pub fn head_len(&self) -> Result<u64> {
        Ok(BLOCK_HEADER_LEN as u64 + self.layout()?.payloads)
    }

    /// A ordem dos *patches* deste bloco.
    pub fn patch_order(&self) -> Result<PatchOrder> {
        let cols = self.num_patches / self.grid_rows.max(1);
        PatchOrder::morton(self.grid_rows, cols).ok_or_else(|| invalid("grade do bloco", "vazia"))
    }

    /// Do começo de uma parte de `len` bytes até o da seguinte. Cifrada, a parte
    /// inclui o enchimento e acaba na etiqueta: todo byte do corpo é autenticado.
    pub(crate) fn part_len(&self, len: u64) -> u64 {
        align_up(len + if self.encrypted { TAG_LEN } else { 0 }, PART_ALIGN)
    }

    /// Um passo depois do último. Cabe em `u64` mesmo no fim da faixa.
    pub fn end_step(&self) -> u64 {
        self.first_step as u64 + self.step_count as u64
    }

    pub fn vector_len(&self) -> usize {
        self.latent_dim as usize * self.dtype.size()
    }

    /// Onde fica cada parte da parte fixa, a partir do começo do corpo. Confere
    /// as faixas dos campos que entram na conta.
    pub fn layout(&self) -> Result<Layout> {
        const W: &str = "forma do bloco";
        if self.step_count == 0 || self.step_count as usize > MAX_STEPS_PER_BLOCK {
            return Err(invalid(
                W,
                format!("{} passos; são de 1 a 256", self.step_count),
            ));
        }
        if self.num_patches == 0
            || self.grid_rows == 0
            || !self.num_patches.is_multiple_of(self.grid_rows)
        {
            return Err(invalid(
                W,
                format!("{} patches em {} linhas", self.num_patches, self.grid_rows),
            ));
        }
        if self.latent_dim == 0 || self.latent_dim > MAX_LATENT_DIM {
            return Err(invalid(
                W,
                format!("dimensão {}; é de 1 a 65.536", self.latent_dim),
            ));
        }
        if self.end_step() > u32::MAX as u64 {
            return Err(invalid(W, "step_index passa de 32 bits"));
        }
        // Ao devolver um passo, o que falta vira zero: um bloco pequeno que dissesse
        // ter uma grade enorme faria alocar o que ele não tem.
        let passo = self.num_patches as u64 * self.vector_len() as u64;
        if passo > MAX_BLOCK_BYTES {
            return Err(Error::too_large("passo", passo, MAX_BLOCK_BYTES));
        }
        if self.scene_count == 0 {
            return Err(invalid(
                W,
                "nenhum vetor de resumo; o da cena é obrigatório",
            ));
        }
        // Nenhum produto abaixo passa de 2^8 * 2^16 * 2^16 * 4 = 2^42.
        let s = self.step_count as u64;
        let summary_step = self.scene_count as u64 * self.vector_len() as u64;
        let action_step = self.action_dim as u64 * 4;
        let proprio_step = self.proprio_dim as u64 * 4;
        let summaries = align_up(s * STEP_ENTRY_LEN as u64, PART_ALIGN);
        let actions = align_up(summaries + s * summary_step, PART_ALIGN);
        let proprio = align_up(actions + s * action_step, PART_ALIGN);
        let payloads = self.part_len(proprio + s * proprio_step);
        if payloads > MAX_BLOCK_BYTES {
            return Err(Error::too_large(W, payloads, MAX_BLOCK_BYTES));
        }
        Ok(Layout {
            summaries,
            summary_step,
            actions,
            action_step,
            proprio,
            proprio_step,
            payloads,
        })
    }

    /// Tamanho do payload de um passo com `absolute` vetores inteiros, e onde
    /// eles começam dentro dele.
    pub fn payload_len(&self, absolute: u16) -> (u64, u64) {
        let bits = (levels_len(self.num_patches) + ref_mode_len(self.num_patches)) as u64;
        let vetores = align_up(bits, PART_ALIGN);
        (
            vetores + absolute as u64 * self.vector_len() as u64,
            vetores,
        )
    }
}

/// Deslocamentos a partir do começo do corpo. `*_step` é o tamanho por passo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub summaries: u64,
    pub summary_step: u64,
    pub actions: u64,
    pub action_step: u64,
    pub proprio: u64,
    pub proprio_step: u64,
    /// Onde a parte fixa acaba e o primeiro payload começa.
    pub payloads: u64,
}

pub(crate) const STEP_KEYFRAME: u16 = 1;
pub(crate) const STEP_HAS_ACTION: u16 = 1 << 1;
pub(crate) const STEP_GAP_BEFORE: u16 = 1 << 2;
pub(crate) const STEP_HAS_PROPRIO: u16 = 1 << 3;
pub(crate) const STEP_NO_SUMMARY: u16 = 1 << 4;
pub(crate) const STEP_SOURCE_SUMMARY: u16 = 1 << 5;
const STEP_FLAGS: u16 = (1 << 6) - 1;

/// Uma linha da tabela de passos.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepEntry {
    pub step_index: u32,
    pub keyframe_step: u32,
    pub ts_capture_us: i64,
    /// Do começo do corpo.
    pub payload_offset: u64,
    pub payload_len: u32,
    pub flags: u16,
    pub n_absolute: u16,
    pub n_residual: u16,
    pub n_elided: u16,
    pub n_absent: u16,
    /// Zero em `ABS`: o vetor é exato no tipo da época.
    pub err_rel_max: f32,
    pub recon_digest: [u8; 16],
    pub payload_crc32c: u32,
}

impl StepEntry {
    pub(crate) fn encode(&self) -> [u8; STEP_ENTRY_LEN] {
        let mut b = [0u8; STEP_ENTRY_LEN];
        put_u32(&mut b, 0, self.step_index);
        put_u32(&mut b, 4, self.keyframe_step);
        put_i64(&mut b, 8, self.ts_capture_us);
        put_u64(&mut b, 16, self.payload_offset);
        put_u32(&mut b, 24, self.payload_len);
        put_u16(&mut b, 28, self.flags);
        put_u16(&mut b, 30, self.n_absolute);
        put_u16(&mut b, 32, self.n_residual);
        put_u16(&mut b, 34, self.n_elided);
        put_u16(&mut b, 36, self.n_absent);
        put_f32(&mut b, 40, self.err_rel_max);
        b[44..60].copy_from_slice(&self.recon_digest);
        put_u32(&mut b, 60, self.payload_crc32c);
        b
    }

    fn decode(b: &[u8]) -> Self {
        Self {
            step_index: u32_at(b, 0),
            keyframe_step: u32_at(b, 4),
            ts_capture_us: i64_at(b, 8),
            payload_offset: u64_at(b, 16),
            payload_len: u32_at(b, 24),
            flags: u16_at(b, 28),
            n_absolute: u16_at(b, 30),
            n_residual: u16_at(b, 32),
            n_elided: u16_at(b, 34),
            n_absent: u16_at(b, 36),
            err_rel_max: f32_at(b, 40),
            recon_digest: arr(b, 44),
            payload_crc32c: u32_at(b, 60),
        }
    }

    pub fn has_action(&self) -> bool {
        self.flags & STEP_HAS_ACTION != 0
    }

    pub fn has_proprio(&self) -> bool {
        self.flags & STEP_HAS_PROPRIO != 0
    }

    /// Houve buraco de captura logo antes deste passo.
    pub fn gap_before(&self) -> bool {
        self.flags & STEP_GAP_BEFORE != 0
    }

    /// Falso no passo sem *patch* para tirar a média: a coluna tem zeros.
    pub fn has_summary(&self) -> bool {
        self.flags & STEP_NO_SUMMARY == 0
    }

    /// O resumo veio da fonte, e não é a média dos *patches* (JEPA-0003-R9).
    pub fn summary_from_source(&self) -> bool {
        self.flags & STEP_SOURCE_SUMMARY != 0
    }

    /// Buraco de captura: nenhum *patch* presente.
    pub fn is_gap(&self) -> bool {
        self.n_absolute == 0
    }
}

/// Lê a tabela de passos e confere cada linha contra o cabeçalho e contra a
/// anterior: índices contínuos (I3), contagens (I1), keyframes (I2, JEPA-0003-R4)
/// e payloads um depois do outro, sem sobra nem sobreposição. Não aloca nada que
/// dependa de um tamanho lido: são no máximo 256 linhas.
pub(crate) fn read_steps(h: &BlockHeader, layout: &Layout, meta: &[u8]) -> Result<Vec<StepEntry>> {
    const W: &str = "tabela de passos";
    let erro = |i: usize, d: &str| corrupt(W, format!("linha {i}: {d}"));
    let mut passos = Vec::with_capacity(h.step_count as usize);
    let (mut livre, mut fim) = (layout.payloads, layout.payloads);
    let (mut min, mut max) = (i64::MAX, i64::MIN);
    for (i, b) in meta
        .chunks_exact(STEP_ENTRY_LEN)
        .take(h.step_count as usize)
        .enumerate()
    {
        let e = StepEntry::decode(b);
        if u16_at(b, 38) != 0 || e.flags & !STEP_FLAGS != 0 {
            return Err(unknown(W, format!("linha {i}: campo reservado em uso")));
        }
        if e.step_index as u64 != h.first_step as u64 + i as u64 {
            return Err(erro(i, "step_index fora de sequência"));
        }
        if e.flags & STEP_KEYFRAME == 0 || e.keyframe_step != e.step_index {
            return Err(erro(i, "passo de bloco ABS que não é keyframe"));
        }
        if e.n_residual != 0
            || e.n_elided != 0
            || e.n_absolute as u32 + e.n_absent as u32 != h.num_patches as u32
        {
            return Err(erro(i, "contagem de níveis não fecha"));
        }
        if !(e.err_rel_max.is_finite() && e.err_rel_max >= 0.0) {
            return Err(erro(i, "err_rel_max inválido"));
        }
        if e.has_action() && h.action_dim == 0 || e.has_proprio() && h.proprio_dim == 0 {
            return Err(erro(i, "marca ação ou estado do corpo que o bloco não tem"));
        }
        if passos
            .last()
            .is_some_and(|a: &StepEntry| a.is_gap() != e.gap_before())
        {
            return Err(erro(i, "marca de buraco não combina com o passo anterior"));
        }
        if !e.has_summary() && e.summary_from_source() {
            return Err(erro(i, "resumo da fonte e sem resumo ao mesmo tempo"));
        }
        let (len, _) = h.payload_len(e.n_absolute);
        if e.payload_offset != livre || e.payload_len as u64 != len {
            return Err(erro(i, "endereço do payload não fecha"));
        }
        livre += h.part_len(len);
        // Em claro o corpo acaba no último byte do último payload.
        fim = if h.encrypted {
            livre
        } else {
            e.payload_offset + len
        };
        if fim > h.body_len {
            return Err(erro(i, "payload passa do fim do corpo"));
        }
        min = min.min(e.ts_capture_us);
        max = max.max(e.ts_capture_us);
        passos.push(e);
    }
    if passos.len() != h.step_count as usize {
        return Err(corrupt(W, "tabela mais curta que o número de passos"));
    }
    if fim != h.body_len {
        return Err(corrupt(W, "sobram bytes depois do último passo"));
    }
    if (min, max) != (h.min_ts_capture_us, h.max_ts_capture_us) {
        return Err(corrupt(W, "tempos não batem com o cabeçalho"));
    }
    Ok(passos)
}
