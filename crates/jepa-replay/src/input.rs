//! O que o sorteio recebe do catálogo. Nada aqui lê arquivo nem fala com rede.

use jepa_types::{BundleId, EpochId, Lsn, Role, TrajectoryId};
use std::fmt;

/// Fonte que gerou a trajetória: câmera, robô, simulador.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SourceId(pub u64);

/// Espaço latente: só se misturam vetores do mesmo.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpaceKey {
    pub epoch: EpochId,
    pub role: Role,
}

impl fmt::Display for SpaceKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "época {} ({})", self.epoch, self.role)
    }
}

/// Trecho contínuo de uma trajetória, com a saúde que o catálogo lhe dá.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentInput {
    pub space: SpaceKey,
    pub trajectory: TrajectoryId,
    pub source: SourceId,
    pub first_step: u32,
    pub step_count: u32,
    /// Primeiro commit destes passos. A compactação **não** pode trocá-lo:
    /// senão dado velho volta a parecer recente.
    pub born_lsn: Lsn,
    /// `true` só para `healthy`. Quarentena e `unknown` entram como `false`.
    pub eligible: bool,
    /// Trajetória imaginada por modelo, e não observada.
    pub imagined: bool,
    /// Existe referência à mídia de origem.
    pub has_media: bool,
    /// Passos sem nenhum *patch* presente (buraco de captura), em ordem crescente.
    pub missing_steps: Vec<u32>,
}

/// Sinais só são comparáveis dentro da mesma chave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SignalKey {
    pub bundle: BundleId,
    pub horizon: u16,
    /// Identidade da política de máscara usada na previsão.
    pub mask_policy: u32,
}

/// Anotações de passos seguidos de uma trajetória.
///
/// Passo sem valor conhecido fica fora do bloco. Se dois blocos cobrem o mesmo passo, vale o último da lista: passe-os
/// em ordem de revisão.
#[derive(Clone, Copy, Debug)]
pub struct SignalBlock<'a> {
    pub trajectory: TrajectoryId,
    pub first_step: u32,
    /// Erro relativo de previsão (SPEC-003).
    pub surprise: &'a [f32],
    /// Incerteza epistêmica, estimada pelo treinador.
    pub uncertainty: Option<&'a [f32]>,
    /// Quanto o erro caiu entre duas avaliações. Pode ser negativo.
    pub gain: Option<&'a [f32]>,
}

/// Passos fixos que o dono do acervo quer sempre presentes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnchorRange {
    pub trajectory: TrajectoryId,
    pub first_step: u32,
    pub step_count: u32,
}
