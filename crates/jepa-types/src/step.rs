//! Um passo, como o cliente o manda e como o banco o devolve.

/// Um passo para gravar. Os *patches* vêm **linha por linha** da grade, como no
/// tensor do cliente; a ordem de Morton é assunto do formato em disco.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepInput {
    /// Relógio da fonte. Pode repetir ou recuar.
    pub ts_capture_us: i64,
    /// `num_patches × latent_dim` números no `dtype` da época, little-endian.
    /// Vazio só se todos os *patches* estiverem ausentes.
    pub patches: Vec<u8>,
    /// Um por *patch*, linha por linha; vazio quer dizer "nenhum ausente". O
    /// *patch* que a máscara de treino esconde **não** é ausente: é o alvo.
    pub absent: Vec<bool>,
    /// `scene_count × latent_dim` números no `dtype`. `None`: o banco calcula a
    /// média dos *patches* presentes.
    pub summary: Option<Vec<u8>>,
    /// A ação que **chegou** a este passo. `None` no passo 0 e depois de buraco.
    pub action_in: Option<Vec<f32>>,
    /// O estado do corpo do robô.
    pub proprio: Option<Vec<f32>>,
}

/// O que fazer com NaN e infinito.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NonFinite {
    #[default]
    Reject,
    /// Grava como ausente o *patch* que os tiver. Só se a fonte pedir.
    MarkAbsent,
}

/// Um passo lido. O que não foi pedido vem vazio.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepData {
    pub step_index: u32,
    pub ts_capture_us: i64,
    /// Linha por linha, no `dtype` da época; *patch* ausente vem em zeros.
    pub patches: Vec<u8>,
    /// Um por *patch*, linha por linha. Sempre preenchido.
    pub absent: Vec<bool>,
    pub summary: Vec<u8>,
    pub action_in: Option<Vec<f32>>,
    pub proprio: Option<Vec<f32>>,
    /// Maior erro relativo por *patch*, medido ao gravar. Zero: sem perda em
    /// relação ao `dtype` da época.
    pub err_rel_max: f32,
}

impl StepData {
    /// Buraco de captura: nenhum *patch* presente.
    pub fn is_gap(&self) -> bool {
        !self.absent.is_empty() && self.absent.iter().all(|a| *a)
    }
}
