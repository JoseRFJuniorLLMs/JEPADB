//! Das medidas à decisão.
//!
//! Duas perguntas que não se misturam:
//!
//! - **Esta fonte está estranha?** Uma janela da fonte, contra a linha de base
//!   dela. O pior que sai daqui, sozinho, é `suspect`.
//! - **O *encoder* colapsou?** Uma janela com várias fontes, contra a linha de
//!   base da época. Só esta põe em quarentena por falta de variedade, e só na
//!   segunda vez seguida. Uma câmera parada não consegue fazê-la mentir.

use jepa_catalog::{Health, Metrics, Reason, Reasons};

/// A versão destas regras. Vai em toda decisão: mudou a regra, muda o número.
pub const WATCHDOG_VERSION: u32 = 2;

/// Os parâmetros `watchdog.*`. **Os valores iniciais são hipóteses**, a ajustar
/// com dado real; ver a SPEC-006.
#[derive(Debug, Clone, PartialEq)]
pub struct WatchdogConfig {
    /// Vetores de uma janela cheia, na amostra do posto.
    pub window_vectors: usize,
    /// Mínimo para medir o posto, em múltiplos da dimensão.
    pub min_samples_per_dim: usize,
    /// *Patches* de cada passo que entram na amostra.
    pub patches_per_step: usize,
    /// Uma janela fecha no máximo com este múltiplo dos passos que a encheriam se
    /// nenhum repetisse.
    pub max_stretch: u64,
    /// Mudança relativa até a qual um passo repete o anterior.
    pub repeat_tolerance: f64,
    /// Fração de passos repetidos acima da qual a cena está parada.
    pub still: f64,
    /// Fração de vetores não finitos que vai para a quarentena.
    pub non_finite_quarantine: f64,
    /// Posto em relação à linha de base: abaixo, suspeito.
    pub rank_suspect: f64,
    /// Posto em relação à linha de base: abaixo, em duas janelas globais, quarentena.
    pub rank_quarantine: f64,
    /// Percentil 5 do desvio em relação à linha de base da fonte: abaixo, suspeito.
    pub spread_suspect: f64,
    /// Desvios da norma média: acima, suspeito.
    pub norm_suspect: f64,
    /// Desvios da norma média: acima, em duas janelas seguidas, quarentena.
    pub norm_quarantine: f64,
    /// O desvio da norma nunca conta como menor que esta fração da norma. Em época
    /// normalizada ele é quase zero, e qualquer arredondamento viraria alarme.
    pub norm_floor: f64,
    /// Variação em relação à linha de base abaixo da qual a saída é constante.
    pub constant: f64,
    /// Janelas saudáveis que formam a linha de base de uma fonte.
    pub baseline_windows: u32,
    /// Posto mínimo no conjunto de referência, como fração da dimensão.
    pub reference_rank: f64,
    /// Sem passo novo por este tempo, a fonte é avaliada com o que houver.
    pub idle_ms: u64,
    /// Com menos vetores que isto, mesmo um colapso grave parece meio colapso: o que
    /// seria `suspect` vai para a quarentena, e o que passa fica `suspect`.
    pub short_vectors: usize,
}

impl Default for WatchdogConfig {
    fn default() -> Self {
        Self {
            window_vectors: 8192,
            min_samples_per_dim: 4,
            patches_per_step: 4,
            max_stretch: 4,
            repeat_tolerance: 0.10,
            still: 0.95,
            non_finite_quarantine: 0.001,
            rank_suspect: 0.70,
            rank_quarantine: 0.40,
            spread_suspect: 0.50,
            norm_suspect: 4.0,
            norm_quarantine: 8.0,
            norm_floor: 0.02,
            constant: 0.05,
            baseline_windows: 4,
            reference_rank: 0.05,
            idle_ms: 5_000,
            short_vectors: 32,
        }
    }
}

impl WatchdogConfig {
    pub fn min_samples(&self, dim: usize) -> usize {
        self.min_samples_per_dim * dim
    }

    /// Vetores da janela: nunca menos que o mínimo para medir.
    pub fn window_for(&self, dim: usize) -> usize {
        self.window_vectors.max(self.min_samples(dim))
    }
}

/// O que as medidas de uma janela dizem.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Verdict {
    pub to: Health,
    pub reasons: Reasons,
    /// A pior razão entre a medida e a linha de base, de 0 a 1.
    pub score: f64,
    /// Um sinal que pede quarentena, mas só se a janela seguinte repetir.
    pub strike: bool,
}

impl Verdict {
    fn new() -> Self {
        Self {
            to: Health::Healthy,
            reasons: Reasons::default(),
            score: 1.0,
            strike: false,
        }
    }

    fn suspect(&mut self, r: Reason) {
        self.reasons.add(r);
        self.to = self.to.max(Health::Suspect);
    }

    fn rate(&mut self, x: f64) {
        self.score = self.score.min(x.clamp(0.0, 1.0));
    }

    /// Junta a este o que outro viu de ruim.
    pub(super) fn blame(&mut self, other: &Self) {
        if self.reasons.has(Reason::Passed) {
            self.reasons = Reasons::default();
        }
        other.reasons.iter().for_each(|r| self.reasons.add(r));
        self.to = self.to.max(other.to);
        self.score = self.score.min(other.score);
    }

    fn done(mut self) -> Self {
        if self.reasons.is_empty() {
            self.reasons.add(Reason::Passed);
        }
        self
    }
}

/// `medida / base`, ou `None` se a base não diz nada.
fn ratio(measured: f64, base: f64) -> Option<f64> {
    (base > 1e-12).then(|| measured / base)
}

/// Julga a janela de uma fonte. `own` é a linha de base dela; `epoch`, a da época.
pub fn judge_source(
    c: &WatchdogConfig,
    m: &Metrics,
    own: Option<&Metrics>,
    epoch: &Metrics,
) -> Verdict {
    let mut v = Verdict::new();
    if m.non_finite > 0 {
        let share = m.non_finite as f64 / (m.vectors + m.non_finite) as f64;
        v.suspect(Reason::NonFinite);
        v.rate(1.0 - share);
        if share > c.non_finite_quarantine {
            v.to = Health::Quarantined;
        }
    }

    let sigma = |b: &Metrics| b.norm_std.max(c.norm_floor * b.norm_mean);
    let base = own.unwrap_or(epoch);
    if sigma(base) > 0.0 {
        let away = (m.norm_mean - base.norm_mean).abs() / sigma(base);
        if away > c.norm_suspect {
            v.suspect(Reason::NormShift);
            v.rate(c.norm_suspect / away);
        }
        v.strike = away > c.norm_quarantine;
    }

    // Os *patches* de um mesmo passo quase iguais entre si: nem parada uma cena
    // faz isso, a menos que seja uma parede.
    let constant = ratio(m.step_dispersion, epoch.step_dispersion).is_some_and(|r| r < c.constant);
    if constant {
        v.suspect(Reason::ConstantOutput);
        v.rate(ratio(m.step_dispersion, epoch.step_dispersion).unwrap_or(0.0));
    }
    let still = m.repeated > c.still;
    if still {
        v.suspect(Reason::StillScene);
        return v.done();
    }

    match m.effective_rank {
        // Nem parada nem variada o bastante para medir.
        None => v.suspect(Reason::FewDistinct),
        Some(rank) => {
            // Sem linha de base da fonte, compara-se com a da época, com o limite
            // mais frouxo: uma câmera vê menos do que o conjunto de referência.
            let (base, limit) = match own.and_then(|b| b.effective_rank) {
                Some(b) => (b, c.rank_suspect),
                None => (epoch.effective_rank.unwrap_or(0.0), c.rank_quarantine),
            };
            if let Some(r) = ratio(rank, base) {
                v.rate(r);
                if r < limit {
                    v.suspect(Reason::LowRank);
                }
            }
        }
    }
    if let Some(r) = own.and_then(|b| ratio(m.std_p5, b.std_p5)) {
        v.rate(r);
        if r < c.spread_suspect {
            v.suspect(Reason::LowSpread);
        }
    }
    v.done()
}

/// Julga a janela global, que junta `sources` fontes. `low` é a fração delas que,
/// sozinhas, também vieram com pouca variedade.
///
/// Nunca diz `healthy` de uma fonte: o que ela não acusa fica como estava.
pub fn judge_global(
    c: &WatchdogConfig,
    m: &Metrics,
    epoch: &Metrics,
    sources: usize,
    low: f64,
) -> Option<Verdict> {
    // Uma fonte só não diz nada do *encoder*: saída constante e cena parada são a
    // mesma coisa, e uma câmera vê menos que o conjunto de referência.
    if sources < 2 {
        return None;
    }
    let mut v = Verdict::new();
    if let Some(r) = ratio(m.dispersion, epoch.dispersion).filter(|r| *r < c.constant) {
        v.suspect(Reason::ConstantOutput);
        v.rate(r);
        v.strike = true;
    }
    let rank = m.effective_rank.zip(epoch.effective_rank);
    if let Some(r) = rank.and_then(|(a, b)| ratio(a, b)) {
        // O colapso atinge quase todas as fontes de uma vez. Se cada uma está como
        // sempre esteve, o posto baixo é do que elas mostram.
        if r < c.rank_suspect && low > 0.5 {
            v.suspect(Reason::LowRank);
            v.rate(r);
            v.strike |= r < c.rank_quarantine;
        }
    }
    (v.to != Health::Healthy).then(|| v.done())
}

/// Julga o conjunto de referência de uma época nova. Aqui não há com que comparar:
/// só se barra o que é ruim em qualquer época.
pub fn judge_reference(c: &WatchdogConfig, dim: usize, m: &Metrics) -> Verdict {
    let mut v = Verdict::new();
    if m.non_finite > 0 {
        v.suspect(Reason::NonFinite);
    }
    if m.dispersion < 1e-4 {
        v.suspect(Reason::ConstantOutput);
    }
    match m.effective_rank {
        None => v.suspect(Reason::FewDistinct),
        Some(rank) => {
            let share = rank / dim as f64;
            v.rate(share / c.reference_rank);
            if share < c.reference_rank {
                v.suspect(Reason::LowRank);
            }
        }
    }
    v.done()
}
