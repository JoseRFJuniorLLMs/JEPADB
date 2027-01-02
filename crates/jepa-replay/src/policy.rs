//! Política de replay: tudo o que muda o sorteio, em um só lugar e com identidade.

use jepa_catalog::Health;
use jepa_types::{Error, Result};

/// Denominador das fatias da mistura.
pub const SHARE_TOTAL: u32 = 1_000_000;

/// Fatias da mistura, em partes por milhão. Somam [`SHARE_TOTAL`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mix {
    /// Proporcional à prioridade.
    pub priority: u32,
    /// Igual entre as janelas mais novas.
    pub recent: u32,
    /// Igual entre as âncoras. Sem conjunto de âncoras, vira `uniform`.
    pub anchors: u32,
    /// Igual entre todas as janelas. É o que limita o peso.
    pub uniform: u32,
    /// Trajetória por igual, depois janela por igual dentro dela.
    pub trajectory: u32,
}

impl Mix {
    pub(crate) fn shares(&self) -> [u32; 5] {
        [
            self.priority,
            self.recent,
            self.anchors,
            self.uniform,
            self.trajectory,
        ]
    }
}

/// De onde vem a prioridade de um passo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PriorityRule {
    /// Surpresa vezes incerteza. Ruído puro tem surpresa alta e incerteza baixa.
    SurpriseTimesUncertainty = 0,
    /// Surpresa vezes ganho de aprendizado. Ganho negativo conta como zero.
    SurpriseTimesGain = 1,
    /// Só surpresa. É o caso ingênuo: persegue ruído.
    Surprise = 2,
}

/// Distribuição que o peso de correção tenta recuperar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Target {
    /// Toda janela vale o mesmo.
    Window = 0,
    /// Toda trajetória vale o mesmo.
    Trajectory = 1,
}

/// O que o lote autoriza entregar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Delivery {
    /// Latentes gravados. Só com *encoder* congelado.
    Latents = 0,
    /// Só referência à mídia, para pré-treino do *encoder*.
    MediaOnly = 1,
}

/// Parâmetros `replay.*` da SPEC-007.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplayPolicy {
    /// Passos por janela.
    pub window_len: u32,
    /// Passos iniciais que são só contexto. A prioridade vem dos outros.
    pub context_len: u32,
    pub mix: Mix,
    pub rule: PriorityRule,
    /// Expoente da prioridade: 0 iguala tudo, 1 é proporcional.
    pub omega: f64,
    /// Prioridade mínima, como fração do teto. Maior que zero.
    pub floor: f64,
    /// Sinal acima deste quantil vale o mesmo que ele.
    pub clip_quantile: f64,
    /// Quantas vezes a fatia uniforme uma fonte pode receber na parte de prioridade.
    pub source_boost: f64,
    /// Quantas janelas contam como recentes.
    pub recent_windows: u64,
    pub target: Target,
    /// Expoente do peso: 1 corrige todo o viés, 0 não corrige.
    pub beta: f64,
    /// Corte do peso. Cortar traz viés, e o lote diz quantos foram cortados.
    pub max_weight: Option<f64>,
    pub include_imagined: bool,
    /// Também o que o vigia ainda não julgou: treinar ao vivo, sem esperar por ele. Se
    /// depois ele reprovar, o trecho sai da tabela, e os lotes que o usaram estão no log.
    pub include_unjudged: bool,
    pub delivery: Delivery,
}

impl ReplayPolicy {
    /// **Experimental**: 50 % prioridade, 30 % recentes, 20 % âncoras. No experimento
    /// de valor não treinou melhor que [`Self::uniform`].
    pub fn jepadb(window_len: u32, context_len: u32) -> Self {
        Self {
            window_len,
            context_len,
            mix: Mix {
                priority: 500_000,
                recent: 300_000,
                anchors: 200_000,
                ..Mix::default()
            },
            rule: PriorityRule::SurpriseTimesUncertainty,
            omega: 0.6,
            floor: 0.01,
            clip_quantile: 0.99,
            source_boost: 4.0,
            recent_windows: 100_000,
            target: Target::Window,
            beta: 1.0,
            max_weight: None,
            include_imagined: false,
            include_unjudged: false,
            delivery: Delivery::Latents,
        }
    }

    /// **O padrão.** Toda janela com a mesma chance.
    pub fn uniform(window_len: u32, context_len: u32) -> Self {
        Self {
            mix: Mix {
                uniform: SHARE_TOTAL,
                ..Mix::default()
            },
            ..Self::jepadb(window_len, context_len)
        }
    }

    /// Toda trajetória com a mesma chance, sem peso.
    pub fn uniform_by_trajectory(window_len: u32, context_len: u32) -> Self {
        Self {
            mix: Mix {
                trajectory: SHARE_TOTAL,
                ..Mix::default()
            },
            target: Target::Trajectory,
            ..Self::jepadb(window_len, context_len)
        }
    }

    /// Só surpresa, sem mistura, sem teto e sem peso. Serve de comparação.
    pub fn surprise_only(window_len: u32, context_len: u32) -> Self {
        Self {
            mix: Mix {
                priority: SHARE_TOTAL,
                ..Mix::default()
            },
            rule: PriorityRule::Surprise,
            omega: 1.0,
            floor: 1e-4,
            clip_quantile: 1.0,
            source_boost: f64::INFINITY,
            beta: 0.0,
            ..Self::jepadb(window_len, context_len)
        }
    }

    /// A mesma política sem a correção de viés.
    pub fn without_weight(self) -> Self {
        Self { beta: 0.0, ..self }
    }

    pub fn validate(&self) -> Result<()> {
        let ok = |cond: bool, why| {
            if cond {
                Ok(())
            } else {
                Err(Error::Invalid(format!("política de replay: {why}")))
            }
        };
        ok(self.window_len >= 1, "window_len precisa ser ao menos 1")?;
        ok(
            self.context_len < self.window_len,
            "context_len precisa ser menor que window_len",
        )?;
        let total: u64 = self.mix.shares().iter().map(|&s| u64::from(s)).sum();
        ok(
            total == u64::from(SHARE_TOTAL),
            "as fatias da mistura precisam somar 1.000.000",
        )?;
        // Sem uma destas, parte do acervo nunca sai e nenhum peso corrige isso.
        ok(
            self.mix.priority > 0 || self.mix.uniform > 0 || self.mix.trajectory > 0,
            "a mistura precisa alcançar todas as janelas: priority, uniform ou trajectory",
        )?;
        ok(
            self.omega.is_finite() && (0.0..=4.0).contains(&self.omega),
            "omega precisa estar entre 0 e 4",
        )?;
        ok(
            self.floor >= 1e-6 && self.floor <= 1.0,
            "floor precisa estar entre 0,000001 e 1",
        )?;
        ok(
            self.clip_quantile > 0.0 && self.clip_quantile <= 1.0,
            "clip_quantile precisa estar entre 0 e 1",
        )?;
        ok(
            self.source_boost >= 1.0,
            "source_boost precisa ser ao menos 1",
        )?;
        ok(
            self.recent_windows >= 1,
            "recent_windows precisa ser ao menos 1",
        )?;
        ok(
            (0.0..=1.0).contains(&self.beta),
            "beta precisa estar entre 0 e 1",
        )?;
        ok(
            self.max_weight.is_none_or(|m| m.is_finite() && m > 0.0),
            "max_weight precisa ser positivo",
        )
    }

    /// Bytes canônicos: a identidade não depende da memória do Rust.
    pub(crate) fn canonical(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(128);
        b.extend_from_slice(b"jepa-replay/policy/1");
        b.extend_from_slice(&self.window_len.to_le_bytes());
        b.extend_from_slice(&self.context_len.to_le_bytes());
        for s in self.mix.shares() {
            b.extend_from_slice(&s.to_le_bytes());
        }
        b.push(self.rule as u8);
        for v in [
            self.omega,
            self.floor,
            self.clip_quantile,
            self.source_boost,
            self.beta,
            self.max_weight.unwrap_or(f64::INFINITY),
        ] {
            b.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        b.extend_from_slice(&self.recent_windows.to_le_bytes());
        b.push(self.target as u8);
        b.push(u8::from(self.include_imagined));
        b.push(self.delivery as u8);
        // Só quando vale, para a identidade das outras políticas não mudar.
        if self.include_unjudged {
            b.push(1);
        }
        b
    }

    /// Um trecho com esta saúde entra na tabela?
    pub fn admits(&self, health: Health) -> bool {
        health.is_eligible() || (self.include_unjudged && health == Health::Unknown)
    }

    /// Identidade da política, para gravar junto do lote.
    pub fn id(&self) -> [u8; 32] {
        *blake3::hash(&self.canonical()).as_bytes()
    }
}
