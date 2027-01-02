//! Tabela de replay: retrato imutável de tudo o que pode ser sorteado.
//!
//! As prioridades viram **inteiros** antes de qualquer sorteio. Somas inteiras
//! não dependem da ordem nem da máquina, então a mesma semente sobre a mesma
//! tabela dá o mesmo lote em qualquer lugar. E a probabilidade devolvida é
//! exatamente a que foi usada, não uma aproximação dela.

use crate::input::{AnchorRange, SegmentInput, SignalBlock, SpaceKey};
use crate::policy::{Delivery, PriorityRule, ReplayPolicy, Target, SHARE_TOTAL};
use jepa_catalog::{SignalKey, SourceId};
use jepa_types::{Error, Lsn, Result, TrajectoryId};
use std::collections::BTreeMap;
use std::ops::Range;

/// Peso inteiro da maior prioridade possível.
const WEIGHT_MAX: u32 = 1 << 30;
/// Com este teto, a soma dos pesos cabe em 63 bits.
const MAX_WINDOWS: u64 = 1 << 33;
/// Janelas por bloco de soma acumulada.
const BLOCK: usize = 256;

/// Uma janela: `len` passos seguidos a partir de `first_step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WindowRef {
    pub trajectory: TrajectoryId,
    pub first_step: u32,
}

/// Passos seguidos, todos elegíveis, da mesma trajetória.
#[derive(Debug)]
struct Run {
    trajectory: TrajectoryId,
    source: SourceId,
    first_step: u32,
    windows: u64,
    /// Número da primeira janela deste trecho na tabela.
    first_window: u64,
    /// As janelas de `recent_from` em diante são recentes.
    recent_from: u64,
    /// Número da primeira janela recente deste trecho, contando só as recentes.
    first_recent: u64,
    /// Soma dos pesos antes deste trecho.
    weight_before: u64,
    weights: Weights,
}

impl Run {
    /// As janelas `part` deste trecho, com a primeira no número `first_window`.
    fn piece(&self, part: Range<u64>, first_window: u64) -> Self {
        Self {
            trajectory: self.trajectory,
            source: self.source,
            first_step: self.first_step + part.start as u32,
            windows: part.end - part.start,
            first_window,
            recent_from: self.recent_from.clamp(part.start, part.end) - part.start,
            first_recent: 0,
            weight_before: 0,
            weights: match &self.weights {
                Weights::Flat(w) => Weights::Flat(*w),
                Weights::Each { weight, .. } => {
                    Weights::each(weight[part.start as usize..part.end as usize].to_vec())
                }
            },
        }
    }
}

#[derive(Debug)]
enum Weights {
    /// Nenhuma janela deste trecho tem sinal: todas com o mesmo peso.
    Flat(u32),
    /// Um peso por janela, e a soma antes de cada bloco de [`BLOCK`].
    Each { weight: Vec<u32>, before: Vec<u64> },
}

impl Weights {
    fn each(weight: Vec<u32>) -> Self {
        let mut before = Vec::with_capacity(weight.len().div_ceil(BLOCK));
        let mut sum = 0u64;
        for chunk in weight.chunks(BLOCK) {
            before.push(sum);
            sum += chunk.iter().map(|&w| u64::from(w)).sum::<u64>();
        }
        Self::Each { weight, before }
    }

    fn get(&self, i: u64) -> u32 {
        match self {
            Self::Flat(w) => *w,
            Self::Each { weight, .. } => weight[i as usize],
        }
    }

    fn total(&self, windows: u64) -> u64 {
        match self {
            Self::Flat(w) => u64::from(*w) * windows,
            Self::Each { weight, .. } => weight.iter().map(|&w| u64::from(w)).sum(),
        }
    }

    /// Janela que contém a posição `x` da soma dos pesos.
    fn locate(&self, x: u64) -> u64 {
        match self {
            Self::Flat(w) => x / u64::from(*w),
            Self::Each { weight, before } => {
                let b = before.partition_point(|&s| s <= x) - 1;
                let mut rest = x - before[b];
                let mut i = b * BLOCK;
                while rest >= u64::from(weight[i]) {
                    rest -= u64::from(weight[i]);
                    i += 1;
                }
                i as u64
            }
        }
    }
}

/// Trechos de uma mesma trajetória, em seguida na tabela.
#[derive(Debug)]
struct Group {
    first_window: u64,
    windows: u64,
}

/// Janelas de âncora seguidas, e quantas vêm antes.
#[derive(Debug)]
struct AnchorSpan {
    windows: Range<u64>,
    before: u64,
}

/// O que entrou, o que ficou de fora e por quê.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TableReport {
    pub windows: u64,
    pub trajectories: u64,
    pub sources: u64,
    /// Janelas sem nenhum sinal. Ficam com a prioridade média das outras.
    pub cold_windows: u64,
    pub recent_windows: u64,
    pub anchor_windows: u64,
    /// Passos de trechos em quarentena ou ainda sem avaliação.
    pub steps_not_eligible: u64,
    pub steps_imagined: u64,
    pub steps_without_media: u64,
    /// Passos sem nenhum *patch* presente.
    pub steps_missing: u64,
    /// Passos em trechos menores que uma janela.
    pub steps_too_short: u64,
    /// Fontes que bateram no teto de `source_boost`.
    pub sources_capped: u64,
}

/// Parte da mistura que escolheu a janela.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Component {
    Priority = 0,
    Recent = 1,
    Anchors = 2,
    Uniform = 3,
    Trajectory = 4,
}

impl Component {
    pub(crate) const ALL: [Self; 5] = [
        Self::Priority,
        Self::Recent,
        Self::Anchors,
        Self::Uniform,
        Self::Trajectory,
    ];
}

/// Retrato imutável do que pode ser sorteado, com as probabilidades prontas.
#[derive(Debug)]
pub struct ReplayTable {
    space: SpaceKey,
    snapshot: Lsn,
    signal_key: Option<SignalKey>,
    policy: ReplayPolicy,
    runs: Vec<Run>,
    groups: Vec<Group>,
    anchors: Vec<AnchorSpan>,
    shares: [u32; 5],
    windows: u64,
    recent: u64,
    anchor_windows: u64,
    weight_total: u64,
    weight_min: u32,
    largest_group: u64,
    report: TableReport,
    id: [u8; 32],
}

/// Sinais de uma tabela, todos da mesma chave.
#[derive(Clone, Copy, Debug)]
pub struct Signals<'a> {
    pub key: &'a SignalKey,
    pub blocks: &'a [SignalBlock<'a>],
}

impl ReplayTable {
    /// Monta a tabela a partir de um retrato do catálogo.
    ///
    /// A ordem de `segments` não importa. Em `signals`, o bloco posterior vale
    /// sobre o anterior quando os dois cobrem o mesmo passo.
    pub fn build(
        space: SpaceKey,
        snapshot: Lsn,
        policy: ReplayPolicy,
        segments: &[SegmentInput],
        signals: Option<Signals<'_>>,
        anchors: &[AnchorRange],
    ) -> Result<Self> {
        policy.validate()?;
        let mut report = TableReport::default();
        let mut runs = find_runs(space, &policy, segments, &mut report)?;
        let windows = runs.last().map_or(0, |r| r.first_window + r.windows);
        if windows == 0 {
            return Err(Error::NotFound(format!(
                "nenhuma janela de {} passos pode ser sorteada na {space}",
                policy.window_len
            )));
        }
        if windows > MAX_WINDOWS {
            return Err(Error::too_large("janelas na tabela", windows, MAX_WINDOWS));
        }
        report.windows = windows;

        report.recent_windows = number_recent(&mut runs);
        report.trajectories = group_by_trajectory(&runs).len() as u64;

        let blocks = signals.map_or(&[][..], |s| s.blocks);
        set_weights(&mut runs, &policy, blocks, &mut report)?;
        cap_sources(&mut runs, policy.source_boost, windows, &mut report);
        let anchors = place_anchors(&runs, policy.window_len, anchors);
        report.anchor_windows = anchors
            .last()
            .map_or(0, |a| a.before + (a.windows.end - a.windows.start));
        let signal_key = signals.map(|s| s.key.clone());
        Ok(Self::assemble(
            space, snapshot, signal_key, policy, runs, anchors, report,
        ))
    }

    /// Com os trechos e os pesos prontos e as janelas numeradas, faz as somas.
    fn assemble(
        space: SpaceKey,
        snapshot: Lsn,
        signal_key: Option<SignalKey>,
        policy: ReplayPolicy,
        mut runs: Vec<Run>,
        anchors: Vec<AnchorSpan>,
        report: TableReport,
    ) -> Self {
        let windows = runs.last().map_or(0, |r| r.first_window + r.windows);
        let recent = number_recent(&mut runs);
        let groups = group_by_trajectory(&runs);
        let (mut weight_total, mut weight_min) = (0u64, u32::MAX);
        for r in &mut runs {
            r.weight_before = weight_total;
            weight_total += r.weights.total(r.windows);
            weight_min = weight_min.min(match &r.weights {
                Weights::Flat(w) => *w,
                Weights::Each { weight, .. } => weight.iter().copied().min().unwrap_or(u32::MAX),
            });
        }

        let anchor_windows = anchors
            .last()
            .map_or(0, |a| a.before + (a.windows.end - a.windows.start));
        let mut shares = policy.mix.shares();
        for (c, n) in [
            (Component::Anchors, anchor_windows),
            (Component::Recent, recent),
        ] {
            if n == 0 {
                // Sem nenhuma, a fatia delas vira amostra de todo o histórico.
                shares[Component::Uniform as usize] += shares[c as usize];
                shares[c as usize] = 0;
            }
        }

        let mut table = Self {
            space,
            snapshot,
            signal_key,
            policy,
            largest_group: groups.iter().map(|g| g.windows).max().unwrap_or(0),
            runs,
            groups,
            anchors,
            shares,
            windows,
            recent,
            anchor_windows,
            weight_total,
            weight_min,
            report,
            id: [0; 32],
        };
        table.id = table.digest();
        table
    }

    /// A mesma tabela sem estes passos, que foram apagados ou deixaram de servir
    /// depois que ela foi montada: ver [`Self::revoked`]. As prioridades das janelas
    /// que ficam não mudam, e as chances passam a somar 1 só sobre elas.
    ///
    /// Depende só da tabela e dos passos. Quem retoma um treino chega à mesma.
    /// O [`Self::report`] continua o da tabela de origem.
    pub fn without(&self, gone: &[(TrajectoryId, Range<u32>)]) -> Result<Self> {
        let len = self.policy.window_len;
        let mut gone: Vec<_> = gone.iter().filter(|(_, g)| g.start < g.end).collect();
        gone.sort_unstable_by_key(|(t, g)| (*t, g.start));
        let mut runs: Vec<Run> = Vec::with_capacity(self.runs.len());
        let mut anchors: Vec<Range<u64>> = Vec::new();
        let mut n = 0;
        for r in &self.runs {
            let end = r.first_step + r.windows as u32;
            // Janelas que tocam um passo que saiu, contadas do começo do trecho.
            let here = gone.partition_point(|(t, _)| *t < r.trajectory);
            let out = gone[here..]
                .iter()
                .take_while(|(t, _)| *t == r.trajectory)
                .map(|(_, g)| {
                    let from = (g.start + 1).saturating_sub(len).max(r.first_step);
                    let to = g.end.min(end);
                    u64::from(from - r.first_step)..u64::from(to.saturating_sub(r.first_step))
                })
                .filter(|o| o.start < o.end)
                .chain(std::iter::once(r.windows..r.windows));
            let mut from = 0;
            for o in out {
                if from < o.start {
                    let old = r.first_window + from..r.first_window + o.start;
                    let first = self.anchors.partition_point(|a| a.windows.end <= old.start);
                    let here = self.anchors[first..]
                        .iter()
                        .map(|a| a.windows.start.max(old.start)..a.windows.end.min(old.end))
                        .take_while(|a| a.start < a.end)
                        .map(|a| n + a.start - old.start..n + a.end - old.start);
                    anchors.extend(here);
                    runs.push(r.piece(from..o.start, n));
                    n += o.start - from;
                }
                from = from.max(o.end);
            }
        }
        if n == 0 {
            return Err(Error::NotFound(format!(
                "nenhuma janela de {len} passos sobrou na {}: tudo o que havia foi apagado ou \
                 saiu do replay",
                self.space
            )));
        }
        Ok(Self::assemble(
            self.space,
            self.snapshot,
            self.signal_key.clone(),
            self.policy,
            runs,
            join_spans(anchors),
            self.report.clone(),
        ))
    }

    /// Os passos que esta tabela usa, em ordem de trajetória e de passo.
    pub(crate) fn steps(&self) -> impl Iterator<Item = (TrajectoryId, Range<u32>)> + '_ {
        let more = self.policy.window_len - 1;
        self.runs.iter().map(move |r| {
            let end = r.first_step + r.windows as u32 + more;
            (r.trajectory, r.first_step..end)
        })
    }

    /// Identidade da tabela. Guardada com a semente e o número do lote, permite
    /// refazer qualquer lote já entregue.
    pub fn id(&self) -> [u8; 32] {
        self.id
    }

    pub fn space(&self) -> SpaceKey {
        self.space
    }

    /// Versão do catálogo usada para montar a tabela.
    pub fn snapshot(&self) -> Lsn {
        self.snapshot
    }

    pub fn policy(&self) -> &ReplayPolicy {
        &self.policy
    }

    pub fn report(&self) -> &TableReport {
        &self.report
    }

    /// Quantas janelas podem ser sorteadas.
    pub fn windows(&self) -> u64 {
        self.windows
    }

    /// Janela de número `index`, em ordem de trajetória e passo.
    pub fn window(&self, index: u64) -> Option<WindowRef> {
        if index >= self.windows {
            return None;
        }
        let r = &self.runs[self.run_of(index)];
        Some(WindowRef {
            trajectory: r.trajectory,
            first_step: r.first_step + (index - r.first_window) as u32,
        })
    }

    /// Número da janela, ou `None` se ela não pode ser sorteada.
    pub fn index_of(&self, window: WindowRef) -> Option<u64> {
        let after = self.runs.partition_point(|r| {
            (r.trajectory, r.first_step) <= (window.trajectory, window.first_step)
        });
        let r = self.runs.get(after.checked_sub(1)?)?;
        let offset = u64::from(window.first_step - r.first_step.min(window.first_step));
        (r.trajectory == window.trajectory && offset < r.windows).then(|| r.first_window + offset)
    }

    /// Fonte da janela de número `index`.
    pub(crate) fn source(&self, index: u64) -> SourceId {
        self.runs[self.run_of(index)].source
    }

    /// Chance real de a janela sair em uma posição do lote, com **toda** a mistura.
    pub fn probability(&self, index: u64) -> f64 {
        let r = &self.runs[self.run_of(index)];
        let offset = index - r.first_window;
        let [p, rec, anc, uni, traj] = self.shares.map(f64::from);
        let mut q = p * f64::from(r.weights.get(offset)) / self.weight_total as f64;
        if offset >= r.recent_from {
            q += rec / self.recent as f64;
        }
        if anc > 0.0 && self.is_anchor(index) {
            q += anc / self.anchor_windows as f64;
        }
        q += uni / self.windows as f64;
        if traj > 0.0 {
            q += traj / (self.groups.len() as f64 * self.group_of(index).windows as f64);
        }
        q / f64::from(SHARE_TOTAL)
    }

    /// Chance que a janela teria na distribuição que se quer recuperar.
    pub fn target_probability(&self, index: u64) -> f64 {
        match self.policy.target {
            Target::Window => 1.0 / self.windows as f64,
            Target::Trajectory => {
                1.0 / (self.groups.len() as f64 * self.group_of(index).windows as f64)
            }
        }
    }

    /// Peso de correção, e se ele foi cortado por `max_weight`.
    pub fn weight(&self, index: u64) -> (f64, bool) {
        if self.policy.beta == 0.0 {
            return (1.0, false);
        }
        let ratio = self.target_probability(index) / self.probability(index);
        let w = if self.policy.beta == 1.0 {
            ratio
        } else {
            ratio.powf(self.policy.beta)
        };
        match self.policy.max_weight {
            Some(max) if w > max => (max, true),
            _ => (w, false),
        }
    }

    /// Maior peso que esta tabela pode devolver.
    pub fn weight_bound(&self) -> f64 {
        if self.policy.beta == 0.0 {
            return 1.0;
        }
        let [p, _, _, uni, traj] = self.shares.map(|s| f64::from(s) / f64::from(SHARE_TOTAL));
        let n = self.windows as f64;
        let floor = p * f64::from(self.weight_min) / self.weight_total as f64;
        let ratio = match self.policy.target {
            // Toda janela tem ao menos a menor prioridade e a parte uniforme.
            Target::Window => {
                let by_trajectory = traj / (self.groups.len() as f64 * self.largest_group as f64);
                1.0 / (n * (floor + uni / n + by_trajectory))
            }
            Target::Trajectory => {
                let m = self.groups.len() as f64;
                let smallest = self.groups.iter().map(|g| g.windows).min().unwrap_or(1) as f64;
                1.0 / (traj + m * smallest * (floor + uni / n))
            }
        };
        let w = ratio.powf(self.policy.beta);
        self.policy.max_weight.map_or(w, |max| w.min(max))
    }

    pub(crate) fn shares(&self) -> [u32; 5] {
        self.shares
    }

    /// Tamanho do espaço inteiro de sorteio de cada parte da mistura.
    pub(crate) fn mass(&self, c: Component) -> u64 {
        match c {
            Component::Priority => self.weight_total,
            Component::Recent => self.recent,
            Component::Anchors => self.anchor_windows,
            Component::Uniform => self.windows,
            Component::Trajectory => self.groups.len() as u64,
        }
    }

    /// Janela na posição `x` do espaço da parte `c`.
    ///
    /// Em [`Component::Trajectory`], `x` é o número da trajetória, e a janela
    /// dentro dela sai de outro sorteio: ver [`Self::group_windows`].
    pub(crate) fn locate(&self, c: Component, x: u64) -> u64 {
        match c {
            Component::Priority => {
                let i = self.runs.partition_point(|r| r.weight_before <= x) - 1;
                let r = &self.runs[i];
                r.first_window + r.weights.locate(x - r.weight_before)
            }
            Component::Recent => {
                // Trecho sem recente divide o número com o seguinte: vale o último.
                let i = self.runs.partition_point(|r| r.first_recent <= x) - 1;
                let r = &self.runs[i];
                r.first_window + r.recent_from + (x - r.first_recent)
            }
            Component::Anchors => {
                let i = self.anchors.partition_point(|a| a.before <= x) - 1;
                let a = &self.anchors[i];
                a.windows.start + (x - a.before)
            }
            Component::Uniform => x,
            Component::Trajectory => self.groups[x as usize].first_window,
        }
    }

    pub(crate) fn group_windows(&self, group: u64) -> u64 {
        self.groups[group as usize].windows
    }

    fn run_of(&self, index: u64) -> usize {
        self.runs.partition_point(|r| r.first_window <= index) - 1
    }

    fn group_of(&self, index: u64) -> &Group {
        &self.groups[self.groups.partition_point(|g| g.first_window <= index) - 1]
    }

    fn is_anchor(&self, index: u64) -> bool {
        let after = self.anchors.partition_point(|a| a.windows.start <= index);
        after > 0 && self.anchors[after - 1].windows.contains(&index)
    }

    /// O que decide o sorteio, e só. O LSN do retrato fica de fora: o log anda até
    /// quando se registra a própria entrega de um lote, e nem por isso o treino tem de
    /// recomeçar.
    fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"jepa-replay/table/2");
        h.update(&self.space.epoch.0.to_le_bytes());
        h.update(&[self.space.role.code()]);
        h.update(&self.policy.id());
        match &self.signal_key {
            None => {
                h.update(&[0]);
            }
            Some(k) => {
                h.update(&[1]);
                h.update(&k.bundle.0.to_le_bytes());
                h.update(&k.horizon.to_le_bytes());
                h.update(&(k.mask_policy.len() as u64).to_le_bytes());
                h.update(k.mask_policy.as_bytes());
            }
        }
        h.update(&(self.runs.len() as u64).to_le_bytes());
        let mut bytes = Vec::new();
        for r in &self.runs {
            for v in [
                r.trajectory.0,
                u64::from(r.source.0),
                u64::from(r.first_step),
                r.windows,
                r.recent_from,
            ] {
                h.update(&v.to_le_bytes());
            }
            match &r.weights {
                Weights::Flat(w) => {
                    h.update(&[0]);
                    h.update(&w.to_le_bytes());
                }
                Weights::Each { weight, .. } => {
                    h.update(&[1]);
                    for chunk in weight.chunks(4096) {
                        bytes.clear();
                        bytes.extend(chunk.iter().flat_map(|w| w.to_le_bytes()));
                        h.update(&bytes);
                    }
                }
            }
        }
        h.update(&(self.anchors.len() as u64).to_le_bytes());
        for a in &self.anchors {
            h.update(&a.windows.start.to_le_bytes());
            h.update(&a.windows.end.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }
}

/// Junta trechos vizinhos e corta onde falta passo.
///
/// O corte sai sozinho: o que fica de fora deixa de ser seguido ao anterior.
fn find_runs(
    space: SpaceKey,
    policy: &ReplayPolicy,
    segments: &[SegmentInput],
    report: &mut TableReport,
) -> Result<Vec<Run>> {
    let mut order: Vec<&SegmentInput> = segments.iter().filter(|s| s.step_count > 0).collect();
    order.sort_by_key(|s| (s.trajectory, s.first_step));

    let mut sources = BTreeMap::new();
    let mut end_of_last: Option<(TrajectoryId, u32)> = None;
    // Faixas de passos utilizáveis, com o LSN de cada pedaço.
    let mut open: Option<OpenRun> = None;
    let mut closed: Vec<OpenRun> = Vec::new();
    for s in order {
        if s.space != space {
            return Err(Error::SpaceMismatch(format!(
                "o replay é da {space}, e a trajetória {} é da {}",
                s.trajectory, s.space
            )));
        }
        let bad = |step: u32| {
            Error::Invalid(format!(
                "trecho repetido ou fora da faixa na trajetória {}, passo {step}",
                s.trajectory
            ))
        };
        let end = s
            .first_step
            .checked_add(s.step_count)
            .ok_or_else(|| bad(s.first_step))?;
        if end_of_last.is_some_and(|(t, e)| t == s.trajectory && e > s.first_step) {
            return Err(bad(s.first_step));
        }
        end_of_last = Some((s.trajectory, end));
        if *sources.entry(s.trajectory).or_insert(s.source) != s.source {
            return Err(Error::Invalid(format!(
                "a trajetória {} tem duas fontes",
                s.trajectory
            )));
        }

        let steps = u64::from(s.step_count);
        let reason = if s.imagined && !policy.include_imagined {
            Some(&mut report.steps_imagined)
        } else if !s.eligible {
            Some(&mut report.steps_not_eligible)
        } else if policy.delivery == Delivery::MediaOnly && !s.has_media {
            Some(&mut report.steps_without_media)
        } else {
            None
        };
        if let Some(count) = reason {
            *count += steps;
            continue;
        }

        let mut from = s.first_step;
        let mut previous = None;
        for &m in &s.missing_steps {
            if m < s.first_step || m >= end || previous.is_some_and(|p| p >= m) {
                return Err(bad(m));
            }
            previous = Some(m);
            report.steps_missing += 1;
            extend(&mut open, &mut closed, s, from..m);
            from = m + 1;
        }
        extend(&mut open, &mut closed, s, from..end);
    }
    closed.extend(open.take());

    let len = policy.window_len;
    closed.retain(|o| {
        let keep = o.steps.end - o.steps.start >= len;
        if !keep {
            report.steps_too_short += u64::from(o.steps.end - o.steps.start);
        }
        keep
    });
    let threshold = recent_threshold(&closed, len, policy.recent_windows);

    let mut runs = Vec::with_capacity(closed.len());
    let mut first_window = 0u64;
    for o in closed {
        let windows = u64::from(o.steps.end - o.steps.start - len + 1);
        // O LSN da janela é o do último passo dela. Como ele não diminui ao longo
        // da trajetória, as recentes ficam todas no fim do trecho.
        let recent_step = o
            .parts
            .iter()
            .find(|(_, lsn)| *lsn >= threshold)
            .map_or(o.steps.end, |(step, _)| *step);
        let first_possible = o.steps.start + len - 1;
        runs.push(Run {
            trajectory: o.trajectory,
            source: o.source,
            first_step: o.steps.start,
            windows,
            first_window,
            recent_from: u64::from(recent_step.max(first_possible) - first_possible),
            first_recent: 0,
            weight_before: 0,
            weights: Weights::Flat(WEIGHT_MAX),
        });
        first_window += windows;
    }
    Ok(runs)
}

struct OpenRun {
    trajectory: TrajectoryId,
    source: SourceId,
    steps: Range<u32>,
    /// Primeiro passo de cada pedaço e o maior LSN até ele.
    parts: Vec<(u32, Lsn)>,
}

fn extend(
    open: &mut Option<OpenRun>,
    closed: &mut Vec<OpenRun>,
    s: &SegmentInput,
    steps: Range<u32>,
) {
    if steps.is_empty() {
        return;
    }
    match open {
        Some(o) if o.trajectory == s.trajectory && o.steps.end == steps.start => {
            let last = o.parts.last().map_or(s.born_lsn, |p| p.1);
            o.parts.push((steps.start, last.max(s.born_lsn)));
            o.steps.end = steps.end;
        }
        _ => {
            closed.extend(open.take());
            *open = Some(OpenRun {
                trajectory: s.trajectory,
                source: s.source,
                parts: vec![(steps.start, s.born_lsn)],
                steps,
            });
        }
    }
}

/// LSN a partir do qual uma janela é recente: o maior que ainda reúne `wanted`.
fn recent_threshold(runs: &[OpenRun], len: u32, wanted: u64) -> Lsn {
    let mut per_lsn: BTreeMap<Lsn, u64> = BTreeMap::new();
    for o in runs {
        let first_possible = o.steps.start + len - 1;
        for (i, &(step, lsn)) in o.parts.iter().enumerate() {
            let end = o.parts.get(i + 1).map_or(o.steps.end, |p| p.0);
            let from = step.max(first_possible);
            *per_lsn.entry(lsn).or_default() += u64::from(end.saturating_sub(from));
        }
    }
    let mut sum = 0;
    for (lsn, n) in per_lsn.iter().rev() {
        sum += n;
        if sum >= wanted {
            return *lsn;
        }
    }
    Lsn(0)
}

fn number_recent(runs: &mut [Run]) -> u64 {
    let mut n = 0;
    for r in runs {
        r.first_recent = n;
        n += r.windows - r.recent_from;
    }
    n
}

fn group_by_trajectory(runs: &[Run]) -> Vec<Group> {
    runs.chunk_by(|a, b| a.trajectory == b.trajectory)
        .map(|g| Group {
            first_window: g[0].first_window,
            windows: g.iter().map(|r| r.windows).sum(),
        })
        .collect()
}

/// Valor de prioridade de um passo, antes do teto e do expoente.
fn step_value(rule: PriorityRule, b: &SignalBlock<'_>, i: usize) -> Result<Option<f32>> {
    let bad = || {
        Error::NonFinite(format!(
            "sinal negativo, infinito ou NaN na trajetória {}, passo {}",
            b.trajectory,
            u64::from(b.first_step) + i as u64
        ))
    };
    let positive = |v: f32| {
        if v.is_finite() && v >= 0.0 {
            Ok(v)
        } else {
            Err(bad())
        }
    };
    let s = positive(b.surprise[i])?;
    let value = match rule {
        PriorityRule::Surprise => Some(s),
        PriorityRule::SurpriseTimesUncertainty => match b.uncertainty {
            Some(u) => Some(s * positive(u[i])?),
            None => None,
        },
        PriorityRule::SurpriseTimesGain => match b.gain {
            Some(g) if g[i].is_finite() => Some(s * g[i].max(0.0)),
            Some(_) => return Err(bad()),
            None => None,
        },
    };
    match value {
        Some(v) if !v.is_finite() => Err(bad()),
        v => Ok(v),
    }
}

fn set_weights(
    runs: &mut [Run],
    policy: &ReplayPolicy,
    blocks: &[SignalBlock<'_>],
    report: &mut TableReport,
) -> Result<()> {
    // Valor por passo, só para os trechos que têm algum sinal. NaN = sem sinal.
    let len = policy.window_len as usize;
    let mut steps: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    for b in blocks {
        let n = b.surprise.len();
        if b.uncertainty.is_some_and(|u| u.len() != n) || b.gain.is_some_and(|g| g.len() != n) {
            return Err(Error::Invalid(format!(
                "sinais de tamanhos diferentes na trajetória {}",
                b.trajectory
            )));
        }
        let values = (0..n)
            .map(|i| step_value(policy.rule, b, i))
            .collect::<Result<Vec<_>>>()?;
        let from = u64::from(b.first_step);
        let to = from + n as u64;
        let first = runs.partition_point(|r| r.trajectory < b.trajectory);
        for (k, r) in runs.iter().enumerate().skip(first) {
            if r.trajectory != b.trajectory {
                break;
            }
            let start = u64::from(r.first_step);
            let count = r.windows as usize + len - 1;
            let end = start + count as u64;
            for step in from.max(start)..to.min(end) {
                if let Some(v) = values[(step - from) as usize] {
                    steps.entry(k).or_insert_with(|| vec![f32::NAN; count])
                        [(step - start) as usize] = v;
                }
            }
        }
    }

    // Valor por janela: média dos passos-alvo que têm sinal.
    let context = policy.context_len as usize;
    let mut per_run: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    let mut known = Vec::new();
    for (k, values) in steps {
        let per_window: Vec<f32> = values
            .windows(len)
            .map(|w| {
                let (mut sum, mut n) = (0f64, 0u32);
                for &v in &w[context..] {
                    if !v.is_nan() {
                        sum += f64::from(v);
                        n += 1;
                    }
                }
                if n == 0 {
                    f32::NAN
                } else {
                    (sum / f64::from(n)) as f32
                }
            })
            .collect();
        known.extend(per_window.iter().copied().filter(|v| !v.is_nan()));
        per_run.insert(k, per_window);
    }
    report.cold_windows = report.windows - known.len() as u64;
    if known.is_empty() {
        return Ok(());
    }

    let rank = (policy.clip_quantile * known.len() as f64).ceil() as usize;
    let rank = rank.clamp(1, known.len()) - 1;
    let ceiling = f64::from(*known.select_nth_unstable_by(rank, f32::total_cmp).1);
    let top = (1.0 + policy.floor).powf(policy.omega);
    let weight_of = |v: f32| -> u32 {
        let x = if ceiling > 0.0 {
            (f64::from(v) / ceiling).min(1.0)
        } else {
            0.0
        };
        let w = (x + policy.floor).powf(policy.omega) / top * f64::from(WEIGHT_MAX);
        (w.round() as u32).clamp(1, WEIGHT_MAX)
    };
    // Sem sinal, a janela não é nem suspeita nem preferida: fica na média.
    let sum: u64 = known.iter().map(|&v| u64::from(weight_of(v))).sum();
    let cold = ((sum / known.len() as u64) as u32).max(1);
    for (k, r) in runs.iter_mut().enumerate() {
        r.weights = match per_run.remove(&k) {
            None => Weights::Flat(cold),
            Some(v) => Weights::each(
                v.into_iter()
                    .map(|v| if v.is_nan() { cold } else { weight_of(v) })
                    .collect(),
            ),
        };
    }
    Ok(())
}

/// Nenhuma fonte recebe, na parte de prioridade, mais que `boost` vezes a fatia
/// que teria no sorteio uniforme.
fn cap_sources(runs: &mut [Run], boost: f64, windows: u64, report: &mut TableReport) {
    let mut mass: BTreeMap<SourceId, (u64, u64)> = BTreeMap::new();
    for r in runs.iter() {
        let m = mass.entry(r.source).or_default();
        m.0 += r.weights.total(r.windows);
        m.1 += r.windows;
    }
    report.sources = mass.len() as u64;
    if !boost.is_finite() || mass.len() < 2 {
        return;
    }
    let mut order: Vec<(SourceId, f64, f64)> = mass
        .into_iter()
        .map(|(s, (m, n))| (s, m as f64, n as f64 / windows as f64))
        .collect();
    // Da fonte mais concentrada para a menos.
    order.sort_by(|a, b| (b.1 / b.2).total_cmp(&(a.1 / a.2)).then(a.0.cmp(&b.0)));
    let mut free: f64 = order.iter().map(|o| o.1).sum();
    let mut room = 1.0;
    let mut scale: BTreeMap<SourceId, f64> = BTreeMap::new();
    // A última nunca passa do teto: com `boost` de ao menos 1, sobra lugar para ela.
    for &(source, m, share) in &order[..order.len() - 1] {
        let total = free / room;
        if m <= boost * share * total {
            break;
        }
        free -= m;
        room -= boost * share;
        scale.insert(source, m / share);
    }
    if scale.is_empty() {
        return;
    }
    report.sources_capped = scale.len() as u64;
    let total = free / room;
    for r in runs {
        let Some(per_share) = scale.get(&r.source) else {
            continue;
        };
        let f = boost * total / per_share;
        let shrink = |w: u32| ((f64::from(w) * f) as u32).max(1);
        r.weights = match std::mem::replace(&mut r.weights, Weights::Flat(1)) {
            Weights::Flat(w) => Weights::Flat(shrink(w)),
            Weights::Each { weight, .. } => Weights::each(weight.into_iter().map(shrink).collect()),
        };
    }
}

/// Janelas inteiras dentro das faixas de âncora, sem repetir.
fn place_anchors(runs: &[Run], len: u32, anchors: &[AnchorRange]) -> Vec<AnchorSpan> {
    let mut found: Vec<Range<u64>> = Vec::new();
    for a in anchors {
        let end = u64::from(a.first_step) + u64::from(a.step_count);
        let first = runs.partition_point(|r| r.trajectory < a.trajectory);
        for r in runs[first..]
            .iter()
            .take_while(|r| r.trajectory == a.trajectory)
        {
            let start = u64::from(r.first_step);
            let from = u64::from(a.first_step).max(start) - start;
            let to = (end + 1)
                .saturating_sub(start + u64::from(len))
                .min(r.windows);
            if from < to {
                found.push(r.first_window + from..r.first_window + to);
            }
        }
    }
    join_spans(found)
}

/// Faixas de janelas em ordem, com as que se tocam em uma só.
fn join_spans(mut found: Vec<Range<u64>>) -> Vec<AnchorSpan> {
    found.sort_by_key(|r| r.start);
    let mut spans: Vec<AnchorSpan> = Vec::new();
    for r in found {
        match spans.last_mut() {
            Some(last) if last.windows.end >= r.start => {
                last.windows.end = last.windows.end.max(r.end);
            }
            _ => spans.push(AnchorSpan {
                windows: r,
                before: 0,
            }),
        }
    }
    let mut n = 0;
    for s in &mut spans {
        s.before = n;
        n += s.windows.end - s.windows.start;
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_soma_por_blocos_acha_a_mesma_janela_que_a_soma_simples() {
        for n in [1usize, 255, 256, 257, 700] {
            let w: Vec<u32> = (0..n).map(|i| 1 + (i as u32 * 7) % 5).collect();
            let each = Weights::each(w.clone());
            let mut x = 0;
            for (i, &k) in w.iter().enumerate() {
                for _ in 0..k {
                    assert_eq!(each.locate(x), i as u64, "{n} janelas, posição {x}");
                    x += 1;
                }
            }
            assert_eq!(each.total(n as u64), x);
        }
    }
}
