//! Adaptadores entre épocas: ajustar, medir e usar.
//!
//! A consulta nasce na época nova, e o acervo está na antiga. Projeta-se só a
//! **consulta**, com um mapa linear único. Ele não conserta mudança que varia
//! conforme a cena, e por isso quem aprova é o recall medido, nunca o cosseno.

use crate::algebra::{orthogonal_factor, solve_positive, Mat};
use crate::event::{AdapterEvaluation, AdapterKind, DomainRecall};
use crate::ids::AdapterId;
use crate::snapshot::{Adapter, AdapterStatus, Snapshot};
use jepa_types::{EpochId, Error, Metric, Result, Role};

/// Vetores do mesmo espaço, um atrás do outro.
#[derive(Debug, Clone, Copy)]
pub struct Vectors<'a> {
    dim: usize,
    data: &'a [f32],
}

impl<'a> Vectors<'a> {
    pub fn new(dim: usize, data: &'a [f32]) -> Result<Self> {
        if dim == 0 || !data.len().is_multiple_of(dim) {
            return Err(Error::Invalid(format!(
                "{} números não formam vetores de {dim}",
                data.len()
            )));
        }
        if !data.iter().all(|x| x.is_finite()) {
            return Err(Error::Invalid("vetor com NaN ou infinito".into()));
        }
        Ok(Self { dim, data })
    }
    pub fn len(&self) -> usize {
        self.data.len() / self.dim
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn get(&self, i: usize) -> &'a [f32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }

    /// Como matriz, com cada vetor de tamanho 1 se a métrica é o cosseno.
    fn mat(&self, metric: Metric) -> Mat {
        let mut m = Mat::from_f32(self.len(), self.dim, self.data);
        if metric == Metric::Cosine {
            (0..m.rows()).for_each(|i| {
                let r = m.row_mut(i);
                let n = r.iter().map(|x| x * x).sum::<f64>().sqrt();
                if n > 0.0 {
                    r.iter_mut().for_each(|x| *x /= n);
                }
            });
        }
        m
    }
}

/// O mapa de um adaptador: uma consulta da época nova vezes a matriz.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearMap {
    from: usize,
    to: usize,
    metric: Metric,
    /// `from` linhas por `to` colunas.
    matrix: Vec<f32>,
}

impl LinearMap {
    pub fn new(from: usize, to: usize, metric: Metric, matrix: Vec<f32>) -> Result<Self> {
        if from == 0 || to == 0 || Some(matrix.len()) != from.checked_mul(to) {
            return Err(Error::Invalid(format!(
                "a matriz do adaptador não é {from}x{to}"
            )));
        }
        Ok(Self {
            from,
            to,
            metric,
            matrix,
        })
    }

    pub fn matrix(&self) -> &[f32] {
        &self.matrix
    }

    /// Ajusta com âncoras da parte de **ajuste**: a mesma mídia, na mesma ordem,
    /// pelos dois *encoders*.
    ///
    /// Procrustes: `Z1' Z2 = U S V'`, e a consulta vai por `V U'`.
    /// Ridge: `(Z2' Z2 + lambda I)^-1 Z2' Z1`.
    pub fn fit(
        kind: AdapterKind,
        metric: Metric,
        new: Vectors<'_>,
        old: Vectors<'_>,
    ) -> Result<Self> {
        if new.len() != old.len() || new.is_empty() {
            return Err(Error::Invalid(format!(
                "as âncoras não formam pares: {} na época nova e {} na antiga",
                new.len(),
                old.len()
            )));
        }
        let (z2, z1) = (new.mat(metric), old.mat(metric));
        let m = match kind {
            AdapterKind::Procrustes => {
                if new.dim != old.dim {
                    return Err(Error::Invalid(format!(
                        "Procrustes pede a mesma dimensão, e são {} e {}",
                        new.dim, old.dim
                    )));
                }
                orthogonal_factor(&z2.t_mul(&z1))
            }
            AdapterKind::Ridge { lambda } => {
                if !(lambda > 0.0 && lambda.is_finite()) {
                    return Err(Error::Invalid(format!(
                        "lambda {lambda} tem de ser positivo"
                    )));
                }
                let mut a = z2.t_mul(&z2);
                (0..a.rows()).for_each(|i| a.row_mut(i)[i] += lambda);
                solve_positive(a, &z2.t_mul(&z1)).ok_or_else(|| {
                    Error::Invalid("lambda pequeno demais para estas âncoras".into())
                })?
            }
        };
        let matrix = m.as_slice().iter().map(|x| *x as f32).collect();
        Self::new(new.dim, old.dim, metric, matrix)
    }

    /// Leva um vetor para o espaço antigo.
    pub fn apply(&self, q: &[f32]) -> Result<Vec<f32>> {
        if q.len() != self.from {
            return Err(Error::SpaceMismatch(format!(
                "o adaptador recebe {} números, e vieram {}",
                self.from,
                q.len()
            )));
        }
        let scale = match self.metric {
            Metric::Cosine => 1.0 / norm(q).max(f32::MIN_POSITIVE),
            Metric::L2 => 1.0,
        };
        let mut out = vec![0.0f32; self.to];
        for (x, row) in q.iter().zip(self.matrix.chunks_exact(self.to)) {
            let x = x * scale;
            out.iter_mut().zip(row).for_each(|(o, m)| *o += x * m);
        }
        if self.metric == Metric::Cosine {
            let n = norm(&out).max(f32::MIN_POSITIVE);
            out.iter_mut().for_each(|x| *x /= n);
        }
        Ok(out)
    }
}

/// As âncoras de **teste** de um assunto, pelos dois *encoders*, e quais delas
/// são consultas.
#[derive(Debug, Clone)]
pub struct TestSet<'a> {
    pub domain: String,
    pub new: Vectors<'a>,
    pub old: Vectors<'a>,
    /// Posições das consultas. Cada uma não conta como vizinha dela mesma.
    pub queries: Vec<usize>,
}

/// Mede o adaptador em âncoras que não entraram no ajuste.
///
/// A resposta certa é a do *encoder* **novo** sobre a mídia recodificada: é o que
/// se perde por não recodificar.
pub fn evaluate(
    map: &LinearMap,
    k: u16,
    min_recall: f64,
    degraded_recall: f64,
    sets: &[TestSet<'_>],
) -> Result<AdapterEvaluation> {
    let mut domains = Vec::with_capacity(sets.len());
    let mut cosines = Vec::new();
    for s in sets {
        if s.new.len() != s.old.len() || s.new.len() <= k as usize || k == 0 {
            return Err(Error::Invalid(format!(
                "o teste de {} precisa de pares, e de mais de {k}",
                s.domain
            )));
        }
        if s.queries.is_empty() || s.queries.iter().any(|q| *q >= s.new.len()) {
            return Err(Error::Invalid(format!(
                "consultas de {} vazias ou fora do conjunto",
                s.domain
            )));
        }
        let mut hits = 0usize;
        for &q in &s.queries {
            let adapted = map.apply(s.new.get(q))?;
            let truth = nearest(map.metric, s.new.get(q), s.new, Some(q), k as usize);
            let got = nearest(map.metric, &adapted, s.old, Some(q), k as usize);
            hits += got.iter().filter(|i| truth.contains(i)).count();
            cosines.push(cosine(&adapted, s.old.get(q)) as f64);
        }
        domains.push(DomainRecall {
            domain: s.domain.clone(),
            queries: s.queries.len() as u32,
            recall: hits as f64 / (s.queries.len() * k as usize) as f64,
        });
    }
    cosines.sort_by(f64::total_cmp);
    Ok(AdapterEvaluation {
        k,
        domains,
        cosine_p05: cosines.get(cosines.len() / 20).copied().unwrap_or(0.0),
        min_recall,
        degraded_recall,
    })
}

/// Quanto os vizinhos mudaram entre duas versões de um *encoder*, na mesma mídia:
/// a fração dos `k` vizinhos de `a` que continuam sendo em `b`. Abaixo de
/// `1 - epoch.publish_drift` vale publicar época nova.
pub fn neighbor_overlap(
    metric: Metric,
    a: Vectors<'_>,
    b: Vectors<'_>,
    queries: &[usize],
    k: u16,
) -> Result<f64> {
    if a.len() != b.len() || a.len() <= k as usize || k == 0 || queries.is_empty() {
        return Err(Error::Invalid(
            "a comparação pede a mesma mídia nos dois lados, e mais itens que k".into(),
        ));
    }
    let mut same = 0usize;
    for &q in queries {
        if q >= a.len() {
            return Err(Error::Invalid(format!("consulta {q} fora do conjunto")));
        }
        let x = nearest(metric, a.get(q), a, Some(q), k as usize);
        let y = nearest(metric, b.get(q), b, Some(q), k as usize);
        same += x.iter().filter(|i| y.contains(i)).count();
    }
    Ok(same as f64 / (queries.len() * k as usize) as f64)
}

/// Os `k` mais próximos, por força bruta.
fn nearest(
    metric: Metric,
    q: &[f32],
    base: Vectors<'_>,
    skip: Option<usize>,
    k: usize,
) -> Vec<usize> {
    let mut all: Vec<(f32, usize)> = (0..base.len())
        .filter(|i| Some(*i) != skip)
        .map(|i| {
            let v = base.get(i);
            let d = match metric {
                Metric::Cosine => -cosine(q, v),
                Metric::L2 => q.iter().zip(v).map(|(a, b)| (a - b) * (a - b)).sum(),
            };
            (d, i)
        })
        .collect();
    let k = k.min(all.len());
    if k < all.len() {
        all.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    }
    all.truncate(k);
    all.into_iter().map(|(_, i)| i).collect()
}

fn norm(v: &[f32]) -> f32 {
    dot(v, v).sqrt()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f32 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + rest
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    dot(a, b) / (norm(a) * norm(b)).max(f32::MIN_POSITIVE)
}

/// O espaço de um vetor: a época e o papel.
pub type Space = (EpochId, Role);

/// O que a consulta aceita quando o acervo está em outro espaço.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CrossEpoch {
    /// Erro. É o padrão. Quem quiser recodifica a consulta ou o acervo: no MVP o
    /// banco não roda o *encoder*.
    #[default]
    Refuse,
    /// Só adaptador `accepted`.
    Accepted,
    /// Também `degraded`. Quem pede assume que vai recodificar os finalistas.
    Degraded,
}

/// Como uma consulta chega ao acervo. Vai junto da resposta.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Route<'a> {
    SameSpace,
    Adapted {
        adapter: &'a Adapter,
        status: AdapterStatus,
        /// O conjunto de âncoras mudou depois do ajuste.
        outdated: bool,
    },
}

/// Um vetor de consulta, com o espaço em que está e por onde passou.
#[derive(Debug, Clone, PartialEq)]
pub struct Query {
    pub space: Space,
    /// O adaptador que já foi aplicado, se algum.
    pub via: Option<AdapterId>,
    pub vector: Vec<f32>,
}

impl Snapshot {
    /// O caminho de um espaço a outro. Só há caminho **direto**: compor dois
    /// adaptadores somaria erros que ninguém mediu.
    pub fn route(&self, query: Space, index: Space, policy: CrossEpoch) -> Result<Route<'_>> {
        if query == index {
            return Ok(Route::SameSpace);
        }
        let mismatch = |why: &str| {
            Error::SpaceMismatch(format!(
                "a consulta é da época {} ({}) e o acervo é da {} ({}): {why}",
                query.0, query.1, index.0, index.1
            ))
        };
        if policy == CrossEpoch::Refuse {
            return Err(mismatch("não se comparam"));
        }
        let worst = |a: &Adapter| {
            let d = &a.spec.evaluation.domains;
            d.iter().map(|d| d.recall).fold(f64::INFINITY, f64::min)
        };
        self.adapters()
            .filter(|a| a.spec.query == query && a.spec.index == index)
            .filter(|a| match a.spec.evaluation.status() {
                AdapterStatus::Accepted => true,
                AdapterStatus::Degraded => policy == CrossEpoch::Degraded,
                AdapterStatus::Rejected => false,
            })
            .max_by(|a, b| worst(a).total_cmp(&worst(b)).then(a.id.cmp(&b.id)))
            .map(|adapter| Route::Adapted {
                adapter,
                status: adapter.spec.evaluation.status(),
                outdated: self.adapter_is_outdated(adapter),
            })
            .ok_or_else(|| mismatch("não há adaptador aprovado"))
    }
}

impl Adapter {
    /// Leva a consulta para o espaço do acervo. Recusa consulta de outro espaço e
    /// consulta que já passou por um adaptador.
    pub fn adapt(&self, map: &LinearMap, q: &Query) -> Result<Query> {
        if let Some(first) = q.via {
            return Err(Error::SpaceMismatch(format!(
                "a consulta já passou pelo adaptador {first}, e adaptadores não se compõem"
            )));
        }
        if q.space != self.spec.query {
            return Err(Error::SpaceMismatch(format!(
                "o adaptador {} recebe consultas da época {} ({}), e veio da {} ({})",
                self.id, self.spec.query.0, self.spec.query.1, q.space.0, q.space.1
            )));
        }
        Ok(Query {
            space: self.spec.index,
            via: Some(self.id),
            vector: map.apply(&q.vector)?,
        })
    }
}
