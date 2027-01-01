//! Busca de estados parecidos (SPEC-012).
//!
//! Uma coleção por época e papel, e a busca sempre diz em qual está: vetores de
//! espaços diferentes nunca se comparam. A busca é **exata**: varre tudo. Ela
//! usa uma conta rápida com erro conhecido para descartar quem com certeza está
//! longe, e decide os finalistas em `f64`.
//!
//! O índice é derivado. Perdê-lo custa relê-lo dos blocos, nunca dado.
//!
//! No banco, são três passos: [`VectorIndex::catch_up`] põe o índice em dia com o
//! retrato, [`VectorIndex::search`] acha os estados, e [`Allowed::follow`] traz o
//! que veio depois de cada um.

mod catalog;
mod collection;
mod follow;
mod kernel;
mod search;

use collection::{Collection, Row};
use jepa_types::{
    BlockRef, EpochId, EpochSpec, Error, Lsn, Metric, Result, Role, StepData, TrajectoryId,
};
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;

pub use catalog::{Allowed, CatchUp, Unread};
pub use follow::{follow, Continuation, Stop};

/// Maior `k` aceito em uma busca.
pub const MAX_K: usize = 10_000;

/// Parâmetros `index.*` da SPEC-012.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexOptions {
    /// Indexa os passos cujo número é múltiplo deste. Com 1, todos.
    pub step_stride: u32,
    /// Linhas de execução por busca.
    pub threads: usize,
}

impl Default for IndexOptions {
    fn default() -> Self {
        Self {
            step_stride: 16,
            threads: std::thread::available_parallelism().map_or(1, usize::from),
        }
    }
}

/// Um vetor de resumo: de que passo ele é, e qual dos vetores do passo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StepRef {
    pub trajectory: TrajectoryId,
    pub step: u32,
    /// Zero é a cena inteira.
    pub slot: u16,
}

impl StepRef {
    pub(crate) fn of(r: &Row) -> Self {
        Self {
            trajectory: r.trajectory,
            step: r.step,
            slot: r.slot,
        }
    }
}

/// Um estado achado.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub at: StepRef,
    /// `1 - cosseno`, ou L2 ao quadrado, conforme a métrica da época.
    pub distance: f64,
    /// Versão do catálogo em que o passo entrou.
    pub born: Lsn,
}

/// Quem pode entrar na resposta. Não há padrão: quem chama tem de dizer.
pub enum Scope<'a> {
    /// Só os passos que a função aceitar: saúde, fonte, janela de tempo.
    Only(&'a (dyn Fn(StepRef) -> bool + Sync)),
    /// Tudo, inclusive quarentena. Só para diagnóstico.
    Diagnostic,
}

impl fmt::Debug for Scope<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Only(_) => "Only",
            Self::Diagnostic => "Diagnostic",
        })
    }
}

/// Uma busca.
#[derive(Debug)]
pub struct Query<'a> {
    pub epoch: EpochId,
    pub role: Role,
    pub vector: &'a [f32],
    /// Quantos devolver.
    pub k: usize,
    /// Distância mínima, em passos, entre dois achados da mesma trajetória.
    /// Sem isto, os dez mais parecidos costumam ser o mesmo instante dez vezes.
    pub min_gap: u32,
    /// Versão do catálogo que o leitor está usando.
    pub snapshot: Lsn,
    /// Aceita responder com o índice atrasado. A resposta avisa.
    pub allow_stale: bool,
    pub scope: Scope<'a>,
}

/// A resposta, com o que é preciso para confiar nela.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchResult {
    pub epoch: EpochId,
    pub role: Role,
    pub metric: Metric,
    /// Versão que foi vista. Menor que a pedida só com `allow_stale`.
    pub at: Lsn,
    /// Falso se o índice estava atrasado ou se não conseguiu ler algum bloco
    /// ([`VectorIndex::unread`]): pode faltar passo.
    pub complete: bool,
    /// Falso em busca com índice aproximado, que ainda não existe.
    pub exact: bool,
    /// De quantos em quantos passos o índice guarda um.
    pub step_stride: u32,
    /// Vetores na coleção, e quantos puderam concorrer.
    pub scanned: u64,
    pub admitted: u64,
    /// Do mais próximo para o mais distante. Empate: trajetória, passo, vetor.
    pub hits: Vec<Hit>,
}

/// O índice inteiro. Clonar é barato e dá um retrato: os clones dividem as
/// páginas, e a escrita em um não aparece no outro.
#[derive(Debug, Clone)]
pub struct VectorIndex {
    options: IndexOptions,
    collections: BTreeMap<(EpochId, Role), Collection>,
    at: Lsn,
    /// Antes desta versão falta o que já saiu da memória.
    oldest: Lsn,
    unread: Vec<Unread>,
}

impl VectorIndex {
    pub fn new(options: IndexOptions) -> Result<Self> {
        if options.step_stride == 0 || options.threads == 0 {
            return Err(Error::Invalid(
                "index.step_stride e index.threads precisam ser ao menos 1".into(),
            ));
        }
        Ok(Self {
            options,
            collections: BTreeMap::new(),
            at: Lsn::ZERO,
            oldest: Lsn::ZERO,
            unread: Vec::new(),
        })
    }

    /// Último evento do log que este índice já viu.
    pub fn at(&self) -> Lsn {
        self.at
    }

    /// Diz que tudo até `lsn` já foi aplicado. Nunca recua.
    pub fn advance(&mut self, lsn: Lsn) {
        self.at = self.at.max(lsn);
    }

    /// Vetores guardados, em todas as coleções.
    pub fn len(&self) -> usize {
        self.collections.values().map(Collection::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes de vetores em memória. A identificação soma 36 bytes por vetor.
    pub fn vector_bytes(&self) -> usize {
        self.collections
            .values()
            .map(Collection::vector_bytes)
            .sum()
    }

    /// Cria a coleção de uma época e papel. Repetir com o mesmo contrato não é erro.
    pub fn open_space(&mut self, epoch: EpochId, role: Role, spec: &EpochSpec) -> Result<()> {
        spec.validate()?;
        match self.collections.get(&(epoch, role)) {
            Some(c) if c.same_space(spec) => Ok(()),
            Some(_) => Err(Error::Conflict(format!(
                "a época {epoch} ({role}) já tem uma coleção com outro contrato"
            ))),
            None => {
                self.collections
                    .insert((epoch, role), Collection::new(spec));
                Ok(())
            }
        }
    }

    /// Põe os resumos de um bloco confirmado em `born`. Entra inteiro ou nada, e
    /// devolve quantos vetores entraram.
    ///
    /// Buraco de captura não entra, nem passo fora de `step_stride`. Um evento já
    /// visto ([`Self::at`]) é ignorado: reaplicar o log não duplica.
    pub fn insert_block(&mut self, born: Lsn, block: &BlockRef, steps: &[StepData]) -> Result<u64> {
        let stride = self.options.step_stride;
        let seen = born <= self.at;
        let c = self.collection_mut(block.epoch, block.role)?;
        if seen {
            return Ok(0);
        }
        c.insert(born, block, steps, stride)
    }

    /// Tira passos das versões de `at` em diante. As anteriores continuam vendo.
    pub fn retire(
        &mut self,
        at: Lsn,
        epoch: EpochId,
        role: Role,
        trajectory: TrajectoryId,
        steps: Range<u32>,
    ) -> Result<u64> {
        Ok(self
            .collection_mut(epoch, role)?
            .retire(at, trajectory, &steps))
    }

    /// Apaga uma trajetória da memória, em todas as épocas e versões.
    ///
    /// Um clone feito antes continua com os vetores até ser descartado: quem
    /// apaga dado de pessoa precisa soltar os retratos antigos.
    pub fn erase(&mut self, trajectory: TrajectoryId) -> u64 {
        self.collections
            .values_mut()
            .map(|c| c.keep(|r| r.trajectory != trajectory))
            .sum()
    }

    /// Solta a memória do que nenhuma versão a partir de `oldest` enxerga. Buscar em
    /// versão anterior passa a dar erro.
    pub fn prune(&mut self, oldest: Lsn) -> u64 {
        self.oldest = self.oldest.max(oldest.min(self.at));
        self.collections
            .values_mut()
            .map(|c| c.keep(|r| r.retired > oldest))
            .sum()
    }

    /// Os `k` estados mais próximos. Ver [`Query`].
    pub fn search(&self, q: &Query<'_>) -> Result<SearchResult> {
        let c = self
            .collections
            .get(&(q.epoch, q.role))
            .ok_or_else(|| self.unknown(q.epoch, q.role))?;
        if q.vector.len() != c.dim {
            return Err(Error::SpaceMismatch(format!(
                "a consulta tem {} números, e a época {} tem {}",
                q.vector.len(),
                q.epoch,
                c.dim
            )));
        }
        if q.vector.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite("vetor da consulta".into()));
        }
        if c.metric == Metric::Cosine && q.vector.iter().all(|x| *x == 0.0) {
            return Err(Error::Invalid(
                "um vetor nulo não tem direção para comparar".into(),
            ));
        }
        if q.k == 0 || q.k > MAX_K {
            return Err(Error::Invalid(format!("k precisa estar entre 1 e {MAX_K}")));
        }
        let up_to_date = self.at >= q.snapshot;
        if !up_to_date && !q.allow_stale {
            return Err(Error::Stale {
                at: self.at,
                wanted: q.snapshot,
            });
        }
        let at = q.snapshot.min(self.at);
        if at < self.oldest {
            return Err(Error::NotFound(format!(
                "o índice só responde da versão {} em diante, e a pedida é a {at}",
                self.oldest
            )));
        }
        let missing =
            |u: &Unread| (u.track.epoch, u.track.role) == (q.epoch, q.role) && u.born <= at;
        let complete = up_to_date && !self.unread.iter().any(missing);
        let found = search::run(
            c,
            q.vector,
            q.k,
            q.min_gap,
            at,
            &q.scope,
            self.options.threads,
        );
        Ok(SearchResult {
            epoch: q.epoch,
            role: q.role,
            metric: c.metric,
            at,
            complete,
            exact: true,
            step_stride: self.options.step_stride,
            scanned: c.len() as u64,
            admitted: found.admitted,
            hits: found.hits,
        })
    }

    fn collection_mut(&mut self, epoch: EpochId, role: Role) -> Result<&mut Collection> {
        if !self.collections.contains_key(&(epoch, role)) {
            return Err(self.unknown(epoch, role));
        }
        Ok(self
            .collections
            .get_mut(&(epoch, role))
            .expect("acabou de ser vista"))
    }

    fn unknown(&self, epoch: EpochId, role: Role) -> Error {
        let same_epoch: Vec<&str> = self
            .collections
            .keys()
            .filter(|(e, _)| *e == epoch)
            .map(|(_, r)| r.name())
            .collect();
        if same_epoch.is_empty() {
            Error::NotFound(format!("a época {epoch} não está no índice"))
        } else {
            Error::SpaceMismatch(format!(
                "a época {epoch} não tem o papel {role}; tem {}",
                same_epoch.join(", ")
            ))
        }
    }
}
