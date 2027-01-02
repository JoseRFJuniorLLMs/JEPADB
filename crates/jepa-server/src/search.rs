//! Achar estados parecidos e trazer o que veio depois de cada um (SPEC-012).

use crate::api::{self, Hash, Precision, Signals};
use crate::arrow::{arrow_error, fixed, float_item, list, Shape};
use crate::db::{lock, shape_metadata, track, Database};
use crate::pool::{Pool, Sheet};
use crate::windows::Tensors;
use arrow_array::{
    ArrayRef, Float32Array, Float64Array, RecordBatch, StringArray, UInt32Array, UInt64Array,
};
use arrow_buffer::Buffer;
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use jepa_catalog::{SegmentView, Signal, SignalKey, Snapshot, SourceId};
use jepa_engine::Engine;
use jepa_index_vector::{Allowed, Hit, Query, Scope, SearchResult, Stop, VectorIndex};
use jepa_replay::{signals_in, SpaceKey};
use jepa_types::{BlockReader, BlockRef, Error, Result, Role, StepData, TrajectoryId, Want};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap};
use std::ops::Range;
use std::sync::{Arc, Mutex, TryLockError};

/// Pede os estados mais parecidos com um vetor, e os passos que vieram depois.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Search {
    pub epoch: u32,
    #[serde(default)]
    pub role: Option<String>,
    /// O *hash* dos pesos que deram o vetor. O do modelo errado tem a mesma forma, e
    /// acharia vizinhos sem sentido.
    pub weights_sha256: Hash,
    /// Um vetor de resumo, no espaço da época.
    pub vector: Vec<f32>,
    /// Quantos achados.
    #[serde(default = "ten")]
    pub k: u32,
    /// Passos a trazer depois de cada achado.
    #[serde(default = "sixteen")]
    pub horizon: u32,
    /// Distância mínima, em passos, entre dois achados da mesma trajetória.
    /// Ausente: o horizonte, e os trechos não se repetem.
    #[serde(default)]
    pub min_gap: Option<u32>,
    /// Só destas fontes, pelo nome. Ausente: de todas.
    #[serde(default)]
    pub sources: Option<Vec<String>>,
    /// Nada destas trajetórias: quem decide ao vivo tira a própria.
    #[serde(default)]
    pub except_trajectories: Vec<u64>,
    /// Sem eles, a resposta é pequena e, com dado em claro, cem vezes mais rápida.
    #[serde(default)]
    pub patches: bool,
    /// Traz, ao lado de cada passo, o que se mediu com esta chave.
    #[serde(default)]
    pub signals: Option<Signals>,
    #[serde(default)]
    pub precision: Precision,
    /// Mostra também quarentena, imaginado e o que ninguém avaliou.
    #[serde(default)]
    pub diagnostic: bool,
}

fn ten() -> u32 {
    10
}
fn sixteen() -> u32 {
    16
}

/// Um achado, com os passos seguintes já lidos.
#[derive(Debug, Clone, PartialEq)]
pub struct FoundRow {
    pub hit: Hit,
    /// O achado e os passos que vieram depois. Pode ter menos que o pedido.
    pub steps: Vec<StepData>,
    /// Por que o trecho acabou: `horizon`, `end`, `gap` ou `unreadable`.
    pub stop: &'static str,
    /// Uma medida por passo de `steps`. Vazio se ninguém pediu.
    pub signals: Vec<Signal>,
}

/// O nome da coluna, e de onde ela vem.
type SignalColumn = (&'static str, fn(&Signal) -> f32);

const SIGNAL_COLUMNS: [SignalColumn; 4] = [
    ("surprise", |s| s.surprise),
    ("uncertainty", |s| s.uncertainty),
    ("gain", |s| s.gain),
    ("cost", |s| s.cost),
];

/// As colunas da resposta: uma linha por achado.
#[derive(Debug, Clone)]
pub struct FoundSchema {
    tensors: Tensors,
    /// O achado e o horizonte.
    steps: usize,
    patches_per_step: usize,
    signals: bool,
    schema: SchemaRef,
}

impl FoundSchema {
    fn new(
        shape: Shape,
        steps: usize,
        patches: bool,
        signals: bool,
        metadata: HashMap<String, String>,
    ) -> Result<Self> {
        let tensors = Tensors::new(shape, steps, patches)?;
        let mut f = vec![
            Field::new("trajectory", DataType::UInt64, false),
            Field::new("first_step", DataType::UInt32, false),
            Field::new("distance", DataType::Float64, false),
            Field::new("steps", DataType::UInt32, false),
            Field::new("stop", DataType::Utf8, false),
        ];
        f.extend(tensors.fields());
        if signals {
            let column = |(name, _)| Field::new(name, list(float_item(), steps), false);
            f.extend(SIGNAL_COLUMNS.map(column));
        }
        Ok(Self {
            tensors,
            steps,
            patches_per_step: shape.patches,
            signals,
            schema: Arc::new(Schema::new_with_metadata(f, metadata)),
        })
    }

    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    pub fn row_bytes(&self) -> usize {
        self.tensors.row_bytes() + if self.signals { 16 * self.steps } else { 0 }
    }

    /// Bytes dos *patches* de uma linha. `None`: a resposta não os leva.
    fn patch_bytes(&self) -> Option<usize> {
        self.tensors.patches().then(|| self.tensors.patch_bytes())
    }

    pub fn batch(&self, rows: &[FoundRow]) -> Result<RecordBatch> {
        self.batch_with(rows, None)
    }

    /// O mesmo, com os *patches* de todas as linhas já em ordem, enchimento incluído.
    fn batch_with(&self, rows: &[FoundRow], patches: Option<Buffer>) -> Result<RecordBatch> {
        // O que falta no fim é enchimento, e `absent` diz que não há nada ali.
        let padded: Vec<Vec<StepData>> = rows
            .iter()
            .map(|r| {
                let nothing = StepData {
                    absent: vec![true; self.patches_per_step],
                    ..StepData::default()
                };
                let mut steps = r.steps.clone();
                steps.resize(self.steps, nothing);
                steps
            })
            .collect();
        let mut cols: Vec<ArrayRef> = vec![
            Arc::new(UInt64Array::from_iter_values(
                rows.iter().map(|r| r.hit.at.trajectory.0),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|r| r.hit.at.step),
            )),
            Arc::new(Float64Array::from_iter_values(
                rows.iter().map(|r| r.hit.distance),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|r| r.steps.len() as u32),
            )),
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.stop))),
        ];
        self.tensors
            .columns(padded.iter().map(|v| Ok(&v[..])), patches, &mut cols)?;
        if self.signals {
            for (_, of) in SIGNAL_COLUMNS {
                let mut v: Vec<f32> = Vec::with_capacity(rows.len() * self.steps);
                for (i, r) in rows.iter().enumerate() {
                    v.extend(r.signals.iter().map(of));
                    v.resize((i + 1) * self.steps, f32::NAN);
                }
                let v = Arc::new(Float32Array::from(v));
                cols.push(fixed(float_item(), self.steps, v, vec![true; rows.len()])?);
            }
        }
        RecordBatch::try_new(self.schema.clone(), cols).map_err(arrow_error)
    }
}

/// Uma busca já feita, com os trechos por ler.
#[derive(Debug)]
pub struct Found {
    pub schema: FoundSchema,
    pub result: SearchResult,
    /// Quantos já foram entregues.
    next: usize,
    space: SpaceKey,
    allowed: Allowed,
    horizon: u32,
    want: Want,
    precision: Precision,
    signals: Option<SignalKey>,
    /// Segurar o retrato segura os blocos que ele cita.
    snapshot: Arc<Snapshot>,
    pool: Pool,
}

impl Database {
    /// O índice em dia, e o retrato que ele viu. A primeira busca depois de abrir o
    /// banco monta o índice, e espera por isso.
    fn current_index(&self) -> Result<(VectorIndex, Arc<Snapshot>)> {
        let mut index = self.index.lock().unwrap_or_else(|broken| {
            // Quem o segurava parou no meio: refazer é certo, aproveitar não é.
            let mut g = broken.into_inner();
            *g = VectorIndex::new(self.options().index).expect("conferidas na abertura");
            self.index.clear_poison();
            g
        });
        // Depois da trava, para nunca ser mais velho que o índice.
        let s = self.engine().snapshot();
        let done = index.catch_up(&s, self.engine().log(), self.engine())?;
        if done.removed > 0 {
            // Quem ainda busca no passado tem a própria cópia.
            index.prune(s.lsn());
        }
        Ok((index.clone(), s))
    }

    /// Tira da memória da busca o que foi apagado, sem esperar a próxima. Se ninguém
    /// buscou ainda, não há nada lá.
    pub fn refresh_index(&self) -> Result<()> {
        if lock(&self.index).is_empty() {
            return Ok(());
        }
        self.current_index().map(drop)
    }

    /// Para a ordem `status`. Não espera: o índice pode estar sendo montado.
    pub(crate) fn index_status(&self) -> Value {
        let index = match self.index.try_lock() {
            Ok(g) => g,
            Err(TryLockError::WouldBlock) => return json!({"state": "busy"}),
            Err(TryLockError::Poisoned(_)) => return json!({"state": "empty"}),
        };
        if index.at() == jepa_types::Lsn::ZERO {
            return json!({"state": "empty"});
        }
        let unread = index.unread();
        json!({
            "state": "ready",
            "lsn": index.at().0,
            "vectors": index.len(),
            "vector_bytes": index.vector_bytes(),
            "unread_steps": unread.iter().map(|u| u.steps.len()).sum::<usize>(),
            "first_error": unread.first().map(|u| u.error.to_string()),
        })
    }

    /// Acha os estados. Os passos de cada um se leem depois, com [`Self::next_found`].
    pub fn search(&self, o: &Search) -> Result<Found> {
        let steps = u64::from(o.k) * (u64::from(o.horizon) + 1);
        let max = self.options().max_read_steps.into();
        if steps > max {
            return Err(Error::too_large("passos em uma busca", steps, max));
        }
        let (index, s) = self.current_index()?;
        let space = self.space(&s, o.epoch, o.role.as_deref())?;
        let epoch = s.epoch_or(space.epoch)?;
        let encoder = match space.role {
            Role::Context => &epoch.spec.context_encoder,
            Role::Target | Role::Shared => &epoch.spec.target_encoder,
        };
        if encoder.weights_sha256 != o.weights_sha256.0 {
            return Err(Error::SpaceMismatch(format!(
                "o vetor não é do modelo do papel {} da época {} ({})",
                space.role, epoch.id, epoch.name
            )));
        }

        let sources = match &o.sources {
            None => None,
            Some(names) => Some(source_ids(&s, names)?),
        };
        let except: BTreeSet<TrajectoryId> = o
            .except_trajectories
            .iter()
            .map(|t| TrajectoryId(*t))
            .collect();
        let keep = |v: &SegmentView<'_>| {
            sources.as_ref().is_none_or(|ids| ids.contains(&v.source()))
                && !except.contains(&v.track.trajectory)
        };
        let allowed = if o.diagnostic {
            Allowed::diagnostic(&s, space.epoch, space.role, keep)
        } else {
            Allowed::healthy(&s, space.epoch, space.role, keep)
        };
        let result = index.search(&Query {
            epoch: space.epoch,
            role: space.role,
            vector: &o.vector,
            k: o.k as usize,
            min_gap: o.min_gap.unwrap_or(o.horizon),
            snapshot: s.lsn(),
            allow_stale: false,
            scope: Scope::Only(&|at| allowed.contains(at)),
        })?;

        let (mut action, mut proprio) = (0, 0);
        for t in result
            .hits
            .iter()
            .map(|h| h.at.trajectory)
            .collect::<BTreeSet<_>>()
        {
            // Trajetória que não se lê ainda aparece, com o trecho vazio.
            if let Ok((a, p)) = self.extras_of(&s, track(space, t)) {
                (action, proprio) = (action.max(a), proprio.max(p));
            }
        }
        let shape = Shape::new(&epoch.spec, action, proprio);
        let metadata = [
            ("jepadb.api", api::API_VERSION.to_string()),
            ("jepadb.epoch", space.epoch.0.to_string()),
            ("jepadb.role", space.role.name().to_owned()),
            ("jepadb.lsn", result.at.0.to_string()),
            ("jepadb.window", (u64::from(o.horizon) + 1).to_string()),
            ("jepadb.metric", result.metric.name().to_owned()),
            ("jepadb.complete", result.complete.to_string()),
            ("jepadb.exact", result.exact.to_string()),
            ("jepadb.step_stride", result.step_stride.to_string()),
            ("jepadb.scanned", result.scanned.to_string()),
            ("jepadb.admitted", result.admitted.to_string()),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .chain(shape_metadata(&shape, epoch.spec.grid))
        .collect();
        Ok(Found {
            schema: FoundSchema::new(
                shape,
                o.horizon as usize + 1,
                o.patches,
                o.signals.is_some(),
                metadata,
            )?,
            result,
            next: 0,
            space,
            allowed,
            horizon: o.horizon,
            want: Want {
                patches: o.patches,
                ..Want::ALL
            },
            precision: o.precision,
            signals: o.signals.as_ref().map(SignalKey::from),
            snapshot: s,
            pool: Pool::default(),
        })
    }

    /// Lê os próximos achados, até `max`. `None`: acabou.
    pub fn next_found(&self, f: &mut Found, max: usize) -> Result<Option<Vec<FoundRow>>> {
        let left = &f.result.hits[f.next..];
        if left.is_empty() {
            return Ok(None);
        }
        let hits = &left[..left.len().min(max.max(1))];
        let rows = self.in_parallel(hits.iter().collect(), |h| self.follow_hit(f, h, None))?;
        f.next += rows.len();
        Ok(Some(rows))
    }

    /// O mesmo, já em mensagens de até `per_message` achados, com os *patches*
    /// escritos direto nelas. Lê de uma vez um achado por linha de leitura, no mínimo.
    pub fn next_found_messages(
        &self,
        f: &mut Found,
        per_message: usize,
    ) -> Result<Option<Vec<RecordBatch>>> {
        let max = per_message.max(self.options().read_threads);
        let Some(size) = f.schema.patch_bytes() else {
            let Some(rows) = self.next_found(f, max)? else {
                return Ok(None);
            };
            let parts = rows.chunks(per_message).map(|r| f.schema.batch(r));
            return parts.collect::<Result<_>>().map(Some);
        };
        let left = &f.result.hits[f.next..];
        if left.is_empty() {
            return Ok(None);
        }
        let hits = &left[..left.len().min(max)];
        let parts = hits.chunks(per_message);
        let mut sheets: Vec<Sheet> = parts.map(|p| f.pool.take(p.len() * size)).collect();
        let places = sheets
            .iter_mut()
            .flat_map(|s| s.bytes_mut().chunks_exact_mut(size));
        let items = hits.iter().zip(places.map(Some)).collect();
        let rows = self.in_parallel(items, |(h, place)| self.follow_hit(f, h, place))?;
        f.next += rows.len();
        let parts = rows.chunks(per_message).zip(sheets);
        parts
            .map(|(rows, sheet)| f.schema.batch_with(rows, Some(sheet.freeze())))
            .collect::<Result<_>>()
            .map(Some)
    }

    /// Com `place`, os *patches* vão para lá, e o que sobra sai zerado.
    fn follow_hit(&self, f: &Found, hit: &Hit, place: Option<&mut [u8]>) -> Result<FoundRow> {
        let follow = |reader: &dyn BlockReader| {
            f.allowed
                .follow(&f.snapshot, reader, hit.at, f.horizon, f.want)
        };
        let read = match place {
            None => follow(self.engine()),
            Some(place) => {
                let per_step = place.len() / (f.horizon as usize + 1);
                let to = Placed {
                    engine: self.engine(),
                    first: hit.at.step,
                    per_step,
                    place: Mutex::new(place),
                };
                let read = follow(&to);
                let place = to.place.into_inner().unwrap_or_else(|e| e.into_inner());
                let read_steps = read.as_ref().map_or(0, |c| c.steps.len());
                place[read_steps * per_step..].fill(0);
                read
            }
        };
        let (steps, stop) = match read {
            Ok(c) => (
                c.steps,
                match c.stop {
                    Stop::Horizon => "horizon",
                    Stop::End => "end",
                    Stop::Gap => "gap",
                },
            ),
            // Um bloco ruim, ou apagado depois da busca, não leva os outros achados
            // junto, e não some calado.
            Err(_) => (Vec::new(), "unreadable"),
        };
        for s in &steps {
            f.precision.check(s.step_index, s.err_rel_max)?;
        }
        let signals = match &f.signals {
            Some(key) if !steps.is_empty() => signals_in(
                &f.snapshot,
                self.engine().log(),
                track(f.space, hit.at.trajectory),
                key,
                hit.at.step..hit.at.step + steps.len() as u32,
            )?,
            _ => Vec::new(),
        };
        Ok(FoundRow {
            hit: *hit,
            steps,
            stop,
            signals,
        })
    }
}

/// O motor, com os *patches* indo direto para o lugar deles na mensagem.
#[derive(Debug)]
struct Placed<'a> {
    engine: &'a Engine,
    /// O passo que vai no começo de `place`.
    first: u32,
    per_step: usize,
    place: Mutex<&'a mut [u8]>,
}

impl BlockReader for Placed<'_> {
    fn read_steps(&self, b: &BlockRef, steps: Range<u32>, want: Want) -> Result<Vec<StepData>> {
        let at = |step: u32| (step - self.first) as usize * self.per_step;
        let mut place = lock(&self.place);
        let here = &mut place[at(steps.start)..at(steps.end)];
        self.engine.read_steps_into(b, steps, want, here)
    }
}

/// As fontes pelo nome. Nome que não existe é erro: calar daria "nada parecido".
fn source_ids(s: &Snapshot, names: &[String]) -> Result<BTreeSet<SourceId>> {
    names
        .iter()
        .map(|n| {
            s.sources()
                .find(|(_, spec)| spec.name == *n)
                .map(|(id, _)| id)
                .ok_or_else(|| Error::NotFound(format!("não há fonte chamada {n}")))
        })
        .collect()
}
