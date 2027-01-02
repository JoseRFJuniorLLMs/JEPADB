//! O banco: junta o log, as chaves, o catálogo e os arquivos.
//!
//! Há **um** ponto de commit, o log. A ordem de toda escrita é *arquivo primeiro,
//! evento depois*:
//!
//! 1. o bloco vai para o shard, e o shard é sincronizado;
//! 2. um registro do log nomeia o bloco, e o log é sincronizado;
//! 3. só então o bloco aparece no retrato, e quem pediu recebe "gravado".
//!
//! Uma queda entre 1 e 2 deixa bytes que ninguém nomeou, e eles não existem. Não
//! há queda que deixe um nome sem os bytes.
//!
//! ```
//! # use jepa_engine::{Engine, NewBlock, Options};
//! # use jepa_format::{BlockBuilder, BlockSpec};
//! # use jepa_types::*;
//! # use jepa_catalog::{Actor, EpochCheck, Event, Metrics, Origin, Reasons, SourceSpec, TrajectorySpec};
//! # fn main() -> Result<()> {
//! # let dir = tempfile::tempdir().unwrap();
//! let (db, _) = Engine::open(io::Env::os(), dir.path(), Options::default())?;
//!
//! let encoder = EncoderId { weights_sha256: [1; 32], license: "MIT".into(), ema_of: None };
//! let space = EpochSpec {
//!     context_encoder: encoder.clone(),
//!     target_encoder: encoder,
//!     preprocess_sha256: [2; 32],
//!     normalization: Normalization::None,
//!     latent_dim: 4,
//!     grid: (1, 2),
//!     tubelet: (1, 16, 16),
//!     dtype: Dtype::F32,
//!     metric: Metric::Cosine,
//!     lossy_allowed: false,
//! };
//! // Um registro só: a época, a câmera, a trajetória e quem escreve nela.
//! let (epoch, trajectory, writer_token) = db.update(|d| {
//!     let epoch = d.epoch("v-jepa", &space)?;
//!     // Uma época só recebe blocos depois de conferida. Quem confere é o vigia,
//!     // do `jepa-ingest`; aqui, uma pessoa responde por ela.
//!     d.push(Event::EpochChecked(EpochCheck {
//!         epoch,
//!         passed: true,
//!         reasons: Reasons::default(),
//!         references: vec![(Role::Shared, Metrics::default())],
//!         actor: Actor::Person("exemplo".into()),
//!         note: String::new(),
//!     }))?;
//!     let source = d.source(&SourceSpec {
//!         name: "camera-04".into(),
//!         domain: "rua".into(),
//!         without_people: true,
//!     })?;
//!     let t = d.trajectory(&TrajectorySpec {
//!         source,
//!         key: "trajeto-17".into(),
//!         origin: Origin::Observed,
//!         media: None,
//!     })?;
//!     Ok((epoch, t, d.writer(t)?))
//! })?;
//!
//! let mut b = BlockBuilder::new(BlockSpec {
//!     trajectory,
//!     ..BlockSpec::new(epoch, &space, Role::Shared)
//! })?;
//! # let patches: Vec<u8> = (1..=8).flat_map(|x| (x as f32).to_le_bytes()).collect();
//! b.push(&StepInput { ts_capture_us: 10, patches, absent: vec![false; 2], ..StepInput::default() })?;
//! let done = db.commit(vec![NewBlock { block: b.finish()?, writer_token }]).remove(0)?;
//!
//! // Daqui em diante uma queda de energia não leva mais este passo.
//! let steps = db.read_steps(&done.block, 0..1, Want::ALL)?;
//! assert_eq!(steps[0].ts_capture_us, 10);
//! assert!(db.verify()?.is_ok());
//! # Ok(()) }
//! ```

mod backup;
mod checkpoint;
mod compact;
mod engine;
mod identity;
mod verify;

pub use backup::Backup;
pub use compact::Compacted;
pub use engine::{Committed, Engine, NewBlock, OpenReport, Options};
pub use verify::{Problem, VerifyReport};
