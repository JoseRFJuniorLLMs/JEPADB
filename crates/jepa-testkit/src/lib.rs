//! Ferramentas de teste do JEPADB: dado sintético com resposta conhecida e uma
//! máquina que falha de propósito.
//!
//! - [`Machine`], [`SimDisk`] e [`SimClock`]: disco e relógio simulados, que entram
//!   no código de produção por `jepa_types::io`.
//! - [`crash_everywhere`]: derruba um trabalho em cada operação de disco e cobra o
//!   que ele confirmou.
//! - [`World`]: passos, ações, contatos raros e ruído impossível de prever, com a
//!   resposta certa de cada passo.
//! - [`Rng`]: sorteio que se repete pela semente.
//!
//! Esta crate só entra como `dev-dependency`. Nada dela vai para o binário que se
//! entrega, fora o comando que gera dado sintético.

mod clock;
mod crash;
mod disk;
mod rng;
mod world;

pub use clock::SimClock;
pub use crash::{crash_everywhere, CrashFailure, CrashPlan, CrashReport, Machine};
pub use disk::{Crash, Damage, Fault, Faults, SimDisk};
pub use rng::Rng;
pub use world::{to_bytes, Kind, Truth, World, WorldSpec, WorldStep, WorldTrajectory, ACTION_DIM};
