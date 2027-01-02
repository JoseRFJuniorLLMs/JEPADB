//! O vigia de colapso.
//!
//! Ele **puxa**: procura no catálogo os segmentos ainda não avaliados, lê os
//! blocos deles e grava a decisão como mais um evento. A escrita não sabe que ele
//! existe, então não espera por ele; e se ele parar, ou o processo cair, nada se
//! perde: os segmentos continuam `unknown`, fora do replay, até ele voltar.
//!
//! Uma janela é de uma fonte, e pode juntar muitas trajetórias dela. Fontes que
//! param com menos do que se mede sozinho, como um vídeo curto cada uma, somam-se
//! umas às outras (`short.rs`).

mod hand;
mod patrol;
mod rules;
mod short;
mod window;
mod worker;

pub use hand::{check_reference, reassess, set_baseline, set_health};
pub use patrol::{Wait, Waiting, Watchdog, WatchdogReport};
pub use rules::{
    judge_global, judge_reference, judge_source, Verdict, WatchdogConfig, WATCHDOG_VERSION,
};
pub use window::{effective_rank, Window};
pub use worker::{WatchdogStatus, WatchdogWorker};
