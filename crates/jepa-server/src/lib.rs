//! O servidor do JEPADB (SPEC-009): Arrow Flight para tensores, JSON para ordens.

pub mod api;
pub mod arrow;
pub mod auth;
pub mod cli;
pub mod db;
pub mod dry;
mod erase;
mod pool;
pub mod search;
pub mod service;
pub mod windows;
mod wire;
