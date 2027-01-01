//! Relógio que só anda quando o teste manda, e que pode recuar.

use jepa_types::io::Clock;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::SeqCst};
use std::sync::Arc;

#[derive(Debug, Default)]
struct Hands {
    mono: AtomicU64,
    /// Diferença entre a hora de parede e o tempo contínuo.
    skew: AtomicI64,
}

/// Clonar dá outro punho para o mesmo relógio.
#[derive(Debug, Clone)]
pub struct SimClock(Arc<Hands>);

/// 1º de janeiro de 2027, 00:00 UTC.
const START_US: i64 = 1_798_761_600_000_000;

impl Default for SimClock {
    fn default() -> Self {
        let h = Hands::default();
        h.skew.store(START_US, SeqCst);
        Self(Arc::new(h))
    }
}

impl SimClock {
    pub fn advance_us(&self, us: u64) {
        self.0.mono.fetch_add(us, SeqCst);
    }

    /// Mexe só na hora de parede, para a frente ou para trás, como um acerto de
    /// NTP ou alguém que troca a data do servidor.
    pub fn shift_wall_us(&self, us: i64) {
        self.0.skew.fetch_add(us, SeqCst);
    }
}

impl Clock for SimClock {
    fn wall_us(&self) -> i64 {
        self.0.skew.load(SeqCst) + self.mono_us() as i64
    }

    fn mono_us(&self) -> u64 {
        self.0.mono.load(SeqCst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_parede_recua_e_o_tempo_continuo_nao() {
        let c = SimClock::default();
        let (w, m) = (c.wall_us(), c.mono_us());
        c.advance_us(10);
        c.shift_wall_us(-1000);
        assert_eq!(c.wall_us(), w - 990);
        assert_eq!(c.mono_us(), m + 10);
    }
}
