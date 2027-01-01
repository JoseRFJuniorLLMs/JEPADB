//! Derrubar um trabalho em cada operação de disco, e conferir o que sobrou.
//!
//! ```
//! use jepa_testkit::{crash_everywhere, CrashPlan};
//! use jepa_types::io::{File, Fs, OpenMode};
//! use std::path::Path;
//!
//! // O trabalho devolve o que foi confirmado, mesmo quando para no meio.
//! let report = crash_everywhere(
//!     &CrashPlan::default(),
//!     |m| {
//!         let p = Path::new("/a");
//!         let mut confirmed = 0u8;
//!         if let Ok(f) = m.disk.open(p, OpenMode::Create) {
//!             for i in 0..5u8 {
//!                 let wrote = f.write_all_at(u64::from(i), &[i + 1]).and_then(|()| f.sync());
//!                 if wrote.is_err() || m.disk.sync_dir(Path::new("/")).is_err() {
//!                     break;
//!                 }
//!                 confirmed = i + 1;
//!             }
//!         }
//!         confirmed
//!     },
//!     // A máquina já foi religada: tudo o que foi confirmado tem de estar aqui.
//!     |m, confirmed| {
//!         let data = m.disk.peek(Path::new("/a")).unwrap_or_default();
//!         let ok = (0..*confirmed).all(|i| data.get(usize::from(i)) == Some(&(i + 1)));
//!         ok.then_some(()).ok_or_else(|| format!("confirmou {confirmed}, sobrou {data:?}"))
//!     },
//! )
//! .unwrap();
//! assert!(report.crashes > 20);
//! ```

use crate::clock::SimClock;
use crate::disk::{Crash, Fault, Faults, SimDisk};
use crate::rng::Rng;
use jepa_types::io::{Entropy, Env};
use std::fmt;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex};

/// Uma máquina inventada: disco, relógio e sorteio, todos da mesma semente.
#[derive(Debug, Clone)]
pub struct Machine {
    pub disk: SimDisk,
    pub clock: SimClock,
    pub seed: u64,
    entropy: Arc<SimEntropy>,
}

/// Acaso que se repete. Não serve para chave de verdade.
#[derive(Debug)]
struct SimEntropy(Mutex<Rng>);

impl Entropy for SimEntropy {
    fn fill(&self, buf: &mut [u8]) -> io::Result<()> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).fill(buf);
        Ok(())
    }
}

impl Machine {
    pub fn new(seed: u64) -> Self {
        let clock = SimClock::default();
        let mut rng = Rng::new(seed);
        let entropy = Arc::new(SimEntropy(Mutex::new(rng.fork())));
        Self {
            disk: SimDisk::new(rng, clock.clone()),
            clock,
            seed,
            entropy,
        }
    }

    /// A máquina no tipo que o código de produção recebe.
    pub fn env(&self) -> Env {
        Env {
            fs: Arc::new(self.disk.clone()),
            clock: Arc::new(self.clock.clone()),
            entropy: self.entropy.clone(),
        }
    }
}

/// O que variar em [`crash_everywhere`].
#[derive(Debug, Clone)]
pub struct CrashPlan {
    pub seed: u64,
    /// Que falha marcar em cada operação. Com `Error` e `Full` a máquina segue
    /// ligada até o trabalho acabar, e só então cai.
    pub faults: Vec<Fault>,
    pub crashes: Vec<Crash>,
    /// Quantas sementes por ponto: numa queda de energia, cada uma deixa no disco
    /// um resto diferente do que não estava garantido.
    pub variants: u64,
    /// Derruba em uma operação a cada `stride`. 1 é todas.
    pub stride: u64,
    /// Chance de leitura e escrita parciais durante o trabalho todo.
    pub short_io: f64,
    /// Derruba outra vez durante a primeira conferência, que é quem reabre o
    /// banco, e confere de novo. Depois de uma queda só do processo, falta também
    /// a energia, e confere uma terceira vez.
    pub crash_in_recovery: bool,
}

impl Default for CrashPlan {
    fn default() -> Self {
        Self {
            seed: 1,
            faults: vec![Fault::Crash],
            crashes: vec![Crash::Process, Crash::Power],
            variants: 4,
            stride: 1,
            short_io: 0.0,
            crash_in_recovery: true,
        }
    }
}

/// Quanto foi exercitado.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrashReport {
    /// Operações do trabalho sem falha nenhuma.
    pub ops: u64,
    /// Execuções com queda ou erro marcado.
    pub crashes: u64,
}

/// Um caso que deu errado, com o que é preciso para repeti-lo.
#[derive(Debug, Clone)]
pub struct CrashFailure {
    /// Operação em que a falha foi marcada; zero é a execução sem falha.
    pub op: u64,
    pub fault: Option<Fault>,
    pub crash: Crash,
    pub seed: u64,
    pub in_recovery: bool,
    pub message: String,
}

impl fmt::Display for CrashFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "operação {} ({:?}, queda {:?}, semente {}, queda na reabertura: {}): {}",
            self.op, self.fault, self.crash, self.seed, self.in_recovery, self.message
        )
    }
}

impl std::error::Error for CrashFailure {}

/// Roda `work` uma vez sem falha, para contar as operações de disco, e depois uma
/// vez para cada operação, com a falha marcada nela. Em todas religa a máquina e
/// chama `check` com o que o trabalho devolveu.
///
/// `work` devolve o que foi **confirmado** até parar: é a promessa que `check`
/// cobra. `check` reabre o banco e pode ser chamada mais de uma vez na mesma
/// máquina. Nas duas, um `panic` conta como defeito do código em teste e para tudo.
///
/// As execuções são independentes e correm em paralelo.
pub fn crash_everywhere<T: Sync + Send>(
    plan: &CrashPlan,
    work: impl Fn(&Machine) -> T + Sync,
    check: impl Fn(&Machine, &T) -> Result<(), String> + Sync,
) -> Result<CrashReport, CrashFailure> {
    let fresh = |seed| {
        let m = Machine::new(seed);
        m.disk.set_faults(Faults {
            short_io: plan.short_io,
            ..Faults::default()
        });
        m
    };
    // Com leitura e escrita parciais o número de operações muda com a semente.
    let ops = (0..plan.variants.max(1))
        .map(|v| {
            let m = fresh(plan.seed + v);
            work(&m);
            m.disk.ops()
        })
        .max()
        .unwrap_or(0);

    let mut cases: Vec<(u64, Option<Fault>, Crash, u64)> = Vec::new();
    for &crash in &plan.crashes {
        for v in 0..plan.variants.max(1) {
            cases.push((0, None, crash, plan.seed + v));
            for op in (1..=ops).step_by(plan.stride.max(1) as usize) {
                cases.extend(
                    plan.faults
                        .iter()
                        .map(|f| (op, Some(*f), crash, plan.seed + v)),
                );
            }
        }
    }

    let run = |&(op, fault, crash, seed): &(u64, Option<Fault>, Crash, u64)| {
        let m = fresh(seed);
        if let Some(f) = fault {
            m.disk.plan(op, f);
        }
        let out = work(&m);
        m.disk.power_off();
        m.disk.reboot(crash);
        m.disk.heal();
        let fail = |in_recovery, message| CrashFailure {
            op,
            fault,
            crash,
            seed,
            in_recovery,
            message,
        };
        if plan.crash_in_recovery {
            // A reabertura também grava, e também pode cair.
            let n = Rng::new(seed ^ op.rotate_left(32)).between(1, 12);
            m.disk.plan(n, Fault::Crash);
            let first = check(&m, &out);
            if m.disk.is_down() {
                m.disk.reboot(crash);
            } else {
                first.map_err(|e| fail(false, e))?;
            }
            m.disk.heal();
            check(&m, &out).map_err(|e| fail(true, e))?;
            if crash == Crash::Process {
                // Nada do que ficou só na memória do sistema pode fazer falta.
                m.disk.power_off();
                m.disk.reboot(Crash::Power);
                check(&m, &out).map_err(|e| fail(true, e))?;
            }
            return Ok(());
        }
        check(&m, &out).map_err(|e| fail(false, e))
    };

    let next = AtomicU64::new(0);
    let worst: Mutex<Option<CrashFailure>> = Mutex::new(None);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, SeqCst) as usize;
                let Some(case) = cases.get(i) else { break };
                if let Err(e) = run(case) {
                    let mut w = worst.lock().unwrap_or_else(|e| e.into_inner());
                    // Fica o ponto mais cedo: costuma ser o mais fácil de entender.
                    if w.as_ref()
                        .is_none_or(|old| (e.op, e.seed) < (old.op, old.seed))
                    {
                        *w = Some(e);
                    }
                    next.store(cases.len() as u64, SeqCst);
                }
            });
        }
    });
    match worst.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(e) => Err(e),
        None => Ok(CrashReport {
            ops,
            crashes: cases.iter().filter(|c| c.1.is_some()).count() as u64,
        }),
    }
}
