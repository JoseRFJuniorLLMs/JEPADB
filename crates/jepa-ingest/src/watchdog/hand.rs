//! O que uma pessoa pede ao vigia. Tudo fica registrado com quem e por quê, e a
//! decisão anterior continua no histórico.

use super::patrol::{Watchdog, WatchdogReport};
use super::rules::{judge_reference, WatchdogConfig, WATCHDOG_VERSION};
use super::window::Window;
use crate::store::Store;
use jepa_catalog::{
    Actor, Baseline, Decision, Epoch, EpochCheck, Event, Health, Reason, Reasons, SourceId,
    StepRange,
};
use jepa_format::num::{first_non_finite, to_f32};
use jepa_types::io::Clock;
use jepa_types::{EpochId, EpochSpec, Error, Result, Role, StepInput};

/// Passa uma época nova pelo conjunto de referência: o que o *encoder* deu para
/// ele, em cada papel. Só depois de aprovada ela recebe escrita, e as medidas daqui
/// são a primeira linha de base dela.
///
/// Devolve a conferência, aprovada ou não; gravar é com quem chama.
pub fn check_reference(
    config: &WatchdogConfig,
    epoch: &Epoch,
    references: &[(Role, Vec<StepInput>)],
) -> Result<EpochCheck> {
    if references.is_empty() {
        return Err(Error::Invalid("conjunto de referência vazio".into()));
    }
    let spec = &epoch.spec;
    let dim = spec.latent_dim as usize;
    let mut check = EpochCheck {
        epoch: epoch.id,
        passed: true,
        reasons: Reasons::default(),
        references: Vec::new(),
        actor: Actor::Watchdog(WATCHDOG_VERSION),
        note: String::new(),
    };
    for (role, steps) in references {
        let mut w = Window::new(
            dim,
            spec.num_patches() as usize,
            config.patches_per_step,
            config.window_for(dim),
            config.repeat_tolerance,
            epoch.id.0 as u64,
        );
        for s in steps {
            let (z, absent, bad) = decode(spec, s)?;
            w.add_non_finite(bad);
            w.cut();
            w.push(z, absent);
        }
        let m = w.metrics(config.min_samples(dim));
        let v = judge_reference(config, dim, &m);
        for r in v.reasons.iter().filter(|r| *r != Reason::Passed) {
            check.reasons.add(r);
        }
        if v.to != Health::Healthy {
            check.passed = false;
            check.note += &format!("{role}: {m:?}; ");
        }
        check.references.push((*role, m));
    }
    if check.passed {
        check.reasons.add(Reason::Passed);
    }
    Ok(check)
}

/// Um passo do cliente em `f32`; vetor não finito vira ausente e é contado.
fn decode(spec: &EpochSpec, s: &StepInput) -> Result<(Vec<f32>, Vec<bool>, u64)> {
    let patches = spec.num_patches() as usize;
    if s.patches.len() != spec.step_bytes() || !(s.absent.is_empty() || s.absent.len() == patches) {
        return Err(Error::Invalid(format!(
            "passo de referência com {} bytes e {} marcas; a época pede {} e {patches}",
            s.patches.len(),
            s.absent.len(),
            spec.step_bytes()
        )));
    }
    let mut absent = s.absent.clone();
    absent.resize(patches, false);
    let mut bad = 0;
    for (v, gone) in s.patches.chunks_exact(spec.vector_bytes()).zip(&mut absent) {
        if !*gone && first_non_finite(v, spec.dtype).is_some() {
            *gone = true;
            bad += 1;
        }
    }
    let mut z = vec![0.0; patches * spec.latent_dim as usize];
    to_f32(&s.patches, spec.dtype, &mut z);
    Ok((z, absent, bad))
}

/// Muda a saúde à mão. Daí em diante o vigia não mexe nestes passos, a não ser
/// que a mudança seja para [`Health::Recovering`], que é devolvê-los a ele.
pub fn set_health(
    store: &dyn Store,
    clock: &dyn Clock,
    ranges: Vec<StepRange>,
    to: Health,
    person: &str,
    why: &str,
) -> Result<()> {
    signed(person, why)?;
    let ev = Event::Health(Decision {
        to,
        reasons: Reasons::default().with(Reason::Manual),
        source: None,
        metrics: None,
        baseline: None,
        score: 1.0,
        confidence: 1.0,
        actor: Actor::Person(person.to_owned()),
        note: why.to_owned(),
        at_us: clock.wall_us(),
        ranges,
    });
    store.update(&mut |d| d.push(ev.clone()))
}

/// Troca a linha de base de uma fonte, ou a da época. O que já foi avaliado fica
/// como está até alguém chamar [`reassess`].
pub fn set_baseline(
    store: &dyn Store,
    (epoch, role): (EpochId, Role),
    source: Option<SourceId>,
    baseline: Baseline,
    person: &str,
) -> Result<()> {
    signed(person, "troca da linha de base")?;
    let ev = Event::BaselineSet {
        epoch,
        role,
        source,
        baseline,
        actor: Actor::Person(person.to_owned()),
    };
    store.update(&mut |d| d.push(ev.clone()))
}

/// Avalia de novo os passos de uma fonte que o vigia tinha por suspeitos ou em
/// quarentena: depois de trocar a linha de base, ou com uma regra nova. Os que
/// estavam em quarentena passam por [`Health::Recovering`].
pub fn reassess(
    watchdog: &Watchdog,
    store: &dyn Store,
    clock: &dyn Clock,
    (epoch, role): (EpochId, Role),
    source: SourceId,
    person: &str,
    why: &str,
) -> Result<WatchdogReport> {
    signed(person, why)?;
    let snap = store.snapshot();
    let of = |health| -> Vec<StepRange> {
        snap.segments(epoch, role)
            .filter(|g| g.source() == source && g.segment.health == health)
            .filter(|g| {
                let last = g.segment.decisions.last();
                let last = last.and_then(|at| snap.decision(*at));
                last.is_some_and(|d| matches!(d.actor, Actor::Watchdog(_)))
            })
            .map(|g| g.range())
            .collect()
    };
    let (suspect, quarantined) = (of(Health::Suspect), of(Health::Quarantined));
    if !quarantined.is_empty() {
        set_health(store, clock, quarantined, Health::Recovering, person, why)?;
    }
    let again = watchdog.again(store, (epoch, role), source, suspect)?;
    let back = watchdog.run_once(store)?;
    Ok(WatchdogReport {
        windows: again.windows + back.windows,
        global_windows: back.global_windows,
        decisions: again.decisions + back.decisions,
        pending_steps: back.pending_steps,
    })
}

fn signed(person: &str, why: &str) -> Result<()> {
    if person.trim().is_empty() || why.trim().is_empty() {
        return Err(Error::Invalid("diga quem mudou e por quê".into()));
    }
    Ok(())
}
