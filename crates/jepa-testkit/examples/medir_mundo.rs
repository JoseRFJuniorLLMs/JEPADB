//! Quantos contatos o mundo tem, conforme `seek` e `empty`.
use jepa_testkit::{World, WorldSpec};

fn main() {
    for (seek, empty) in [
        (0.0, 0.0),
        (0.15, 0.0),
        (0.5, 0.0),
        (1.0, 0.0),
        (0.15, 0.8),
        (0.15, 0.9),
    ] {
        let spec = WorldSpec {
            seek,
            empty,
            trajectories: 1500,
            ..WorldSpec::default()
        };
        let all = World::new(spec, 5).all();
        let steps: usize = all.iter().map(|t| t.steps.len()).sum();
        let mut kinds = [0usize; 4];
        for k in all
            .iter()
            .flat_map(|t| &t.steps)
            .filter_map(|s| s.truth.contact)
        {
            kinds[k as usize] += 1;
        }
        let pct = |n: usize| 100.0 * n as f64 / steps as f64;
        println!(
            "seek {seek:.2}, vazias {empty:.1}: {steps} passos, contato {:.2} % {:.2?}",
            pct(kinds.iter().sum()),
            kinds.map(pct)
        );
    }
}
