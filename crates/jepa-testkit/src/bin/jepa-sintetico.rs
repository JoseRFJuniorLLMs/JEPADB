//! Grava um mundo sintético em arquivos simples, para usar fora do banco.
//!
//! ```text
//! cargo run --release -p jepa-testkit --bin jepa-sintetico -- PASTA --semente 1
//! ```
//!
//! Sai `z.f32` (passos × *patches* × dimensão), `acao.f32` (a ação que **sai** de
//! cada passo; zeros no último da trajetória), `inicio.u32` (primeiro passo de cada
//! trajetória, mais o total no fim), `verdade.u8` (bits 0 a 2: 1 + tipo do objeto
//! tocado ao chegar ao passo; bit 3: fonte com ruído), `etapa.u8` (por trajetória)
//! e `mundo.json`. Tudo little-endian.

use jepa_testkit::{World, WorldSpec, ACTION_DIM};
use std::error::Error;
use std::fs::{create_dir_all, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::str::FromStr;

const HELP: &str =
    "uso: jepa-sintetico PASTA [--semente N] [--trajetorias N] [--lado N] [--dim N] \
[--passos-min N] [--passos-max N] [--procura F] [--vazias F] [--ruido F] [--etapas N]";

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().filter(|a| !a.starts_with('-')).ok_or(HELP)?);
    let (mut spec, mut seed) = (WorldSpec::default(), 1u64);
    while let Some(name) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("falta o valor de {name}\n{HELP}"))?;
        fn num<T: FromStr>(name: &str, v: &str) -> Result<T, String> {
            v.parse().map_err(|_| format!("{name}: '{v}' não serve"))
        }
        match name.as_str() {
            "--semente" => seed = num(&name, &value)?,
            "--trajetorias" => spec.trajectories = num(&name, &value)?,
            "--lado" => spec.grid = (num(&name, &value)?, num(&name, &value)?),
            "--dim" => spec.latent_dim = num(&name, &value)?,
            "--passos-min" => spec.steps.0 = num(&name, &value)?,
            "--passos-max" => spec.steps.1 = num(&name, &value)?,
            "--procura" => spec.seek = num(&name, &value)?,
            "--vazias" => spec.empty = num(&name, &value)?,
            "--ruido" => spec.noisy = num(&name, &value)?,
            "--etapas" => spec.stages = num(&name, &value)?,
            _ => return Err(format!("opção desconhecida: {name}\n{HELP}").into()),
        }
    }

    create_dir_all(&dir)?;
    let open = |n: &str| File::create(dir.join(n)).map(BufWriter::new);
    let (mut z, mut a, mut t, mut v, mut e) = (
        open("z.f32")?,
        open("acao.f32")?,
        open("inicio.u32")?,
        open("verdade.u8")?,
        open("etapa.u8")?,
    );
    let world = World::new(spec.clone(), seed);
    let mut total = 0u32;
    for tr in world.all() {
        t.write_all(&total.to_le_bytes())?;
        e.write_all(&[tr.stage as u8])?;
        total += tr.steps.len() as u32;
        for (i, s) in tr.steps.iter().enumerate() {
            for x in &s.latents {
                z.write_all(&x.to_le_bytes())?;
            }
            let out = tr
                .steps
                .get(i + 1)
                .and_then(|n| n.action_in)
                .unwrap_or([0.0; ACTION_DIM]);
            for x in out {
                a.write_all(&x.to_le_bytes())?;
            }
            let contact = s.truth.contact.map_or(0, |k| k as u8 + 1);
            v.write_all(&[contact | u8::from(s.truth.noisy) << 3])?;
        }
    }
    t.write_all(&total.to_le_bytes())?;
    for mut f in [z, a, t, v, e] {
        f.flush()?;
    }
    std::fs::write(
        dir.join("mundo.json"),
        format!(
            "{{\"semente\": {seed}, \"passos\": {total}, \"trajetorias\": {}, \"grade\": [{}, {}], \"dim\": {}, \
             \"acao\": {ACTION_DIM}, \"procura\": {}, \"vazias\": {}, \"ruido\": {}, \"patches_com_ruido\": {}, \
             \"etapas\": {}, \"versao\": \"{}\"}}\n",
            spec.trajectories,
            spec.grid.0,
            spec.grid.1,
            spec.latent_dim,
            spec.seek,
            spec.empty,
            spec.noisy,
            (world.patches() as f64 * spec.noisy_patches).ceil(),
            spec.stages,
            env!("CARGO_PKG_VERSION"),
        ),
    )?;
    Ok(())
}
