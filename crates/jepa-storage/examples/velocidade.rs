//! Mede gravação e leitura de blocos no disco desta máquina.
//!
//! `cargo run --release -p jepa-storage --example velocidade -- <pasta> [blocos]`
//!
//! O bloco é o de referência da SPEC-003: 16 passos de 256 *patches* de 1.024
//! números em 2 bytes, perto de 8,4 MB. A pasta é criada, e apagada no fim.

use jepa_format::{Block, BlockBuilder, BlockSpec, EncodedBlock};
use jepa_storage::{Options, Storage};
use jepa_types::{
    BlockAddr, BlockId, BundleId, Dtype, Env, EpochId, Role, StepInput, TrajectoryId, Want,
};
use std::path::PathBuf;
use std::time::Instant;

type Saida<T> = Result<T, Box<dyn std::error::Error>>;

const PASSOS: u32 = 16;
const PATCHES: usize = 256;
const DIM: usize = 1024;

/// Números sem repetição, que nenhum disco comprime nem acha iguais.
fn bloco(n: u32) -> Saida<EncodedBlock> {
    let mut b = BlockBuilder::new(BlockSpec {
        block: BlockId::new(i64::from(n), [n as u8; 10]),
        trajectory: TrajectoryId(1),
        first_step: n * PASSOS,
        epoch: EpochId(1),
        bundle: BundleId(1),
        role: Role::Shared,
        dtype: Dtype::Bf16,
        latent_dim: DIM as u32,
        grid: (16, 16),
        scene_count: 1,
        action_dim: 0,
        proprio_dim: 0,
        non_finite: Default::default(),
        gap_before: false,
    })?;
    let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(n);
    for t in 0..PASSOS {
        let mut patches = Vec::with_capacity(PATCHES * DIM * 2);
        while patches.len() < PATCHES * DIM * 2 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // Sem o bit alto do expoente não há infinito nem NaN.
            patches.extend((x & 0xbfff_bfff_bfff_bfff).to_le_bytes());
        }
        b.push(&StepInput {
            ts_capture_us: i64::from(n * PASSOS + t),
            patches,
            ..StepInput::default()
        })?;
    }
    Ok(b.finish()?)
}

/// Mediana, 99 % e maior, em milissegundos.
fn resumo(mut us: Vec<f64>) -> String {
    us.sort_by(f64::total_cmp);
    let em = |q: f64| us[((us.len() - 1) as f64 * q) as usize] / 1000.0;
    format!(
        "mediana {:.2} ms, 99 % {:.2} ms, maior {:.2} ms",
        em(0.5),
        em(0.99),
        em(1.0)
    )
}

fn cronometra<T>(mut f: impl FnMut() -> Saida<T>) -> Saida<(T, f64)> {
    let t = Instant::now();
    let r = f()?;
    Ok((r, t.elapsed().as_secs_f64() * 1e6))
}

fn main() -> Saida<()> {
    let mut args = std::env::args().skip(1);
    let pasta = PathBuf::from(args.next().ok_or("diga a pasta")?);
    let n: u32 = args.next().map_or(Ok(200), |a| a.parse())?;
    if pasta.exists() {
        return Err("a pasta já existe; diga uma nova".into());
    }

    let (blocos, us) = cronometra(|| (0..n).map(bloco).collect::<Saida<Vec<_>>>())?;
    let total: u64 = blocos.iter().map(|b| b.bytes().len() as u64).sum();
    let mbs = |bytes: u64, us: f64| bytes as f64 / us;
    println!("{n} blocos, {:.0} MB", total as f64 / 1e6);
    println!(
        "montar (com os números ao acaso): {:.0} MB/s",
        mbs(total, us)
    );

    let s = Storage::open(Env::os(), &pasta, Options::default())?;
    let mut w = s.writer()?;
    let mut addrs: Vec<BlockAddr> = Vec::new();
    for grupo in [1usize, 8] {
        let mut us = Vec::new();
        for g in blocos.chunks(grupo) {
            let (a, t) = cronometra(|| {
                g.iter().try_for_each(|b| w.append(b))?;
                Ok(w.sync()?)
            })?;
            us.push(t);
            addrs.extend(a);
        }
        let soma = us.iter().sum();
        println!(
            "gravar e sincronizar, grupo de {grupo}: {:.0} MB/s; {}",
            mbs(total, soma),
            resumo(us)
        );
    }

    // Se não puder, mede a memória do sistema, e diz.
    let solto = std::fs::write("/proc/sys/vm/drop_caches", "3").is_ok();
    println!(
        "cache do sistema solto antes de ler: {}",
        if solto { "sim" } else { "não" }
    );
    let (frios, resto) = addrs.split_at(n as usize);
    let mede =
        |addrs: &[BlockAddr], f: &dyn Fn(&BlockAddr, usize) -> Saida<Block>| -> Saida<Vec<f64>> {
            // Salteado, para a leitura antecipada do sistema não ajudar.
            let salto = addrs.len() / 2 + 1;
            (0..addrs.len())
                .map(|i| Ok(cronometra(|| f(&addrs[i * salto % addrs.len()], i % 16))?.1))
                .collect()
        };
    let us = mede(frios, &|a, i| {
        Ok(s.read_steps(a, i..i + 1, Want::ALL, None)?)
    })?;
    println!("ler um passo (512 KiB), primeira vez: {}", resumo(us));
    let us = mede(frios, &|a, i| {
        Ok(s.read_steps(a, i..i + 1, Want::ALL, None)?)
    })?;
    println!("ler um passo, de novo: {}", resumo(us));
    let us = mede(resto, &|a, _| Ok(s.read_block(a, None)?))?;
    println!(
        "ler o bloco inteiro, primeira vez: {:.0} MB/s; {}",
        mbs(total, us.iter().sum()),
        resumo(us)
    );
    let us = mede(resto, &|a, _| Ok(s.read_block(a, None)?))?;
    println!(
        "ler o bloco inteiro, de novo: {:.0} MB/s; {}",
        mbs(total, us.iter().sum()),
        resumo(us)
    );
    w.close()?;
    drop(s);
    std::fs::remove_dir_all(&pasta)?;
    Ok(())
}
