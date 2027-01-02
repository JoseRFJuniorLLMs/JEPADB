//! O que os testes da crate dividem. O "log" aqui é um `Vec<BlockRef>`: o que
//! estiver nele foi confirmado.
#![allow(dead_code)]

use jepa_format::num::push_f32;
use jepa_format::{BlockBuilder, BlockSpec, EncodedBlock};
use jepa_storage::{BlockAddr, BlockRef, Copier, Options, Storage, Writer};
use jepa_testkit::{Machine, Rng};
use jepa_types::{
    BlockId, BundleId, Dtype, Env, EpochId, NonFinite, Result, Role, StepInput, TrajectoryId,
};
use jepa_wal::{KeyStore, TrajectoryCipher};
use std::collections::{btree_map::Entry, BTreeMap};
use std::path::Path;
use std::sync::{LazyLock, Mutex};

pub const DIR: &str = "/banco/shards";

/// Shards pequenos, para o selo e a troca de arquivo acontecerem muito.
pub fn opcoes() -> Options {
    Options {
        shard_max_bytes: 20_000,
        max_open_files: 2,
        gc_grace_s: 10,
    }
}

pub fn abre(env: Env) -> Result<Storage> {
    Storage::open(env, Path::new(DIR), opcoes())
}

/// A chave da trajetória, do `jepa-wal` de verdade e sempre a mesma.
pub fn chave(t: TrajectoryId) -> &'static TrajectoryCipher {
    static CHAVES: LazyLock<Vec<TrajectoryCipher>> = LazyLock::new(|| {
        let env = Machine::new(1).env();
        let ts: Vec<_> = (0..5).map(TrajectoryId).collect();
        let (k, _) = KeyStore::open(env, Path::new("/chaves"), [1; 16], None).unwrap();
        k.create(&ts).unwrap();
        ts.iter().map(|t| k.cipher(*t).unwrap()).collect()
    });
    &CHAVES[t.0 as usize]
}

/// Fecha um bloco cifrado. O mesmo `acaso` dá os mesmos bytes.
pub fn cifra(b: BlockBuilder, acaso: u64) -> EncodedBlock {
    let t = b.spec().trajectory;
    let entropy = Machine::new(acaso).env().entropy;
    b.finish_sealed(chave(t), &*entropy).unwrap()
}

/// O bloco de número `i`: sempre o mesmo, e diferente de todos os outros. Duas
/// épocas e dois papéis se alternam, duas das cinco trajetórias são cifradas, e o
/// tamanho varia.
pub fn bloco(i: u32) -> EncodedBlock {
    // Guardados: os testes de queda pedem os mesmos milhares de vezes.
    static FEITOS: Mutex<BTreeMap<u32, EncodedBlock>> = Mutex::new(BTreeMap::new());
    let mut feitos = FEITOS.lock().unwrap();
    feitos.entry(i).or_insert_with(|| monta(i)).clone()
}

fn monta(i: u32) -> EncodedBlock {
    let mut rng = Rng::new(0xb10c + i as u64);
    let dtype = Dtype::ALL[i as usize % 3];
    let (linhas, colunas, dim) = (1 + i as u16 % 4, 3, 1 + (i * 7) % 90);
    let mut b = BlockBuilder::new(BlockSpec {
        block: BlockId::new(1_767_225_600_000_000 + i as i64 * 1000, [i as u8; 10]),
        trajectory: TrajectoryId(i as u64 % 5),
        first_step: i * 10,
        epoch: EpochId(1 + i % 2),
        bundle: BundleId(1),
        role: if i.is_multiple_of(3) {
            Role::Target
        } else {
            Role::Context
        },
        dtype,
        latent_dim: dim,
        grid: (linhas, colunas),
        scene_count: 1,
        action_dim: 2,
        proprio_dim: 0,
        non_finite: NonFinite::Reject,
        gap_before: false,
    })
    .unwrap();
    let n = linhas as usize * colunas as usize;
    for t in 0..1 + i % 4 {
        let mut patches = Vec::new();
        let v: Vec<f32> = (0..n * dim as usize)
            .map(|_| rng.unit() as f32 - 0.5)
            .collect();
        push_f32(&mut patches, &v, dtype, "teste").unwrap();
        let buraco = (i + t) % 7 == 6;
        let meio = (i + t) % 5 == 4;
        b.push(&StepInput {
            ts_capture_us: (i * 100 + t) as i64,
            patches: if buraco { Vec::new() } else { patches },
            absent: (0..n).map(|k| buraco || meio && k % 2 == 1).collect(),
            summary: None,
            action_in: (t > 0).then(|| vec![t as f32, -1.0]),
            proprio: None,
        })
        .unwrap();
    }
    match i % 5 {
        1 | 3 => cifra(b, i as u64),
        _ => b.finish().unwrap(),
    }
}

/// Grava um grupo e devolve o que o commit levaria ao log.
pub fn grupo(w: &mut Writer, quais: impl IntoIterator<Item = u32>) -> Result<Vec<BlockRef>> {
    let blocos: Vec<_> = quais.into_iter().map(bloco).collect();
    for b in &blocos {
        w.append(b)?;
    }
    let addrs = w.sync()?;
    assert_eq!(addrs.len(), blocos.len());
    Ok(blocos
        .iter()
        .zip(addrs)
        .map(|(b, a)| b.block_ref(a))
        .collect())
}

/// Copia blocos confirmados para arquivos novos, um por época e papel, e devolve os
/// endereços na mesma ordem. Cabe a quem chama trocá-los no log.
pub fn copia(s: &Storage, log: &[BlockRef]) -> Result<Vec<BlockAddr>> {
    let mut abertos: BTreeMap<_, Copier> = BTreeMap::new();
    let mut novos = Vec::with_capacity(log.len());
    for r in log {
        let c = match abertos.entry((r.epoch, r.role)) {
            Entry::Occupied(c) => c.into_mut(),
            Entry::Vacant(v) => v.insert(s.copier(r.epoch, r.role)?),
        };
        novos.push(c.copy(r)?);
    }
    abertos.into_values().try_for_each(Copier::finish)?;
    Ok(novos)
}

/// O número de quem gravou este bloco, tirado do `block_id`.
pub fn numero(r: &BlockRef) -> u32 {
    r.first_step / 10
}

/// Todo bloco confirmado está no lugar, byte a byte.
pub fn confere(s: &Storage, log: &[BlockRef]) -> Result<(), String> {
    for r in log {
        let quero = bloco(numero(r));
        match s.read_raw(&r.addr) {
            Ok(b) if b == quero.bytes() => {}
            Ok(_) => return Err(format!("o bloco {} voltou diferente", numero(r))),
            Err(e) => return Err(format!("o bloco {} confirmado não volta: {e}", numero(r))),
        }
    }
    Ok(())
}

/// Nenhum shard do log tem problema.
pub fn sem_problemas(s: &Storage, log: &[BlockRef]) -> Result<(), String> {
    for i in s.shards().map_err(|e| e.to_string())? {
        let daqui: Vec<_> = log
            .iter()
            .filter(|r| r.addr.shard == i.shard)
            .copied()
            .collect();
        if daqui.is_empty() {
            continue;
        }
        let c = s.check_shard(i.shard, &daqui);
        if !c.problems.is_empty() {
            return Err(format!("{:?}", c.problems));
        }
    }
    Ok(())
}
