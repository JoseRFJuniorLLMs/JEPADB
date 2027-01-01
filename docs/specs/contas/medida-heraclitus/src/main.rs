//! Medidas sobre as crates do HeraclitusDB 6.0.0, para as contas do JEPADB.
//! Nao e benchmark do JEPADB. Uma execucao, uma maquina: serve de ordem de grandeza.
use heraclitus_core::{Episode, EventKind, FsyncPolicy, ProductPoint};
use heraclitus_index_graph::GraphIndex;
use heraclitus_index_vector::VectorIndex;
use heraclitus_log::v6::V6Log;
use heraclitus_manifold::ProductMetric;
use heraclitus_views::View;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

const PASSO: usize = 524_288;
fn bytes(r: &mut StdRng, n: usize) -> Vec<u8> { let mut v = vec![0u8; n]; r.fill(&mut v[..]); v }
fn ev(c: Vec<u8>) -> Episode { Episode::new("traj-1", EventKind::Custom("JepaStep".into()), c) }
fn pasta(base: &str, n: &str) -> std::path::PathBuf {
    let p = std::path::Path::new(base).join(n);
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}
fn main() {
    let base = std::env::args().nth(1).expect("pasta de trabalho");
    let mut r = StdRng::seed_from_u64(1);
    let gop: Vec<Vec<u8>> = (0..16).map(|_| bytes(&mut r, PASSO)).collect();
    let total = 64usize; // GOPs de 8 MiB = 512 MiB
    let mb = (total * 16 * PASSO) as f64 / 1e6;

    for (nome, seg, cifra) in [("seg 8 MiB", 8u64 << 20, false), ("seg 256 MiB", 256 << 20, false), ("seg 256 MiB, cifrado", 256 << 20, true)] {
        let p = pasta(&base, "log");
        let ks = cifra.then(|| heraclitus_crypto::KeyStore::open(p.join("ks")).unwrap());
        let log = V6Log::open_with_keystore(p.join("d"), seg, FsyncPolicy::Shared, ks).unwrap();
        let t = Instant::now();
        for _ in 0..total { log.append_lote(gop.iter().map(|c| ev(c.clone())).collect()).unwrap(); }
        let s = t.elapsed().as_secs_f64();
        println!("A. passo no evento, lote de 16, {nome}: {:.0} MB/s", mb / s);
        let t = Instant::now();
        let n = 200;
        for _ in 0..n { let l = r.gen_range(0..log.head()); assert!(log.read(l).unwrap().is_some()); }
        println!("   leitura pontual de 1 passo (cache quente): {:.2} ms", t.elapsed().as_secs_f64() * 1e3 / n as f64);
    }
    // por referencia: bloco em ficheiro proprio + 1 evento pequeno por GOP
    {
        let p = pasta(&base, "ref");
        let log = V6Log::open(p.join("d"), 8 << 20, FsyncPolicy::Shared).unwrap();
        let mut f = std::fs::File::create(p.join("bloco")).unwrap();
        let t = Instant::now();
        for _ in 0..total {
            let mut h = blake3::Hasher::new();
            for c in &gop { h.update(c); f.write_all(c).unwrap(); }
            f.sync_data().unwrap();
            log.append(ev(h.finalize().as_bytes().to_vec())).unwrap();
        }
        println!("B. bloco em ficheiro + evento de referencia por GOP: {:.0} MB/s", mb / t.elapsed().as_secs_f64());
    }
    // teto do disco: so escrever e sincronizar
    {
        let p = pasta(&base, "cru");
        let mut f = std::fs::File::create(p.join("x")).unwrap();
        let t = Instant::now();
        for _ in 0..total { for c in &gop { f.write_all(c).unwrap(); } f.sync_data().unwrap(); }
        println!("C. so escrever e sincronizar por GOP: {:.0} MB/s", mb / t.elapsed().as_secs_f64());
    }
    // eventos pequenos
    for th in [1usize, 16, 64] {
        let p = pasta(&base, "peq");
        let log = Arc::new(V6Log::open(p.join("d"), 8 << 20, FsyncPolicy::Shared).unwrap());
        let por = 3200 / th;
        let t = Instant::now();
        let hs: Vec<_> = (0..th).map(|_| { let l = log.clone(); std::thread::spawn(move || for _ in 0..por { l.append(ev(vec![7; 400])).unwrap(); }) }).collect();
        for h in hs { h.join().unwrap(); }
        println!("D. eventos de 400 B, {th} escritores, ACK duravel: {:.0}/s", (por * th) as f64 / t.elapsed().as_secs_f64());
    }
    // hash do pedido com chave de idempotencia: conteudo passa por JSON
    {
        let t = Instant::now();
        for c in &gop { let mut h = blake3::Hasher::new(); serde_json::to_writer(&mut h, c).unwrap(); h.finalize(); }
        println!("E. hash do conteudo como JSON (como em hash_do_pedido): {:.1} ms por passo, {} bytes de JSON", t.elapsed().as_secs_f64() * 1e3 / 16.0, serde_json::to_vec(&gop[0]).unwrap().len());
        let t = Instant::now();
        for c in &gop { blake3::hash(c); }
        println!("   blake3 direto: {:.2} ms por passo", t.elapsed().as_secs_f64() * 1e3 / 16.0);
    }
    // indice vetorial com d=1024 na componente euclidiana
    {
        let d = 1024;
        let n = 10_000;
        // 200 grupos, para haver estrutura
        let cent: Vec<Vec<f32>> = (0..200).map(|_| (0..d).map(|_| r.gen_range(-1.0..1.0)).collect()).collect();
        let mut ponto = |r: &mut StdRng| { let c = &cent[r.gen_range(0..200)]; let mut v: Vec<f32> = c.iter().map(|x| x + r.gen_range(-1.0f32..1.0)).collect(); let m = v.iter().map(|x| x * x).sum::<f32>().sqrt(); v.iter_mut().for_each(|x| *x /= m); v };
        let mut idx = VectorIndex::new(ProductMetric::default());
        let t = Instant::now();
        for l in 0..n { let mut e = ev(vec![]); e.embedding = Some(ProductPoint { euc: ponto(&mut r), ..Default::default() }); idx.apply(l, &e); }
        let s = t.elapsed().as_secs_f64();
        println!("F. HNSW d=1024: {:.0} insercoes/s, {:.0} bytes residentes por vetor", n as f64 / s, idx.resident_bytes() as f64 / n as f64);
        let (mut ac, mut th, mut te) = (0usize, 0.0, 0.0);
        let q = 100;
        for _ in 0..q {
            let p = ProductPoint { euc: ponto(&mut r), ..Default::default() };
            let t = Instant::now(); let a = idx.search(&p, 10, 128, None); th += t.elapsed().as_secs_f64();
            let t = Instant::now(); let b = idx.search_exact_as_of(&p, 10, Some(u64::MAX)); te += t.elapsed().as_secs_f64();
            ac += a.iter().filter(|x| b.iter().any(|y| y.id == x.id)).count();
        }
        println!("   busca HNSW {:.2} ms, exata {:.2} ms, recall@10 {:.3} (dado sintetico)", th * 1e3 / q as f64, te * 1e3 / q as f64, ac as f64 / (q * 10) as f64);
        let h = idx.search(&ProductPoint { hyp: vec![0.01; d], ..Default::default() }, 3, 128, None);
        println!("   consulta NEAREST (vetor lido como hiperbolico) sobre vetores euclidianos: distancias {:?}", h.iter().map(|x| x.dist).collect::<Vec<_>>());
    }
    // cadeia de parents
    {
        let mut g = GraphIndex::new();
        let n = 1_000_000u64;
        let mut ids = Vec::with_capacity(n as usize);
        for l in 0..n { let mut e = ev(vec![]); if l > 0 { e.parents = vec![ids[l as usize - 1]]; } ids.push(e.id); g.apply(l, &e); }
        println!("G. grafo: {:.0} bytes residentes por passo com 1 pai", g.resident_bytes() as f64 / n as f64);
        let t = Instant::now();
        let k = 20_000;
        for _ in 0..k { let mut id = ids[r.gen_range(0..n as usize - 17)]; for _ in 0..16 { id = g.children(&id)[0]; } std::hint::black_box(id); }
        println!("   16 saltos para a frente: {:.1} us", t.elapsed().as_secs_f64() * 1e6 / k as f64);
    }
}
