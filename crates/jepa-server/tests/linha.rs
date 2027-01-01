//! O comando `jepadb`, como alguém o usa.

mod comum;

use comum::*;
use jepa_server::cli::{verify, Args, ENDPOINT_FILE};
use jepa_types::{Dtype, Env};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn jepadb(args: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_jepadb"));
    c.args(args);
    c
}

/// Saída e código de um comando que termina.
fn ran(args: &[&str]) -> (i32, String) {
    let o = jepadb(args).output().unwrap();
    let text =
        String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr);
    (o.status.code().unwrap(), text)
}

/// Um banco com dados em claro e cifrados, e com *checkpoint*.
fn fill(dir: &Path) {
    let db = open(Env::os(), dir).unwrap();
    let w = world(2);
    let e = epoch(&db, "a", "f16").unwrap();
    for k in 0..2 {
        let t = trajectory(&db, k).unwrap();
        append(&db, e, t, &inputs(&w, k, Dtype::F16)).unwrap();
        healthy(&db, e, t.0, 20).unwrap();
    }
    db.close().unwrap();
}

fn files(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut all = BTreeMap::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            all.extend(files(&p));
        } else {
            all.insert(p.clone(), std::fs::read(&p).unwrap());
        }
    }
    all
}

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn serve(dir: &Path) -> Server {
    let _ = std::fs::remove_file(dir.join(ENDPOINT_FILE));
    let child = jepadb(&["serve", dir.to_str().unwrap(), "--listen=127.0.0.1:0"])
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let s = Server(child);
    let since = Instant::now();
    while !dir.join(ENDPOINT_FILE).exists() {
        assert!(since.elapsed() < Duration::from_secs(20), "não subiu");
        std::thread::sleep(Duration::from_millis(10));
    }
    s
}

#[test]
fn sobe_responde_cai_e_confere() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("dados");
    let d = dir.to_str().unwrap();
    assert_eq!(ran(&["verify", d]).0, 2, "pasta que não existe");
    assert!(!dir.exists(), "conferir criou o banco");
    assert_eq!(ran(&["init", d]).0, 0);
    fill(&dir);

    let mut s = serve(&dir);
    // Com o servidor no ar, quem responde é ele.
    let (code, text) = ran(&["verify", d]);
    assert_eq!(code, 0, "{text}");
    assert!(
        text.contains("80 passos") && text.contains("nenhum defeito"),
        "{text}"
    );
    let (code, text) = ran(&["status", d]);
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("healthy: 40 passos"), "{text}");
    // Dois servidores na mesma pasta: o segundo não sobe.
    let (code, text) = ran(&["serve", d, "--listen", "127.0.0.1:0"]);
    assert_eq!(code, 2);
    assert!(text.contains("JEPA_E_LOCKED"), "{text}");

    // Morto sem aviso. Conferir não muda um byte do que ficou.
    s.0.kill().unwrap();
    s.0.wait().unwrap();
    let before = files(&dir);
    let (code, text) = ran(&["verify", d, "--json"]);
    assert_eq!(code, 0, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["steps"], 80);
    assert_eq!(ran(&["status", d]).0, 0);
    assert!(files(&dir) == before, "a conferência mudou o banco");

    // Desligado com jeito: sai com 0, e o endereço some.
    let mut s = serve(&dir);
    let pid = s.0.id().to_string();
    assert!(Command::new("kill").arg(&pid).status().unwrap().success());
    assert_eq!(s.0.wait().unwrap().code(), Some(0));
    assert!(!dir.join(ENDPOINT_FILE).exists());
    assert_eq!(ran(&["verify", d]).0, 0);
}

/// Um bit trocado em qualquer arquivo do banco, em qualquer lugar que guarde dado:
/// o `verify` sai com 1, e diz onde.
#[test]
fn jepa_0009_r12_um_bit_trocado_em_cada_arquivo_aparece() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("dados");
    fill(&dir);
    let args = Args {
        dir: dir.clone(),
        ..Args::default()
    };
    let env = Env::os();
    let (code, v) = verify(&env, &args).unwrap();
    assert_eq!(code, 0, "{v}");

    let all = files(&dir);
    let (mut flips, mut missed) = (0, Vec::new());
    for (path, good) in &all {
        let name = path.strip_prefix(&dir).unwrap();
        if name == Path::new("LOCK") || good.is_empty() {
            continue;
        }
        // Os primeiros bytes, os últimos, e umas posições no meio.
        let n = good.len();
        let mut at: Vec<usize> = (0..40).map(|i| i * n / 40).collect();
        at.extend([1, 9, 17, n - 1, n.saturating_sub(9), n.saturating_sub(40)]);
        at.retain(|i| *i < n);
        at.sort_unstable();
        at.dedup();
        for i in at {
            let mut bad = good.clone();
            bad[i] ^= 1 << (i % 8);
            std::fs::write(path, &bad).unwrap();
            flips += 1;
            match verify(&env, &args) {
                Ok((1, v)) => assert!(!v["problems"].as_array().unwrap().is_empty()),
                Ok((_, _)) => missed.push(format!("{} byte {i} de {n}", name.display())),
                Err(e) => missed.push(format!("{} byte {i}: erro {e}", name.display())),
            }
        }
        std::fs::write(path, good).unwrap();
    }
    assert!(flips > 100, "{flips}");
    assert!(
        missed.is_empty(),
        "{} de {flips}:\n{}",
        missed.len(),
        missed.join("\n")
    );
    assert_eq!(verify(&env, &args).unwrap().0, 0);
}

#[test]
fn linha_de_comando_errada_diz_o_que_falta() {
    let parse = |a: &[&str]| Args::parse(a.iter().map(ToString::to_string));
    let a = parse(&["serve", "x", "--listen=127.0.0.1:0", "--tls-key", "k"]).unwrap();
    assert_eq!((a.command.as_str(), a.dir.to_str()), ("serve", Some("x")));
    assert_eq!(a.listen.unwrap().port(), 0);
    for (args, says) in [
        (&["verify"][..], "falta a pasta"),
        (&["verify", "a", "b"], "sobrou b"),
        (&["serve", "a", "--listen"], "pede um valor"),
        (&["serve", "a", "--listen", "aqui"], "127.0.0.1:7432"),
        (
            &["serve", "a", "--porta", "1"],
            "opção desconhecida: --porta",
        ),
    ] {
        let e = parse(args).unwrap_err().to_string();
        assert!(e.contains(says), "{e}");
    }
    assert_eq!(ran(&["voar", "x"]).0, 2);
    let (code, text) = ran(&["--help"]);
    assert!(code == 0 && text.contains("jepadb serve"), "{text}");
    // Fora da própria máquina sem certificado, nem a pasta é criada.
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path().join("x");
    let (code, text) = ran(&["serve", d.to_str().unwrap(), "--listen", "0.0.0.0:0"]);
    assert!(code == 2 && text.contains("TLS") && !d.exists(), "{text}");
}
