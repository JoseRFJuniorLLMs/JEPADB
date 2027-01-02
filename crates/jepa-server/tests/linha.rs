//! O comando `jepadb`, como alguém o usa.

mod comum;

use comum::*;
use jepa_server::cli::{verify, Args, ENDPOINT_FILE};
use jepa_types::{Dtype, Env};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Um processo filho nasce com uma cópia da trava do banco, por um instante, e quem
/// confere ao lado a veria ocupada.
static ALONE: Mutex<()> = Mutex::new(());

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
    serve_with(dir, &["--listen=127.0.0.1:0"])
}

fn serve_with(dir: &Path, options: &[&str]) -> Server {
    let _ = std::fs::remove_file(dir.join(ENDPOINT_FILE));
    let child = jepadb(&["serve", dir.to_str().unwrap()])
        .args(options)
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
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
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

/// Copiar com o servidor no ar e sem ele, e pôr a cópia no lugar.
#[test]
fn jepa_0009_r15_copia_e_volta() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = tempfile::tempdir().unwrap();
    let at = |n: &str| tmp.path().join(n).to_str().unwrap().to_owned();
    let (dir, d) = (tmp.path().join("dados"), at("dados"));
    let (code, text) = ran(&["backup", &d, &at("nada")]);
    assert!(code == 2 && text.contains("não há banco"), "{text}");
    assert!(!dir.exists() && !tmp.path().join("nada").exists());
    fill(&dir);

    // No ar. O caminho se entende a partir de onde a pessoa está, e não do servidor.
    let mut s = serve(&dir);
    let o = jepadb(&["backup", &d, "no ar", "--json"])
        .current_dir(tmp.path())
        .output()
        .unwrap();
    assert!(o.status.success(), "{o:?}");
    let v: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert!(v["blocks"].as_u64() > Some(1) && v["damaged"] == serde_json::json!([]));
    let (code, text) = ran(&["backup", &d, &at("no ar")]);
    assert!(code == 2 && text.contains("já há um banco"), "{text}");
    s.0.kill().unwrap();
    s.0.wait().unwrap();

    // Parado: a pasta copiada não muda um byte.
    let before = files(&dir);
    let (code, text) = ran(&["backup", &d, &at("parado")]);
    assert!(code == 0 && text.contains("cópia pronta em"), "{text}");
    assert!(files(&dir) == before, "a cópia mudou o banco");
    assert_eq!(ran(&["backup", &d, &at("dados/dentro")]).0, 2);
    assert!(files(&dir) == before);

    // O banco se perde, e a cópia ocupa o lugar dele.
    std::fs::remove_dir_all(&dir).unwrap();
    for n in ["no ar", "parado"] {
        let (code, text) = ran(&["verify", &at(n)]);
        assert!(code == 0 && text.contains("80 passos"), "{text}");
        let _s = serve(&tmp.path().join(n));
        let (code, text) = ran(&["status", &at(n)]);
        assert!(code == 0 && text.contains("80 passos"), "{text}");
    }

    // Uma que parou no meio se recusa, e diz o que fazer.
    std::fs::remove_file(tmp.path().join("parado/JEPADB")).unwrap();
    std::fs::write(tmp.path().join("parado/COPIA-INCOMPLETA"), b"").unwrap();
    for c in ["verify", "status", "serve"] {
        let (code, text) = ran(&[c, &at("parado")]);
        assert!(
            code == 2 && text.contains("não terminou: faça outra"),
            "{text}"
        );
    }
    assert_eq!(ran(&["backup", &at("no ar"), &at("parado")]).0, 0);
    assert_eq!(ran(&["verify", &at("parado")]).0, 0);
}

/// Apagar pela linha de comando, com o servidor no ar e sem ele.
#[test]
fn apaga_uma_trajetoria() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("dados");
    let d = dir.to_str().unwrap();
    let ana = ["--person", "Ana"];
    let erase = |more: &[&str]| ran(&[&["erase", d], more].concat());
    assert_eq!(erase(&[&["--trajectory", "1"][..], &ana].concat()).0, 2);
    assert!(!dir.exists(), "apagar criou um banco");
    fill(&dir);

    let (code, text) = erase(&["--trajectory", "1"]);
    assert!(code == 2 && text.contains("--person"), "{text}");
    let (code, text) = erase(&[&["--trajectory", "9"][..], &ana].concat());
    assert!(code == 2 && text.contains("JEPA_E_NOT_FOUND"), "{text}");

    // Sem servidor.
    let by_name = ["--source", "camera-1", "--key", "t1"];
    let (code, text) = erase(&[&by_name[..], &ana].concat());
    assert!(
        code == 0 && text.contains("apagada para sempre: trajetória 2"),
        "{text}"
    );
    let status = |text: &str| -> Value { serde_json::from_str(text).unwrap() };
    let v = status(&ran(&["status", d, "--json"]).1);
    assert_eq!(
        (v["trajectories"].as_u64(), v["steps"].as_u64()),
        (Some(1), Some(40))
    );

    // Com ele no ar, quem apaga é ele.
    let mut s = serve(&dir);
    let (code, text) = erase(&[&["--trajectory=1", "--json"][..], &ana].concat());
    assert_eq!(code, 0, "{text}");
    assert_eq!(status(&text)["erased"], serde_json::json!([1]));
    let v = status(&ran(&["status", d, "--json"]).1);
    assert_eq!(
        (v["trajectories"].as_u64(), v["steps"].as_u64()),
        (Some(0), Some(0))
    );
    assert_eq!(v["compaction"]["error"], Value::Null);
    s.0.kill().unwrap();
    s.0.wait().unwrap();
    assert_eq!(ran(&["verify", d]).0, 0);
}

/// Fora da própria máquina, com certificado: sobe, responde a quem confia nele, e
/// não a quem não confia.
#[test]
fn jepa_0009_r8_fora_da_maquina_so_com_certificado() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("dados");
    fill(&dir);
    let path = |n: &str| tmp.path().join(n).to_str().unwrap().to_owned();
    for name in ["certo", "outro"] {
        let made = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
        std::fs::write(path(name), made.cert.pem()).unwrap();
        std::fs::write(
            path(&format!("{name}.key")),
            made.signing_key.serialize_pem(),
        )
        .unwrap();
    }
    let (cert, key) = (path("certo"), path("certo.key"));
    let mut s = serve_with(
        &dir,
        &["--listen=0.0.0.0:0", "--tls-cert", &cert, "--tls-key", &key],
    );
    let url = std::fs::read_to_string(dir.join(ENDPOINT_FILE)).unwrap();
    assert!(url.starts_with("grpc+tls://localhost:"), "{url}");
    let d = dir.to_str().unwrap();
    let (code, text) = ran(&["verify", d, "--tls-cert", &cert]);
    assert_eq!(code, 0, "{text}");
    for other in [
        &["verify", d][..],
        &["verify", d, "--tls-cert", &path("outro")],
    ] {
        let (code, text) = ran(other);
        assert_eq!(code, 2, "{text}");
        assert!(!text.contains("nenhum defeito"), "{text}");
    }
    s.0.kill().unwrap();
}

/// O que um byte de um arquivo do banco é.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Part {
    /// Estragar tem de dar defeito.
    Data,
    /// Repete o que o log diz, e se refaz: basta avisar.
    Footer,
    /// Espaço entre blocos. Não guarda nada.
    Slack,
}

fn part(name: &Path, at: usize, blocks: &[jepa_types::BlockRef]) -> Part {
    let text = name.to_str().unwrap();
    if text.ends_with("durable.jpd") {
        // Duas cópias de 48 bytes, cada uma no seu setor.
        return match at % 4096 {
            0..48 => Part::Data,
            _ => Part::Slack,
        };
    }
    if !text.starts_with("shards/") {
        return Part::Data;
    }
    let of = |b: &jepa_types::BlockRef| {
        let from = b.addr.offset as usize;
        from..from + b.addr.len as usize
    };
    let mine = blocks
        .iter()
        .filter(|b| text.contains(&b.addr.shard.to_string()));
    let end = mine.clone().map(|b| of(b).end).max().unwrap();
    if at < 4096 || mine.clone().any(|b| of(b).contains(&at)) {
        Part::Data
    } else if at >= end.next_multiple_of(4096) {
        Part::Footer
    } else {
        Part::Slack
    }
}

/// Um bit trocado em qualquer arquivo do banco, em qualquer lugar que guarde dado:
/// o `verify` sai com 1, e diz onde. E o arquivo fica como estava.
#[test]
fn jepa_0009_r12_um_bit_trocado_em_cada_arquivo_aparece() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("dados");
    fill(&dir);
    let args = Args {
        dir: dir.clone(),
        ..Args::default()
    };
    let env = Env::os();
    let (code, v) = verify(&env, &args).unwrap();
    assert_eq!((code, v["notes"].as_array().unwrap().len()), (0, 0), "{v}");
    let blocks: Vec<_> = {
        let db = open(env.clone(), &dir).unwrap();
        let s = db.engine().snapshot();
        let b = s.blocks().map(|b| b.block).collect();
        db.close().unwrap();
        b
    };

    let all = files(&dir);
    let mut kinds: BTreeMap<String, u32> = BTreeMap::new();
    let mut missed = Vec::new();
    for (path, good) in &all {
        let name = path.strip_prefix(&dir).unwrap();
        if name == Path::new("LOCK") || good.is_empty() {
            continue;
        }
        // Os primeiros bytes, os últimos, e umas posições no meio.
        let n = good.len();
        let mut at: Vec<usize> = (0..40).map(|i| i * n / 40).collect();
        at.extend([1, 9, 17, 4096, 4101, 4140]);
        at.extend([n - 1, n.saturating_sub(9), n.saturating_sub(40)]);
        at.retain(|i| *i < n);
        at.sort_unstable();
        at.dedup();
        for i in at {
            let what = part(name, i, &blocks);
            let mut bad = good.clone();
            bad[i] ^= 1 << (i % 8);
            std::fs::write(path, &bad).unwrap();
            let r = verify(&env, &args);
            assert!(std::fs::read(path).unwrap() == bad, "consertou o arquivo");
            let some = |v: &Value, k: &str| v[k].as_array().is_some_and(|a| !a.is_empty());
            let right = match (&r, what) {
                (Ok((1, v)), Part::Data | Part::Footer) => some(v, "problems"),
                (Ok((0, v)), Part::Footer) => some(v, "notes"),
                (Ok((0, _)), Part::Slack) => true,
                _ => false,
            };
            let kind = name.components().next().unwrap().as_os_str();
            *kinds
                .entry(format!("{} {what:?}", kind.to_str().unwrap()))
                .or_default() += 1;
            if !right {
                missed.push(format!(
                    "{} byte {i} de {n} ({what:?}): {r:?}",
                    name.display()
                ));
            }
        }
        std::fs::write(path, good).unwrap();
    }
    assert!(
        missed.is_empty(),
        "{}:\n{}",
        missed.len(),
        missed.join("\n")
    );
    // Todo tipo de arquivo passou por aqui, e as três partes do shard também.
    for k in [
        "catalogo Data",
        "chaves Data",
        "log Data",
        "shards Data",
        "shards Footer",
    ] {
        assert!(kinds.contains_key(k), "{kinds:?}");
    }
    assert_eq!(verify(&env, &args).unwrap().0, 0);
}

#[test]
fn linha_de_comando_errada_diz_o_que_falta() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let parse = |a: &[&str]| Args::parse(a.iter().map(ToString::to_string));
    let a = parse(&["serve", "x", "--listen=127.0.0.1:0", "--tls-key", "k"]).unwrap();
    assert_eq!((a.command.as_str(), a.dir.to_str()), ("serve", Some("x")));
    assert_eq!(a.listen.unwrap().port(), 0);
    for (args, says) in [
        (&["verify"][..], "falta a pasta"),
        (&["verify", "a", "b"], "sobrou b"),
        (&["backup", "a"], "falta a pasta da cópia"),
        (&["backup", "a", "b", "c"], "sobrou c"),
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
