//! Linha de comando: `jepadb init`, `serve`, `verify`, `status`, `backup`, `erase`.

use crate::api::{backup_json, parse, API_VERSION};
use crate::auth::{Auth, TOKEN_FILE};
use crate::db::{Database, DbOptions};
use crate::dry::dry_run;
use crate::service::{bind, serve, verify_json, ServerOptions, Tls};
use arrow_flight::{Action, FlightClient};
use futures::TryStreamExt;
use jepa_engine::{Engine, OpenReport, Problem};
use jepa_types::error::IoContext;
use jepa_types::{Env, Error, Lsn, Result};
use jepa_wal::MasterKey;
use serde_json::{json, Value};
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tonic::transport::{Certificate, Channel, ClientTlsConfig};

/// Onde o servidor diz o endereço dele, dentro da pasta do banco.
pub const ENDPOINT_FILE: &str = "endpoint";

/// Porta padrão.
const LISTEN: &str = "127.0.0.1:7432";

/// Quanto o servidor espera por quem ainda está conectado, ao desligar.
const GRACE: Duration = Duration::from_secs(5);

const HELP: &str = "\
jepadb: banco de estados latentes e trajetórias para modelos JEPA

  jepadb init   PASTA             cria um banco vazio, com a senha de acesso
  jepadb serve  PASTA             põe o banco no ar; cria se não existir
  jepadb verify PASTA             confere log, catálogo, blocos e chaves, sem mudar nada
  jepadb status PASTA             o que há no banco
  jepadb backup PASTA DESTINO     copia o banco inteiro, no ar ou parado, para uma pasta
                                  nova; para restaurar, abra a cópia
  jepadb erase  PASTA             apaga uma trajetória para sempre, com a chave dela

Opções:
  --listen ENDEREÇO               onde escutar; padrão 127.0.0.1:7432, e a porta 0
                                  escolhe uma livre
  --tls-cert ARQUIVO              certificado em PEM; obrigatório fora de 127.0.0.1
  --tls-key ARQUIVO               chave do certificado, em PEM
  --master-key ARQUIVO            chave-mestra, guardada fora da pasta do banco
  --json                          resposta em JSON

Para o erase:
  --trajectory NÚMERO             qual apagar, ou, no lugar do número,
  --source FONTE --key CHAVE      a fonte e a chave com que foi aberta
  --person NOME                   quem mandou apagar; fica no log, com a hora
  --with-imagined                 apaga também o que foi imaginado a partir dela

O verify sai com 0 se está tudo certo, 1 se achou defeito e 2 se não conseguiu
conferir. O backup, com 1 se copiou tudo mas havia bloco já estragado, e 2 se a cópia
não ficou pronta.

A cópia leva as chaves. Sem --master-key, quem tem a cópia lê tudo; com ela, a cópia
precisa da mesma. E o que for apagado depois continua nas cópias já feitas.
";

/// O que se pediu na linha de comando.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Args {
    pub command: String,
    pub dir: PathBuf,
    /// Para onde vai a cópia do `backup`.
    pub to: Option<PathBuf>,
    pub listen: Option<SocketAddr>,
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    pub master_key: Option<PathBuf>,
    pub json: bool,
    /// Os campos da ordem `erase_trajectory`.
    pub erase: serde_json::Map<String, Value>,
}

impl Args {
    pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Self> {
        let invalid = |s: String| Error::Invalid(s);
        let mut a = Self::default();
        let mut words = Vec::new();
        let mut args = args.into_iter();
        while let Some(x) = args.next() {
            let (name, glued) = match x.split_once('=') {
                Some((n, v)) if n.starts_with("--") => (n.to_owned(), Some(v.to_owned())),
                _ => (x, None),
            };
            let mut value = || {
                glued
                    .clone()
                    .or_else(|| args.next())
                    .ok_or_else(|| invalid(format!("{name} pede um valor")))
            };
            match name.as_str() {
                "--listen" => {
                    let v = value()?;
                    let at = v
                        .parse()
                        .map_err(|_| invalid(format!("{v}: esperava um endereço como {LISTEN}")))?;
                    a.listen = Some(at);
                }
                "--tls-cert" => a.tls_cert = Some(value()?.into()),
                "--tls-key" => a.tls_key = Some(value()?.into()),
                "--master-key" => a.master_key = Some(value()?.into()),
                "--json" => a.json = true,
                "--trajectory" => {
                    let v = value()?;
                    let n: u64 = v
                        .parse()
                        .map_err(|_| invalid(format!("{v}: esperava o número da trajetória")))?;
                    a.erase.insert("trajectory".into(), n.into());
                }
                "--source" | "--key" | "--person" => {
                    a.erase.insert(name[2..].to_owned(), value()?.into());
                }
                "--with-imagined" => {
                    a.erase.insert("with_imagined".into(), true.into());
                }
                "-h" | "--help" | "-V" | "--version" => words.push(name),
                n if n.starts_with('-') => return Err(invalid(format!("opção desconhecida: {n}"))),
                _ => words.push(name),
            }
        }
        let mut words = words.into_iter();
        a.command = words.next().unwrap_or_else(|| "help".into());
        let no_dir = ["help", "version"].contains(&a.command.trim_start_matches('-'));
        match words.next() {
            Some(d) => a.dir = d.into(),
            None if no_dir || ["-h", "-V"].contains(&a.command.as_str()) => {}
            None => return Err(invalid(format!("{}: falta a pasta do banco", a.command))),
        }
        if a.command == "backup" {
            a.to = words.next().map(PathBuf::from);
            if a.to.is_none() {
                return Err(invalid("backup: falta a pasta da cópia".into()));
            }
        }
        if let Some(x) = words.next() {
            return Err(invalid(format!("sobrou {x} na linha de comando")));
        }
        Ok(a)
    }

    fn engine(&self, env: &Env) -> Result<jepa_engine::Options> {
        Ok(jepa_engine::Options {
            master_key: match &self.master_key {
                None => None,
                Some(p) => Some(MasterKey::load(env, p)?),
            },
            ..Default::default()
        })
    }
}

/// Roda um comando e devolve o código de saída.
pub fn run(env: &Env, args: impl IntoIterator<Item = String>, out: &mut dyn Write) -> i32 {
    let done = Args::parse(args).and_then(|a| match a.command.as_str() {
        "help" | "-h" | "--help" => print(out, HELP.trim_end()).map(|()| 0),
        "version" | "-V" | "--version" => {
            print(out, &format!("jepadb {}", env!("CARGO_PKG_VERSION"))).map(|()| 0)
        }
        "init" => init(env, &a, out),
        "serve" => serve_command(env, &a, out),
        "verify" => verify_command(env, &a, out),
        "status" => status_command(env, &a, out),
        "backup" => backup_command(env, &a, out),
        "erase" => erase_command(env, &a, out),
        c => Err(Error::Invalid(format!(
            "comando desconhecido: {c}; veja jepadb --help"
        ))),
    });
    done.unwrap_or_else(|e| {
        eprintln!("{e}");
        2
    })
}

fn print(out: &mut dyn Write, text: &str) -> Result<()> {
    writeln!(out, "{text}")
        .and_then(|()| out.flush())
        .ctx(|| "escrever a resposta".into())
}

fn init(env: &Env, a: &Args, out: &mut dyn Write) -> Result<i32> {
    let (db, report) = Engine::open(env.clone(), &a.dir, a.engine(env)?)?;
    Auth::open(env, &a.dir)?;
    db.close()?;
    let what = if report.created {
        "banco criado em"
    } else {
        "já havia um banco em"
    };
    let text = format!(
        "{what} {}\nsenha de acesso em {}\npara pôr no ar: jepadb serve {}",
        a.dir.display(),
        a.dir.join(TOKEN_FILE).display(),
        a.dir.display()
    );
    print(out, &text).map(|()| 0)
}

fn serve_command(env: &Env, a: &Args, out: &mut dyn Write) -> Result<i32> {
    let rt = tokio::runtime::Runtime::new().ctx(|| "preparar o servidor".into())?;
    let done = rt.block_on(serve_async(env, a, out));
    // Quem ainda estiver lendo do disco não segura a saída.
    rt.shutdown_timeout(Duration::from_secs(1));
    done.map(|()| 0)
}

async fn serve_async(env: &Env, a: &Args, out: &mut dyn Write) -> Result<()> {
    let read = |p: &PathBuf| env.read(p, 1 << 20).ctx(|| format!("ler {}", p.display()));
    let tls = match (&a.tls_cert, &a.tls_key) {
        (None, None) => None,
        (Some(c), Some(k)) => Some(Tls {
            certificate: read(c)?,
            key: read(k)?,
        }),
        _ => return Err(Error::Invalid("--tls-cert e --tls-key vão juntos".into())),
    };
    let listen = a
        .listen
        .unwrap_or_else(|| LISTEN.parse().expect("endereço fixo"));
    // A porta antes do banco: se ela estiver ocupada, nada foi aberto à toa.
    let listener = bind(listen, tls.as_ref()).await?;
    let at = listener
        .local_addr()
        .ctx(|| "saber a porta reservada".into())?;
    let (db, report) = Database::open(env.clone(), &a.dir, a.engine(env)?, DbOptions::default())?;
    let auth = Auth::open(env, &a.dir)?;
    let scheme = if tls.is_some() { "grpc+tls" } else { "grpc" };
    let url = format!("{scheme}://{}", reachable(at));
    let endpoint = a.dir.join(ENDPOINT_FILE);
    env.publish(&endpoint, format!("{url}\n").as_bytes())
        .ctx(|| format!("gravar {}", endpoint.display()))?;
    for note in notes(&report) {
        print(out, &note)?;
    }
    print(
        out,
        &format!(
            "no ar em {url}, com o banco {}. Ctrl+C desliga.",
            a.dir.display()
        ),
    )?;

    let db = Arc::new(db);
    let (stop, stopped) = tokio::sync::watch::channel(false);
    tokio::spawn(async move {
        asked_to_stop().await;
        let _ = stop.send(true);
    });
    let wait = |mut s: tokio::sync::watch::Receiver<bool>| async move {
        let _ = s.wait_for(|s| *s).await;
    };
    let late = {
        let asked = wait(stopped.clone());
        async move {
            asked.await;
            tokio::time::sleep(GRACE).await;
        }
    };
    let served = tokio::select! {
        r = serve(listener, db.clone(), auth, ServerOptions::default(), tls, wait(stopped)) => r,
        () = late => Ok(()),
    };
    let _ = env.fs.remove_file(&endpoint);
    match Arc::try_unwrap(db) {
        Ok(db) => db.close()?,
        // Alguém ainda lê. O que foi confirmado já está no disco.
        Err(db) => db.engine().checkpoint()?,
    }
    served?;
    print(out, "desligado")
}

/// Por onde um cliente desta máquina chega. Quem escuta em todos os endereços
/// responde em `localhost`, que é também o nome que o certificado costuma ter.
fn reachable(at: SocketAddr) -> String {
    if at.ip().is_unspecified() {
        return format!("localhost:{}", at.port());
    }
    at.to_string()
}

async fn asked_to_stop() {
    let term = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending().await,
        }
    };
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        () = term => {}
    }
}

/// O que a abertura encontrou e vale dizer.
fn notes(r: &OpenReport) -> Vec<String> {
    let mut v = Vec::new();
    for (b, e) in &r.storage.damaged {
        v.push(format!(
            "PERDA DE DADO CONFIRMADO: shard {}, bloco {}: {e}",
            b.addr.shard, b.addr.block
        ));
    }
    if let Some(lsn) = r.unproven_after {
        v.push(unproven(lsn));
    }
    for (s, e) in &r.storage.pending {
        v.push(format!("o shard {s} ainda não deu para selar: {e}"));
    }
    if r.created {
        v.push("banco novo".into());
    }
    if let Some(t) = &r.tail_cut {
        v.push(format!(
            "no fim do log havia {} bytes de uma escrita sem confirmação ({}), separados em {}",
            t.bytes,
            t.why,
            t.saved_to.display()
        ));
    }
    for c in &r.rejected_checkpoints {
        v.push(format!("checkpoint que não serviu, refeito do log: {c}"));
    }
    if !r.missing_keys.is_empty() {
        v.push(format!(
            "falta a chave de {} trajetórias, e os passos delas não se leem",
            r.missing_keys.len()
        ));
    }
    let names = &r.locked_names;
    if !names.no_key.is_empty() {
        v.push(format!(
            "{} trajetórias só aparecem pelo número: falta a chave que abre o nome delas. \
             Devolva a pasta `chaves`, ou a chave mestra, e reabra",
            names.no_key.len()
        ));
    }
    if !names.damaged.is_empty() {
        v.push(format!(
            "o nome de {} trajetórias não abre com a chave delas: rode `jepadb verify`",
            names.damaged.len()
        ));
    }
    if !r.erasures_finished.is_empty() {
        v.push(format!(
            "terminada a exclusão de {} trajetórias que uma queda tinha interrompido",
            r.erasures_finished.len()
        ));
    }
    v
}

/// Abre sem mudar nada: as correções da abertura ficam na memória.
fn open_dry(env: &Env, a: &Args) -> Result<(Engine, OpenReport)> {
    if !env
        .fs
        .exists(&a.dir)
        .ctx(|| format!("olhar {}", a.dir.display()))?
    {
        return Err(no_bank(&a.dir));
    }
    let options = jepa_engine::Options {
        background: false,
        checkpoint_every: 0,
        ..a.engine(env)?
    };
    let (db, report) = Engine::open(dry_run(env, &a.dir), &a.dir, options)?;
    if report.created {
        return Err(no_bank(&a.dir));
    }
    Ok((db, report))
}

fn no_bank(dir: &Path) -> Error {
    Error::NotFound(format!("não há banco em {}", dir.display()))
}

/// O que o `verify` respondeu: 0 certo, 1 defeito.
pub fn verify(env: &Env, a: &Args) -> Result<(i32, Value)> {
    let (report, found) = match open_dry(env, a) {
        Ok((db, opened)) => {
            let mut r = db.verify()?;
            r.problems.extend(problems_of(&opened));
            let mut v = verify_json(&r);
            v["notes"] = json!(notes_dry(&opened));
            (v, true)
        }
        // Há um servidor com o banco aberto: quem confere é ele.
        Err(Error::Locked(_)) => (ask(env, a, "verify", json!({}))?, true),
        // O estrago impede até de abrir.
        Err(e @ (Error::Corrupt(_) | Error::Format(_) | Error::KeyMissing(_))) => {
            (json!({"ok": false, "problems": [e.to_string()]}), false)
        }
        Err(e) => return Err(e),
    };
    let ok = found && report["ok"] == true;
    Ok((i32::from(!ok), report))
}

/// O que a abertura viu e a conferência do banco aberto já não vê, porque ela
/// trabalhou em cima do conserto.
fn problems_of(r: &OpenReport) -> Vec<Problem> {
    let mut v: Vec<Problem> = r
        .storage
        .damaged
        .iter()
        .map(|(b, e)| Problem {
            place: format!("shard {}, bloco {}", b.addr.shard, b.addr.block),
            error: e.clone(),
        })
        .collect();
    if let Some(lsn) = r.unproven_after {
        v.push(Problem {
            place: "log".into(),
            error: Error::Corrupt(unproven(lsn)),
        });
    }
    v.extend(r.rejected_checkpoints.iter().map(|c| Problem {
        place: "checkpoint".into(),
        error: Error::Corrupt(c.clone()),
    }));
    v
}

fn unproven(lsn: Lsn) -> String {
    format!(
        "a marca de durabilidade não está inteira. Até o registro {lsn} está tudo aqui; se algo confirmado depois dele se perdeu, não há como saber. Uma queda no meio da escrita da marca deixa o mesmo sinal, e nesse caso nada se perdeu"
    )
}

/// O mesmo que [`notes`], dito de quem não mudou nada.
fn notes_dry(r: &OpenReport) -> Vec<String> {
    let mut v = Vec::new();
    for s in &r.storage.sealed {
        v.push(format!(
            "o shard {s} ficou aberto numa queda, ou o rodapé dele se estragou; a próxima abertura refaz o rodapé, que só repete o que o log diz"
        ));
    }
    if let Some(t) = &r.tail_cut {
        v.push(format!(
            "no fim do log há {} bytes de uma escrita sem confirmação ({}); a próxima abertura os separa",
            t.bytes, t.why
        ));
    }
    if !r.erasures_finished.is_empty() {
        v.push(format!(
            "a exclusão de {} trajetórias foi interrompida; a próxima abertura a termina",
            r.erasures_finished.len()
        ));
    }
    v
}

fn verify_command(env: &Env, a: &Args, out: &mut dyn Write) -> Result<i32> {
    let (code, v) = verify(env, a)?;
    if a.json {
        return print(out, &v.to_string()).map(|()| code);
    }
    let mut t = String::new();
    if v["lsn"].is_u64() {
        t += &format!(
            "conferido até o registro {}: {} registros do log, {} checkpoints, {} blocos em {} shards, {} passos, {} chaves\n",
            v["lsn"], v["records"], v["checkpoints"], v["blocks"], v["shards"], v["steps"], v["keys"]
        );
    }
    let list = |k: &str| v[k].as_array().cloned().unwrap_or_default();
    for n in list("notes") {
        t += &format!("aviso: {}\n", n.as_str().unwrap_or_default());
    }
    let problems = list("problems");
    for p in &problems {
        t += &format!("DEFEITO: {}\n", p.as_str().unwrap_or_default());
    }
    t += match (code, problems.len()) {
        (0, _) => "nenhum defeito",
        (_, 1) => "1 defeito",
        (_, n) => return print(out, &format!("{t}{n} defeitos")).map(|()| code),
    };
    print(out, &t).map(|()| code)
}

fn status_command(env: &Env, a: &Args, out: &mut dyn Write) -> Result<i32> {
    let v = match open_dry(env, a) {
        Ok((db, _)) => {
            drop(db);
            let options = DbOptions {
                background: false,
                ..DbOptions::default()
            };
            let engine = jepa_engine::Options {
                background: false,
                checkpoint_every: 0,
                ..a.engine(env)?
            };
            Database::open(dry_run(env, &a.dir), &a.dir, engine, options)?
                .0
                .status()
        }
        Err(Error::Locked(_)) => ask(env, a, "status", json!({}))?,
        Err(e) => return Err(e),
    };
    if a.json {
        return print(out, &v.to_string()).map(|()| 0);
    }
    let mut t = format!(
        "registro {}, {} trajetórias, {} passos em {} blocos, {:.1} MiB\n",
        v["lsn"],
        v["trajectories"],
        v["steps"],
        v["blocks"],
        v["block_bytes"].as_f64().unwrap_or_default() / (1 << 20) as f64
    );
    let text = |v: &Value| v.as_str().unwrap_or_default().to_owned();
    for (k, n) in v["steps_by_health"].as_object().into_iter().flatten() {
        t += &format!("  {k}: {n} passos\n");
    }
    for e in v["epochs"].as_array().into_iter().flatten() {
        t += &format!(
            "  época {} ({}): {}, grade {}x{}, dimensão {}, {}, licença {}\n",
            e["epoch"],
            text(&e["name"]),
            text(&e["state"]),
            e["grid"][0],
            e["grid"][1],
            e["dim"],
            text(&e["dtype"]),
            text(&e["license"]),
        );
    }
    if let Some(why) = v["read_only"].as_str() {
        t += &format!("  SÓ LEITURA: {why}\n");
    }
    print(out, t.trim_end()).map(|()| 0)
}

/// Copia o banco, pelo servidor se houver um no ar. Sem servidor, a pasta do banco não
/// muda em nada: é o que se quer de um disco que está falhando.
fn backup_command(env: &Env, a: &Args, out: &mut dyn Write) -> Result<i32> {
    let whole = |p: &Path| std::path::absolute(p).ctx(|| format!("achar {}", p.display()));
    let to = whole(a.to.as_deref().unwrap_or(Path::new("")))?;
    let a = &Args {
        dir: whole(&a.dir)?,
        ..a.clone()
    };
    let (v, notes) = match open_dry(env, a) {
        Ok((db, opened)) => {
            let v = backup_json(&db.backup(&to)?);
            let lost = problems_of(&opened);
            (v, lost.iter().map(ToString::to_string).collect())
        }
        Err(Error::Locked(_)) => (ask(env, a, "backup", json!({"to": to}))?, Vec::new()),
        Err(e) => return Err(e),
    };
    let damaged = v["damaged"].as_array().map_or(0, Vec::len);
    let code = i32::from(damaged > 0);
    if a.json {
        return print(out, &v.to_string()).map(|()| code);
    }
    let mut t = String::new();
    for n in &notes {
        t += &format!("aviso: {n}\n");
    }
    for b in v["damaged"].as_array().into_iter().flatten() {
        t += &format!(
            "JÁ ESTAVA ESTRAGADO, e está na cópia como está: {}\n",
            b.as_str().unwrap_or_default()
        );
    }
    t += &format!(
        "cópia pronta em {}: tudo até o registro {}, com {} blocos e {:.1} MiB\npara conferir: jepadb verify {}",
        to.display(),
        v["lsn"],
        v["blocks"],
        v["bytes"].as_f64().unwrap_or_default() / (1 << 20) as f64,
        to.display()
    );
    print(out, &t).map(|()| code)
}

/// Apaga uma trajetória, pelo servidor se houver um no ar.
fn erase_command(env: &Env, a: &Args, out: &mut dyn Write) -> Result<i32> {
    let mut order = Value::Object(a.erase.clone());
    if order["person"].is_null() {
        return Err(Error::Invalid(
            "erase: diga quem mandou apagar, com --person".into(),
        ));
    }
    // Sem isto, um nome de pasta errado criaria um banco.
    let v = match open_dry(env, a) {
        Ok((db, _)) => {
            drop(db);
            let options = DbOptions {
                background: false,
                ..DbOptions::default()
            };
            let db = Database::open(env.clone(), &a.dir, a.engine(env)?, options)?.0;
            order["v"] = json!(API_VERSION);
            let v = db.erase_trajectory(&parse(order.to_string().as_bytes())?)?;
            db.close()?;
            v
        }
        Err(Error::Locked(_)) => ask(env, a, "erase_trajectory", order)?,
        Err(e) => return Err(e),
    };
    if a.json {
        return print(out, &v.to_string()).map(|()| 0);
    }
    let list = |k: &str| {
        let all = v[k].as_array().into_iter().flatten();
        all.map(Value::to_string).collect::<Vec<_>>().join(", ")
    };
    let mut t = format!("apagada para sempre: trajetória {}\n", list("erased"));
    let left = list("imagined_left");
    if !left.is_empty() {
        t += &format!(
            "continuam no banco as imaginadas a partir dela: {left}. Para apagá-las também, repita com --trajectory {} --with-imagined\n",
            v["trajectory"]
        );
    }
    if v["clear_bytes_left"].as_u64().is_some_and(|n| n > 0) {
        t += &format!(
            "a fonte foi declarada sem pessoas, e {} bytes em claro dela ficam em arquivos que outras trajetórias usam\n",
            v["clear_bytes_left"]
        );
    }
    print(out, t.trim_end()).map(|()| 0)
}

/// Pergunta ao servidor que está com o banco aberto.
fn ask(env: &Env, a: &Args, action: &str, mut order: Value) -> Result<Value> {
    order["v"] = json!(API_VERSION);
    let file = |name: &str| -> Result<String> {
        let p = a.dir.join(name);
        let b = env.read(&p, 4096).map_err(|e| {
            Error::Locked(format!(
                "outro processo está com o banco aberto, e não é um servidor que responda ({}: {e})",
                p.display()
            ))
        })?;
        Ok(String::from_utf8_lossy(&b).trim().to_owned())
    };
    let (url, token) = (file(ENDPOINT_FILE)?, file(TOKEN_FILE)?);
    let other = |e: &dyn std::fmt::Display| {
        Error::io(
            format!("perguntar ao servidor em {url}"),
            &std::io::Error::other(e.to_string()),
        )
    };
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .ctx(|| "preparar a pergunta".into())?;
    rt.block_on(async {
        let secure = url.starts_with("grpc+tls://");
        let http = url
            .replacen("grpc+tls://", "https://", 1)
            .replacen("grpc://", "http://", 1);
        let mut to = Channel::from_shared(http).map_err(|e| other(&e))?;
        if secure {
            let pem = a
                .tls_cert
                .as_ref()
                .ok_or_else(|| other(&"o servidor usa TLS; passe --tls-cert"))?;
            let pem = env
                .read(pem, 1 << 20)
                .ctx(|| format!("ler {}", pem.display()))?;
            let tls = ClientTlsConfig::new()
                .ca_certificate(Certificate::from_pem(pem))
                .domain_name("localhost");
            to = to.tls_config(tls).map_err(|e| other(&e))?;
        }
        let mut c = FlightClient::new(to.connect().await.map_err(|e| other(&e))?);
        c.add_header("authorization", &format!("Bearer {token}"))
            .map_err(|_| other(&"senha de acesso com letra que não vai em cabeçalho"))?;
        let order = Action::new(action, order.to_string());
        let all: Vec<_> = c
            .do_action(order)
            .await
            .map_err(|e| other(&e))?
            .try_collect()
            .await
            .map_err(|e| other(&e))?;
        all.first()
            .and_then(|b| serde_json::from_slice(b).ok())
            .ok_or_else(|| other(&"resposta vazia"))
    })
}
