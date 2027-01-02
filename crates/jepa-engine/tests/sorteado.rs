//! Milhares de operações em ordem sorteada, com queda, erro e disco cheio no meio,
//! comparadas a cada passo com um modelo na memória, simples o bastante para se ver que
//! está certo. Os outros testes contam histórias que alguém imaginou; este conta as que
//! ninguém imaginou.
//!
//! Mais sementes: `JEPADB_SEMENTES=5000 cargo test --release -p jepa-engine --test sorteado`.

mod comum;

use comum::*;
use jepa_catalog::{Snapshot, TrackKey};
use jepa_engine::{Engine, NewBlock};
use jepa_testkit::{Crash, Fault, Machine, Rng};
use jepa_types::{BlockRef, Role};
use std::fmt::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::Arc;

type Certo<T = ()> = Result<T, String>;

/// O que se sabe de uma trajetória.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Vida {
    Viva,
    Apagada,
    /// Pediu-se para apagar, e a máquina caiu antes da resposta.
    Duvida,
}

#[derive(Debug, Clone)]
struct Uma {
    nome: String,
    x: Trilha,
    vida: Vida,
    /// Até onde o banco confirmou.
    firme: u32,
    /// Até onde se tentou, sem resposta. Depois de uma queda pode estar lá, inteiro.
    tentou: u32,
}

struct Mundo {
    m: Machine,
    rng: Rng,
    db: Option<Engine>,
    todas: Vec<Uma>,
    /// Retratos que alguém segurou, para ler depois.
    velhos: Vec<Arc<Snapshot>>,
    copias: u32,
    conta: [u64; 6],
    historia: String,
}

/// O bloco que começa em `de` tem sempre o mesmo tamanho: pedir de novo é o mesmo pedido.
fn fim(x: &Trilha, de: u32) -> u32 {
    de + 1 + (x.t.0 as u32 * 7 + de * 13) % 6
}

/// Os blocos de uma trajetória no retrato, conferidos como corrente: do passo zero, sem
/// falta nem sobra. Devolve onde acabam.
fn corrente(s: &Snapshot, u: &Uma) -> Certo<(Vec<BlockRef>, u32)> {
    let k = TrackKey {
        epoch: u.x.epoca,
        role: Role::Shared,
        trajectory: u.x.t,
    };
    let blocos: Vec<_> = s.blocks_in(k, 0..u32::MAX).map(|b| b.block).collect();
    let mut at = 0;
    for b in &blocos {
        if b.steps() != (at..fim(&u.x, at)) {
            return Err(format!("{}: {:?}, e devia começar em {at}", u.nome, b));
        }
        at = b.steps().end;
    }
    Ok((blocos, at))
}

impl Mundo {
    fn novo(semente: u64) -> Self {
        let m = Machine::new(semente);
        let db = abre(m.env()).unwrap();
        Self {
            m,
            rng: Rng::new(semente ^ 0x5eed),
            db: Some(db),
            todas: Vec::new(),
            velhos: Vec::new(),
            copias: 0,
            conta: [0; 6],
            historia: String::new(),
        }
    }

    fn db(&self) -> &Engine {
        self.db.as_ref().expect("aberto")
    }

    /// O banco tem exatamente o que o modelo tem.
    fn igual(&self, db: &Engine) -> Certo {
        let s = db.snapshot();
        let mut total = 0;
        for u in &self.todas {
            let t = s.trajectory(u.x.t).ok_or(format!("sumiu {}", u.nome))?;
            let (blocos, at) = corrente(&s, u)?;
            if u.vida == Vida::Apagada {
                let chave = db.cipher(u.x.t).map(drop);
                if !t.erased || !blocos.is_empty() || codigo(chave) != "JEPA_E_SHREDDED" {
                    return Err(format!("{} devia estar apagada", u.nome));
                }
                continue;
            }
            if t.erased || at != u.firme || t.next_step != u.firme {
                return Err(format!("{u:?}, e o banco tem até {at}: {t:?}"));
            }
            for b in &blocos {
                confere(db, b)?;
            }
            total += blocos.len();
        }
        match s.blocks().count() {
            n if n == total => sem_problemas(db),
            n => Err(format!("{n} blocos, e deviam ser {total}")),
        }
    }

    /// Abre, com a máquina caindo outra vez se estiver marcado, e vê o que ficou.
    fn reabre(&mut self) -> Certo {
        self.velhos.clear();
        self.db = None;
        if self.rng.chance(0.3) {
            let n = self.rng.between(1, 15);
            self.m.disk.plan(n, Fault::Crash);
        }
        if self.m.disk.is_down() {
            self.religa();
        }
        let mut abertura = abre(self.m.env());
        if abertura.is_err() {
            self.religa();
            abertura = abre(self.m.env());
        } else if self.m.disk.is_down() {
            drop(abertura);
            self.religa();
            abertura = abre(self.m.env());
        }
        self.m.disk.heal();
        self.db = Some(abertura.map_err(|x| format!("não abre: {x}"))?);
        let s = self.db().snapshot();
        for u in &mut self.todas {
            let t = s.trajectory(u.x.t).ok_or(format!("sumiu {}", u.nome))?;
            if u.vida == Vida::Duvida {
                u.vida = if t.erased { Vida::Apagada } else { Vida::Viva };
            }
            if u.vida == Vida::Viva {
                let (_, at) = corrente(&s, u)?;
                if at < u.firme || at > u.tentou {
                    return Err(format!("{u:?}, e voltou até {at}"));
                }
                u.firme = at;
                u.tentou = at;
            }
            u.x.token = t.writer_token;
        }
        Ok(())
    }

    fn religa(&mut self) {
        let como = *self.rng.pick(&[Crash::Process, Crash::Power]).unwrap();
        self.m.disk.power_off();
        self.m.disk.reboot(como);
        self.m.disk.heal();
        self.conta[0] += 1;
    }

    /// A operação falhou. O banco continua valendo, ou é preciso reabrir?
    fn incerto(&self) -> bool {
        self.m.disk.is_down() || self.db().read_only().is_some()
    }

    fn vivas(&self) -> Vec<usize> {
        let viva = |i: &usize| self.todas[*i].vida == Vida::Viva;
        (0..self.todas.len()).filter(viva).collect()
    }

    fn cria(&mut self) {
        let i = self.todas.len();
        let (nome, clara) = (format!("t{i}"), self.rng.chance(0.4));
        if let Ok(x) = trilha(self.db(), &nome, clara) {
            // Uma resposta que se perdeu pode ter criado esta antes.
            self.todas.push(Uma {
                nome,
                x,
                vida: Vida::Viva,
                firme: 0,
                tentou: 0,
            });
        }
    }

    /// Um grupo com blocos de várias trajetórias, alguns repetidos.
    fn grava(&mut self) -> Certo {
        let mut vivas = self.vivas();
        self.rng.shuffle(&mut vivas);
        vivas.truncate(self.rng.between(1, 4) as usize);
        let (mut grupo, mut quem) = (Vec::new(), Vec::new());
        for i in vivas {
            let u = &self.todas[i];
            let (x, mut at) = (u.x, u.firme);
            for _ in 0..self.rng.between(1, 3) {
                let ate = fim(&x, at);
                let Ok(block) = bloco(self.db(), &x, at..ate) else {
                    break;
                };
                let vezes = 1 + usize::from(self.rng.chance(0.1));
                for _ in 0..vezes {
                    grupo.push(NewBlock {
                        block: block.clone(),
                        writer_token: x.token,
                    });
                    quem.push((i, at, ate));
                }
                at = ate;
            }
        }
        let respostas = self.db().commit(grupo);
        let incerto = self.incerto();
        for ((i, de, ate), r) in quem.into_iter().zip(respostas) {
            let u = &mut self.todas[i];
            match r {
                Ok(c) if c.block.steps() == (de..ate) && u.firme >= de => {
                    u.firme = u.firme.max(ate);
                    u.tentou = u.tentou.max(ate);
                    self.conta[1] += 1;
                }
                Ok(c) => return Err(format!("confirmou {c:?} com {u:?}")),
                // Sem queda, o que foi recusado não pode aparecer nunca.
                Err(_) if incerto => u.tentou = u.tentou.max(ate),
                Err(_) => {}
            }
        }
        Ok(())
    }

    fn apaga(&mut self) -> Certo {
        let Some(&i) = self.rng.pick(&self.vivas()) else {
            return Ok(());
        };
        let t = self.todas[i].x.t;
        let r = self.db().erase(t, &quem());
        let ja = self.db().snapshot().trajectory(t).unwrap().erased;
        self.todas[i].vida = match r {
            Ok(()) => Vida::Apagada,
            Err(_) if self.incerto() => Vida::Duvida,
            // O registro entrou, e o disco não deixou tirar a chave: pedir de novo
            // termina.
            Err(_) if ja => {
                self.m.disk.heal();
                self.db().erase(t, &quem()).map_err(|x| x.to_string())?;
                Vida::Apagada
            }
            Err(_) => Vida::Viva,
        };
        self.conta[2] += 1;
        Ok(())
    }

    fn copia(&mut self) -> Certo {
        self.copias += 1;
        let to = format!("/copias/{}", self.copias);
        let feita = self.db().backup(Path::new(&to));
        if self.m.disk.is_down() {
            return Ok(());
        }
        self.m.disk.heal();
        let la = Engine::open(self.m.env(), Path::new(&to), opcoes());
        match (feita, la) {
            (Ok(f), Ok((la, _))) => {
                self.conta[3] += 1;
                if !f.damaged.is_empty() || la.snapshot().lsn() != f.lsn {
                    return Err(format!("a cópia saiu errada: {f:?}"));
                }
                // O que ficou em dúvida no banco não está confirmado, e não vai.
                self.igual(&la)?;
            }
            (Ok(_), Err(x)) => return Err(format!("a cópia não abre: {x}")),
            (Err(_), Ok((_, r))) if !r.created => return Err("abriu a cópia que falhou".into()),
            (Err(_), _) => {}
        }
        for (p, _) in self.m.disk.files() {
            if p.starts_with(&to) {
                self.m.env().fs.remove_file(&p).map_err(|x| x.to_string())?;
            }
        }
        Ok(())
    }

    /// Quem segurou um retrato lê dele o que lia, menos o que foi apagado.
    fn le_velhos(&mut self) -> Certo {
        for s in &self.velhos {
            for u in &self.todas {
                let Some(t) = s.trajectory(u.x.t) else {
                    continue;
                };
                for b in corrente(s, u)?.0 {
                    let r = confere(self.db(), &b);
                    match u.vida {
                        Vida::Viva => r?,
                        Vida::Apagada if r.is_ok() => {
                            return Err(format!("leu {b:?}, apagada: {t:?}"))
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(())
    }

    fn passo(&mut self) -> Certo {
        let armado = self.rng.chance(0.2);
        if armado {
            let f = *self
                .rng
                .pick(&[Fault::Crash, Fault::Crash, Fault::Error, Fault::Full])
                .unwrap();
            let n = self.rng.between(1, 20);
            self.m.disk.plan(n, f);
            let _ = write!(self.historia, "{f:?} em {n}; ");
        }
        let op = self.rng.below(100);
        let _ = writeln!(self.historia, "op {op}");
        match op {
            0..=11 => self.cria(),
            12..=54 => self.grava()?,
            55..=61 => self.apaga()?,
            62..=71 => {
                let morto = self.rng.uniform(0.0, 0.8);
                if let Ok(c) = self.db().compact(morto) {
                    self.conta[4] += c.moved_blocks;
                }
            }
            72..=75 => {
                let _ = self.db().checkpoint();
            }
            76..=80 => self.copia()?,
            81..=86 => {
                if self.velhos.len() == 3 {
                    self.velhos.remove(0);
                }
                let s = self.db().snapshot();
                self.velhos.push(s);
            }
            87..=91 => {
                let _ = self.db().collect();
            }
            92..=95 => {
                self.velhos.clear();
                let db = self.db.take().unwrap();
                let antes = db.snapshot();
                let fechou = db.close().is_ok();
                self.reabre()?;
                let agora = self.db().snapshot();
                // Fechado com jeito, volta igual em tudo, e não só nos blocos.
                if fechou && !armado && agora.state_hash() != antes.state_hash() {
                    return Err("reabriu com outro catálogo".into());
                }
                self.conta[5] += 1;
            }
            _ => {
                self.m.disk.power_off();
            }
        }
        self.m.clock.advance_us(self.rng.below(8_000_000));
        if self.incerto() {
            self.reabre()?;
        }
        self.m.disk.heal();
        self.le_velhos()?;
        let db = self.db.as_ref().expect("aberto");
        self.igual(db)
    }
}

#[test]
fn qualquer_ordem_da_o_mesmo_que_o_modelo() {
    let quantas = std::env::var("JEPADB_SEMENTES").map_or(30, |s| s.parse().unwrap());
    let proxima = AtomicU64::new(0);
    let linhas = std::thread::available_parallelism().map_or(1, |n| n.get());
    let contas: Vec<[u64; 6]> = std::thread::scope(|s| {
        let todas: Vec<_> = (0..linhas)
            .map(|_| {
                s.spawn(|| {
                    let mut soma = [0; 6];
                    loop {
                        let semente = proxima.fetch_add(1, SeqCst);
                        if semente >= quantas {
                            return soma;
                        }
                        let mut w = Mundo::novo(semente);
                        for n in 0..80 {
                            if let Err(x) = w.passo() {
                                panic!("semente {semente}, passo {n}: {x}\n{}", w.historia);
                            }
                        }
                        soma.iter_mut().zip(w.conta).for_each(|(a, b)| *a += b);
                    }
                })
            })
            .collect();
        todas.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let soma = |i: usize| contas.iter().map(|c| c[i]).sum::<u64>();
    let [quedas, blocos, apagou, copias, mudados, fechou] = [0, 1, 2, 3, 4, 5].map(soma);
    eprintln!("{quantas} sementes: {quedas} quedas, {blocos} blocos, {apagou} exclusões, {copias} cópias, {mudados} mudados, {fechou} fechamentos");
    // Se nada disto aconteceu, o teste não testou nada.
    for n in [quedas, blocos, apagou, copias, mudados, fechou] {
        assert!(n >= quantas, "{contas:?}");
    }
}
