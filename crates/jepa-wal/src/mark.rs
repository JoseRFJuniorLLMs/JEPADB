//! A marca de durabilidade: até que byte um `fsync` do log já devolveu com êxito.
//!
//! A ordem de uma confirmação é: `fsync` do log, marca, `fsync` da marca, resposta.
//! Por isso **tudo o que foi respondido está coberto pela marca**, e a abertura
//! sabe a diferença entre uma escrita que não acabou (corta) e um registro
//! confirmado que se estragou (recusa). Sem ela, o último registro não teria quem
//! o denunciasse: uma queda de energia e um bit trocado nele seriam um corte em
//! silêncio.
//!
//! Custa um `fsync` a mais por grupo, em um arquivo que não muda de tamanho: na
//! máquina em que se mediu, metade do tempo do `fsync` do log.
//!
//! Duas vagas em setores distantes, usadas uma de cada vez. Uma queda estraga no
//! máximo a que estava sendo escrita, e a outra é a confirmação anterior.

use crate::frame::u64_at;
use jepa_types::error::IoContext;
use jepa_types::io::{Env, File, OpenMode};
use jepa_types::Result;
use std::io::ErrorKind;
use std::path::Path;

pub const NAME: &str = "durable.jpd";
const MAGIC: [u8; 8] = *b"JPDMARK1";
const SLOT: usize = 48;
const SLOTS: [u64; 2] = [0, 4096];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Point {
    pub segment: u64,
    pub bytes: u64,
}

#[derive(Debug)]
pub struct Mark {
    file: Box<dyn File>,
    seq: u64,
    last: Point,
    /// A vaga que com certeza está no disco. A próxima escrita vai na outra.
    safe: usize,
}

/// O que a marca diz ao abrir.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Reading {
    /// Até onde, com certeza, um `fsync` já devolveu.
    pub point: Option<Point>,
    /// Falta uma vaga que devia estar lá. Ou a queda foi no meio da escrita dela,
    /// e ninguém recebeu resposta, ou ela se estragou, e dizia um ponto mais
    /// adiante. Não há como saber qual.
    pub incomplete: bool,
}

fn encode(seq: u64, p: Point) -> [u8; SLOT] {
    let mut b = [0u8; SLOT];
    b[..8].copy_from_slice(&MAGIC);
    b[8..16].copy_from_slice(&seq.to_le_bytes());
    b[16..24].copy_from_slice(&p.segment.to_le_bytes());
    b[24..32].copy_from_slice(&p.bytes.to_le_bytes());
    let c = crc32c::crc32c(&b[..44]);
    b[44..].copy_from_slice(&c.to_le_bytes());
    b
}

fn decode(b: &[u8]) -> Option<(u64, Point)> {
    let b = b.get(..SLOT)?;
    (b[..8] == MAGIC && b[44..] == crc32c::crc32c(&b[..44]).to_le_bytes()).then(|| {
        (
            u64_at(b, 8),
            Point {
                segment: u64_at(b, 16),
                bytes: u64_at(b, 24),
            },
        )
    })
}

/// A vaga mais nova: qual é, a sequência e o que diz.
fn newest(bytes: &[u8]) -> Option<(usize, u64, Point)> {
    (0..SLOTS.len())
        .filter_map(|i| decode(bytes.get(SLOTS[i] as usize..)?).map(|(seq, p)| (i, seq, p)))
        .max_by_key(|(_, seq, _)| *seq)
}

fn reading(bytes: &[u8]) -> Reading {
    let Some((slot, seq, point)) = newest(bytes) else {
        return Reading {
            point: None,
            incomplete: bytes.iter().any(|b| *b != 0),
        };
    };
    // As vagas se alternam: ao lado da de número `seq` está a `seq - 1`. Só a
    // primeira marca de todas tem uma vaga vazia como vizinha.
    let other = bytes.get(SLOTS[1 - slot] as usize..).unwrap_or_default();
    let other = other.get(..SLOT).unwrap_or(other);
    let whole = match decode(other) {
        Some((s, _)) => s + 1 == seq,
        None => seq == 1 && other.len() == SLOT && other.iter().all(|b| *b == 0),
    };
    Reading {
        point: Some(point),
        incomplete: !whole,
    }
}

/// A última marca publicada. Sem arquivo, ou com as duas vagas ilegíveis, não há
/// ponto: não se sabe.
pub fn read(env: &Env, dir: &Path) -> Result<Reading> {
    match env.read(&dir.join(NAME), 1 << 16) {
        Ok(b) => Ok(reading(&b)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(Reading::default()),
        Err(e) => Err(e).ctx(|| "ler a marca de durabilidade".into()),
    }
}

impl Mark {
    pub fn open(env: &Env, dir: &Path) -> Result<Self> {
        let path = dir.join(NAME);
        let (safe, seq, last) = match env.read(&path, 1 << 16) {
            Ok(b) => newest(&b).unwrap_or_default(),
            Err(e) if e.kind() == ErrorKind::NotFound => {
                env.publish(&path, &[0; SLOTS[1] as usize + 512])
                    .ctx(|| "criar a marca de durabilidade".into())?;
                Default::default()
            }
            Err(e) => return Err(e).ctx(|| "ler a marca de durabilidade".into()),
        };
        let file = env
            .fs
            .open(&path, OpenMode::ReadWrite)
            .ctx(|| "abrir a marca de durabilidade".into())?;
        // O que se acabou de ler pode estar só na memória do sistema, dado por
        // gravado depois de um `fsync` que falhou: escrever de novo o garante.
        let again = || match seq {
            0 => Ok(()),
            _ => file.write_all_at(SLOTS[safe], &encode(seq, last)),
        };
        again()
            .and_then(|()| file.sync())
            .ctx(|| "sincronizar a marca de durabilidade".into())?;
        Ok(Self {
            file,
            seq,
            last,
            safe,
        })
    }

    /// Publica `p` e espera o disco. Só depois de um `fsync` do segmento ter
    /// devolvido com êxito até ali, e antes de responder a quem espera; e, em um
    /// segmento novo, antes de gravar qualquer coisa nele.
    pub fn advance(&mut self, p: Point) -> Result<()> {
        // Dois `fsync` podem acabar fora de ordem; a marca nunca recua.
        if (p.segment, p.bytes) <= (self.last.segment, self.last.bytes) {
            return Ok(());
        }
        let (slot, seq) = (1 - self.safe, self.seq + 1);
        self.file
            .write_all_at(SLOTS[slot], &encode(seq, p))
            .and_then(|()| self.file.sync())
            .ctx(|| "gravar a marca de durabilidade".into())?;
        self.seq = seq;
        self.last = p;
        self.safe = slot;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vaga_estragada_devolve_a_anterior_e_diz_que_falta_uma() {
        let d = tempfile::tempdir().unwrap();
        let env = Env::os();
        let ler = || read(&env, d.path()).unwrap();
        assert_eq!(ler(), Reading::default());
        let p = |segment, bytes| Point { segment, bytes };
        let certo = |p| Reading {
            point: Some(p),
            incomplete: false,
        };
        let mut m = Mark::open(&env, d.path()).unwrap();
        assert_eq!(ler(), Reading::default(), "nova, e inteira");
        m.advance(p(3, 100)).unwrap();
        assert_eq!(ler(), certo(p(3, 100)));
        m.advance(p(3, 200)).unwrap();
        m.advance(p(3, 150)).unwrap();
        m.advance(p(2, 900)).unwrap();
        assert_eq!(ler(), certo(p(3, 200)));

        let path = d.path().join(NAME);
        let bom = std::fs::read(&path).unwrap();
        // A segunda está na vaga 0. Qualquer bit dela, ou ela toda zerada.
        for i in 0..SLOT * 8 {
            let mut b = bom.clone();
            b[i / 8] ^= 1 << (i % 8);
            std::fs::write(&path, &b).unwrap();
            let r = ler();
            assert_eq!((r.point, r.incomplete), (Some(p(3, 100)), true), "bit {i}");
        }
        let mut b = bom.clone();
        b[..SLOT].fill(0);
        b[SLOTS[1] as usize] ^= 1;
        std::fs::write(&path, &b).unwrap();
        assert_eq!((ler().point, ler().incomplete), (None, true));
        // A de trás, estragada: o ponto é o mesmo, e a falta aparece.
        let mut b = bom;
        b[SLOTS[1] as usize + 20] ^= 1;
        std::fs::write(&path, &b).unwrap();
        assert_eq!((ler().point, ler().incomplete), (Some(p(3, 200)), true));

        // Reabrir e avançar conserta.
        let mut m = Mark::open(&env, d.path()).unwrap();
        m.advance(p(4, 128)).unwrap();
        assert_eq!(ler(), certo(p(4, 128)));
    }
}
