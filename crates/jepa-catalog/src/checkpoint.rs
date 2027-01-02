//! O retrato em bytes, e a abertura a partir do log.
//!
//! O *checkpoint* só poupa tempo: o log é a verdade. Um *checkpoint* que falta,
//! está estragado, é de outra versão ou é de outro log custa reaplicar do começo,
//! e isso é dito em [`OpenReport`]. A codificação é canônica, em ordem de chave,
//! então o *hash* dos bytes é o *hash* do catálogo.
//!
//! Lições do HeraclitusDB que estão aqui: conferir o *hash* antes de decodificar
//! (um corpo estragado pode trazer um tamanho absurdo); o LSN mora **dentro** do
//! retrato, e não em um arquivo ao lado que possa discordar; e recusar retrato
//! que esteja à frente do log, que é o que uma queda de energia pode deixar.

use crate::event::{check_name, AdapterSpec, Sealed, SignalKey, SourceSpec, TrajectorySpec};
use crate::health::{Actor, Baseline, Decision, Health};
use crate::ids::{AdapterId, AnchorSetId, EventRef, SourceId, TrackKey};
use crate::snapshot::*;
use crate::CowMap;
use jepa_types::wire::{Dec, Enc};
use jepa_types::{
    BlockRef, BundleId, BundleSpec, EpochId, EpochSpec, Error, EventLog, Lsn, Result, Role,
    ShardId, TrajectoryId,
};
use std::sync::Arc;

const MAGIC: &[u8; 4] = b"JPC1";
/// A 1 guardava em claro o nome de toda trajetória.
const VERSION: u16 = 2;
/// magic, versão, reservado, tamanho do corpo, BLAKE3 do corpo.
const HEADER: usize = 4 + 2 + 2 + 8 + 32;

/// Como a abertura foi.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OpenReport {
    /// O LSN do *checkpoint* usado; zero se começou do nada.
    pub from_checkpoint: Lsn,
    /// Por que o *checkpoint* não serviu, se havia um.
    pub rejected: Option<String>,
    /// Registros reaplicados.
    pub replayed: u64,
}

impl Snapshot {
    /// Reconstrói o catálogo: usa o *checkpoint* se ele servir, e reaplica o
    /// resto do log. Um registro que não se aplica é corrupção, e é erro.
    pub fn open(checkpoint: Option<&[u8]>, log: &dyn EventLog) -> Result<(Self, OpenReport)> {
        let mut report = OpenReport::default();
        let mut snap = Self::new();
        if let Some(bytes) = checkpoint {
            match Self::from_checkpoint(bytes).and_then(|s| s.belongs_to(log).map(|()| s)) {
                Ok(s) => {
                    report.from_checkpoint = s.lsn;
                    snap = s;
                }
                // Não ler o log não é culpa do *checkpoint*.
                Err(e @ (Error::Io { .. } | Error::ReadOnly(_))) => return Err(e),
                Err(e) => report.rejected = Some(e.to_string()),
            }
        }
        let first = snap.lsn.next();
        if first <= log.head() {
            log.read_from(first, &mut |r| {
                snap = snap.apply_record(r.lsn, r.kind, r.payload).map_err(|e| {
                    Error::Corrupt(format!(
                        "o registro {} do log não se aplica ao catálogo: {e}",
                        r.lsn
                    ))
                })?;
                report.replayed += 1;
                Ok(())
            })?;
        }
        if snap.lsn != log.head() {
            return Err(Error::Corrupt(format!(
                "o log diz ir até o registro {}, e a leitura parou no {}",
                log.head(),
                snap.lsn
            )));
        }
        Ok((snap, report))
    }

    /// Erro se o último registro aplicado não é o que está no log neste LSN.
    fn belongs_to(&self, log: &dyn EventLog) -> Result<()> {
        if self.lsn == Lsn::ZERO {
            return Ok(());
        }
        if self.lsn > log.head() {
            return Err(Error::Stale {
                at: log.head(),
                wanted: self.lsn,
            });
        }
        let (kind, payload) = log.read_one(self.lsn)?;
        if record_hash(kind, &payload) != self.last_record {
            return Err(Error::Corrupt(format!(
                "o registro {} do log não é o que este checkpoint aplicou",
                self.lsn
            )));
        }
        Ok(())
    }

    /// Os bytes do *checkpoint*. Grave com `Env::publish`.
    pub fn to_checkpoint(&self) -> Vec<u8> {
        let mut e = Enc::new();
        e.raw(&[0; HEADER]);
        self.encode(&mut e);
        let mut v = e.into_vec();
        let (head, body) = v.split_at_mut(HEADER);
        let mut h = Enc::new();
        h.raw(MAGIC).u16(VERSION).u16(0).u64(body.len() as u64);
        h.raw(blake3::hash(body).as_bytes());
        head.copy_from_slice(h.as_slice());
        v
    }

    /// Decodifica e confere. Não diz se é do log aberto: isso é com
    /// [`Snapshot::open`].
    pub fn from_checkpoint(bytes: &[u8]) -> Result<Self> {
        let mut d = Dec::new(bytes, "checkpoint do catálogo");
        if d.array::<4>()? != *MAGIC {
            return Err(Error::Format("não é um checkpoint do catálogo".into()));
        }
        let version = (d.u16()?, d.u16()?);
        if version != (VERSION, 0) {
            return Err(Error::Format(format!(
                "checkpoint do catálogo na versão {version:?}; este programa lê a {VERSION}"
            )));
        }
        let (len, hash) = (d.u64()?, d.array::<32>()?);
        if len != d.remaining() as u64 {
            return Err(Error::Corrupt(format!(
                "o checkpoint do catálogo diz ter {len} bytes, e tem {}",
                d.remaining()
            )));
        }
        if *blake3::hash(&bytes[HEADER..]).as_bytes() != hash {
            return Err(Error::Corrupt("checkpoint do catálogo estragado".into()));
        }
        let s = Self::decode(&mut d)?;
        d.finish()?;
        Ok(s)
    }

    /// O *hash* do catálogo inteiro, LSN incluído. Dois catálogos com o mesmo
    /// valor são iguais em tudo.
    pub fn state_hash(&self) -> [u8; 32] {
        let mut e = Enc::new();
        self.encode(&mut e);
        *blake3::hash(e.as_slice()).as_bytes()
    }

    fn encode(&self, e: &mut Enc) {
        e.u64(self.lsn.0).raw(&self.last_record);
        map(e, &self.epochs, |e, _, x| {
            e.u32(x.id.0).str(&x.name);
            x.spec.encode(e);
            e.u8(x.state as u8);
            e.list(&x.roles, |e, r| {
                e.u8(r.code());
            });
            e.list(&x.checks, |e, (at, ok)| {
                at.encode(e);
                e.bool(*ok);
            });
        });
        map(e, &self.bundles, |e, _, x| {
            e.u32(x.id.0).u32(x.epoch.0);
            x.spec.encode(e);
        });
        map(e, &self.sources, |e, k, x| {
            e.u32(k.0);
            x.encode(e);
        });
        map(e, &self.trajectories, |e, _, x| {
            e.u64(x.id.0);
            e.opt(x.sealed.as_ref(), |e, s| s.encode(e));
            // O que se sabe por ter a chave não vai ao disco, nem muda o *hash*.
            match x.sealed {
                Some(_) => x.without_names().encode(e),
                None => x.spec.encode(e),
            }
            e.u64(x.writer_token).bool(x.closed).bool(x.erased);
            e.u32(x.next_step);
        });
        map(e, &self.tracks, |e, k, x| {
            k.encode(e);
            e.u32(x.first).u32(x.end);
        });
        map(e, &self.blocks, |e, _, x| {
            x.block.encode(e);
            e.u64(x.first_lsn.0).u64(x.lsn.0).u32(x.non_finite);
        });
        map(e, &self.gaps, |e, k, n| {
            k.0.encode(e);
            e.u32(k.1).u32(*n);
        });
        map(e, &self.segments, |e, k, x| {
            k.0.encode(e);
            e.u32(x.first).u32(x.end).u8(x.health.code());
            e.u64(x.first_lsn.0).u64(x.last_lsn.0);
            e.list(&x.decisions, |e, at| at.encode(e));
        });
        map(e, &self.shards, |e, k, x| {
            e.raw(&k.0).u32(x.epoch.0).u8(x.role.code());
            e.u64(x.blocks).u64(x.bytes).u64(x.end);
        });
        map(e, &self.decisions, |e, k, x| {
            k.encode(e);
            x.encode_head(e);
        });
        map(e, &self.baselines, |e, k, x| {
            e.u32(k.0 .0).u8(k.1.code()).opt(k.2, |e, s| {
                e.u32(s.0);
            });
            x.baseline.encode(e);
            x.actor.encode(e);
            x.at.encode(e);
        });
        map(e, &self.anchors, |e, _, x| {
            e.u32(x.id.0).u32(x.version).str(&x.name);
            e.list(&x.domains, |e, s| {
                e.str(s);
            });
            e.list(&x.counts, |e, c| {
                c.iter().for_each(|n| {
                    e.u32(*n);
                });
            });
            x.at.encode(e);
        });
        map(e, &self.adapters, |e, _, x| {
            e.u32(x.id.0);
            x.spec.encode(e);
            x.at.encode(e);
        });
        map(e, &self.annotations, |e, _, x| {
            x.track.encode(e);
            x.key.encode(e);
            e.u32(x.first).u32(x.end);
            x.at.encode(e);
        });
        map(e, &self.deliveries, |e, _, x| {
            e.raw(&x.run).u64(x.first_batch).u32(x.batches);
            e.u64(x.catalog.0);
            x.at.encode(e);
        });
    }

    fn decode(d: &mut Dec<'_>) -> Result<Self> {
        let mut s = Self {
            lsn: Lsn(d.u64()?),
            last_record: d.array()?,
            ..Self::default()
        };
        s.epochs = items(d, |d| {
            let id = EpochId(d.u32()?);
            let x = Epoch {
                id,
                name: d.str()?.to_owned(),
                spec: EpochSpec::decode(d)?,
                state: match d.u8()? {
                    0 => EpochState::Registered,
                    1 => EpochState::Active,
                    2 => EpochState::Retired,
                    n => return Err(d.erro(format!("estado de época desconhecido: {n}"))),
                },
                roles: d.list(1, |d| Role::from_code(d.u8()?))?,
                checks: d.list(EventRef::ENCODED_LEN, |d| {
                    Ok((EventRef::decode(d)?, d.bool()?))
                })?,
            };
            Ok((id, Arc::new(x)))
        })?;
        s.bundles = items(d, |d| {
            let id = BundleId(d.u32()?);
            let x = Bundle {
                id,
                epoch: EpochId(d.u32()?),
                spec: BundleSpec::decode(d)?,
            };
            Ok((id, Arc::new(x)))
        })?;
        s.sources = items(d, |d| {
            Ok((SourceId(d.u32()?), Arc::new(SourceSpec::decode(d)?)))
        })?;
        s.trajectories = items(d, |d| {
            let id = TrajectoryId(d.u64()?);
            let x = Trajectory {
                id,
                sealed: d.opt(Sealed::decode)?,
                spec: TrajectorySpec::decode(d)?,
                writer_token: d.u64()?,
                closed: d.bool()?,
                erased: d.bool()?,
                next_step: d.u32()?,
            };
            if x.sealed.is_some() && (x.erased || x.spec != x.without_names()) {
                return Err(d.erro(format!("a trajetória {id} tem nome demais")));
            }
            Ok((id, Arc::new(x)))
        })?;
        s.tracks = items(d, |d| {
            let k = TrackKey::decode(d)?;
            Ok((
                k,
                Track {
                    first: d.u32()?,
                    end: d.u32()?,
                },
            ))
        })?;
        s.blocks = items(d, |d| {
            let block = BlockRef::decode(d)?;
            let x = BlockEntry {
                block,
                first_lsn: Lsn(d.u64()?),
                lsn: Lsn(d.u64()?),
                non_finite: d.u32()?,
            };
            Ok(((TrackKey::of(&block), block.first_step), Arc::new(x)))
        })?;
        s.gaps = items(d, |d| Ok(((TrackKey::decode(d)?, d.u32()?), d.u32()?)))?;
        s.segments = items(d, |d| {
            let track = TrackKey::decode(d)?;
            let x = Segment {
                first: d.u32()?,
                end: d.u32()?,
                health: Health::from_code(d.u8()?)?,
                first_lsn: Lsn(d.u64()?),
                last_lsn: Lsn(d.u64()?),
                decisions: d.list(EventRef::ENCODED_LEN, EventRef::decode)?,
            };
            Ok(((track, x.first), Arc::new(x)))
        })?;
        s.shards = items(d, |d| {
            let id = ShardId(d.array()?);
            let x = Shard {
                epoch: EpochId(d.u32()?),
                role: Role::from_code(d.u8()?)?,
                blocks: d.u64()?,
                bytes: d.u64()?,
                end: d.u64()?,
            };
            Ok((id, x))
        })?;
        s.decisions = items(d, |d| {
            Ok((EventRef::decode(d)?, Arc::new(Decision::decode_head(d)?)))
        })?;
        s.baselines = items(d, |d| {
            let k = (
                EpochId(d.u32()?),
                Role::from_code(d.u8()?)?,
                d.opt(|d| Ok(SourceId(d.u32()?)))?,
            );
            let x = BaselineEntry {
                baseline: Baseline::decode(d)?,
                actor: Actor::decode(d)?,
                at: EventRef::decode(d)?,
            };
            Ok((k, Arc::new(x)))
        })?;
        s.anchors = items(d, |d| {
            let id = AnchorSetId(d.u32()?);
            let x = AnchorInfo {
                id,
                version: d.u32()?,
                name: d.str()?.to_owned(),
                domains: d.list(4, |d| Ok(d.str()?.to_owned()))?,
                counts: d.list(12, |d| Ok([d.u32()?, d.u32()?, d.u32()?]))?,
                at: EventRef::decode(d)?,
            };
            Ok((id, Arc::new(x)))
        })?;
        s.adapters = items(d, |d| {
            let id = AdapterId(d.u32()?);
            let x = Adapter {
                id,
                spec: AdapterSpec::decode(d)?,
                at: EventRef::decode(d)?,
            };
            Ok((id, Arc::new(x)))
        })?;
        s.annotations = items(d, |d| {
            let x = AnnotationInfo {
                track: TrackKey::decode(d)?,
                key: SignalKey::decode(d)?,
                first: d.u32()?,
                end: d.u32()?,
                at: EventRef::decode(d)?,
            };
            Ok(((x.track, x.first, x.at), Arc::new(x)))
        })?;
        s.deliveries = items(d, |d| {
            let x = DeliveryInfo {
                run: d.array()?,
                first_batch: d.u64()?,
                batches: d.u32()?,
                catalog: Lsn(d.u64()?),
                at: EventRef::decode(d)?,
            };
            Ok((x.at, Arc::new(x)))
        })?;

        for (k, _) in s.segments.iter().filter(|(_, g)| g.is_waiting()) {
            s.waiting.insert(*k, ());
        }
        for e in s.epochs.values() {
            s.epoch_by_print.insert(e.spec.fingerprint(), e.id);
        }
        for (id, x) in s.sources.iter() {
            check_name("o nome da fonte", &x.name)?;
            s.source_by_name.insert(x.name.clone(), *id);
        }
        for t in s.trajectories.values().filter(|t| t.name().is_some()) {
            s.trajectory_by_key
                .insert((t.spec.source, t.spec.key.clone(), t.id), ());
        }
        Ok(s)
    }
}

fn map<K: Ord + Clone, V: Clone>(
    e: &mut Enc,
    m: &CowMap<K, V>,
    mut f: impl FnMut(&mut Enc, &K, &V),
) {
    e.u64(m.len() as u64);
    m.iter().for_each(|(k, v)| f(e, k, v));
}

/// Lê um mapa. As chaves têm de vir em ordem e sem repetir: assim só há uma
/// codificação para cada catálogo.
fn items<K: Ord + Clone, V: Clone>(
    d: &mut Dec<'_>,
    mut f: impl FnMut(&mut Dec<'_>) -> Result<(K, V)>,
) -> Result<CowMap<K, V>> {
    let n = d.u64()?;
    let mut m = CowMap::new();
    for _ in 0..n {
        let (k, v) = f(d)?;
        if m.last().is_some_and(|(last, _)| *last >= k) {
            return Err(d.erro("chaves fora de ordem".into()));
        }
        m.insert(k, v);
    }
    Ok(m)
}
