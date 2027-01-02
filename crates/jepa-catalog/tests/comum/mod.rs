//! Um log em memória e um mundo pequeno para os testes do catálogo.
#![allow(dead_code)]

use jepa_catalog::*;
use jepa_types::*;
use std::sync::Mutex;

#[derive(Debug, Default)]
pub struct MemLog(pub Mutex<Vec<(u16, Vec<u8>)>>);

impl MemLog {
    pub fn cut(&self, n: usize) -> MemLog {
        MemLog(Mutex::new(self.0.lock().unwrap()[..n].to_vec()))
    }
}

impl EventLog for MemLog {
    fn append(&self, kind: u16, payload: &[u8]) -> Result<Lsn> {
        let mut v = self.0.lock().unwrap();
        v.push((kind, payload.to_vec()));
        Ok(Lsn(v.len() as u64))
    }
    fn sync(&self, _: Lsn) -> Result<()> {
        Ok(())
    }
    fn head(&self) -> Lsn {
        Lsn(self.0.lock().unwrap().len() as u64)
    }
    fn durable(&self) -> Lsn {
        self.head()
    }
    fn read_from(&self, from: Lsn, f: &mut dyn FnMut(LogRecord<'_>) -> Result<()>) -> Result<()> {
        let v = self.0.lock().unwrap();
        for (i, (kind, payload)) in v.iter().enumerate().skip(from.0.max(1) as usize - 1) {
            f(LogRecord {
                lsn: Lsn(i as u64 + 1),
                hlc: i as u64,
                kind: *kind,
                payload,
            })?;
        }
        Ok(())
    }
    fn read_one(&self, lsn: Lsn) -> Result<(u16, Vec<u8>)> {
        let v = self.0.lock().unwrap();
        v.get((lsn.0 as usize).wrapping_sub(1))
            .cloned()
            .ok_or_else(|| Error::NotFound(format!("registro {lsn}")))
    }
}

/// Uma cifra de brinquedo: o contrário dela é ela mesma.
pub fn seal(t: TrajectoryId, name: &[u8]) -> Vec<u8> {
    name.iter().map(|b| b ^ 0xA5 ^ t.0 as u8).collect()
}

/// Abre os nomes, como o motor ao abrir o banco.
pub fn unlocked(mut s: Snapshot) -> Snapshot {
    let left = s.unlock(|t, sealed| Ok(Some(seal(t, sealed)))).unwrap();
    assert_eq!(left, Locked::default());
    s
}

/// Um catálogo com o log dele, como o motor faria: valida antes de gravar.
#[derive(Debug, Default)]
pub struct World {
    pub log: MemLog,
    pub snap: Snapshot,
    pub next_offset: u64,
}

impl World {
    /// Como o motor: monta, grava, e só então o catálogo muda.
    pub fn update<T>(&mut self, f: impl FnOnce(&mut Draft) -> Result<T>) -> Result<T> {
        let mut d = Draft::new(&self.snap);
        let value = f(&mut d)?;
        d.seal(|t, name| Ok(seal(t, &name)))?;
        if let Some(p) = d.finish()? {
            let lsn = self.log.append(RECORD_KIND, &p.record)?;
            assert_eq!(lsn, p.snapshot.lsn());
            self.snap = p.snapshot;
        }
        Ok(value)
    }

    pub fn apply(&mut self, ev: Event) -> Result<EventRef> {
        self.update(|d| d.push(ev))?;
        Ok(EventRef {
            lsn: self.snap.lsn(),
            index: 0,
        })
    }

    /// Uma época com os pesos `n`, já ativa no papel `shared`.
    pub fn active_epoch(&mut self, n: u8, dim: u32) -> EpochId {
        let id = self.update(|d| d.epoch("época", &epoch(n, dim))).unwrap();
        self.apply(check(id, true)).unwrap();
        id
    }

    pub fn source(&mut self, name: &str) -> SourceId {
        self.update(|d| d.source(&source(name))).unwrap()
    }

    /// Uma trajetória nova, já com escritor.
    pub fn trajectory(&mut self, source: SourceId, key: &str) -> TrajectoryId {
        self.update(|d| {
            let id = d.trajectory(&trajectory(source, key))?;
            d.writer(id)?;
            Ok(id)
        })
        .unwrap()
    }

    pub fn block(&mut self, epoch: EpochId, t: TrajectoryId, first: u32, n: u16) -> BlockRef {
        let offset = self.next_offset + 4096;
        self.next_offset = offset;
        BlockRef {
            addr: BlockAddr {
                shard: shard(epoch),
                offset,
                len: 100 + n as u64,
                block: BlockId([offset as u8; 16]),
                hash: *blake3::hash(&offset.to_le_bytes()).as_bytes(),
            },
            trajectory: t,
            epoch,
            role: Role::Shared,
            bundle: BundleId(0),
            first_step: first,
            step_count: n,
            gap_steps: 0,
            min_ts_capture_us: first as i64,
            max_ts_capture_us: first as i64 + n as i64,
        }
    }

    pub fn commit(&mut self, e: EpochId, t: TrajectoryId, first: u32, n: u16) -> Result<EventRef> {
        let block = self.block(e, t, first, n);
        let writer_token = self.snap.trajectory(t).map_or(0, |t| t.writer_token);
        self.apply(Event::Commit {
            blocks: vec![CommittedBlock {
                block,
                writer_token,
                gaps: vec![],
                non_finite: 0,
            }],
        })
    }
}

/// O arquivo em que o teste põe os blocos da época.
pub fn shard(epoch: EpochId) -> ShardId {
    ShardId([epoch.0 as u8; 16])
}

pub fn track(epoch: EpochId, trajectory: TrajectoryId) -> TrackKey {
    TrackKey {
        epoch,
        role: Role::Shared,
        trajectory,
    }
}

pub fn encoder(n: u8) -> EncoderId {
    EncoderId {
        weights_sha256: [n; 32],
        license: "MIT".into(),
        ema_of: None,
    }
}

pub fn epoch(n: u8, dim: u32) -> EpochSpec {
    EpochSpec {
        context_encoder: encoder(n),
        target_encoder: encoder(n),
        preprocess_sha256: [0; 32],
        normalization: Normalization::LayerNorm,
        latent_dim: dim,
        grid: (2, 2),
        tubelet: (1, 16, 16),
        dtype: Dtype::F16,
        metric: Metric::Cosine,
        lossy_allowed: false,
    }
}

pub fn check(epoch: EpochId, passed: bool) -> Event {
    Event::EpochChecked(EpochCheck {
        epoch,
        passed,
        reasons: Reasons::default().with(if passed {
            Reason::Passed
        } else {
            Reason::LowRank
        }),
        references: vec![(Role::Shared, Metrics::default())],
        actor: Actor::Watchdog(1),
        note: String::new(),
    })
}

pub fn source(name: &str) -> SourceSpec {
    SourceSpec {
        name: name.into(),
        domain: "rua".into(),
        // Das duas espécies, conforme o nome.
        without_people: name.len().is_multiple_of(2),
    }
}

pub fn trajectory(source: SourceId, key: &str) -> TrajectorySpec {
    TrajectorySpec {
        source,
        key: key.into(),
        origin: Origin::Observed,
        media: None,
    }
}

pub fn decision(to: Health, actor: Actor, t: TrackKey, steps: std::ops::Range<u32>) -> Event {
    Event::Health(Decision {
        to,
        reasons: Reasons::default().with(Reason::Manual),
        source: None,
        metrics: None,
        baseline: None,
        score: 1.0,
        confidence: 1.0,
        actor,
        note: String::new(),
        at_us: 0,
        ranges: vec![StepRange {
            track: t,
            first: steps.start,
            end: steps.end,
        }],
    })
}

pub fn watchdog() -> Actor {
    Actor::Watchdog(1)
}
