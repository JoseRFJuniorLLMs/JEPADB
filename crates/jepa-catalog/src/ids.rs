//! Identidades que só o catálogo dá.

use jepa_types::wire::{Dec, Enc};
use jepa_types::{BlockRef, EpochId, Lsn, Result, Role, TrajectoryId};
use std::fmt;

macro_rules! id {
    ($(#[$doc:meta])* $nome:ident) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
        pub struct $nome(pub u32);

        impl fmt::Display for $nome {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(f)
            }
        }
    };
}

id!(
    /// Uma câmera, um robô, um simulador. Dada pelo banco, a partir de 1.
    SourceId
);
id!(
    /// Um conjunto de âncoras, com versões. Dado pelo banco, a partir de 1.
    AnchorSetId
);
id!(
    /// Um adaptador entre duas épocas. Dado pelo banco, a partir de 1.
    AdapterId
);

/// Onde um evento está: o registro do log e a posição dentro dele. Um registro é
/// uma transação, com um ou mais eventos.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct EventRef {
    pub lsn: Lsn,
    pub index: u32,
}

impl EventRef {
    pub(crate) const ENCODED_LEN: usize = 12;

    pub(crate) fn encode(self, e: &mut Enc) {
        e.u64(self.lsn.0).u32(self.index);
    }
    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            lsn: Lsn(d.u64()?),
            index: d.u32()?,
        })
    }
}

impl fmt::Display for EventRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.lsn, self.index)
    }
}

/// Os passos de uma trajetória em uma época e papel. Dentro dela `step_index` é
/// contínuo, e há no máximo um bloco para cada passo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TrackKey {
    pub epoch: EpochId,
    pub role: Role,
    pub trajectory: TrajectoryId,
}

impl TrackKey {
    pub(crate) const ENCODED_LEN: usize = 4 + 1 + 8;

    pub fn of(b: &BlockRef) -> Self {
        Self {
            epoch: b.epoch,
            role: b.role,
            trajectory: b.trajectory,
        }
    }

    pub(crate) fn encode(self, e: &mut Enc) {
        e.u32(self.epoch.0)
            .u8(self.role.code())
            .u64(self.trajectory.0);
    }

    pub(crate) fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            epoch: EpochId(d.u32()?),
            role: Role::from_code(d.u8()?)?,
            trajectory: TrajectoryId(d.u64()?),
        })
    }
}

impl fmt::Display for TrackKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "trajetória {}, época {}, papel {}",
            self.trajectory, self.epoch, self.role
        )
    }
}
