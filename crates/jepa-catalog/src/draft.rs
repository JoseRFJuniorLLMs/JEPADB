//! A próxima transação, enquanto se monta.
//!
//! O motor abre um rascunho sobre o retrato mais novo, sob a trava de escrita;
//! quem chama põe nele o que quer mudar; e o motor grava o resultado como **um**
//! registro do log. Um pedido que não vale é recusado aqui, e o rascunho fica como
//! estava: os outros eventos dele continuam de pé.

use crate::event::*;
use crate::ids::SourceId;
use crate::snapshot::{record_hash, Snapshot};
use jepa_types::{BundleId, BundleSpec, EpochId, EpochSpec, Error, Result, TrajectoryId};

/// Uma transação em montagem.
#[derive(Debug, Clone)]
pub struct Draft {
    snap: Snapshot,
    events: Vec<Event>,
}

/// Uma transação pronta: os bytes para o log, e o catálogo depois dela.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// Grave com o tipo [`RECORD_KIND`]. O LSN tem de ser `snapshot.lsn()`.
    pub record: Vec<u8>,
    pub snapshot: Snapshot,
}

impl Draft {
    /// Abre sobre `base`, que tem de ser o retrato **mais novo**, confirmado ou
    /// não. Sobre um antigo, dois pedidos levariam o mesmo número.
    pub fn new(base: &Snapshot) -> Self {
        let mut snap = base.clone();
        snap.lsn = base.lsn.next();
        Self {
            snap,
            events: Vec::new(),
        }
    }

    /// O catálogo com o que já está no rascunho.
    pub fn snapshot(&self) -> &Snapshot {
        &self.snap
    }

    /// O que já está no rascunho, na ordem em que entrou.
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// Nada a gravar: tudo o que se pediu já existia. Quem pediu espera o disco
    /// do mesmo jeito, porque o que existe pode ainda não estar confirmado.
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Valida `ev` e o põe na transação. Em erro, o rascunho não muda.
    pub fn push(&mut self, ev: Event) -> Result<()> {
        let mut next = self.snap.clone();
        next.change(self.events.len() as u32, &ev)?;
        self.snap = next;
        self.events.push(ev);
        Ok(())
    }

    /// Fecha a transação. `None` se não há nada a gravar.
    pub fn finish(mut self) -> Result<Option<Prepared>> {
        if self.events.is_empty() {
            return Ok(None);
        }
        let record = encode_record(&self.events)?;
        self.snap.last_record = record_hash(RECORD_KIND, &record);
        Ok(Some(Prepared {
            record,
            snapshot: self.snap,
        }))
    }

    /// Registra uma época, ou acha a que já é deste espaço.
    ///
    /// O nome não conta: pesos iguais são a mesma época, e pesos diferentes são
    /// outra, mesmo com nome igual. Com outra licença ou outra permissão de perda é
    /// erro: quem pediu não pode achar que vale a dele.
    pub fn epoch(&mut self, name: &str, spec: &EpochSpec) -> Result<EpochId> {
        if let Some(e) = self.snap.epoch_of(spec) {
            let licenses = |s: &EpochSpec| {
                [
                    s.context_encoder.license.clone(),
                    s.target_encoder.license.clone(),
                ]
            };
            if licenses(&e.spec) != licenses(spec) {
                return Err(Error::Conflict(format!(
                    "estes pesos já são a época {}, com outra licença: {:?}",
                    e.id,
                    licenses(&e.spec)
                )));
            }
            if e.spec.lossy_allowed != spec.lossy_allowed {
                let de = |x| if x { "com" } else { "sem" };
                return Err(Error::Conflict(format!(
                    "estes pesos já são a época {}, {} perda permitida, e o pedido é {}",
                    e.id,
                    de(e.spec.lossy_allowed),
                    de(spec.lossy_allowed)
                )));
            }
            return Ok(e.id);
        }
        let id = self.snap.next_epoch();
        self.push(Event::EpochRegistered {
            id,
            name: name.to_owned(),
            spec: spec.clone(),
        })?;
        Ok(id)
    }

    /// Registra um conjunto de modelos, ou acha o igual da mesma época.
    pub fn bundle(&mut self, epoch: EpochId, spec: &BundleSpec) -> Result<BundleId> {
        let same = |b: &&crate::Bundle| b.epoch == epoch && b.spec == *spec;
        if let Some(b) = self.snap.bundles().find(same) {
            return Ok(b.id);
        }
        let id = self.snap.next_bundle();
        self.push(Event::BundleRegistered {
            id,
            epoch,
            spec: spec.clone(),
        })?;
        Ok(id)
    }

    /// Registra uma fonte, ou acha a do mesmo nome.
    pub fn source(&mut self, spec: &SourceSpec) -> Result<SourceId> {
        if let Some(id) = self.snap.source_by_name.get(&spec.name) {
            if **self.snap.source_or(*id)? != *spec {
                return Err(Error::Conflict(format!(
                    "a fonte {} já existe com outro assunto ou outra declaração",
                    spec.name
                )));
            }
            return Ok(*id);
        }
        let id = self.snap.next_source();
        self.push(Event::SourceRegistered {
            id,
            spec: spec.clone(),
        })?;
        Ok(id)
    }

    /// Abre uma trajetória, ou acha a do mesmo nome na mesma fonte.
    pub fn trajectory(&mut self, spec: &TrajectorySpec) -> Result<TrajectoryId> {
        let key = (spec.source, spec.key.clone());
        if let Some(id) = self.snap.trajectory_by_key.get(&key) {
            if self.snap.trajectory_or(*id)?.spec != *spec {
                return Err(Error::Conflict(format!(
                    "{} já é a trajetória {id} desta fonte, com outra origem ou mídia",
                    spec.key
                )));
            }
            return Ok(*id);
        }
        let id = self.snap.next_trajectory();
        self.push(Event::TrajectoryOpened {
            id,
            spec: spec.clone(),
        })?;
        Ok(id)
    }

    /// Assume a escrita de uma trajetória. O número que volta vale daqui em
    /// diante, e quem tinha o anterior passa a ser recusado.
    pub fn writer(&mut self, trajectory: TrajectoryId) -> Result<u64> {
        let token = self.snap.trajectory_or(trajectory)?.writer_token + 1;
        self.push(Event::WriterAcquired { trajectory, token })?;
        Ok(token)
    }
}
