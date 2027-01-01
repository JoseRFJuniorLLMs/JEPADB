//! Um passo antes de entrar: o que se exige dele, e como se sabe que é o mesmo.

use jepa_format::num::first_non_finite;
use jepa_types::{Dtype, Error, NonFinite, Result, StepData, StepInput};

/// O que todo passo de uma trilha tem de ter.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Shape {
    pub dtype: Dtype,
    pub dim: usize,
    pub patches: usize,
    pub scene_count: usize,
    pub action_dim: usize,
    pub proprio_dim: usize,
    pub non_finite: NonFinite,
}

/// Um passo conferido.
#[derive(Debug)]
pub(crate) struct Checked {
    /// Os ausentes que o cliente marcou, mais os que tinham número não finito.
    pub absent: Vec<bool>,
    /// Identidade do conteúdo: reenviar o mesmo dá o mesmo.
    pub digest: [u8; 32],
    /// O que ocupa na fila.
    pub bytes: u64,
}

fn invalid<T>(s: String) -> Result<T> {
    Err(Error::Invalid(s))
}

impl Shape {
    fn vector(&self) -> usize {
        self.dim * self.dtype.size()
    }

    /// Confere tudo o que o bloco exigiria. Depois daqui o passo sempre entra, e
    /// por isso um pedido é aceito inteiro ou recusado inteiro.
    pub fn check(&self, s: &StepInput) -> Result<Checked> {
        let n = self.patches;
        if !(s.absent.is_empty() || s.absent.len() == n) {
            return invalid(format!("{} marcas de ausente, de {n}", s.absent.len()));
        }
        let mut absent = s.absent.clone();
        absent.resize(n, false);
        let all_absent = absent.iter().all(|a| *a);
        let want = n * self.vector();
        if s.patches.len() != want && !(s.patches.is_empty() && all_absent) {
            return invalid(format!(
                "{} bytes de patches, e a época pede {want}",
                s.patches.len()
            ));
        }
        for (i, v) in s.patches.chunks_exact(self.vector()).enumerate() {
            if absent[i] || first_non_finite(v, self.dtype).is_none() {
                continue;
            }
            if self.non_finite == NonFinite::Reject {
                return Err(Error::NonFinite(format!("no patch {i}")));
            }
            absent[i] = true;
        }
        self.summary(s, absent.iter().all(|a| *a))?;
        column(s.action_in.as_deref(), self.action_dim, "ação")?;
        column(s.proprio.as_deref(), self.proprio_dim, "estado do corpo")?;

        let extra =
            s.summary.as_ref().map_or(0, Vec::len) + 4 * (self.action_dim + self.proprio_dim);
        Ok(Checked {
            digest: self.digest(s, &absent),
            absent,
            bytes: (s.patches.len() + extra + 128) as u64,
        })
    }

    fn summary(&self, s: &StepInput, nothing: bool) -> Result<()> {
        match &s.summary {
            None if nothing || self.scene_count == 1 => Ok(()),
            None => invalid(format!(
                "falta o resumo: são {} por passo, e só a fonte sabe todos",
                self.scene_count
            )),
            Some(v) if v.len() != self.scene_count * self.vector() => invalid(format!(
                "{} bytes de resumo, e não {}",
                v.len(),
                self.scene_count * self.vector()
            )),
            Some(v) if first_non_finite(v, self.dtype).is_some() => {
                Err(Error::NonFinite("no resumo".into()))
            }
            Some(_) => Ok(()),
        }
    }

    fn digest(&self, s: &StepInput, absent: &[bool]) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(&s.ts_capture_us.to_le_bytes());
        // Patches presentes em seguida entram de uma vez.
        let v = self.vector();
        let mut i = 0;
        while i < absent.len() {
            let end = (i..absent.len())
                .find(|j| absent[*j] != absent[i])
                .unwrap_or(absent.len());
            h.update(&[absent[i] as u8]);
            h.update(&(end as u32).to_le_bytes());
            if !absent[i] {
                h.update(&s.patches[i * v..end * v]);
            }
            i = end;
        }
        for c in [&s.action_in, &s.proprio] {
            h.update(&[c.is_some() as u8]);
            for x in c.iter().flatten() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        h.update(&[s.summary.is_some() as u8]);
        h.update(s.summary.as_deref().unwrap_or(&[]));
        *h.finalize().as_bytes()
    }

    /// O passo enviado é o que está gravado?
    pub fn is_stored(&self, s: &StepInput, c: &Checked, d: &StepData) -> bool {
        let v = self.vector();
        // Em bloco com perda os vetores não voltam iguais, e não há como cobrar.
        let same_vectors = d.err_rel_max > 0.0
            || (0..self.patches)
                .filter(|i| !c.absent[*i])
                .all(|i| s.patches[i * v..][..v] == d.patches[i * v..][..v]);
        s.ts_capture_us == d.ts_capture_us
            && c.absent == d.absent
            && same_vectors
            && s.action_in == d.action_in
            && s.proprio == d.proprio
            && s.summary.as_ref().is_none_or(|s| *s == d.summary)
    }
}

fn column(v: Option<&[f32]>, dim: usize, what: &str) -> Result<()> {
    match v {
        None => Ok(()),
        Some(v) if v.len() != dim || dim == 0 => invalid(format!(
            "{what} com {} números, e a trilha tem {dim}",
            v.len()
        )),
        Some(v) if !v.iter().all(|x| x.is_finite()) => Err(Error::NonFinite(format!("em {what}"))),
        Some(_) => Ok(()),
    }
}
