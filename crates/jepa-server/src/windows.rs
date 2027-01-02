//! Lotes de treino em Arrow: uma linha por janela.
//!
//! Cada coluna de tensor é uma lista fixa com os passos da janela em seguida. Quem
//! recebe só muda a forma: `patches` vira `(linhas, passos, patches, dimensão)`,
//! sem copiar.

use crate::arrow::{arrow_error, fixed, flag_item, float_item, item, list, Shape, ERROR_COLUMN};
use arrow_array::{
    ArrayRef, BooleanArray, Float16Array, Float32Array, Float64Array, Int64Array, RecordBatch,
    StringArray, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_buffer::{BooleanBufferBuilder, Buffer, MutableBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use jepa_types::{Dtype, Error, Result, StepData};
use std::collections::HashMap;
use std::sync::Arc;

/// Uma janela sorteada e lida.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowRow {
    /// Número do lote a que ela pertence. Um lote grande chega em pedaços.
    pub batch: u64,
    pub trajectory: u64,
    pub first_step: u32,
    /// Chance de ela sair em uma posição do lote.
    pub probability: f64,
    /// Peso para multiplicar a perda.
    pub weight: f64,
    pub content: Content,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Content {
    Steps(Vec<StepData>),
    /// Só a referência à mídia: não há latente para vazar.
    Media {
        uri: String,
        sha256: Option<[u8; 32]>,
    },
}

/// As colunas de tensor de quem manda uma sequência de passos por linha. O replay e
/// a busca usam as mesmas, e o cliente lê as duas do mesmo jeito.
#[derive(Debug, Clone)]
pub(crate) struct Tensors {
    shape: Shape,
    /// Passos por linha.
    steps: usize,
    /// O que não foi pedido nem aparece no esquema.
    patches: bool,
}

impl Tensors {
    pub(crate) fn new(shape: Shape, steps: usize, patches: bool) -> Result<Self> {
        let of_step = [
            if patches { shape.step_numbers() } else { 0 },
            shape.scene_numbers(),
            shape.patches,
            shape.action,
            shape.proprio,
        ];
        let largest = of_step.iter().max().map_or(0, |n| n.saturating_mul(steps));
        if i32::try_from(largest).is_err() {
            return Err(Error::too_large(
                "números em uma linha",
                largest as u64,
                i32::MAX as u64,
            ));
        }
        Ok(Self {
            shape,
            steps,
            patches,
        })
    }

    pub(crate) fn fields(&self) -> Vec<Field> {
        let (shape, steps) = (&self.shape, self.steps);
        let floats = |n| list(float_item(), n);
        let flags = |n| list(flag_item(), n);
        let number = item(shape.dtype);
        let mut f = vec![Field::new("ts_capture_us", list(ts_item(), steps), false)];
        if self.patches {
            let n = steps * shape.step_numbers();
            f.push(Field::new("patches", list(number.clone(), n), false));
        }
        f.push(Field::new("absent", flags(steps * shape.patches), false));
        let n = steps * shape.scene_numbers();
        f.push(Field::new("summary", list(number, n), false));
        if shape.action > 0 {
            f.push(Field::new("action_in", floats(steps * shape.action), false));
            f.push(Field::new("has_action", flags(steps), false));
        }
        if shape.proprio > 0 {
            f.push(Field::new("proprio", floats(steps * shape.proprio), false));
            f.push(Field::new("has_proprio", flags(steps), false));
        }
        f.push(Field::new(ERROR_COLUMN, DataType::Float32, false));
        f
    }

    /// Bytes de uma linha, para dividir mensagens.
    pub(crate) fn row_bytes(&self) -> usize {
        let s = &self.shape;
        let patches = if self.patches { s.step_numbers() } else { 0 };
        let step = (patches + s.scene_numbers()) * s.dtype.size()
            + 4 * (s.action + s.proprio)
            + s.patches
            + 16;
        self.steps * step + 64
    }

    pub(crate) fn patches(&self) -> bool {
        self.patches
    }

    /// Bytes dos *patches* de uma linha.
    pub(crate) fn patch_bytes(&self) -> usize {
        self.steps * self.shape.step_numbers() * self.shape.dtype.size()
    }

    /// Uma linha por sequência, cada uma com todos os passos que o esquema diz.
    ///
    /// `patches` são os de todas as linhas, já em ordem. Sem eles, vêm dos passos.
    pub(crate) fn columns<'a>(
        &self,
        rows: impl ExactSizeIterator<Item = Result<&'a [StepData]>>,
        patches: Option<Buffer>,
        cols: &mut Vec<ArrayRef>,
    ) -> Result<()> {
        let s = &self.shape;
        let n_rows = rows.len();
        let mut all: Vec<&StepData> = Vec::with_capacity(n_rows * self.steps);
        for r in rows {
            let v = r?;
            if v.len() != self.steps {
                return Err(Error::Corrupt(format!(
                    "sequência com {} passos, e o pedido é de {}",
                    v.len(),
                    self.steps
                )));
            }
            all.extend(v);
        }
        let valid = || vec![true; n_rows];
        let put = |item, per_step: usize, values| {
            fixed(item, self.steps * per_step, values, valid()).map(Some)
        };

        let ts = Int64Array::from_iter_values(all.iter().map(|d| d.ts_capture_us));
        cols.extend(put(ts_item(), 1, Arc::new(ts))?);
        if self.patches {
            let n = s.step_numbers();
            let v = match patches {
                Some(b) => {
                    let want = all.len() * n * s.dtype.size();
                    same("bytes de latente", b.len(), want)?;
                    typed(b, s.dtype)
                }
                None => numbers(all.iter().map(|d| &d.patches[..]), n, s.dtype)?,
            };
            cols.extend(put(item(s.dtype), n, v)?);
        }

        let mut absent = BooleanBufferBuilder::new(all.len() * s.patches);
        for d in &all {
            same("marcas de ausência", d.absent.len(), s.patches)?;
            absent.append_slice(&d.absent);
        }
        let absent = BooleanArray::new(absent.finish(), None);
        cols.extend(put(flag_item(), s.patches, Arc::new(absent))?);

        let n = s.scene_numbers();
        let v = numbers(all.iter().map(|d| &d.summary[..]), n, s.dtype)?;
        cols.extend(put(item(s.dtype), n, v)?);

        for (name, n, of) in [
            (
                "ação",
                s.action,
                (|d: &StepData| d.action_in.as_deref()) as fn(&StepData) -> Option<&[f32]>,
            ),
            ("estado do corpo", s.proprio, |d| d.proprio.as_deref()),
        ] {
            let mut has = BooleanBufferBuilder::new(all.len());
            let mut v: Vec<f32> = Vec::with_capacity(all.len() * n);
            for d in &all {
                let x = of(d);
                has.append(x.is_some());
                match x {
                    // Um passo com ação num acervo que dizia não ter: calar seria
                    // jogar dado fora.
                    Some(x) => same(name, x.len(), n)?,
                    None => v.resize(v.len() + n, 0.0),
                }
                v.extend_from_slice(x.unwrap_or_default());
            }
            if n > 0 {
                cols.extend(put(float_item(), n, Arc::new(Float32Array::from(v)))?);
                let has = BooleanArray::new(has.finish(), None);
                cols.extend(put(flag_item(), 1, Arc::new(has))?);
            }
        }

        cols.push(Arc::new(Float32Array::from_iter_values(
            all.chunks(self.steps)
                .map(|w| w.iter().map(|d| d.err_rel_max).fold(0.0, f32::max)),
        )));
        Ok(())
    }
}

/// As colunas de um lote de treino.
#[derive(Debug, Clone)]
pub struct WindowSchema {
    tensors: Tensors,
    media_only: bool,
    schema: SchemaRef,
}

impl WindowSchema {
    pub fn new(
        shape: Shape,
        steps: u32,
        patches: bool,
        media_only: bool,
        metadata: HashMap<String, String>,
    ) -> Result<Self> {
        let tensors = Tensors::new(shape, steps as usize, patches)?;
        let mut f = vec![
            Field::new("batch", DataType::UInt64, false),
            Field::new("trajectory", DataType::UInt64, false),
            Field::new("first_step", DataType::UInt32, false),
            Field::new("probability", DataType::Float64, false),
            Field::new("weight", DataType::Float64, false),
        ];
        if media_only {
            f.push(Field::new("media", DataType::Utf8, false));
            f.push(Field::new("media_sha256", DataType::Utf8, true));
        } else {
            f.extend(tensors.fields());
        }
        Ok(Self {
            tensors,
            media_only,
            schema: Arc::new(Schema::new_with_metadata(f, metadata)),
        })
    }

    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// Bytes de uma linha, para dividir mensagens.
    pub fn row_bytes(&self) -> usize {
        if self.media_only {
            return 2048;
        }
        self.tensors.row_bytes()
    }

    /// Bytes dos *patches* de uma linha. `None`: a resposta não os leva.
    pub(crate) fn patch_bytes(&self) -> Option<usize> {
        (self.tensors.patches && !self.media_only).then(|| self.tensors.patch_bytes())
    }

    pub fn batch(&self, rows: &[WindowRow]) -> Result<RecordBatch> {
        self.batch_with(rows, None)
    }

    /// O mesmo, com os *patches* de todas as linhas já em ordem.
    pub(crate) fn batch_with(
        &self,
        rows: &[WindowRow],
        patches: Option<Buffer>,
    ) -> Result<RecordBatch> {
        let mut cols: Vec<ArrayRef> = vec![
            Arc::new(UInt64Array::from_iter_values(rows.iter().map(|r| r.batch))),
            Arc::new(UInt64Array::from_iter_values(
                rows.iter().map(|r| r.trajectory),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|r| r.first_step),
            )),
            Arc::new(Float64Array::from_iter_values(
                rows.iter().map(|r| r.probability),
            )),
            Arc::new(Float64Array::from_iter_values(
                rows.iter().map(|r| r.weight),
            )),
        ];
        if self.media_only {
            self.media(rows, &mut cols)?;
        } else {
            let steps = rows.iter().map(|r| match &r.content {
                Content::Steps(v) => Ok(&v[..]),
                Content::Media { .. } => Err(wrong_kind()),
            });
            self.tensors.columns(steps, patches, &mut cols)?;
        }
        RecordBatch::try_new(self.schema.clone(), cols).map_err(arrow_error)
    }

    fn media(&self, rows: &[WindowRow], cols: &mut Vec<ArrayRef>) -> Result<()> {
        let mut uris = Vec::with_capacity(rows.len());
        let mut hashes = Vec::with_capacity(rows.len());
        for r in rows {
            let Content::Media { uri, sha256 } = &r.content else {
                return Err(wrong_kind());
            };
            uris.push(uri.as_str());
            hashes.push(sha256.map(|h| h.iter().map(|b| format!("{b:02x}")).collect::<String>()));
        }
        cols.push(Arc::new(StringArray::from_iter_values(uris)));
        cols.push(Arc::new(StringArray::from(hashes)));
        Ok(())
    }
}

fn ts_item() -> Arc<Field> {
    Arc::new(Field::new("item", DataType::Int64, false))
}

fn wrong_kind() -> Error {
    Error::Invalid("lote com janela de latente e de mídia misturadas".into())
}

fn same(what: &str, got: usize, want: usize) -> Result<()> {
    if got == want {
        return Ok(());
    }
    Err(Error::Conflict(format!(
        "{what}: um passo tem {got}, e os outros deste lote têm {want}"
    )))
}

/// Os números de todos os passos, um atrás do outro. Passo sem nenhum vira zeros,
/// e a coluna `absent` diz que ele falta.
fn numbers<'a>(
    steps: impl ExactSizeIterator<Item = &'a [u8]>,
    per_step: usize,
    dtype: Dtype,
) -> Result<ArrayRef> {
    let bytes = per_step * dtype.size();
    let n = steps.len() * per_step;
    // Alinhada em 64, para o outro lado ler sem copiar.
    let mut buf = MutableBuffer::with_capacity(n * dtype.size());
    for s in steps {
        if s.is_empty() {
            buf.extend_zeros(bytes);
        } else {
            same("bytes de latente", s.len(), bytes)?;
            buf.extend_from_slice(s);
        }
    }
    Ok(typed(buf.into(), dtype))
}

/// Os mesmos bytes, como números do tipo da época.
pub(crate) fn typed(b: Buffer, dtype: Dtype) -> ArrayRef {
    let n = b.len() / dtype.size();
    match dtype {
        Dtype::F16 => Arc::new(Float16Array::new(ScalarBuffer::new(b, 0, n), None)),
        Dtype::F32 => Arc::new(Float32Array::new(ScalarBuffer::new(b, 0, n), None)),
        Dtype::Bf16 => Arc::new(UInt16Array::new(ScalarBuffer::new(b, 0, n), None)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, UInt16Type};

    fn shape(action: usize) -> Shape {
        Shape {
            patches: 2,
            dim: 3,
            dtype: Dtype::Bf16,
            scenes: 1,
            action,
            proprio: 0,
        }
    }

    fn step(k: u8, action: Option<Vec<f32>>) -> StepData {
        StepData {
            step_index: k as u32,
            ts_capture_us: k as i64,
            patches: vec![k; 12],
            absent: vec![false, k == 2],
            summary: vec![k; 6],
            action_in: action,
            ..StepData::default()
        }
    }

    fn row(steps: Vec<StepData>) -> WindowRow {
        WindowRow {
            batch: 7,
            trajectory: 1,
            first_step: 1,
            probability: 0.5,
            weight: 1.0,
            content: Content::Steps(steps),
        }
    }

    #[test]
    fn os_passos_da_janela_ficam_em_seguida() {
        let w = WindowSchema::new(shape(2), 2, true, false, HashMap::new()).unwrap();
        let gap = StepData {
            patches: vec![],
            summary: vec![],
            absent: vec![true; 2],
            ..step(9, None)
        };
        let rows = [
            row(vec![step(1, None), step(2, Some(vec![0.5, 1.5]))]),
            row(vec![step(3, Some(vec![2.0, 3.0])), gap]),
        ];
        let b = w.batch(&rows).unwrap();
        let p = b["patches"].as_fixed_size_list();
        assert_eq!(p.value_length(), 12);
        let p = p.values().as_primitive::<UInt16Type>().values();
        assert_eq!(p[0], 0x0101);
        assert_eq!(p[6], 0x0202);
        assert_eq!(p[12], 0x0303);
        assert_eq!(&p[18..24], &[0; 6]);
        let a = b["action_in"].as_fixed_size_list();
        let a = a.values().as_primitive::<Float32Type>().values();
        assert_eq!(&a[..], &[0.0, 0.0, 0.5, 1.5, 2.0, 3.0, 0.0, 0.0]);
        let bits = |c: &str| -> Vec<bool> {
            let l = b[c].as_fixed_size_list();
            l.values().as_boolean().values().iter().collect()
        };
        assert_eq!(bits("has_action"), [false, true, true, false]);
        assert_eq!(
            bits("absent"),
            [false, false, false, true, false, false, true, true]
        );
    }

    /// Uma ação de outro tamanho, ou onde se disse que não havia, é erro. Calar
    /// seria treinar sem ela.
    #[test]
    fn acao_de_outro_tamanho_e_erro() {
        for (declared, sent) in [(0, 2), (2, 3)] {
            let w = WindowSchema::new(shape(declared), 1, true, false, HashMap::new()).unwrap();
            let r = row(vec![step(1, Some(vec![1.0; sent]))]);
            assert_eq!(w.batch(&[r]).unwrap_err().code(), "JEPA_E_CONFLICT");
        }
    }

    #[test]
    fn jepa_0009_r7_modo_de_so_midia_nao_tem_coluna_de_latente() {
        let w = WindowSchema::new(shape(2), 2, true, true, HashMap::new()).unwrap();
        for c in ["patches", "summary", "action_in", "absent"] {
            assert!(w.schema().field_with_name(c).is_err(), "{c}");
        }
        let media = WindowRow {
            content: Content::Media {
                uri: "cam04.mp4".into(),
                sha256: Some([0xab; 32]),
            },
            ..row(vec![])
        };
        let b = w.batch(&[media]).unwrap();
        assert_eq!(b["media"].as_string::<i32>().value(0), "cam04.mp4");
        // E uma janela com latente não entra num lote destes.
        assert!(w.batch(&[row(vec![step(1, None); 2])]).is_err());
    }
}
