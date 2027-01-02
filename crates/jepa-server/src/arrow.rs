//! Passos em Arrow, na ida e na volta.
//!
//! BF16 não é o `HalfFloat` do Arrow: vai como `UInt16` com a extensão
//! `jepadb.bf16`, e quem não conhece a extensão vê inteiros, não números errados.

use crate::windows::typed;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int64Type, UInt32Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, Int64Array, RecordBatch,
    UInt32Array,
};
use arrow_buffer::{BooleanBuffer, Buffer, MutableBuffer, NullBuffer};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use jepa_types::{Dtype, EpochSpec, Error, Result, StepData, StepInput};
use std::collections::HashMap;
use std::sync::Arc;

/// Nome da extensão Arrow de um número BF16.
pub const BF16_EXTENSION: &str = "jepadb.bf16";

/// O maior erro relativo de reconstrução da linha. Só vem na leitura.
pub const ERROR_COLUMN: &str = "err_rel_max";

/// As colunas que um lote de passos pode ter.
const STEP_COLUMNS: [&str; 8] = [
    "step_index",
    "ts_capture_us",
    "patches",
    "absent",
    "summary",
    "action_in",
    "proprio",
    ERROR_COLUMN,
];

/// A forma de um passo: o que é preciso para montar e conferir as colunas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub patches: usize,
    pub dim: usize,
    pub dtype: Dtype,
    /// Vetores de resumo por passo.
    pub scenes: usize,
    pub action: usize,
    pub proprio: usize,
}

impl Shape {
    pub fn new(spec: &EpochSpec, action: usize, proprio: usize) -> Self {
        Self {
            patches: spec.num_patches() as usize,
            dim: spec.latent_dim as usize,
            dtype: spec.dtype,
            scenes: 1,
            action,
            proprio,
        }
    }

    pub(crate) fn step_numbers(&self) -> usize {
        self.patches * self.dim
    }

    pub(crate) fn scene_numbers(&self) -> usize {
        self.scenes * self.dim
    }

    /// Bytes de um passo inteiro, para dividir mensagens.
    pub fn step_bytes(&self) -> usize {
        (self.step_numbers() + self.scene_numbers()) * self.dtype.size()
            + 4 * (self.action + self.proprio)
            + 64
    }
}

/// Um número da época, como campo de uma lista.
pub(crate) fn item(dtype: Dtype) -> Arc<Field> {
    Arc::new(match dtype {
        Dtype::F16 => Field::new("item", DataType::Float16, false),
        Dtype::F32 => Field::new("item", DataType::Float32, false),
        Dtype::Bf16 => {
            Field::new("item", DataType::UInt16, false).with_metadata(HashMap::from([(
                "ARROW:extension:name".to_owned(),
                BF16_EXTENSION.to_owned(),
            )]))
        }
    })
}

pub(crate) fn list(item: Arc<Field>, n: usize) -> DataType {
    DataType::FixedSizeList(item, n as i32)
}

pub(crate) fn float_item() -> Arc<Field> {
    Arc::new(Field::new("item", DataType::Float32, false))
}

pub(crate) fn flag_item() -> Arc<Field> {
    Arc::new(Field::new("item", DataType::Boolean, false))
}

/// O esquema de passos desta forma. Ação e corpo só aparecem quando existem.
pub fn step_schema(shape: &Shape, metadata: HashMap<String, String>) -> SchemaRef {
    step_schema_with(shape, true, metadata)
}

/// O mesmo, com ou sem os *patches*.
pub fn step_schema_with(
    shape: &Shape,
    patches: bool,
    metadata: HashMap<String, String>,
) -> SchemaRef {
    let mut f = vec![
        Field::new("step_index", DataType::UInt32, false),
        Field::new("ts_capture_us", DataType::Int64, false),
        Field::new(
            "patches",
            list(item(shape.dtype), shape.step_numbers()),
            true,
        ),
        Field::new("absent", list(flag_item(), shape.patches), true),
        Field::new(
            "summary",
            list(item(shape.dtype), shape.scene_numbers()),
            true,
        ),
    ];
    if shape.action > 0 {
        f.push(Field::new(
            "action_in",
            list(float_item(), shape.action),
            true,
        ));
    }
    if shape.proprio > 0 {
        f.push(Field::new(
            "proprio",
            list(float_item(), shape.proprio),
            true,
        ));
    }
    f.push(Field::new(ERROR_COLUMN, DataType::Float32, false));
    f.retain(|f| patches || f.name() != "patches");
    Arc::new(Schema::new_with_metadata(f, metadata))
}

/// Uma coluna de números da época a partir dos bytes de cada linha. Linha vazia
/// vira nulo, com zeros embaixo.
fn numbers<'a>(
    rows: impl ExactSizeIterator<Item = &'a [u8]>,
    per_row: usize,
    dtype: Dtype,
) -> Result<ArrayRef> {
    let bytes = per_row * dtype.size();
    let mut valid = Vec::with_capacity(rows.len());
    // Memória alinhada em 64, para o outro lado ler sem copiar.
    let mut buf = MutableBuffer::with_capacity(bytes * rows.len());
    for r in rows {
        valid.push(!r.is_empty());
        if r.is_empty() {
            buf.extend_zeros(bytes);
        } else if r.len() == bytes {
            buf.extend_from_slice(r);
        } else {
            return Err(Error::Corrupt(format!(
                "passo com {} bytes, e a época pede {bytes}",
                r.len()
            )));
        }
    }
    let values = typed(buf.into(), dtype);
    fixed(item(dtype), per_row, values, valid)
}

fn floats<'a>(
    rows: impl ExactSizeIterator<Item = Option<&'a [f32]>>,
    per_row: usize,
) -> Result<ArrayRef> {
    let mut valid = Vec::with_capacity(rows.len());
    let mut v = Vec::with_capacity(per_row * rows.len());
    for r in rows {
        valid.push(r.is_some());
        match r {
            None => v.resize(v.len() + per_row, 0.0),
            Some(r) if r.len() == per_row => v.extend_from_slice(r),
            Some(r) => {
                return Err(Error::Corrupt(format!(
                    "{} números onde cabem {per_row}",
                    r.len()
                )))
            }
        }
    }
    fixed(
        float_item(),
        per_row,
        Arc::new(Float32Array::from(v)),
        valid,
    )
}

fn flags<'a>(rows: impl ExactSizeIterator<Item = &'a [bool]>, per_row: usize) -> Result<ArrayRef> {
    let mut valid = Vec::with_capacity(rows.len());
    let mut v = Vec::with_capacity(per_row * rows.len());
    for r in rows {
        valid.push(!r.is_empty());
        v.extend_from_slice(r);
        v.resize(valid.len() * per_row, false);
    }
    fixed(
        flag_item(),
        per_row,
        Arc::new(BooleanArray::new(BooleanBuffer::from(v), None)),
        valid,
    )
}

pub(crate) fn fixed(
    item: Arc<Field>,
    per_row: usize,
    values: ArrayRef,
    valid: Vec<bool>,
) -> Result<ArrayRef> {
    let nulls = valid.contains(&false).then(|| NullBuffer::from(valid));
    Ok(Arc::new(
        FixedSizeListArray::try_new(item, per_row as i32, values, nulls).map_err(arrow_error)?,
    ))
}

pub(crate) fn arrow_error(e: arrow_schema::ArrowError) -> Error {
    Error::Invalid(format!("Arrow: {e}"))
}

/// O tamanho de uma lista fixa do lote, ou zero se a coluna não veio.
pub fn list_len(schema: &Schema, column: &str) -> Result<usize> {
    match schema.field_with_name(column).map(Field::data_type) {
        Err(_) => Ok(0),
        Ok(DataType::FixedSizeList(_, n)) => Ok(*n as usize),
        Ok(t) => Err(Error::Invalid(format!(
            "coluna {column}: esperava lista fixa, veio {t}"
        ))),
    }
}

/// Passos lidos do banco, prontos para enviar, um por linha.
pub fn steps_to_batch(
    shape: &Shape,
    schema: &SchemaRef,
    steps: &[StepData],
) -> Result<RecordBatch> {
    steps_to_batch_with(shape, schema, steps, None)
}

/// O mesmo. `patches` são os de todos os passos, já em ordem, com zeros no buraco;
/// sem eles, vêm dos passos.
pub(crate) fn steps_to_batch_with(
    shape: &Shape,
    schema: &SchemaRef,
    steps: &[StepData],
    patches: Option<Buffer>,
) -> Result<RecordBatch> {
    // Buraco de captura vai nulo, e não como zeros que alguém possa treinar.
    fn present<'a>(s: &StepData, v: &'a [u8]) -> &'a [u8] {
        if s.is_gap() {
            &[]
        } else {
            v
        }
    }
    let mut cols: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from_iter_values(
            steps.iter().map(|s| s.step_index),
        )),
        Arc::new(Int64Array::from_iter_values(
            steps.iter().map(|s| s.ts_capture_us),
        )),
    ];
    if schema.field_with_name("patches").is_ok() {
        let n = shape.step_numbers();
        cols.push(match patches {
            Some(b) => {
                let valid = steps.iter().map(|s| !s.is_gap()).collect();
                fixed(item(shape.dtype), n, typed(b, shape.dtype), valid)?
            }
            None => numbers(steps.iter().map(|s| present(s, &s.patches)), n, shape.dtype)?,
        });
    }
    cols.push(flags(
        steps.iter().map(|s| s.absent.as_slice()),
        shape.patches,
    )?);
    cols.push(numbers(
        steps.iter().map(|s| present(s, &s.summary)),
        shape.scene_numbers(),
        shape.dtype,
    )?);
    if shape.action > 0 {
        cols.push(floats(
            steps.iter().map(|s| s.action_in.as_deref()),
            shape.action,
        )?);
    }
    if shape.proprio > 0 {
        cols.push(floats(
            steps.iter().map(|s| s.proprio.as_deref()),
            shape.proprio,
        )?);
    }
    cols.push(Arc::new(Float32Array::from_iter_values(
        steps.iter().map(|s| s.err_rel_max),
    )));
    RecordBatch::try_new(schema.clone(), cols).map_err(arrow_error)
}

/// Uma lista fixa de um lote recebido, já conferida: tipo, tamanho e nulos.
struct ListColumn<'a> {
    array: &'a FixedSizeListArray,
}

impl<'a> ListColumn<'a> {
    fn find(
        batch: &'a RecordBatch,
        name: &str,
        per_row: usize,
        want: &DataType,
    ) -> Result<Option<Self>> {
        let Some(c) = batch.column_by_name(name) else {
            return Ok(None);
        };
        let wrong = |why: String| Error::Invalid(format!("coluna {name}: {why}"));
        let array = c
            .as_fixed_size_list_opt()
            .ok_or_else(|| wrong(format!("esperava lista fixa, veio {}", c.data_type())))?;
        if array.value_length() as usize != per_row {
            return Err(wrong(format!(
                "{} por passo, e a época pede {per_row}",
                array.value_length()
            )));
        }
        if array.values().data_type() != want {
            return Err(wrong(format!(
                "números em {}, e a época pede {want}",
                array.values().data_type()
            )));
        }
        if array.values().null_count() > 0 {
            return Err(wrong(
                "nulo dentro de um passo; o nulo vale para o passo inteiro".into(),
            ));
        }
        Ok(Some(Self { array }))
    }

    /// Os bytes da linha, sem copiar; `None` se nula.
    fn bytes(&self, row: usize, size: usize) -> Option<&'a [u8]> {
        if self.array.is_null(row) {
            return None;
        }
        let per_row = self.array.value_length() as usize;
        let data = self.array.values();
        // O deslocamento de um lote fatiado já vem aplicado no tampão tipado.
        let all: &[u8] = match data.data_type() {
            DataType::Float16 => data
                .as_primitive::<arrow_array::types::Float16Type>()
                .values()
                .inner(),
            DataType::Float32 => data.as_primitive::<Float32Type>().values().inner(),
            DataType::UInt16 => data
                .as_primitive::<arrow_array::types::UInt16Type>()
                .values()
                .inner(),
            _ => return None,
        };
        let from = self.array.value_offset_at(row) * size;
        all.get(from..from + per_row * size)
    }

    fn floats(&self, row: usize) -> Option<Vec<f32>> {
        (!self.array.is_null(row)).then(|| {
            self.array
                .value(row)
                .as_primitive::<Float32Type>()
                .values()
                .to_vec()
        })
    }

    fn flags(&self, row: usize) -> Option<Vec<bool>> {
        (!self.array.is_null(row))
            .then(|| self.array.value(row).as_boolean().values().iter().collect())
    }
}

/// Um lote recebido do cliente, em passos prontos para o motor conferir e gravar.
/// Devolve cada um com o seu número.
pub fn batch_to_steps(shape: &Shape, batch: &RecordBatch) -> Result<Vec<(u32, StepInput)>> {
    let missing = |n: &str| Error::Invalid(format!("falta a coluna {n}"));
    for f in batch.schema_ref().fields() {
        if !STEP_COLUMNS.contains(&f.name().as_str()) {
            return Err(Error::Invalid(format!(
                "coluna desconhecida: {}; as que existem são {}",
                f.name(),
                STEP_COLUMNS[..7].join(", ")
            )));
        }
    }
    let index = batch
        .column_by_name("step_index")
        .and_then(|c| c.as_primitive_opt::<UInt32Type>())
        .ok_or_else(|| missing("step_index (UInt32)"))?;
    let ts = batch
        .column_by_name("ts_capture_us")
        .and_then(|c| c.as_primitive_opt::<Int64Type>())
        .ok_or_else(|| missing("ts_capture_us (Int64)"))?;
    if index.null_count() + ts.null_count() > 0 {
        return Err(Error::Invalid(
            "step_index e ts_capture_us não podem ser nulos".into(),
        ));
    }
    let number = item(shape.dtype);
    let patches = ListColumn::find(batch, "patches", shape.step_numbers(), number.data_type())?
        .ok_or_else(|| missing("patches"))?;
    let absent = ListColumn::find(batch, "absent", shape.patches, &DataType::Boolean)?;
    let summary = ListColumn::find(batch, "summary", shape.scene_numbers(), number.data_type())?;
    let action = ListColumn::find(batch, "action_in", shape.action, &DataType::Float32)?;
    let proprio = ListColumn::find(batch, "proprio", shape.proprio, &DataType::Float32)?;
    let size = shape.dtype.size();
    (0..batch.num_rows())
        .map(|i| {
            let data = patches.bytes(i, size);
            let mut gone = absent.as_ref().and_then(|a| a.flags(i)).unwrap_or_default();
            if data.is_none() {
                if gone.iter().any(|g| !g) {
                    return Err(Error::Invalid(format!(
                        "passo {}: patches nulo, mas absent diz que há patch presente",
                        index.value(i)
                    )));
                }
                gone = vec![true; shape.patches];
            }
            let step = StepInput {
                ts_capture_us: ts.value(i),
                patches: data.map(<[u8]>::to_vec).unwrap_or_default(),
                absent: gone,
                summary: summary
                    .as_ref()
                    .and_then(|s| s.bytes(i, size))
                    .map(<[u8]>::to_vec),
                action_in: action.as_ref().and_then(|a| a.floats(i)),
                proprio: proprio.as_ref().and_then(|p| p.floats(i)),
            };
            Ok((index.value(i), step))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(dtype: Dtype) -> Shape {
        Shape {
            patches: 4,
            dim: 3,
            dtype,
            scenes: 1,
            action: 2,
            proprio: 0,
        }
    }

    fn steps(dtype: Dtype) -> Vec<StepData> {
        let bytes = |n: usize, k: u8| {
            (0..n * dtype.size())
                .map(|i| (i as u8).wrapping_mul(7) ^ k)
                .collect()
        };
        vec![
            StepData {
                step_index: 5,
                ts_capture_us: -3,
                patches: bytes(12, 1),
                absent: vec![false; 4],
                summary: bytes(3, 2),
                ..StepData::default()
            },
            // Um buraco de captura no meio.
            StepData {
                step_index: 6,
                ts_capture_us: 9,
                absent: vec![true; 4],
                ..StepData::default()
            },
            StepData {
                step_index: 7,
                ts_capture_us: 9,
                patches: bytes(12, 9),
                absent: vec![false, true, false, false],
                summary: bytes(3, 4),
                action_in: Some(vec![0.5, -1.0]),
                ..StepData::default()
            },
        ]
    }

    #[test]
    fn jepa_0009_r1_bf16_vai_rotulado_e_nunca_como_half_float() {
        let at = |d| match step_schema(&shape(d), HashMap::new())
            .field_with_name("patches")
            .unwrap()
            .data_type()
        {
            DataType::FixedSizeList(f, 12) => f.clone(),
            t => panic!("{t}"),
        };
        let f = at(Dtype::Bf16);
        assert_eq!(f.data_type(), &DataType::UInt16);
        assert_eq!(f.metadata()["ARROW:extension:name"], "jepadb.bf16");
        assert_eq!(at(Dtype::F16).data_type(), &DataType::Float16);
        assert!(at(Dtype::F16).metadata().is_empty());
    }

    #[test]
    fn passos_vao_e_voltam_nos_tres_tipos() {
        for dtype in [Dtype::Bf16, Dtype::F16, Dtype::F32] {
            let (sh, sent) = (shape(dtype), steps(dtype));
            let schema = step_schema(&sh, HashMap::new());
            let batch = steps_to_batch(&sh, &schema, &sent).unwrap();
            // Fatiado também: o deslocamento não pode ser esquecido.
            for (from, n) in [(0, 3), (1, 2), (2, 1)] {
                let got = batch_to_steps(&sh, &batch.slice(from, n)).unwrap();
                assert_eq!(got.len(), n);
                for ((i, g), s) in got.iter().zip(&sent[from..]) {
                    assert_eq!(*i, s.step_index);
                    assert_eq!(g.ts_capture_us, s.ts_capture_us);
                    assert_eq!(g.patches, s.patches);
                    assert_eq!(g.absent, s.absent);
                    assert_eq!(g.summary.clone().unwrap_or_default(), s.summary);
                    assert_eq!(g.action_in, s.action_in);
                }
            }
        }
    }

    #[test]
    fn coluna_errada_e_recusada_com_o_nome_dela() {
        let sh = shape(Dtype::F16);
        let batch =
            steps_to_batch(&sh, &step_schema(&sh, HashMap::new()), &steps(Dtype::F16)).unwrap();
        let refused = |sh: Shape, b: &RecordBatch, name: &str| {
            let e = batch_to_steps(&sh, b).unwrap_err();
            assert_eq!(e.code(), "JEPA_E_INVALID");
            assert!(e.to_string().contains(name), "{e}");
        };
        // BF16 no lugar de binary16 tem o mesmo tamanho, e mesmo assim não passa.
        refused(shape(Dtype::Bf16), &batch, "patches");
        refused(Shape { dim: 4, ..sh }, &batch, "patches");
        refused(Shape { action: 3, ..sh }, &batch, "action_in");
        refused(sh, &batch.project(&[0, 2]).unwrap(), "ts_capture_us");
    }
}
