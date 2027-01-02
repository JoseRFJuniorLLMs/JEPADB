"""O protocolo da SPEC-009 em Arrow e JSON. Tudo o que o servidor e o cliente
precisam combinar está neste arquivo."""

import json
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

API_VERSION = 1

# BF16 não é o HalfFloat do Arrow: vai como UInt16 com este rótulo.
BF16 = {b"ARROW:extension:name": b"jepadb.bf16"}
_NUMPY = {"bf16": np.dtype("<u2"), "f16": np.dtype("<f2"), "f32": np.dtype("<f4")}


def order(body):
    return json.dumps({"v": API_VERSION, **body}).encode()


def numpy_dtype(name):
    """O tipo `numpy` de uma época. BF16 não existe em `numpy`: vem em bits, `uint16`."""
    if name not in _NUMPY:
        raise ValueError(f"dtype desconhecido: {name}; use bf16, f16 ou f32")
    return _NUMPY[name]


def to_bf16(x):
    """`float32` nos bits de BF16, arredondando para o mais próximo, empate para o par."""
    x = np.ascontiguousarray(x, np.float32)
    bits = x.view(np.uint32).astype(np.uint64)
    out = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where(np.isnan(x), np.uint16(0x7FC0), out)


def from_bf16(x):
    """Os bits de BF16 em `float32`, sem perda."""
    return (np.asarray(x, np.uint16).astype(np.uint32) << 16).view(np.float32)


def to_numpy(x):
    """Um vetor de `numpy`, `torch` ou `jax`, na memória do processador."""
    if hasattr(x, "detach"):  # torch
        x = x.detach().cpu()
        if str(x.dtype) == "torch.bfloat16":
            import torch

            return x.contiguous().view(torch.uint16).numpy()
        return x.numpy()
    return np.asarray(x)


def encode(x, dtype):
    """Os números no `dtype` da época. Não aceita perda calada de um inteiro qualquer."""
    x, want = to_numpy(x), numpy_dtype(dtype)
    if x.dtype == want:
        return x
    if x.dtype.kind != "f":
        raise TypeError(f"a época guarda {dtype}, e veio {x.dtype}")
    return to_bf16(x) if dtype == "bf16" else x.astype(want)


def _plain(kind):
    """O tipo `numpy` de um número do Arrow. O `to_pandas_dtype` de versões antigas exige o pandas."""
    return np.dtype({"halffloat": "f2", "float": "f4", "double": "f8"}.get(str(kind), str(kind)))


def _item(dtype):
    kind = {"bf16": pa.uint16(), "f16": pa.float16(), "f32": pa.float32()}[dtype]
    return pa.field("item", kind, nullable=False, metadata=BF16 if dtype == "bf16" else None)


def _column(rows, item, width):
    """Uma lista fixa por linha; `None` vira nulo, com zeros embaixo."""
    gone = np.array([r is None for r in rows])
    kind = _plain(item.type)
    values = np.zeros((len(rows), width), kind)
    for to, r in zip(values, rows):
        if r is not None:
            to[:] = np.asarray(r).reshape(-1)
    return pa.FixedSizeListArray.from_arrays(
        pa.array(values.reshape(-1), item.type),
        type=pa.list_(item, width),
        mask=pa.array(gone) if gone.any() else None,
    )


@dataclass(frozen=True)
class Step:
    """Um passo pronto para enviar."""

    index: int
    ts: int
    patches: np.ndarray | None
    absent: np.ndarray | None
    summary: np.ndarray | None
    action: np.ndarray | None
    proprio: np.ndarray | None


def steps_batch(steps, patches, dim, dtype):
    """Passos seguidos em um lote Arrow."""
    flag = pa.field("item", pa.bool_(), nullable=False)
    real = pa.field("item", pa.float32(), nullable=False)
    columns = {
        "step_index": pa.array([s.index for s in steps], pa.uint32()),
        "ts_capture_us": pa.array([s.ts for s in steps], pa.int64()),
        "patches": _column([s.patches for s in steps], _item(dtype), patches * dim),
    }
    optional = {
        "absent": (flag, patches),
        "summary": (_item(dtype), dim),
        "action": (real, None),
        "proprio": (real, None),
    }
    for name, (item, width) in optional.items():
        rows = [getattr(s, name) for s in steps]
        size = width or max((r.size for r in rows if r is not None), default=0)
        if any(r is not None for r in rows):
            columns["action_in" if name == "action" else name] = _column(rows, item, size)
    return pa.RecordBatch.from_pydict(columns)


def signals_batch(trajectory, step, signals):
    return pa.RecordBatch.from_pydict({
        "trajectory": pa.array(trajectory, pa.uint64()),
        "step_index": pa.array(step, pa.uint32()),
        **{k: pa.array(v, pa.float32()) for k, v in signals.items()},
    })


def column(batch, name, *shape):
    """Uma coluna em `numpy`, `(linhas, *shape)`, sem copiar. `None` se não veio ou é toda nula.

    Uma dimensão `-1` é descoberta pelo tamanho da lista. Linha nula no meio vira NaN
    em ação e corpo, e zeros no resto: quem diz que um *patch* falta é `absent`.
    """
    at = batch.schema.get_field_index(name)
    if at < 0:
        return None
    c = batch.column(at)
    if c.null_count == len(c) and len(c):
        return None
    gone = c.is_null().to_numpy(zero_copy_only=False) if c.null_count else None
    if pa.types.is_fixed_size_list(c.type):
        size = c.type.list_size
        known = int(np.prod([n for n in shape if n > 0]))
        shape = [size // known if n < 0 else n for n in shape]
        c = c.values.slice(c.offset * size, len(c) * size)
    if pa.types.is_boolean(c.type):
        out = c.fill_null(True).to_numpy(zero_copy_only=False)  # um bit por valor: sempre copia
    else:
        out = np.frombuffer(c.buffers()[1], _plain(c.type), len(c), c.offset * (c.type.bit_width // 8))
    out = out.reshape(batch.num_rows, *shape) if shape else out
    if gone is not None and out.dtype != bool:
        out = out.copy()
        out[gone] = np.nan if name in ("action_in", "proprio") else 0
    return out


def metadata(schema):
    """Os metadados `jepadb.*` do esquema."""
    prefix = b"jepadb."
    return {k[len(prefix):].decode(): v.decode() for k, v in (schema.metadata or {}).items() if k.startswith(prefix)}
