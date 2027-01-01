#!/usr/bin/env python3
"""Leitor independente de um shard do JEPADB, só com a biblioteca padrão.

Escrito a partir da SPEC-003, sem usar o código Rust: se os dois discordarem, um
dos dois não segue a spec. Confere todas as somas, o BLAKE3 de cada bloco e o de
cada passo, e escreve o conteúdo em texto.

    python3 ler_shard.py exemplo-f16.jps
"""
import struct
import sys

# ── CRC-32C e BLAKE3, escritos da definição ──────────────────────────────────

_CRC = []
for _i in range(256):
    for _ in range(8):
        _i = (_i >> 1) ^ (0x82F63B78 if _i & 1 else 0)
    _CRC.append(_i)


def crc32c(data):
    c = 0xFFFFFFFF
    for x in data:
        c = (c >> 8) ^ _CRC[(c ^ x) & 0xFF]
    return c ^ 0xFFFFFFFF


_M32 = 0xFFFFFFFF
_IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
       0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_START, _END, _PARENT, _ROOT = 1, 2, 4, 8


def _compress(cv, block, counter, size, flags):
    m = list(struct.unpack("<16I", block.ljust(64, b"\0")))
    v = list(cv) + list(_IV[:4]) + [counter & _M32, counter >> 32, size, flags]

    def g(a, b, c, d, x, y):
        v[a] = (v[a] + v[b] + x) & _M32
        v[d] = _rot(v[d] ^ v[a], 16)
        v[c] = (v[c] + v[d]) & _M32
        v[b] = _rot(v[b] ^ v[c], 12)
        v[a] = (v[a] + v[b] + y) & _M32
        v[d] = _rot(v[d] ^ v[a], 8)
        v[c] = (v[c] + v[d]) & _M32
        v[b] = _rot(v[b] ^ v[c], 7)

    for r in range(7):
        g(0, 4, 8, 12, m[0], m[1])
        g(1, 5, 9, 13, m[2], m[3])
        g(2, 6, 10, 14, m[4], m[5])
        g(3, 7, 11, 15, m[6], m[7])
        g(0, 5, 10, 15, m[8], m[9])
        g(1, 6, 11, 12, m[10], m[11])
        g(2, 7, 8, 13, m[12], m[13])
        g(3, 4, 9, 14, m[14], m[15])
        m = [m[i] for i in _PERM]
    return [v[i] ^ v[i + 8] for i in range(8)]


def _rot(x, n):
    return ((x >> n) | (x << (32 - n))) & _M32


def _node(data, chunk, root):
    """Valor de encadeamento da subárvore que cobre `data`."""
    if len(data) <= 1024:
        cv, n = _IV, max(1, (len(data) + 63) // 64)
        for i in range(n):
            part = data[i * 64:(i + 1) * 64]
            flags = (_START if i == 0 else 0)
            if i == n - 1:
                flags |= _END | (_ROOT if root else 0)
            cv = _compress(cv, part, chunk, len(part), flags)
        return cv
    # A esquerda leva a maior potência de dois de pedaços que deixa algo à direita.
    chunks = (len(data) + 1023) // 1024
    left = 1 << ((chunks - 1).bit_length() - 1)
    a = _node(data[:left * 1024], chunk, False)
    b = _node(data[left * 1024:], chunk + left, False)
    return _compress(_IV, struct.pack("<16I", *a, *b), 0, 64, _PARENT | (_ROOT if root else 0))


def blake3(data):
    return struct.pack("<8I", *_node(bytes(data), 0, True))


assert blake3(b"").hex().startswith("af1349b9f5f9a1a6a0404dea36dcc949")
assert crc32c(b"123456789") == 0xE3069283

# ── formato ──────────────────────────────────────────────────────────────────

DTYPE = {1: ("bf16", 2), 2: ("f16", 2), 3: ("f32", 4)}
ROLE = {0: "context", 1: "target", 2: "shared"}


def up(v, to=64):
    return (v + to - 1) // to * to


def numbers(raw, dtype):
    if dtype == 1:  # os 16 bits altos de um binary32
        raw = b"".join(b"\0\0" + raw[i:i + 2] for i in range(0, len(raw), 2))
    fmt, size = ("e", 2) if dtype == 2 else ("f", 4)
    return struct.unpack("<%d%s" % (len(raw) // size, fmt), raw)


def text(values):
    return " ".join("%.9g" % v for v in values)


def check(ok, what):
    if not ok:
        raise SystemExit("ERRO: " + what)


def morton(rows, cols):
    """Posição no bloco -> (linha, coluna)."""
    def code(rc):
        r, c = rc
        return sum(((c >> i & 1) << (2 * i)) | ((r >> i & 1) << (2 * i + 1)) for i in range(16))
    return sorted(((r, c) for r in range(rows) for c in range(cols)), key=code)


def read_block(b):
    check(b[:4] == b"JPB1", "magic do bloco")
    check(crc32c(b[:124]) == struct.unpack_from("<I", b, 124)[0], "crc do cabeçalho")
    (version, header_len, trajectory, first, count, patches, dim, epoch, bundle, codec_bundle,
     role, codec, dtype, flags, action, proprio, block_id, body_len, tmin, tmax, nonce,
     scenes, rows, meta_crc) = struct.unpack_from("<HHQIHHIIIIBBBBHH16sQqq12sHHI", b, 4)
    check((version, header_len, codec, codec_bundle, flags) == (1, 128, 0, 0, 0), "versão ou codec")
    check(not any(b[108:124]) and not any(nonce), "reservado")
    check(len(b) == 128 + body_len, "tamanho do bloco")
    size = DTYPE[dtype][1]
    vec = dim * size
    body = b[128:]
    summaries = up(count * 64)
    actions = up(summaries + count * scenes * vec)
    bodies = up(actions + count * action * 4)
    meta = up(bodies + count * proprio * 4)
    check(crc32c(body[:meta]) == meta_crc, "crc da parte fixa")
    print("bloco %s trajetória %d época %d pacote %d %s %s" %
          (block_id.hex(), trajectory, epoch, bundle, ROLE[role], DTYPE[dtype][0]))
    print("  grade %dx%d dimensão %d tempos %d a %d" % (rows, patches // rows, dim, tmin, tmax))
    order = morton(rows, patches // rows)
    for i in range(count):
        (index, key, ts, at, length, flags, n_abs, n_res, n_el, n_miss, zero, err, digest,
         crc) = struct.unpack_from("<IIqQIHHHHHHf16sI", body, i * 64)
        check(index == first + i and key == index and flags & 1, "passo fora de ordem")
        check(n_res == n_el == zero == 0 and err == 0 and n_abs + n_miss == patches, "contagens")
        p = body[at:at + length]
        check(at % 64 == 0 and crc32c(p) == crc, "crc do passo")
        bits = (patches + 3) // 4
        level = [p[j // 4] >> (2 * (j % 4)) & 3 for j in range(patches)]
        vectors = p[up(bits + (patches + 7) // 8):]
        present = bytearray((patches + 7) // 8)
        for j, l in enumerate(level):
            check(l in (2, 3), "nível que não é de ABS")
            if l == 2:
                present[j // 8] |= 1 << (j % 8)
        check(level.count(2) == n_abs and len(vectors) == n_abs * vec, "mapa de níveis")
        check(blake3(bytes(present) + vectors)[:16] == digest, "recon_digest")
        marks = [n for bit, n in ((2, "ação"), (4, "buraco-antes"), (8, "corpo"),
                                  (16, "sem-resumo"), (32, "resumo-da-fonte")) if flags & bit]
        print("  passo %d tempo %d %s" % (index, ts, ",".join(marks) or "-"))
        s = body[summaries + i * scenes * vec:][:scenes * vec]
        print("    resumo " + text(numbers(s, dtype)))
        if action:
            print("    ação " + text(numbers(body[actions + i * action * 4:][:action * 4], 3)))
        if proprio:
            print("    corpo " + text(numbers(body[bodies + i * proprio * 4:][:proprio * 4], 3)))
        found = {}
        for j, l in enumerate(level):
            if l == 2:
                found[order[j]], vectors = vectors[:vec], vectors[vec:]
        for rc in sorted(order):
            v = text(numbers(found[rc], dtype)) if rc in found else "ausente"
            print("    patch %d,%d %s" % (*rc, v))


def read_shard(path):
    data = open(path, "rb").read()
    head, tail = data[:4096], data[-64:]
    check(head[:4] == b"JPS1" and crc32c(head[:4092]) == struct.unpack_from("<I", head, 4092)[0],
          "cabeçalho do shard")
    shard, epoch, role = struct.unpack_from("<16sIB", head, 8)
    check(tail[:4] == b"JPSF" and crc32c(tail[:60]) == struct.unpack_from("<I", tail, 60)[0], "fecho")
    _, _, at, length, count, crc, same = struct.unpack_from("<HHQQII16s", tail, 4)
    footer = data[at:at + length]
    check(same == shard and at + length + 64 == len(data) and length == count * 128, "fecho")
    check(crc32c(footer) == crc, "rodapé")
    print("shard %s época %d %s, %d blocos" % (shard.hex(), epoch, ROLE[role], count))
    for i in range(count):
        offset, size, block_id, digest = struct.unpack_from("<QQ16s32s", footer, i * 128)
        b = data[offset:offset + size]
        check(offset % 4096 == 0 and blake3(b) == digest and b[48:64] == block_id, "hash do bloco")
        read_block(b)


if __name__ == "__main__":
    read_shard(sys.argv[1])
