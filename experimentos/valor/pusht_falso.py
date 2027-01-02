#!/usr/bin/env python3
"""Um PushT de mentira, na mesma arrumação de arquivos do conjunto de verdade, para
testar o programa sem os dados. Não entra em nenhum resultado.

    python3 pusht_falso.py PASTA [episodios]
"""
import json
import sys
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

LADO = 96
T_PECAS = np.array([[-15, -4, 15, 4], [-4, 4, 4, 22]], float)      # dois retângulos, no eixo do bloco


def desenhar(agente, centro, angulo, alvo):
    y, x = np.mgrid[0:LADO, 0:LADO] + 0.5
    im = np.full((LADO, LADO, 3), 255, np.uint8)

    def t(centro, angulo, cor):
        dx, dy = x - centro[0], y - centro[1]
        u, v = dx * np.cos(angulo) + dy * np.sin(angulo), -dx * np.sin(angulo) + dy * np.cos(angulo)
        for x0, y0, x1, y1 in T_PECAS:
            im[(u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)] = cor

    t(*alvo, (144, 238, 144))
    t(centro, angulo, (119, 136, 153))
    im[(x - agente[0]) ** 2 + (y - agente[1]) ** 2 <= 9] = (65, 105, 225)
    return im


def episodio(r):
    agente, centro, angulo = r.uniform(15, 81, 2), r.uniform(30, 66, 2), r.uniform(0, 2 * np.pi)
    alvo = (np.array([48.0, 48.0]), np.pi / 4)
    ims, estados, acoes = [], [], []
    destino = agente
    for k in range(r.integers(70, 130)):
        if k % 8 == 0:                                   # ora vai ao bloco, ora passeia
            destino = np.clip(centro + r.normal(0, 14, 2), 5, 91)
        acao = np.clip(destino + r.normal(0, 1.0, 2), 3, 93)
        ims.append(desenhar(agente, centro, angulo, alvo))
        estados.append(agente.copy())
        acoes.append(acao)
        passo = 0.35 * (acao - agente)
        novo = agente + passo
        perto = novo - centro
        if np.hypot(*perto) < 16:                        # encostou: o bloco anda e gira
            centro = np.clip(centro + 0.8 * passo, 20, 76)
            angulo += 0.01 * (perto[0] * passo[1] - perto[1] * passo[0])
        agente = novo
    escala = 512 / LADO                                  # o conjunto de verdade usa 0 a 512
    return np.stack(ims), np.float32(estados) * escala, np.float32(acoes) * escala


def gerar(pasta, n):
    pasta = Path(pasta)
    dados, videos = pasta / "data/chunk-000", pasta / "videos/chunk-000/observation.image"
    for p in (dados, videos, pasta / "meta"):
        p.mkdir(parents=True, exist_ok=True)
    r, total = np.random.default_rng(0), 0
    for e in range(n):
        ims, s, a = episodio(r)
        t = len(ims)
        pq.write_table(pa.table({
            "observation.state": list(s), "action": list(a), "episode_index": np.full(t, e), "frame_index": np.arange(t),
            "timestamp": np.arange(t, dtype=np.float32) / 10}), dados / f"episode_{e:06d}.parquet")
        with av.open(str(videos / f"episode_{e:06d}.mp4"), "w") as f:
            v = f.add_stream("libsvtav1", rate=10)
            v.width = v.height = LADO
            v.pix_fmt = "yuv420p"
            v.codec_context.options = {"crf": "30", "preset": "8"}
            for im in ims:
                f.mux(v.encode(av.VideoFrame.from_ndarray(im, format="rgb24")))
            f.mux(v.encode(None))
        total += t
    (pasta / "meta/info.json").write_text(json.dumps({
        "codebase_version": "v2.1", "total_episodes": n, "total_frames": total, "fps": 10,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"}))
    print(f"{n} episódios, {total} quadros em {pasta}")


if __name__ == "__main__":
    gerar(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40)
