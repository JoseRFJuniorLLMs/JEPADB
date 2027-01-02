#!/usr/bin/env python3
"""Do vídeo ao treino, com o JEPADB no meio. Roda em CPU, em poucos minutos:

    cargo build --release -p jepa-server
    pip install './python[torch]'
    python python/examples/video_to_training.py

1. Inventa vídeos de um agente que anda e empurra uma bola, com a ação de cada passo.
2. Treina um *encoder* I-JEPA pequeno nos quadros, e o congela.
3. Grava no JEPADB o que ele viu em cada quadro. No meio, mata o servidor com
   `kill -9`. Ele volta sozinho, e a gravação continua de onde estava.
4. Lê tudo de volta e confere bit a bit com o que o *encoder* deu.
5. Treina um preditor do próximo estado com as janelas que o banco entrega, devolve
   o erro e a dúvida dele, e segue treinando com o sorteio por prioridade e o peso
   que corrige o viés.
6. Mede o preditor em trajetórias que ele nunca viu.

Os dados e o *encoder* nascem aqui: não há licença de terceiros. O mundo é pequeno e
inventado, e serve para mostrar que as peças se encaixam, não que um modelo é bom.
"""

import argparse
import copy
import io
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "python"))

import jepadb  # noqa: E402
from jepadb.torch import Replay  # noqa: E402

LADO, GRADE, DIM, ACAO = 48, 6, 64, 2
PATCHES = GRADE * GRADE


# ── 1. o mundo ──────────────────────────────────────────────────────────────


def mundo(r, passos):
    """Um vídeo `(passos, lado, lado, 3)` e as ações. `acao[t]` é a que levou ao quadro `t`."""
    agente, bola, vel = r.uniform(0.2, 0.8, 2), r.uniform(0.2, 0.8, 2), np.zeros(2)
    fundo = r.uniform(0.1, 0.35, 3)
    y, x = (np.mgrid[:LADO, :LADO] + 0.5) / LADO
    rumo, quadros, acoes, toques = r.uniform(-1, 1, 2), [], [], []
    for t in range(passos):
        acao = np.zeros(2)
        toque = False
        if t:
            if r.random() < 0.15:
                rumo = r.uniform(-1, 1, 2) if r.random() < 0.5 else (bola - agente) * 4
            acao = np.clip(rumo + r.normal(0, 0.15, 2), -1, 1)
            agente = np.clip(agente + 0.06 * acao, 0.08, 0.92)
            longe = bola - agente
            toque = np.hypot(*longe) < 0.17
            if toque:  # a bola salta para longe do agente
                vel = 0.09 * longe / (np.hypot(*longe) + 1e-6)
            bola = np.clip(bola + vel, 0.08, 0.92)
            vel *= 0.7
        q = np.broadcast_to(fundo, (LADO, LADO, 3)).copy()
        q += 0.1 * x[..., None]
        for centro, raio, cor in ((bola, 0.09, (0.95, 0.75, 0.2)), (agente, 0.08, (0.2, 0.6, 0.95))):
            perto = np.clip((raio - np.hypot(x - centro[0], y - centro[1])) * LADO + 0.5, 0, 1)[..., None]
            q = q * (1 - perto) + np.array(cor) * perto
        quadros.append((q * 255).astype(np.uint8))
        acoes.append(acao)
        toques.append(toque)
    return np.stack(quadros), np.array(acoes, np.float32), np.array(toques)


# ── 2. o encoder ────────────────────────────────────────────────────────────


def blocos(dim, n):
    camada = nn.TransformerEncoderLayer(dim, 4, 2 * dim, 0.0, F.gelu, batch_first=True, norm_first=True)
    return nn.TransformerEncoder(camada, n, enable_nested_tensor=False)


class Encoder(nn.Module):
    """Um ViT pequeno: um vetor por pedaço da imagem."""

    def __init__(self):
        super().__init__()
        self.corte = nn.Conv2d(3, DIM, LADO // GRADE, LADO // GRADE)
        self.lugar = nn.Parameter(torch.randn(1, PATCHES, DIM) * 0.02)
        self.corpo = blocos(DIM, 3)
        self.fim = nn.LayerNorm(DIM)
        # Medidos depois do treino, e congelados com os pesos: ver `centrar`.
        self.register_buffer("centro", torch.zeros(PATCHES, DIM))
        self.register_buffer("escala", torch.ones(()))

    def forward(self, quadros, ver=None):
        """`quadros`: `uint8`, `(n, lado, lado, 3)`. `ver`: quais pedaços entram."""
        x = quadros.permute(0, 3, 1, 2).float() / 127.5 - 1
        x = self.corte(x).flatten(2).transpose(1, 2) + self.lugar
        if ver is not None:
            x = x[:, ver]
        x = self.fim(self.corpo(x))
        return x if ver is not None else (x - self.centro) / self.escala

    @torch.no_grad()
    def centrar(self, quadros):
        """Tira de cada lugar da grade a média dele. Quase todo o tamanho do vetor é o
        lugar, que não muda; sem isto, um erro relativo pareceria sempre pequeno."""
        z = torch.cat([self(torch.from_numpy(q)) for q in np.array_split(quadros, 1 + len(quadros) // 512)])
        self.centro.copy_(z.mean(0))
        self.escala.copy_((z - z.mean(0)).std())


def mascaras(r):
    """Três retângulos para adivinhar; o contexto é o que sobra, como no I-JEPA."""
    alvo = np.zeros((GRADE, GRADE), bool)
    for _ in range(3):
        a, l = r.integers(2, 4, 2)
        i, j = r.integers(0, GRADE - a + 1), r.integers(0, GRADE - l + 1)
        alvo[i:i + a, j:j + l] = True
    return torch.from_numpy(np.flatnonzero(~alvo)), torch.from_numpy(np.flatnonzero(alvo))


def treinar_encoder(quadros, passos, r):
    """I-JEPA: prever o que o *encoder* de alvo (média móvel) vê nos pedaços escondidos."""
    encoder = Encoder()
    alvo = copy.deepcopy(encoder).requires_grad_(False)
    preditor, falta = blocos(DIM, 2), nn.Parameter(torch.zeros(1, 1, DIM))
    lugar, saida = nn.Parameter(torch.randn(1, PATCHES, DIM) * 0.02), nn.Linear(DIM, DIM)
    pesos = [*encoder.parameters(), *preditor.parameters(), falta, lugar, *saida.parameters()]
    opt = torch.optim.AdamW(pesos, 1e-3, weight_decay=0.02)
    for p in range(passos):
        x = torch.from_numpy(quadros[np.sort(r.choice(len(quadros), 128, replace=False))])
        ver, adivinhar = mascaras(r)
        with torch.no_grad():
            certo = F.layer_norm(alvo(x), (DIM,))[:, adivinhar]
        visto = encoder(x, ver) + lugar[:, ver]
        pergunta = (falta + lugar[:, adivinhar]).expand(len(x), -1, -1)
        palpite = saida(preditor(torch.cat([visto, pergunta], 1))[:, len(ver):])
        perda = F.smooth_l1_loss(palpite, certo)
        opt.zero_grad()
        perda.backward()
        opt.step()
        media = 0.99 + 0.01 * p / passos
        with torch.no_grad():
            for a, e in zip(alvo.parameters(), encoder.parameters()):
                a.lerp_(e, 1 - media)
    alvo.centrar(quadros)
    return alvo.eval()


# ── 5. o preditor ───────────────────────────────────────────────────────────


class Preditor(nn.Module):
    """O estado de agora e a ação dão o estado seguinte. Duas redes: onde discordam, há dúvida."""

    def __init__(self, n=2, h=96):
        super().__init__()
        self.redes = nn.ModuleList(nn.Sequential(
            nn.Conv2d(DIM + ACAO + 2, h, 3, padding=1), nn.GELU(), nn.Conv2d(h, h, 3, padding=1), nn.GELU(),
            nn.Conv2d(h, h, 3, padding=1), nn.GELU(), nn.Conv2d(h, DIM, 3, padding=1)) for _ in range(n))
        g = torch.linspace(-1, 1, GRADE)
        self.register_buffer("lugar", torch.stack(torch.meshgrid(g, g, indexing="ij")))

    def forward(self, z, a):
        """`z`: `(..., patches, dim)`, `a`: `(..., 2)`. Devolve um palpite por rede."""
        x = z.reshape(-1, GRADE, GRADE, DIM).permute(0, 3, 1, 2)
        a = a.reshape(-1, ACAO, 1, 1).expand(-1, -1, GRADE, GRADE)
        entra = torch.cat([x, a, self.lugar.expand(len(x), -1, -1, -1)], 1)
        return torch.stack([(x + rede(entra)).permute(0, 2, 3, 1).reshape(z.shape) for rede in self.redes])


def relativo(x, y):
    """O erro de um estado inteiro, sem unidade: a surpresa da SPEC-003."""
    return (x - y).flatten(-2).norm(dim=-1) / y.flatten(-2).norm(dim=-1)


def treinar(modelo, opt, dados, db=None, bundle=None, processos=0):
    for lote in dados.loader(num_workers=processos):
        z, a = lote.patches.float(), lote.actions
        palpites = modelo(z[:, :-1], a[:, 1:])                        # o passo t e a ação que levou a t+1
        erro = (palpites - z[:, 1:]).pow(2).mean((0, 2, 3, 4))        # um por janela
        perda = (erro * lote.weight).mean()
        opt.zero_grad()
        perda.backward()
        opt.step()
        if db:
            with torch.no_grad():
                media = palpites.mean(0)
                duvida = torch.stack([relativo(p, media) for p in palpites]).mean(0)
                db.report(lote, surprise=relativo(media, z[:, 1:]), uncertainty=duvida, bundle=bundle)


@torch.no_grad()
def avaliar(modelo, provas):
    """Erro de um passo, em todas as transições e só nas que têm toque; e o de repetir o estado atual."""
    erro, parado, toques = [], [], []
    for z, a, toque in provas:
        z, a = torch.from_numpy(z).float(), torch.from_numpy(a)
        erro.append(relativo(modelo(z[:-1], a[1:]).mean(0), z[1:]))
        parado.append(relativo(z[:-1], z[1:]))
        toques.append(torch.from_numpy(toque[1:]))
    erro, parado, toques = map(torch.cat, (erro, parado, toques))
    return {"erro": erro.mean().item(), "repetir": parado.mean().item(),
            "erro_no_toque": erro[toques].mean().item(), "repetir_no_toque": parado[toques].mean().item()}


# ── tudo ────────────────────────────────────────────────────────────────────


def etapa(texto, inicio=[time.perf_counter()]):
    agora = time.perf_counter()
    print(f"[{agora - inicio[0]:5.1f} s] {texto}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Do vídeo ao treino, com o JEPADB no meio.")
    p.add_argument("--pasta", type=Path, help="onde deixar vídeos e banco; sem isto, uma pasta temporária que se apaga")
    p.add_argument("--semente", type=int, default=0)
    p.add_argument("--trajetorias", type=int, default=160)
    p.add_argument("--passos-encoder", type=int, default=400)
    p.add_argument("--lotes", type=int, default=400, help="lotes de treino em cada uma das duas etapas")
    p.add_argument("--processos", type=int, default=2, help="processos do DataLoader")
    op = p.parse_args()
    if "JEPADB_BIN" not in os.environ and not shutil.which("jepadb"):
        feitos = [f for f in (RAIZ / "target/release/jepadb", RAIZ / "target/debug/jepadb") if f.is_file()]
        if not feitos:
            sys.exit("Falta o servidor. Rode antes: cargo build --release -p jepa-server")
        os.environ["JEPADB_BIN"] = str(feitos[0])
    if op.pasta:
        op.pasta.mkdir(parents=True, exist_ok=True)
        return rodar(op, op.pasta)
    with tempfile.TemporaryDirectory(prefix="jepadb-exemplo-") as pasta:
        return rodar(op, Path(pasta))


def rodar(op, pasta):
    r = np.random.default_rng(op.semente)
    torch.manual_seed(op.semente)

    videos = [mundo(r, int(r.integers(30, 80))) for _ in range(op.trajetorias)]
    (pasta / "videos").mkdir(exist_ok=True)
    for k, (v, _, _) in enumerate(videos):
        np.save(pasta / f"videos/{k:04}.npy", v)
    corte = op.trajetorias * 4 // 5
    quadros = np.concatenate([v for v, _, _ in videos[:corte]])
    toques = np.mean(np.concatenate([t for _, _, t in videos]))
    etapa(f"{op.trajetorias} vídeos, {sum(len(v) for v, _, _ in videos)} quadros, com toque na bola em {toques:.0%} deles")

    encoder = treinar_encoder(quadros, op.passos_encoder, r)
    with torch.no_grad():
        latentes = [encoder(torch.from_numpy(v)).numpy().astype(np.float16) for v, _, _ in videos]
    etapa(f"encoder I-JEPA treinado e congelado: {GRADE}x{GRADE} vetores de {DIM} números por quadro")

    # A época é o conteúdo do arquivo de pesos.
    arquivo = io.BytesIO()
    torch.save(encoder.state_dict(), arquivo)
    (pasta / "encoder.pt").write_bytes(arquivo.getvalue())
    db = jepadb.connect(pasta / "banco")
    referencia = np.concatenate(latentes[:corte])[r.choice(len(quadros), min(512, len(quadros)), replace=False)]
    ep = db.epoch(pasta / "encoder.pt", license="nossa, treinado neste exemplo", grid=(GRADE, GRADE), dim=DIM,
                  dtype="f16", reference=referencia, preprocess={"escala": "x / 127.5 - 1"})
    etapa(f"época {ep.id} registrada pelo hash dos pesos, {ep.weights['shared'][:12]}, e aprovada pelo banco")

    ids, morto = [], False
    for k, (z, (_, a, _)) in enumerate(zip(latentes[:corte], videos)):
        with db.record(ep, source=f"camera{k % 4}", media=f"videos/{k:04}.npy", without_people=True) as t:
            for i in range(len(z)):
                if k == corte // 2 and i == len(z) // 2 and not morto:
                    antes = t.flush()
                    db._server.kill()  # sem aviso, no meio da gravação; o cliente o sobe de novo sozinho
                    morto = True
                t.append(z[i], action=a[i] if i else None, ts=i * 100_000)
        ids.append(t.trajectory)
        if k == corte // 2:
            etapa(f"servidor morto com kill -9 depois do passo {antes} da trajetória {t.trajectory}; "
                  f"ele voltou, e a gravação seguiu até o passo {t.confirmed}")
    etapa(f"{corte} trajetórias gravadas; o resto fica fora do banco, para a prova")

    for t, z, (_, a, _) in zip(ids, latentes, videos):
        lido = db.read(t, ep)
        assert np.array_equal(lido.patches, z) and np.array_equal(lido.actions[1:], a[1:]), f"trajetória {t} voltou diferente"
    assert db.verify()["ok"]
    etapa("tudo lido de volta, igual bit a bit ao que o encoder deu, e o verify não achou defeito")

    db.settle()
    etapa("o vigia avaliou os trechos novos: nenhum colapso, tudo liberado para o treino")

    modelo = Preditor()
    opt = torch.optim.AdamW(modelo.parameters(), 2e-3)
    provas = [(z, a, t) for z, (_, a, t) in zip(latentes[corte:], videos[corte:])]
    quem = db.bundle(ep, predictor=json.dumps({"preditor": "exemplo", "semente": op.semente}).encode())
    dados = Replay(db, ep, window=4, context=1, batch_size=32, batches=op.lotes, seed=op.semente)
    treinar(modelo, opt, dados, db, quem, op.processos)
    meio = avaliar(modelo, provas)
    etapa(f"{op.lotes} lotes com sorteio uniforme, devolvendo erro e dúvida: erro na prova {meio['erro']:.3f} "
          f"(repetir o estado atual: {meio['repetir']:.3f})")

    for g in opt.param_groups:
        g["lr"] /= 3
    dados.refresh(policy="jepadb", bundle=quem, seed=op.semente + 1)
    primeiro = next(iter(dados))
    treinar(modelo, opt, dados, processos=op.processos)
    fim = avaliar(modelo, provas)
    etapa(f"{op.lotes} lotes com sorteio por prioridade, pesos de {primeiro.weight.min():.2f} a {primeiro.weight.max():.2f}: "
          f"erro na prova {fim['erro']:.3f}")
    print(f"\nNas transições com toque: {fim['erro_no_toque']:.3f}, contra {fim['repetir_no_toque']:.3f} de repetir o estado atual.")
    print("A segunda etapa treinou mais, então a queda do erro não compara os dois sorteios.")
    db.close()
    if not fim["erro"] < 0.8 * fim["repetir"]:
        sys.exit("O preditor não aprendeu: o erro dele deveria ficar bem abaixo do de repetir o estado atual.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
