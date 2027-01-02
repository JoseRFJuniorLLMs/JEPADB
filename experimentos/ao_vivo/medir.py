#!/usr/bin/env python3
"""Gravar e treinar ao mesmo tempo, apagar e trocar de modelo: JEPADB e arquivos. Ver PLANO.md.

    cargo build --release -p jepa-server
    pip install './python[torch]'
    python experimentos/ao_vivo/medir.py rodar --pasta /caminho/com/10GB --saida bruto.jsonl
    python experimentos/ao_vivo/medir.py relatar bruto.jsonl
"""

import argparse
import json
import multiprocessing as mp
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

RAIZ = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(RAIZ / "python"), str(Path(__file__).parent)]

import arquivos  # noqa: E402

import jepadb  # noqa: E402

GRADE, DIM, JANELA, LOTE = (16, 16), 384, 16, 8
TIPO = arquivos.registro(GRADE[0] * GRADE[1], DIM)
PASSO = TIPO.itemsize
BASE, PASSOS_BASE = 24, 100
MODELOS = {"A": b"pesos do modelo A", "B": b"pesos do modelo B"}
CAMINHOS = ("jepadb", "jepadb cifrado", "arquivos", "arquivos sem olhar", "arquivos numa pasta so")


class Vetores:
    """Ruído já sorteado, para gerar não pesar na conta, com a marca de quem é cada passo."""

    def __init__(self):
        self.fundo = np.random.default_rng(3).standard_normal((257, 256, DIM), np.float32).astype(np.float16)

    def passo(self, modelo, fonte, i):
        z = self.fundo[(i * 7 + fonte) % 257].copy()
        z[0, :4] = (ord(modelo), fonte, i % 1000, i // 1000)
        return z, np.array([fonte, i], np.float32)


def confere(z, a, modelo=None):
    """A janela é de uma fonte só, em ordem, sem passo pela metade? Devolve os modelos e as fontes."""
    marca = z[:, :, 0, :4].astype(np.int64)
    fonte, passo = marca[..., 1], marca[..., 2] + 1000 * marca[..., 3]
    assert (fonte == fonte[:, :1]).all(), "janela com passos de duas fontes"
    assert (passo == passo[:, :1] + np.arange(z.shape[1])).all(), "passos fora de ordem"
    assert (a[..., 0] == fonte).all() and (a[..., 1] == passo).all(), "ação de outro passo"
    if modelo:
        assert (marca[..., 0] == ord(modelo)).all(), "vetor de outro modelo"
    return marca[:, :, 0], fonte[:, 0], passo[:, 0]


# ── os dois caminhos, com as mesmas quatro operações ────────────────────────


class Banco:
    def __init__(self, caminho, pasta):
        self.claro, self.db = caminho != "jepadb cifrado", jepadb.connect(pasta)

    def epoca(self, modelo):
        ep = self.db.epoch(MODELOS[modelo], license="nossa", grid=GRADE, dim=DIM, dtype="f16")
        if next(e for e in self.db.status()["epochs"] if e["epoch"] == ep.id)["state"] == "registered":
            self.db.approve(ep, person="medir.py", why="medida")
        return ep

    def gravador(self, modelo, fonte, nome):
        t = self.db.record(self.epoca(modelo), source=f"fonte{fonte}", key=nome, without_people=self.claro)
        return lambda z, a: t.append(z, action=a), t.close

    def treino(self, modelo, semente, espera=60):
        """Lotes sem fim. Cada `send(True)` faz o treino passar a ver o que é novo."""
        ep = self.epoca(modelo)
        fim = time.monotonic() + espera
        while True:
            try:
                for b in self.db.replay(ep, window=JANELA, context=1, batch_size=LOTE, seed=semente):
                    if (yield b.patches, b.actions):
                        break
                semente += 1
            except jepadb.JepaError as e:
                # Ainda não há passo liberado deste modelo.
                if e.code != "JEPA_E_NOT_FOUND" or time.monotonic() > fim:
                    raise
                yield None
                time.sleep(0.05)

    def valem(self):
        return sum(n for k, n in self.db.status()["steps_by_health"].items() if k != "unknown")

    def apagar(self, fonte, nome):
        self.db.erase(source=f"fonte{fonte}", key=nome, person="medir.py")

    def pronto(self):
        self.db.settle(60)

    def fechar(self):
        self.db.close()


class Arquivos:
    def __init__(self, caminho, pasta):
        self.pasta, self.junto = Path(pasta), caminho == "arquivos numa pasta so"
        self.olha = caminho != "arquivos sem olhar"

    def onde(self, modelo):
        return arquivos.pasta_do_modelo(self.pasta, MODELOS["A" if self.junto else modelo])

    def gravador(self, modelo, fonte, nome):
        g = arquivos.Gravador(self.onde(modelo), f"{fonte}-{nome}", TIPO)
        return g.append, g.close

    def treino(self, modelo, semente, espera=60):
        r = arquivos.Leitor(self.onde(modelo), TIPO, JANELA, LOTE, semente, olhar=self.olha)
        while True:
            if not len(r.ate):
                yield None
                time.sleep(0.05)
                r.refresh()
                continue
            z, a, _ = r.lote()
            if (yield z, a):
                r.refresh()

    def valem(self):
        return sum(f.stat().st_size // PASSO for f in self.pasta.glob("*/*.bin"))

    def apagar(self, fonte, nome):
        arquivos.apagar(self.onde("A"), f"{fonte}-{nome}")

    def pronto(self):
        pass

    def fechar(self):
        pass


def abrir(caminho, pasta):
    return (Banco if caminho.startswith("jepadb") else Arquivos)(caminho, pasta)


def preparar(caminho, pasta):
    """A base, em uma fonte só: o vigia pede 384 passos por fonte."""
    shutil.rmtree(pasta, ignore_errors=True)
    pasta.mkdir(parents=True)
    c, v = abrir(caminho, pasta), Vetores()

    def uma(k):
        grava, fecha = c.gravador("A", 100, f"base{k}")
        for i in range(PASSOS_BASE):
            # Na base, o número do passo leva o da trajetória, para se saber qual é.
            grava(*v.passo("A", 100, 1000 * k + i))
        fecha()

    em_paralelo([(uma, k) for k in range(BASE)])
    c.pronto()
    return c


def em_paralelo(trabalhos):
    erros = []

    def um(f, *args):
        try:
            f(*args)
        except BaseException as e:
            erros.append(e)

    fios = [threading.Thread(target=um, args=t) for t in trabalhos]
    for f in fios:
        f.start()
    for f in fios:
        f.join()
    if erros:
        raise erros[0]


# ── os processos de apoio ───────────────────────────────────────────────────


def gravar(saida, caminho, pasta, fontes, ritmo, comeco, ate, para_em):
    """`fontes` linhas de execução, cada uma a `ritmo` passos por segundo. Devolve a hora de cada `append`."""
    c, v = abrir(caminho, pasta), Vetores()
    horas = [[] for _ in range(fontes)]

    def uma(k):
        grava, fecha = c.gravador("A", k, "viva")
        i = 0
        while max(alvo := comeco + i / ritmo, time.monotonic()) < ate and i != para_em:
            time.sleep(max(0, alvo - time.monotonic()))
            z_a = v.passo("A", k, i)
            horas[k].append(time.monotonic())
            grava(*z_a)
            i += 1
        if para_em:  # a fonte para, e ninguém fecha a trajetória até o fim
            time.sleep(max(0, ate - time.monotonic()))
        fecha()

    em_paralelo([(uma, k) for k in range(fontes)])
    saida.put(horas)
    c.fechar()


def olhar(saida, caminho, pasta, ate):
    """Quantos passos valem, a cada 50 ms."""
    c, visto = abrir(caminho, pasta), []
    while time.monotonic() < ate:
        visto.append((time.monotonic(), c.valem()))
        time.sleep(0.05)
    saida.put(visto)
    c.fechar()


CTX = mp.get_context("forkserver")


def apoio(f, *args):
    """Roda `f` em outro processo. Chamar o que volta espera por ele e devolve o resultado."""
    fila = CTX.SimpleQueue()
    p = CTX.Process(target=f, args=(fila, *args))
    p.start()

    def resultado():
        r = fila.get()
        p.join()
        return r

    return resultado


def esperas(horas, visto, base):
    """De cada `append` até o passo valer. As fontes andam juntas: o m-ésimo passo gravado vale
    quando há `m` a mais do que a base."""
    quando = np.sort(np.concatenate([np.array(h) for h in horas]))
    t, n = np.array([x[0] for x in visto]), np.array([x[1] for x in visto]) - base
    onde = np.searchsorted(np.maximum.accumulate(n), np.arange(1, len(quando) + 1))
    viu = onde < len(t)
    return t[onde[viu]] - quando[viu], int((~viu).sum())


# ── 1. gravar e treinar ─────────────────────────────────────────────────────


def ao_mesmo_tempo(caminho, pasta, fontes, ritmo, segundos, para_em=None):
    c = preparar(caminho, pasta)
    base = c.valem()
    comeco = time.monotonic() + 4
    fim = comeco + segundos
    ajuda = []
    if fontes:
        ajuda = [apoio(gravar, caminho, pasta, fontes, ritmo, comeco, fim, para_em), apoio(olhar, caminho, pasta, fim)]
    time.sleep(max(0, comeco - time.monotonic()))
    treino, lotes, novos, primeiro, vez = c.treino("A", 1), 0, 0, None, comeco
    next(treino)
    while (agora := time.monotonic()) < fim:
        novo = agora - vez >= 1
        vez = agora if novo else vez
        z, a = treino.send(novo)
        fonte = confere(z, a, "A")[1]
        lotes += 1
        novos += int((fonte < 100).sum())
        primeiro = primeiro or (time.monotonic() - comeco if (fonte < 100).any() else None)
    r = {"lotes_s": lotes / segundos}
    if fontes:
        horas, visto = (pronto() for pronto in ajuda)
        espera, nunca = esperas(horas, visto, base)
        r |= {"passos_s": sum(map(len, horas)) / (segundos if not para_em else para_em / ritmo), "ainda_sem_valer": nunca,
              "primeiro_lote_com_novo_s": primeiro, "janelas_novas": novos,
              "espera_s": [float(x) for x in np.percentile(espera, (0, 50, 100))] if len(espera) else None}
    treino.close()
    c.fechar()
    return r


# ── 2. apagar ───────────────────────────────────────────────────────────────


def mandar_apagar(saida, caminho, pasta, quais, comeco):
    c, feito = abrir(caminho, pasta), []
    for n, k in enumerate(quais):
        time.sleep(max(0, comeco + n / 2 - time.monotonic()))
        t = time.monotonic()
        c.apagar(100, f"base{k}")
        feito.append((k, t, time.monotonic()))
    saida.put(feito)
    c.fechar()


def sobrou_no_disco(pasta, quais):
    """Em quantas das apagadas um pedaço do vetor ainda está em algum arquivo da pasta."""
    v = Vetores()
    marcas = {k: v.passo("A", 100, 1000 * k + 50)[0][0].tobytes() for k in quais}  # o primeiro patch, com a marca
    achou = set()
    for f in Path(pasta).rglob("*"):
        if f.is_file():
            dados = f.read_bytes()
            achou |= {k for k, m in marcas.items() if m in dados}
    return len(achou)


class Lotes(IterableDataset):
    """O treino de A, para passar pelo `DataLoader`."""

    def __init__(self, caminho, pasta):
        self.caminho, self.pasta = caminho, pasta

    def __iter__(self):
        me = get_worker_info()
        yield from abrir(self.caminho, self.pasta).treino("A", 1 + (me.id if me else 0))


def apagar(caminho, pasta, processos, depois):
    c = preparar(caminho, pasta)
    quais = [3, 8, 11, 17, 20]
    antes = sobrou_no_disco(pasta, quais)
    if processos:
        lotes = ((z.numpy(), a.numpy()) for z, a in DataLoader(
            Lotes(caminho, pasta), batch_size=None, num_workers=processos, multiprocessing_context="forkserver"))
    else:
        lotes = c.treino("A", 1)
    for _ in range(4):
        next(lotes)
    comeco = time.monotonic() + 4
    mandado = apoio(mandar_apagar, caminho, pasta, quais, comeco)
    chegou, erro = [], None
    while time.monotonic() < comeco + len(quais) / 2 + 1:
        try:
            z, a = next(lotes)
        except Exception as e:
            erro = f"{type(e).__name__}: {str(e)[:160]}"
            break
        t = time.monotonic()
        _, fonte, passo = confere(z, a, "A")
        chegou.append((t, set((passo[fonte == 100] // 1000).tolist())))
    feito = mandado()
    atrasados = {k: [t - volta for t, tem in chegou if k in tem and t > volta] for k, _, volta in feito}
    horas = [t for t, _ in chegou]
    r = {"ordem_ms": [1e3 * (v - t) for _, t, v in feito], "lotes_depois": [len(x) for x in atrasados.values()],
         "ultimo_depois_ms": max((1e3 * max(x) for x in atrasados.values() if x), default=0.0),
         "maior_intervalo_ms": 1e3 * max(b - a for a, b in zip(horas, horas[1:])), "lotes": len(chegou), "erro": erro,
         "no_disco_antes": antes, "no_disco_logo": sobrou_no_disco(pasta, quais)}
    if depois:
        time.sleep(70)
        r["no_disco_70s"] = sobrou_no_disco(pasta, quais)
    lotes.close()
    c.fechar()
    return r


# ── 3. trocar o modelo ──────────────────────────────────────────────────────


def gravar_trocando(saida, caminho, pasta, comeco, ate, engano):
    """Quatro fontes a 100 passos por segundo. A fonte `k` passa do modelo A para o B aos `k + 1` segundos."""
    c, v = abrir(caminho, pasta), Vetores()

    def uma(k):
        troca, i = comeco + k + 1, 0
        for modelo, limite in (("A", troca), ("B", ate)):
            grava, fecha = c.gravador(modelo, k, f"viva{modelo}")
            while (alvo := comeco + i / 100) < limite:
                time.sleep(max(0, alvo - time.monotonic()))
                # No engano, a fonte 0 diz que é B e continua com o A na memória.
                grava(*v.passo("A" if engano and k == 0 else modelo, k, i))
                i += 1
            fecha()

    em_paralelo([(uma, k) for k in range(4)])
    saida.put(None)
    c.fechar()


def trocar(caminho, pasta, segundos, engano=False):
    c = preparar(caminho, pasta)
    if isinstance(c, Banco):
        c.epoca("B")
    comeco = time.monotonic() + 4
    fim = comeco + segundos
    gravado = apoio(gravar_trocando, caminho, pasta, comeco, fim, engano)
    time.sleep(max(0, comeco - time.monotonic()))
    treinos = {m: c.treino(m, 1) for m in "AB"}
    r = {m: {"lotes": 0, "janelas": 0, "erradas": 0, "lotes_misturados": 0} for m in "AB"}
    primeiro, vez = None, comeco
    for t in treinos.values():
        next(t)
    while (agora := time.monotonic()) < fim:
        novo = agora - vez >= 1
        vez = agora if novo else vez
        for m, treino in treinos.items():
            lote = treino.send(novo)
            if lote is None:
                continue
            modelos = confere(*lote)[0]
            if primeiro is None and m == "B" and (modelos == ord("B")).any():
                primeiro = time.monotonic() - (comeco + 1)
            r[m]["janelas"] += len(modelos)
            r[m]["lotes"] += 1
            r[m]["erradas"] += int((modelos != ord(m)).any(axis=1).sum())
            r[m]["lotes_misturados"] += int((modelos != modelos[0, 0]).any())
    gravado()
    for t in treinos.values():
        t.close()
    c.fechar()
    return {"treino_A": r["A"], "treino_B": r["B"], "primeiro_lote_de_B_s": primeiro}


# ── rodar ───────────────────────────────────────────────────────────────────


def rodar(op):
    os.environ.setdefault("JEPADB_BIN", str(RAIZ / "target/release/jepadb"))
    CTX.set_forkserver_preload(["numpy", "torch.utils.data", "pyarrow.flight"])
    saida = open(op.saida, "a", buffering=1)

    def anota(**k):
        linha = json.dumps(k, ensure_ascii=False)
        saida.write(linha + "\n")
        print(linha, flush=True)

    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ, capture_output=True, text=True).stdout.strip()
    cpu = next((x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")), "")
    anota(medida="maquina", commit=git, cpu=cpu, nucleos=os.cpu_count(), python=platform.python_version(),
          numpy=np.__version__, comando=" ".join(sys.argv[1:]), quando=time.strftime("%F %T"))
    pasta = Path(op.pasta) / "ao-vivo"
    for v in range(op.vezes):
        for caminho in op.caminhos:
            dito = {"caminho": caminho, "vez": v}
            if "gravar" in op.partes and caminho in ("jepadb", "jepadb cifrado", "arquivos"):
                for fontes, ritmo, segundos, para_em in ((0, 0, 8, None), (4, 100, 26, None), (16, 25, 12, None),
                                                         (4, 100, 10, 200), (4, 100, 13, 400)):
                    anota(medida="gravar", **dito, fontes=fontes, ritmo=ritmo, para_em=para_em,
                          **ao_mesmo_tempo(caminho, pasta, fontes, ritmo, segundos, para_em))
            if "apagar" in op.partes and caminho != "arquivos numa pasta so":
                for processos in (0, 2):
                    anota(medida="apagar", **dito, processos=processos,
                          **apagar(caminho, pasta, processos, op.esperar and v == 0 and not processos))
            if "trocar" in op.partes and caminho not in ("jepadb cifrado", "arquivos sem olhar"):
                anota(medida="trocar", **dito, engano=False, **trocar(caminho, pasta, 27))
                if v == 0 and caminho != "arquivos numa pasta so":
                    anota(medida="trocar", **dito, engano=True, **trocar(caminho, pasta, 27, engano=True))
    shutil.rmtree(pasta, ignore_errors=True)


def relatar(op):
    linhas = [json.loads(x) for x in open(op.arquivo)]

    def grupos(medida, *chaves):
        juntos = {}
        for x in linhas:
            if x["medida"] == medida:
                juntos.setdefault(tuple(x[k] for k in chaves), []).append(x)
        return juntos.items()

    def faixa(v, casas=0):
        v = [x for x in v if x is not None]
        return f"{statistics.median(v):.{casas}f} ({min(v):.{casas}f} a {max(v):.{casas}f})" if v else "nenhum"

    print("## gravar\n\n| Caminho | Fontes | Para em | Lotes/s | Passos/s gravados | Espera mediana, s | Pior, s | 1º lote com novo, s | Sem valer no fim |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (c, f, r, p), v in grupos("gravar", "caminho", "fontes", "ritmo", "para_em"):
        e = [x.get("espera_s") or (None,) * 3 for x in v]
        print(f"| {c} | {f} a {r}/s | {p or ''} | {faixa([x['lotes_s'] for x in v])} | {faixa([x.get('passos_s') for x in v])} | "
              f"{faixa([x[1] for x in e], 2)} | {faixa([x[2] for x in e], 2)} | "
              f"{faixa([x.get('primeiro_lote_com_novo_s') for x in v], 1)} | {faixa([x.get('ainda_sem_valer') for x in v])} |")
    print("\n## apagar\n\n| Caminho | Processos | Ordem, ms | Lotes com ela depois | Até, ms | Maior intervalo, ms | No disco antes, logo, 70 s | Erro |")
    print("|---|---|---|---|---|---|---|---|")
    for (c, n), v in grupos("apagar", "caminho", "processos"):
        tudo = lambda k: [y for x in v for y in x[k]]
        disco = [next((str(x[k]) for x in v if k in x), "") for k in ("no_disco_antes", "no_disco_logo", "no_disco_70s")]
        print(f"| {c} | {n} | {faixa(tudo('ordem_ms'), 1)} | {faixa(tudo('lotes_depois'))} | {faixa([x['ultimo_depois_ms'] for x in v])} | "
              f"{faixa([x['maior_intervalo_ms'] for x in v])} | {', '.join(disco)} | {next((x['erro'] for x in v if x['erro']), '')} |")
    print("\n## trocar\n\n| Caminho | Engano | Treino | Janelas | Do modelo errado | Lotes misturados | 1º lote de B, s |\n|---|---|---|---|---|---|---|")
    for (c, e), v in grupos("trocar", "caminho", "engano"):
        for m in "AB":
            soma = lambda k: sum(x[f"treino_{m}"][k] for x in v)
            print(f"| {c} | {'sim' if e else ''} | {m} | {soma('janelas')} | {soma('erradas')} | {soma('lotes_misturados')} | "
                  f"{faixa([x['primeiro_lote_de_B_s'] for x in v], 1) if m == 'B' else ''} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="ordem", required=True)
    a = s.add_parser("rodar")
    a.add_argument("--pasta", required=True)
    a.add_argument("--saida", required=True)
    a.add_argument("--vezes", type=int, default=3)
    a.add_argument("--partes", nargs="+", default=["gravar", "apagar", "trocar"])
    a.add_argument("--esperar", action="store_true", help="depois de apagar, espera 70 s e olha o disco de novo")
    a.add_argument("--caminhos", nargs="+", default=list(CAMINHOS), choices=CAMINHOS)
    a = s.add_parser("relatar")
    a.add_argument("arquivo")
    op = p.parse_args()
    {"rodar": rodar, "relatar": relatar}[op.ordem](op)
