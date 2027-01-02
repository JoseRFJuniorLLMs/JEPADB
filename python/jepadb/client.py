"""O cliente: gravar passos, receber lotes de treino, devolver medidas e ler."""

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sysconfig
import threading
import time
import uuid
import warnings
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
from pyarrow import flight

from . import wire
from .errors import WIRE, Busy, JepaError, TableChanged, Unreachable, translate

# Uma mensagem de gravação. Bem abaixo do teto do servidor (64 MiB).
MESSAGE_BYTES = 8 << 20
MESSAGE_STEPS = 128
# Mensagens enviadas e ainda sem confirmação. É o que limita a memória do cliente.
IN_FLIGHT = 4
# Quanto um passo espera por companhia antes de sair.
LINGER_S = 0.2
# De quanto em quanto tempo se pergunta ao servidor se ele está lá, e quanto se espera a
# resposta. A rede que some sem avisar deixa a conexão aberta, e a espera não teria fim.
ALIVE_S = 10


def connect(where, *, token=None, ca=None):
    """Conecta a um banco.

    `where` é a pasta do banco, na mesma máquina, ou um endereço como
    `grpc+tls://treino.local:7432`, com `token` e, se o certificado for próprio,
    o arquivo `ca`.

    Com a pasta, a porta e a senha são achadas lá dentro. Se o servidor não estiver no
    ar e o programa `jepadb` estiver instalado, ele sobe junto, volta se cair, e para
    quando o banco for fechado.
    """
    if "://" in str(where):
        if token is None:
            raise ValueError("com um endereço, diga também o token")
        return Database(str(where), token, ca=Path(ca).read_bytes() if ca else None)
    db = Database(None, None, folder=Path(where))
    if not db._find():
        db._start()
    return db


def _sha256(x):
    """O *hash* do conteúdo: de um arquivo, ou de bytes já na memória."""
    if isinstance(x, (bytes, bytearray, memoryview)):
        return hashlib.sha256(x).hexdigest()
    h = hashlib.sha256()
    with open(x, "rb") as f:
        while piece := f.read(1 << 20):
            h.update(piece)
    return h.hexdigest()


@dataclass(frozen=True)
class Epoch:
    """Um espaço de vetores: a versão exata do *encoder*. `id` só vale neste banco."""

    id: int
    name: str
    roles: tuple
    dim: int
    grid: tuple
    dtype: str
    license: str
    weights: dict = field(repr=False, hash=False)
    """O *hash* dos pesos de cada papel. Vai em toda gravação: vetor de outro modelo tem
    a mesma forma, e só assim o banco percebe."""

    @property
    def patches(self):
        return self.grid[0] * self.grid[1]

    def role(self, role):
        if role is None and len(self.roles) > 1:
            raise ValueError(f"a época {self.id} tem mais de um papel; diga qual: {', '.join(self.roles)}")
        return role or self.roles[0]


@dataclass(frozen=True)
class Bundle:
    """Os modelos que mediram alguma coisa em uma época: preditor e crítico."""

    id: int
    epoch: int
    max_horizon: int


@dataclass(frozen=True, eq=False)
class Steps:
    """Passos seguidos de uma trajetória. `bf16` vem em bits; `jepadb.from_bf16` converte."""

    trajectory: int
    index: np.ndarray
    ts: np.ndarray
    patches: np.ndarray | None
    absent: np.ndarray | None
    summary: np.ndarray | None
    actions: np.ndarray | None
    proprio: np.ndarray | None
    err_rel_max: np.ndarray
    meta: dict

    def __len__(self):
        return len(self.index)


@dataclass(frozen=True, eq=False)
class Hits:
    """Os estados mais parecidos, do mais perto para o mais longe, e o que veio depois de cada um.

    O passo 0 de cada linha é o achado. Só os `steps[i]` primeiros valem: `stop[i]` diz
    por que o trecho acabou (`horizon`, `end`, `gap` ou `unreadable`).
    """

    trajectory: np.ndarray
    first_step: np.ndarray
    distance: np.ndarray
    steps: np.ndarray
    ts: np.ndarray
    patches: np.ndarray | None
    absent: np.ndarray
    summary: np.ndarray
    actions: np.ndarray | None
    has_action: np.ndarray | None
    proprio: np.ndarray | None
    has_proprio: np.ndarray | None
    surprise: np.ndarray | None
    uncertainty: np.ndarray | None
    gain: np.ndarray | None
    cost: np.ndarray | None
    stop: list
    meta: dict = field(repr=False)

    def __len__(self):
        return len(self.trajectory)

    @property
    def complete(self):
        """Falso se algum bloco não se deixou ler, e pode faltar achado."""
        return self.meta["complete"] == "true"


@dataclass(frozen=True, eq=False)
class Batch:
    """Um lote de janelas de treino.

    `actions[:, t]` é a ação que **chegou** ao passo `t`. Para prever o passo
    `t + 1` a partir do `t`, a ação é `actions[:, t + 1]`. Onde `has_action` é falso,
    como no primeiro passo de uma trajetória, ela vem zerada. `weight` multiplica a
    perda de cada janela e tira o viés do sorteio.
    """

    index: int
    trajectory: np.ndarray
    first_step: np.ndarray
    probability: np.ndarray
    weight: np.ndarray
    ts: np.ndarray | None
    patches: np.ndarray | None
    absent: np.ndarray | None
    summary: np.ndarray | None
    actions: np.ndarray | None
    has_action: np.ndarray | None
    proprio: np.ndarray | None
    has_proprio: np.ndarray | None
    err_rel_max: np.ndarray | None
    media: list | None
    """Só com `media_only`: o endereço da mídia de cada janela, no lugar dos tensores."""
    media_sha256: list | None
    window: int
    context: int
    meta: dict = field(repr=False)

    def __len__(self):
        return len(self.trajectory)

    @property
    def steps(self):
        """O número de cada passo, `(janelas, passos)`."""
        return self.first_step[:, None] + np.arange(self.window, dtype=np.uint32)


class Database:
    """Uma conexão. Pode ir para outro processo: lá ela abre a sua própria."""

    def __init__(self, endpoint, token, *, ca=None, folder=None):
        self.endpoint = endpoint
        self._token = token
        self._ca = ca
        self._folder = folder
        self._client = None
        self._pid = None
        self._server = None  # só em quem subiu o servidor
        self._default_bundles = {}

    def __repr__(self):
        return f"Database({self.endpoint!r})"

    def __getstate__(self):
        return {"endpoint": self.endpoint, "token": self._token, "ca": self._ca, "folder": self._folder}

    def __setstate__(self, state):
        self.__init__(**state)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        """Fecha a conexão e para o servidor, se foi este cliente que o subiu."""
        if self._pid not in (None, os.getpid()):
            return
        self._hang_up()
        if self._server is not None:
            self._server.terminate()
            self._server.wait()
            self._server = None

    # ---------------------------------------------------------------- conexão

    def _flight(self):
        if self._client is not None and self._pid != os.getpid():
            # As linhas de execução do gRPC não passam pelo `fork`: a chamada travaria.
            raise RuntimeError(
                "esta conexão veio por fork, e o gRPC não funciona assim; crie o processo com "
                "\"forkserver\" ou \"spawn\" (no PyTorch, use `Replay.loader`)")
        if self._client is None:
            extra = {"tls_root_certs": self._ca} if self._ca else {}
            # Sem isto, uma conexão nova herda a espera da que caiu, que chega a 2 minutos.
            own = [("grpc.use_local_subchannel_pool", 1), ("grpc.http2.max_pings_without_data", 0)]
            # O gRPC também pergunta por conta própria, para medir a rede, e esperaria 60 s por essa resposta.
            own += [(f"grpc.{k}_ms", int(ALIVE_S * 1000)) for k in
                    ("keepalive_time", "keepalive_timeout", "http2.ping_timeout", "min_reconnect_backoff")]
            self._client, self._pid = flight.FlightClient(self.endpoint, generic_options=own, **extra), os.getpid()
        return self._client

    def _hang_up(self):
        if self._client is not None:
            self._client.close()
        self._client = None

    def _find(self, timeout=60):
        """Acha na pasta a porta e a senha de um servidor que esteja no ar."""
        try:
            self.endpoint = (self._folder / "endpoint").read_text().strip()
            self._token = (self._folder / "token").read_text().strip()
            self._hang_up()
            self._act("status", {}, timeout, again=False)
            return True
        except (FileNotFoundError, Unreachable):
            return False

    def _start(self):
        """Sobe o servidor da pasta."""
        # O pip o põe ao lado do Python. Sem ativar o ambiente, aquela pasta não está no PATH.
        program = (os.environ.get("JEPADB_BIN") or shutil.which("jepadb", path=sysconfig.get_path("scripts"))
                   or shutil.which("jepadb"))
        if not program:
            raise Unreachable(
                "JEPA_E_UNREACHABLE",
                f"nenhum servidor no ar em {self._folder}, e o programa jepadb não está instalado; "
                f"instale o pacote jepadb-server, suba com `jepadb serve {self._folder}`, ou diga onde ele está "
                "em JEPADB_BIN")
        self._folder.mkdir(parents=True, exist_ok=True)
        told = self._folder / "server.log"
        with open(told, "ab") as log:
            # Porta livre: dois bancos na mesma máquina não disputam a mesma.
            self._server = subprocess.Popen([program, "serve", str(self._folder), "--listen", "127.0.0.1:0"],
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        deadline = time.monotonic() + 600  # reabrir um banco grande pode demorar
        while time.monotonic() < deadline and self._server.poll() is None:
            if self._find():
                return
            time.sleep(0.02)
        self.close()
        raise Unreachable(
            "JEPA_E_UNREACHABLE", f"o servidor não subiu:\n{told.read_text('utf-8', 'replace')[-2000:]}")

    def _reconnect(self):
        """Depois de perder a conexão: outra, com o servidor de volta se era nosso e morreu."""
        self._hang_up()
        if self._server is not None:
            # A conexão cai um instante antes de o processo terminar de morrer.
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._server.wait(0.2)
        if self._server is not None and self._server.poll() is not None:
            self._start()
        elif self._folder is not None:
            self._find(ALIVE_S)

    def _patiently(self, send, timeout, progress=lambda: 0, waited=lambda s: None):
        """Repete `send` enquanto o banco estiver cheio ou fora do ar.

        Desiste com o erro só depois de `timeout` segundos sem avançar. Nada é
        descartado em silêncio.
        """
        since, mark, pause = time.monotonic(), progress(), 0.05
        while True:
            try:
                return send()
            except (Busy, Unreachable) as e:
                why = e
            except WIRE as e:
                why = translate(e)
            if not isinstance(why, (Busy, Unreachable)):
                raise why
            now = time.monotonic()
            if progress() != mark:
                since, mark, pause = now, progress(), 0.05
            if now - since > timeout:
                raise why
            time.sleep(why.retry_after if isinstance(why, Busy) else pause)
            pause = min(pause * 2, 2)
            if isinstance(why, Unreachable):
                self._reconnect()
            waited(time.monotonic() - now)

    def _options(self, timeout=None):
        return flight.FlightCallOptions(timeout=timeout, headers=[(b"authorization", b"Bearer " + self._token.encode())])

    def _once_more(self, ask):
        """Faz um pedido que se pode repetir. Se o servidor caiu desde o último, tenta mais uma vez."""
        try:
            return ask()
        except Unreachable:
            self._reconnect()
            return ask()

    def _act(self, name, body, timeout=60, again=True):
        def ask():
            try:
                results = list(self._flight().do_action(flight.Action(name, wire.order(body)), self._options(timeout)))
            except WIRE as e:
                raise translate(e) from None
            return json.loads(results[0].body.to_pybytes()) if results else {}

        return self._once_more(ask) if again else ask()

    def _get(self, body):
        """As mensagens de uma leitura, com os metadados do esquema."""
        try:
            reader = self._flight().do_get(flight.Ticket(wire.order(body)), self._options())
            meta = wire.metadata(reader.schema)
            try:
                none = True
                for chunk in reader:
                    none = False
                    yield chunk.data, meta
                if none:  # o esquema e os metadados dizem alguma coisa mesmo sem linhas
                    yield pa.RecordBatch.from_pylist([], reader.schema), meta
            finally:
                reader.cancel()
        except WIRE as e:
            raise translate(e) from None

    def status(self):
        """O que há no banco: passos, épocas, fila, e o que o vigia ainda não olhou."""
        return self._act("status", {})

    def verify(self):
        """Confere log, catálogo e todos os blocos, sem mudar nada."""
        return self._act("verify", {}, timeout=None)

    def backup(self, to):
        """Copia o banco inteiro para a pasta `to`, **na máquina do servidor**, sem
        parar quem grava. Restaurar é abrir a cópia: `jepadb.connect(to)`.

        A cópia leva as chaves, e o que for apagado depois continua nela.
        """
        return self._act("backup", {"to": os.path.abspath(to)}, timeout=None)

    def settle(self, timeout=60):
        """Espera o vigia avaliar tudo o que já foi gravado.

        Passo novo só entra no treino depois disso. Uma fonte que parou de gravar é
        avaliada em 5 s, e em 10 s se são poucos passos; uma que continua, quando enche
        a janela do vigia.

        Trechos curtos são avaliados juntos, mesmo de fontes diferentes. Em um banco que
        ainda não tem nada aprovado, eles esperam até somar tantos passos quanto a
        dimensão do vetor, e **passo que muda menos de 10 % do anterior não conta**. O
        erro diz qual fonte espera, e quanto falta.
        """
        deadline = time.monotonic() + timeout
        while (now := self.status())["steps_by_health"].get("unknown", 0):
            if time.monotonic() > deadline:
                waiting = now["steps_by_health"]["unknown"]
                seen = (now.get("watchdog") or {}).get("waiting", [])[:3]
                why = "".join(f"\n- fonte {w['source']!r}, {w['steps']} passos: {w['why']}" for w in seen)
                raise TimeoutError(f"{waiting} passos ainda esperam o vigia depois de {timeout} s{why}")
            time.sleep(0.1)

    # ----------------------------------------------------------------- modelos

    def epoch(self, encoder, *, license, grid, dim, dtype, target=None, ema=False, preprocess=None,
              normalization="none", metric="cosine", name=None, reference=None):
        """Registra a época, ou devolve a que já existe com os mesmos pesos.

        `encoder` e `target` são o **arquivo** de pesos, ou os bytes dele: a
        identidade é o *hash* do conteúdo, e um nome não serve. `preprocess` é o que
        se faz com a imagem antes do *encoder* (texto, bytes, ou algo que vire JSON).

        Uma época nova só recebe passos depois de aprovada. `reference` são os vetores
        que o *encoder* deu para um conjunto fixo e variado de cenas, `(cenas, patches,
        dim)`: o banco confere que ele não colapsou. Com *encoder* de alvo, é um
        dicionário por papel. A outra saída é `approve`.
        """
        weights = {"shared": _sha256(encoder)}
        if target is not None and (other := _sha256(target)) != weights["shared"]:
            weights = {"context": weights["shared"], "target": other}
        first = next(iter(weights.values()))
        if name is None:
            name = f"sha256:{first[:12]}" if isinstance(encoder, (bytes, bytearray, memoryview)) else Path(encoder).name
        if not isinstance(preprocess, (bytes, bytearray)):
            preprocess = json.dumps(preprocess, sort_keys=True).encode()
        body = {
            "name": name, "context_encoder": {"weights_sha256": first, "license": license},
            "preprocess_sha256": _sha256(preprocess), "normalization": normalization, "dim": int(dim),
            "grid": [int(g) for g in grid], "dtype": dtype, "metric": metric,
        }
        if "target" in weights:
            body["target_encoder"] = {"weights_sha256": weights["target"], "license": license,
                                      **({"ema_of": first} if ema else {})}
        r = self._act("register_epoch", body)
        ep = Epoch(r["epoch"], name, tuple(r["roles"]), body["dim"], tuple(body["grid"]), dtype, license, weights)
        if reference is not None and r["state"] == "registered":
            self._check(ep, reference if isinstance(reference, dict) else {ep.role(None): reference})
        return ep

    def _check(self, ep, references):
        for role, z in references.items():
            z = wire.encode(z, ep.dtype).reshape(-1, ep.patches, ep.dim)
            steps = [wire.Step(i, 0, x, None, None, None, None) for i, x in enumerate(z)]
            size = _per_message(ep)
            parts = [wire.steps_batch(steps[i:i + size], ep.patches, ep.dim, ep.dtype) for i in range(0, len(z), size)]
            check = self._put({"op": "check_epoch", "epoch": ep.id, "role": role}, parts)[-1]["check"]
            if not check["passed"]:
                raise JepaError(
                    "JEPA_E_INVALID", f"a época {ep.id} ({role}) não passou no conjunto de referência: "
                                      f"{', '.join(check['reasons'])}. {check['note']}")

    def approve(self, epoch, *, person, why):
        """Uma pessoa responde pela época, sem conjunto de referência. Fica registrado."""
        self._act("approve_epoch", {"epoch": epoch.id, "person": person, "why": why})

    def epochs(self):
        """As épocas do banco, para quem treina sem ter o arquivo do *encoder*."""
        return [
            Epoch(e["epoch"], e["name"], tuple(e["roles"]), e["dim"], tuple(e["grid"]), e["dtype"], e["license"],
                  {e["roles"][0]: e["weights_sha256"]})
            for e in self.status()["epochs"]
        ]

    def bundle(self, epoch, *, predictor=None, critic=None, max_horizon=1):
        """Registra quem mede surpresa e custo. `predictor` e `critic` são arquivo ou bytes dos pesos."""
        who = {"predictor_sha256": predictor, "critic_sha256": critic}
        body = {k: _sha256(v) for k, v in who.items() if v is not None}
        r = self._act("register_bundle", {"epoch": epoch.id, "max_horizon": max_horizon, **body})
        return Bundle(r["bundle"], epoch.id, max_horizon)

    def _bundle(self, epoch, horizon):
        """O bundle de quem mede sem dizer com que preditor."""
        key = (epoch, horizon)
        if key not in self._default_bundles:
            body = {"epoch": epoch, "max_horizon": max(horizon, 1)}
            self._default_bundles[key] = self._act("register_bundle", body)["bundle"]
        return self._default_bundles[key]

    # ---------------------------------------------------------------- gravação

    def record(self, epoch, source, *, key=None, media=None, role=None, domain=None, without_people=False,
               simulated=False, resume=False, timeout=60):
        """Abre uma trajetória para gravar. Use com `with`.

        A mesma `source` e a mesma `key` são a mesma trajetória. Sem `key`, vale o
        endereço da mídia; sem mídia, um nome sorteado. Gravar de novo desde o passo 0
        é aceito se os passos forem iguais; `resume=True` continua do último confirmado.

        Os dados são cifrados, a menos que você declare `without_people=True`.
        """
        body = {"source": source, "key": key or media or uuid.uuid4().hex, "without_people": without_people}
        if domain is not None:
            body["domain"] = domain
        if media is not None:
            body["media"] = str(media)
        if simulated:
            body["origin"] = "simulated"
        role = epoch.role(role)
        r = self._patiently(lambda: self._act("open_trajectory", body), timeout)
        done = next((t["next_step"] for t in r["tracks"] if (t["epoch"], t["role"]) == (epoch.id, role)), 0)
        return Recorder(self, epoch, role, body, r, done if resume else 0, timeout)

    # ----------------------------------------------------------------- leitura

    def read(self, trajectory, epoch, start=0, stop=None, *, role=None, patches=True, precision="exact"):
        """Lê passos seguidos. `precision` é `"exact"`, `"any"` ou o maior erro relativo aceito."""
        body = {"op": "read", "trajectory": trajectory, "epoch": epoch.id, "role": epoch.role(role), "from": start, "patches": patches,
                "precision": precision if isinstance(precision, str) else {"within": precision}}
        if stop is not None:
            body["to"] = stop
        shapes = {"patches": (epoch.patches, epoch.dim), "absent": (epoch.patches,), "summary": (epoch.dim,),
                  "action_in": (-1,), "proprio": (-1,), "err_rel_max": ()}
        got, meta = [], {}
        for data, meta in self._once_more(lambda: list(self._get(body))):
            got.append((data, [wire.column(data, "step_index"), wire.column(data, "ts_capture_us"),
                               *(wire.column(data, n, *s) for n, s in shapes.items())]))
        if not got[0][0].num_rows:
            raise JepaError("JEPA_E_NOT_FOUND", f"nenhum passo de {start} a {stop} na trajetória {trajectory}")
        return Steps(trajectory, *_join([c for _, c in got]), meta)

    def erase(self, trajectory=None, *, source=None, key=None, person, with_imagined=False):
        """Apaga uma trajetória **para sempre**: pelo número dela, ou por `source` e `key`.

        Quando volta, nenhuma leitura ou busca a traz, o servidor não a põe em mais nenhum
        lote, e a chave que a abria foi destruída. Os lotes que já estavam a caminho do
        treino ainda podem trazê-la. `person` é quem mandou, e fica registrado. A resposta diz em
        `clear_bytes_left` quantos bytes de trajetória **sem cifra** ainda estão no disco:
        eles só saem quando metade do arquivo onde estão já não serve. Repetir pelo número é seguro; o nome é apagado junto.
        """
        who = {"trajectory": int(trajectory)} if trajectory is not None else {"source": source, "key": key}
        return self._act("erase_trajectory", {**who, "person": person, "with_imagined": with_imagined})

    def trained_on(self, trajectory=None, *, source=None, key=None, start=0, stop=None):
        """Que treinos levaram esta trajetória, ou só os passos de `start` até antes de `stop`.

        Devolve `{run: [(primeiro, depois do último), ...]}`, com os números dos lotes; `run` é o
        que vem em `lote.meta["run"]`. O servidor anota até 64 lotes seguidos de uma vez: a
        trajetória está em algum lote de cada trecho, e em nenhum fora deles. Pelo número, vale
        também depois de apagada.
        """
        who = {"trajectory": int(trajectory)} if trajectory is not None else {"source": source, "key": key}
        body = {**who, "from": start, **({} if stop is None else {"to": stop})}
        return {r["run"]: [tuple(b) for b in r["batches"]] for r in self._act("trained_on", body)["runs"]}

    def search(self, epoch, vector, *, k=10, horizon=16, role=None, patches=False, sources=None,
               except_trajectories=None, bundle=None, signal_horizon=1, mask_policy="none", **more):
        """Os `k` estados mais parecidos com `vector`, e os `horizon` passos que vieram depois.

        `vector` é um resumo de cena, `(dim,)`, do mesmo *encoder* da época. Com `bundle`,
        vêm ao lado as medidas dele: surpresa, incerteza, ganho e custo por passo, NaN onde
        ninguém mediu (o custo de um crítico se guarda com `signal_horizon=0`).
        """
        role = epoch.role(role)
        vector = wire.to_numpy(vector).astype(np.float64).reshape(epoch.dim)
        body = {"op": "search", "epoch": epoch.id, "role": role, "weights_sha256": epoch.weights[role],
                "vector": vector.tolist(), "k": k, "horizon": horizon, "patches": patches, **more}
        if sources is not None:
            body["sources"] = list(sources)
        if except_trajectories is not None:
            body["except_trajectories"] = [int(t) for t in except_trajectories]
        if bundle is not None:
            body["signals"] = {"bundle": bundle.id, "horizon": signal_horizon, "mask_policy": mask_policy}
        w = horizon + 1
        shapes = {"trajectory": (), "first_step": (), "distance": (), "steps": (), **_window_shapes(epoch, w),
                  "surprise": (w,), "uncertainty": (w,), "gain": (w,), "cost": (w,)}
        parts = self._once_more(lambda: list(self._get(body)))
        cols = _join([[wire.column(p, n, *s) for n, s in shapes.items()] for p, _ in parts])
        hits = Hits(*cols, sum((p.column("stop").to_pylist() for p, _ in parts), []), parts[0][1])
        if not hits.complete:
            warnings.warn("a busca não conseguiu ler todos os blocos, e pode faltar achado: rode verify", stacklevel=2)
        if not len(hits) and (waiting := self.status()["steps_by_health"].get("unknown", 0)):
            warnings.warn(f"nada achado, e {waiting} passos ainda esperam o vigia: `settle()` espera por eles",
                          stacklevel=2)
        return hits

    # ------------------------------------------------------------------ replay

    def replay(self, epoch, *, window, batch_size, context=1, seed=0, batches=None, first=0, stride=1, lsn=None,
               policy="uniform", bundle=None, horizon=1, mask_policy="none", role=None, patches=True,
               include_unjudged=False, **more):
        """Lotes de treino: os de número `first`, `first + stride`, ..., até antes de `batches`, ou sem fim.

        A mesma semente, no mesmo `lsn`, dá sempre os mesmos lotes, também depois de
        gravar mais dados. Sem `lsn`, vale o acervo de agora; o usado vem em
        `lote.meta["lsn"]`. Se a conexão cair, o cliente pede de novo a partir do lote em
        que estava.

        `policy` é `"uniform"`, `"uniform_by_trajectory"`, `"jepadb"` (erro, recentes e
        âncoras) ou `"surprise_only"`. As duas últimas usam as medidas de `bundle`,
        devolvidas com `report` até o `lsn`. `patches=False` traz só o resumo de cada passo.

        `include_unjudged=True` é para treinar ao vivo: entra também o que o vigia ainda não
        julgou, em vez de esperar por ele. Se depois ele reprovar um trecho, os lotes seguintes
        já vêm sem. Os que já saíram podem ter levado vetor ruim para o treino.
        """
        body = {"op": "replay", "epoch": epoch.id, "role": epoch.role(role), "window": window, "context": context,
                "batch_size": batch_size, "seed": seed, "stride": stride, "policy": policy, "patches": patches,
                "run": uuid.uuid4().hex, **more}
        if include_unjudged:
            body["include_unjudged"] = True
        if policy in ("jepadb", "surprise_only"):
            who = bundle.id if bundle else self._bundle(epoch.id, horizon)
            body["signals"] = {"bundle": who, "horizon": horizon, "mask_policy": mask_policy}
        if lsn is not None:
            body["lsn"] = lsn
        return self._batches(epoch, body, first, batches)

    def _batches(self, epoch, body, following, total):
        table = None
        since, pause = time.monotonic(), 0.05
        while total is None or following < total:
            body["first_batch"] = following
            if total is not None:
                body["batches"] = -(-(total - following) // body["stride"])
            parts = []
            try:
                for data, meta in self._get(body):
                    if table is None:
                        table, body["lsn"] = meta["table"], int(meta["lsn"])
                    if meta["table"] != table:
                        raise TableChanged("JEPA_E_STALE", "depois de reconectar, o sorteio já não é o mesmo")
                    parts.append(data)
                    if sum(p.num_rows for p in parts) < body["batch_size"]:
                        continue
                    yield _batch(epoch, body, following, parts, meta)
                    parts, following = [], following + body["stride"]
                    since, pause = time.monotonic(), 0.05
                if total is None or following < total:
                    raise Unreachable("JEPA_E_UNREACHABLE", "o servidor parou de mandar lotes")
            except (Busy, Unreachable) as e:
                if time.monotonic() - since > 60:
                    raise
                time.sleep(e.retry_after if isinstance(e, Busy) else pause)
                pause = min(pause * 2, 2)
                if isinstance(e, Unreachable):
                    self._reconnect()

    def report(self, batch, *, surprise=None, uncertainty=None, gain=None, cost=None, bundle=None, horizon=1,
               mask_policy="none"):
        """Devolve o que um modelo mediu em um lote de treino, ou em um trecho lido com `read`.

        Vale na próxima tabela. Em um trecho, cada medida tem um número por passo, `(passos,)`.
        Em um lote, um por janela, `(janelas,)`, um por passo previsto, `(janelas, passos -
        context)`, ou um por passo, `(janelas, passos)`. NaN é "não medido". Um passo que
        aparece em duas janelas do lote fica com a média.
        """
        given = {"surprise": surprise, "uncertainty": uncertainty, "gain": gain, "cost": cost}
        rows = {k: _per_step(k, v, batch) for k, v in given.items() if v is not None}
        if not rows:
            raise ValueError("nenhuma medida para devolver")
        if isinstance(batch, Steps):
            track = np.full(len(batch), batch.trajectory, np.uint64)
            step = batch.index.astype(np.uint64)
        else:
            track = np.repeat(wire.to_numpy(batch.trajectory).astype(np.uint64), batch.window)
            step = wire.to_numpy(batch.steps).reshape(-1).astype(np.uint64)
        seen = np.any([~np.isnan(v) for v in rows.values()], axis=0)
        where, at = np.unique(np.stack([track[seen], step[seen]]), axis=1, return_inverse=True)
        at = at.reshape(-1)
        means = {}
        for k, v in rows.items():
            v = v[seen]
            ok = ~np.isnan(v)
            n = np.bincount(at[ok], minlength=where.shape[1])
            total = np.bincount(at[ok], v[ok], minlength=where.shape[1])
            means[k] = np.divide(total, n, out=np.full(len(n), np.nan), where=n > 0).astype(np.float32)
        if where.shape[1]:
            head = {"op": "annotate", "epoch": int(batch.meta["epoch"]), "role": batch.meta["role"], "horizon": horizon,
                    "bundle": bundle.id if bundle else self._bundle(int(batch.meta["epoch"]), horizon),
                    "mask_policy": mask_policy}
            rows = wire.signals_batch(where[0], where[1], means)
            self._patiently(lambda: self._put(head, [rows]), 60)

    def _put(self, head, parts):
        """Uma gravação curta: manda tudo, e devolve as respostas."""
        answers = []
        try:
            what = flight.FlightDescriptor.for_command(wire.order(head))
            writer, reader = self._flight().do_put(what, parts[0].schema, self._options(60))
            with writer:
                for rows in parts:
                    writer.write_batch(rows)
                writer.done_writing()
                while (answer := reader.read()) is not None:
                    answers.append(json.loads(answer.to_pybytes()))
        except WIRE as e:
            raise translate(e) from None
        return answers


def _per_message(epoch):
    """Quantos passos vão em uma mensagem."""
    step = epoch.patches * epoch.dim * wire.numpy_dtype(epoch.dtype).itemsize
    return max(1, min(MESSAGE_STEPS, MESSAGE_BYTES // step))


def _per_step(name, v, batch):
    v = wire.to_numpy(v).astype(np.float64)
    if isinstance(batch, Steps):
        if v.shape != (len(batch),):
            raise ValueError(f"{name}: veio {v.shape}, e cabe ({len(batch)},), um número por passo")
        return v
    n, w, c = len(batch), batch.window, batch.context
    out = np.full((n, w), np.nan)
    if v.shape == (n,):
        out[:, c:] = v[:, None]
    elif v.shape == (n, w - c):
        out[:, c:] = v
    elif v.shape == (n, w):
        out[:] = v
    else:
        raise ValueError(f"{name}: veio {v.shape}, e cabem ({n},), ({n}, {w - c}) ou ({n}, {w})")
    return out.reshape(-1)


def _join(parts):
    """Junta as colunas de várias mensagens. Uma só passa sem copiar."""
    if len(parts) == 1:
        return parts[0]
    out = []
    for cols in zip(*parts):
        like = next((c for c in cols if c is not None), None)
        if like is None:
            out.append(None)
            continue
        n = [len(p[0]) for p in parts]
        fill = np.nan if like.dtype.kind == "f" else 0
        out.append(np.concatenate([
            c if c is not None else np.full((k, *like.shape[1:]), fill, like.dtype) for c, k in zip(cols, n)]))
    return out


def _window_shapes(epoch, w):
    """As colunas de tensor de uma janela de `w` passos, na ordem dos campos de `Batch` e `Hits`."""
    return {"ts_capture_us": (w,), "patches": (w, epoch.patches, epoch.dim), "absent": (w, epoch.patches),
            "summary": (w, epoch.dim), "action_in": (w, -1), "has_action": (w,), "proprio": (w, -1),
            "has_proprio": (w,)}


def _batch(epoch, asked, index, parts, meta):
    got = {int(n) for p in parts for n in (p.column("batch")[0].as_py(), p.column("batch")[-1].as_py())}
    size, w = asked["batch_size"], asked["window"]
    if got != {index} or sum(p.num_rows for p in parts) != size:
        raise JepaError("JEPA_E_CORRUPT", f"esperava o lote {index} com {size} janelas, e vieram os {sorted(got)}")
    shapes = {"trajectory": (), "first_step": (), "probability": (), "weight": (), **_window_shapes(epoch, w),
              "err_rel_max": ()}
    cols = _join([[wire.column(p, n, *s) for n, s in shapes.items()] for p in parts])
    media = [sum((p.column(n).to_pylist() for p in parts), []) if n in parts[0].schema.names else None
             for n in ("media", "media_sha256")]
    return Batch(index, *cols, *media, w, asked["context"], meta)


class Recorder:
    """Uma trajetória sendo gravada. Ao sair do `with`, tudo está no disco do servidor."""

    def __init__(self, db, epoch, role, order, opened, start, timeout):
        self._db = db
        self._epoch = epoch
        self._order = order
        self._head = {"op": "append", "trajectory": opened["trajectory"], "writer_token": opened["writer_token"],
                      "epoch": epoch.id, "role": role, "weights_sha256": epoch.weights[role]}
        self._timeout = timeout
        self._open = None        # a chamada em curso: (escrita, respostas)
        self._buffer = []        # passos ainda não enviados
        self._pending = deque()  # lotes enviados e sem confirmação: (fim, lote)
        self._sent = 0           # quantos de _pending já foram nesta chamada
        self._lock = threading.RLock()  # quem grava, e o prazo do passo sozinho
        self._timer = None
        self._failed = None             # erro de um envio feito pelo prazo
        self._per_message = _per_message(epoch)
        self.trajectory = opened["trajectory"]
        self.next_step = start
        self.confirmed = start
        """Até onde o servidor disse que está no disco: os passos antes deste."""
        self.waited = 0.0
        """Segundos esperando o banco, porque estava cheio ou fora do ar."""

    def append(self, patches, *, action=None, ts=None, absent=None, summary=None, proprio=None):
        """Junta um passo e devolve o número dele.

        `patches` é `(linhas × colunas, dim)`, ou `None` para um buraco de captura.
        `action` é a ação que **chegou** a este passo. `ts` é o relógio da fonte em
        microssegundos; sem ele, vale o desta máquina.

        Não espera o disco. O passo sai daqui em até 0,2 s, também se for o último antes
        de uma pausa. Para saber o que está garantido, `flush()`.
        """
        e = self._epoch
        if patches is not None:
            patches = wire.encode(patches, e.dtype)
            if patches.size != e.patches * e.dim:
                raise ValueError(f"a época guarda {e.patches} vetores de {e.dim} por passo, e veio {patches.shape}")
        if absent is not None:
            absent = np.asarray(absent, bool).reshape(e.patches)
        if summary is not None:
            summary = wire.encode(summary, e.dtype).reshape(e.dim)
        ts = time.time_ns() // 1000 if ts is None else int(ts)
        vec = [None if v is None else wire.to_numpy(v).astype(np.float32).reshape(-1) for v in (action, proprio)]
        # Cópia: a câmera costuma reusar a mesma memória no próximo quadro.
        patches = None if patches is None else np.array(patches)
        with self._lock:
            self._raise_failed()
            index = self.next_step
            self._buffer.append(wire.Step(index, ts, patches, absent, summary, *vec))
            self.next_step += 1
            if len(self._buffer) >= self._per_message:
                self._ship()
                self._settle(IN_FLIGHT)
            elif self._timer is None:
                self._timer = threading.Timer(LINGER_S, self._late)
                self._timer.daemon = True
                self._timer.start()
            return index

    def _late(self):
        """Passou o prazo sem a mensagem encher: manda o que há. Sem isto, a fonte que
        faz uma pausa deixaria os últimos passos só na memória dela."""
        with self._lock:
            if self._timer is not threading.current_thread():
                return  # a mensagem encheu, ou a gravação acabou, enquanto se esperava a vez
            try:
                self._ship()
                self._settle(IN_FLIGHT)
            except Exception as e:
                self._failed = e

    def _raise_failed(self):
        if self._failed is not None:
            e, self._failed = self._failed, None
            raise e

    def flush(self):
        """Espera até todo passo juntado estar no disco do servidor."""
        with self._lock:
            self._raise_failed()
            self._ship()
            self._settle(0)
            return self.confirmed

    def close(self):
        """Confirma tudo e fecha a trajetória. O `with` faz isto sozinho."""
        try:
            self.flush()
            # Fechar duas vezes é aceito: a resposta da primeira pode ter se perdido na queda.
            end = {k: self._head[k] for k in ("trajectory", "writer_token")}
            self._db._patiently(lambda: self._db._act("close_trajectory", end), self._timeout)
        finally:
            self._stop()

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        if kind is None:
            return self.close()
        # Um erro de quem grava não joga fora o que já foi visto: aqueles passos
        # aconteceram. A trajetória fica aberta, para alguém continuar.
        try:
            if not issubclass(kind, JepaError):
                self.flush()
        finally:
            self._stop()

    def _stop(self):
        with self._lock:
            self._timer = None
            self._hang_up()

    def _settle(self, limit):
        def waited(seconds):
            self.waited += seconds

        self._db._patiently(lambda: self._drain(limit), self._timeout, lambda: self.confirmed, waited)

    def _ship(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._buffer:
            e = self._epoch
            self._pending.append((self.next_step, wire.steps_batch(self._buffer, e.patches, e.dim, e.dtype)))
            self._buffer = []

    def _drain(self, limit):
        """Envia o que falta e lê respostas até sobrarem no máximo `limit` lotes sem confirmação.

        Em erro, a chamada é abandonada, e a próxima reenvia tudo o que não foi
        confirmado: o servidor aceita de novo um passo igual.
        """
        try:
            while self._sent < len(self._pending) or len(self._pending) > limit:
                if self._sent < len(self._pending) and self._sent < IN_FLIGHT:
                    self._write(self._pending[self._sent][1])
                    self._sent += 1
                elif limit == 0 and self._sent == len(self._pending):
                    self._finish()
                else:
                    self._read()
        except WIRE as e:
            self._hang_up()
            e = translate(e)
            if e.code != "JEPA_E_NOT_FOUND":
                raise e from None
            # O servidor reiniciou e pede para abrir a trajetória de novo. Se outro
            # escritor tivesse assumido, a resposta seria JEPA_E_FENCED.
            self._head["writer_token"] = self._db._act("open_trajectory", self._order)["writer_token"]
            raise Unreachable("JEPA_E_UNREACHABLE", "o servidor reiniciou") from None
        except BaseException:
            self._hang_up()
            raise

    def _write(self, rows):
        if self._open is not None and self._open[2] != rows.schema:
            # Uma coluna apareceu ou sumiu, como a primeira ação: outra chamada.
            self._finish()
        if self._open is None:
            what = flight.FlightDescriptor.for_command(wire.order(self._head))
            writer, reader = self._db._flight().do_put(what, rows.schema, self._db._options())
            self._open = (writer, reader, rows.schema)
        self._open[0].write_batch(rows)

    def _read(self):
        answer = self._open[1].read()
        if answer is None:
            # A chamada acabou sem confirmar: o motivo sai ao fechar a escrita.
            self._open[0].close()
            raise Unreachable("JEPA_E_UNREACHABLE", "o servidor encerrou a gravação")
        self.confirmed = max(self.confirmed, json.loads(answer.to_pybytes())["next_step"])
        while self._pending and self._pending[0][0] <= self.confirmed:
            self._pending.popleft()
            self._sent -= 1

    def _finish(self):
        """Encerra a chamada e espera todas as respostas dela.

        Dizer que acabou faz o servidor fechar o último bloco na hora, em vez de
        esperar 200 ms por mais passos.
        """
        self._open[0].done_writing()
        while self._sent:
            self._read()
        self._open[0].close()
        self._open = None

    def _hang_up(self):
        if self._open is not None:
            try:
                self._open[0].close()
            except WIRE:
                pass
        self._open, self._sent = None, 0
