"""Um servidor de mentira, em memória, que fala o protocolo da SPEC-009.

Serve para testar o cliente contra falhas marcadas: fila cheia, queda no meio da
gravação, lote partido. Não é o banco, e o sorteio dele não é o do `jepa-replay`.
"""

import hashlib
import json
import threading

import numpy as np
import pyarrow as pa
from pyarrow import flight

TOKEN = "senha-de-teste-com-mais-de-32-letras"


class Conta(flight.ServerMiddlewareFactory):
    def start_call(self, info, headers):
        if headers.get("authorization") != [f"Bearer {TOKEN}"]:
            raise flight.FlightUnauthenticatedError("JEPA_E_AUTH: senha de acesso errada")


class Acervo:
    """O que sobrevive quando o servidor de mentira reinicia."""

    def __init__(self):
        self.epocas, self.bundles, self.trajetorias = [], [], []
        self.passos, self.medidas, self.lsn = {}, [], 0


class Falso(flight.FlightServerBase):
    def __init__(self, acervo, porta=0, linhas_por_mensagem=1 << 30):
        super().__init__(f"grpc://127.0.0.1:{porta}", middleware={"auth": Conta()})
        self.a = acervo
        self.linhas = linhas_por_mensagem
        self.abertas = set()    # o que se perde quando o servidor reinicia
        self.cheio = 0          # quantas gravações ainda recusar com a fila cheia
        self.cair_depois = None  # derruba a gravação depois de tantas mensagens confirmadas
        self.calar_depois = None  # confirma no disco e não responde, e então cai
        self.derrubar_lotes = None  # cai depois de mandar tantos lotes de treino
        self.trava = threading.Lock()

    # ------------------------------------------------------------- ordens

    def do_action(self, context, action):
        body = json.loads(action.body.to_pybytes())
        assert body.pop("v") == 1
        with self.trava:
            yield flight.Result(json.dumps(getattr(self, "ordem_" + action.type)(body)).encode())

    def _unico(self, lista, item, chave):
        for i, x in enumerate(lista):
            if chave(x) == chave(item):
                return i + 1
        lista.append(item)
        self.a.lsn += 1
        return len(lista)

    def ordem_status(self, body):
        return {"lsn": self.a.lsn, "epochs": [self._epoca(i + 1) for i in range(len(self.a.epocas))],
                "steps_by_health": {}}

    def _epoca(self, n):
        e = self.a.epocas[n - 1]
        alvo = e.get("target_encoder")
        return {"epoch": n, "name": e["name"], "state": "active" if e.get("aprovada") else "registered",
                "roles": ["context", "target"] if alvo else ["shared"], "dim": e["dim"], "grid": e["grid"],
                "dtype": e["dtype"], "license": e["context_encoder"]["license"],
                "weights_sha256": e["context_encoder"]["weights_sha256"]}

    def ordem_register_epoch(self, body):
        return self._epoca(self._unico(
            self.a.epocas, body, lambda e: json.dumps({**e, "name": "", "aprovada": ""}, sort_keys=True)))

    def ordem_approve_epoch(self, body):
        assert body["person"] and body["why"]
        self.a.epocas[body["epoch"] - 1]["aprovada"] = True
        return self._epoca(body["epoch"])

    def ordem_register_bundle(self, body):
        return {"bundle": self._unico(self.a.bundles, body, lambda b: json.dumps(b, sort_keys=True))}

    def ordem_open_trajectory(self, body):
        t = {**body, "token": 0, "aberta": True}
        n = self._unico(self.a.trajetorias, t, lambda t: (t["source"], t["key"]))
        t = self.a.trajetorias[n - 1]
        t["token"] += 1
        self.abertas.add(n)
        trilhas = [{"epoch": e, "role": p, "next_step": max(s) + 1}
                   for (tr, e, p), s in self.a.passos.items() if tr == n and s]
        return {"trajectory": n, "writer_token": t["token"], "tracks": trilhas}

    def ordem_close_trajectory(self, body):
        self.a.trajetorias[body["trajectory"] - 1]["aberta"] = False
        return {}

    # ------------------------------------------------------------- gravar

    def do_put(self, context, descriptor, reader, writer):
        h = json.loads(descriptor.command)
        assert h.pop("v") == 1
        op = h.pop("op")
        if op == "annotate":
            return self._anotar(h, reader, writer)
        if op == "check_epoch":
            z = np.concatenate([c.data.column("patches").values.to_numpy(zero_copy_only=False) for c in reader])
            passou = bool(z.std() > 0)
            self.a.epocas[h["epoch"] - 1]["aprovada"] = passou
            check = {"passed": passou, "reasons": ["passed" if passou else "low_variance"], "note": ""}
            return writer.write(json.dumps({**self._epoca(h["epoch"]), "check": check}).encode())
        if self.cheio:
            self.cheio -= 1
            raise flight.FlightUnavailableError("JEPA_E_BUSY: fila cheia, tente de novo em 20 ms")
        epoca = self.a.epocas[h["epoch"] - 1]
        if h["weights_sha256"] != epoca["context_encoder"]["weights_sha256"]:
            raise flight.FlightServerError("JEPA_E_SPACE_MISMATCH: os pesos em uso não são os da época")
        item = {"f16": pa.float16(), "f32": pa.float32(), "bf16": pa.uint16()}[epoca["dtype"]]
        meta = reader.schema.field("patches").type.value_field.metadata or {}
        assert (meta.get(b"ARROW:extension:name") == b"jepadb.bf16") == (epoca["dtype"] == "bf16")
        trilha = self.a.passos.setdefault((h["trajectory"], h["epoch"], h["role"]), {})
        for n, chunk in enumerate(reader):
            if self.a.trajetorias[h["trajectory"] - 1]["token"] != h["writer_token"]:
                raise flight.FlightServerError("JEPA_E_FENCED: a trajetória tem outro escritor")
            if h["trajectory"] not in self.abertas:
                raise flight.FlightServerError("JEPA_E_NOT_FOUND: a trajetória não está aberta neste servidor")
            b = chunk.data
            assert b.schema.field("patches").type.value_type == item
            for linha in range(b.num_rows):
                passo = {"ts": b.column("ts_capture_us")[linha].as_py()}
                for nome in ("patches", "absent", "summary", "action_in", "proprio"):
                    v = b.column(nome)[linha] if nome in b.schema.names else None
                    passo[nome] = None if v is None or not v.is_valid else v.values.to_numpy(zero_copy_only=False).copy()
                i = b.column("step_index")[linha].as_py()
                if i in trilha:
                    if not _iguais(trilha[i], passo):
                        raise flight.FlightServerError(f"JEPA_E_CONFLICT: o passo {i} já existe, e é outro")
                elif i != len(trilha):
                    raise flight.FlightServerError(f"JEPA_E_INVALID: esperava o passo {len(trilha)}, veio o {i}")
                else:
                    self.a.lsn += 1
                    trilha[i] = {**passo, "lsn": self.a.lsn}
            if self.calar_depois == n + 1:
                self.calar_depois = None
                raise flight.FlightUnavailableError("conexão perdida")
            writer.write(json.dumps({"next_step": len(trilha)}).encode())
            if self.cair_depois == n + 1:
                self.cair_depois = None
                raise flight.FlightUnavailableError("conexão perdida")

    def _anotar(self, h, reader, writer):
        chave = json.dumps({k: h[k] for k in ("bundle", "horizon", "mask_policy")}, sort_keys=True)
        for chunk in reader:
            for r in chunk.data.to_pylist():
                t, i = r.pop("trajectory"), r.pop("step_index")
                if i not in self.a.passos.get((t, h["epoch"], h["role"]), {}):
                    raise flight.FlightServerError(f"JEPA_E_INVALID: a trajetória {t} não tem o passo {i}")
                self.a.medidas.append((self.a.lsn + 1, chave, t, i, r))
        self.a.lsn += 1
        writer.write(json.dumps({"lsn": self.a.lsn}).encode())

    # ------------------------------------------------------------- ler

    def do_get(self, context, ticket):
        b = json.loads(ticket.ticket)
        assert b.pop("v") == 1
        if b.pop("op") == "read":
            return self._ler(b)
        b.setdefault("lsn", self.a.lsn)
        tabela = self._tabela(b)
        return flight.GeneratorStream(self._lote(b, tabela, 0).schema, self._lotes(b, tabela))

    def _tabela(self, b):
        """As janelas e a chance de cada uma, com o que havia no `lsn` pedido."""
        w, c, lsn = b["window"], b["context"], b["lsn"]
        medidas = {}
        if "signals" in b:
            chave = json.dumps(b["signals"], sort_keys=True)
            medidas = {(t, i): r for quando, k, t, i, r in self.a.medidas if k == chave and quando <= lsn}
        janelas, valor = [], []
        for (t, e, papel), passos in sorted(self.a.passos.items()):
            if (e, papel) != (b["epoch"], b["role"]):
                continue
            for i in sorted(passos):
                janela = [passos.get(i + k) for k in range(w)]
                if all(p and p["patches"] is not None and p["lsn"] <= lsn for p in janela):
                    janelas.append((t, i))
                    m = [medidas.get((t, i + k), {}) for k in range(c, w)]
                    valor.append(np.mean([x.get("surprise", 0) * x.get("uncertainty", 1) for x in m]))
        if not janelas:
            raise flight.FlightServerError("JEPA_E_NOT_FOUND: nenhuma janela elegível")
        q = np.full(len(janelas), 1 / len(janelas))
        if b["policy"] == "jepadb" and np.sum(valor) > 0:
            q = 0.5 * q + 0.5 * np.array(valor) / np.sum(valor)
        return janelas, q, hashlib.sha256(json.dumps([janelas, q.tolist()]).encode()).hexdigest()

    def _esquema(self, epoca, papel, extra=()):
        return {b"jepadb.epoch": str(epoca).encode(), b"jepadb.role": papel.encode(),
                b"jepadb.lsn": str(self.a.lsn).encode(), **dict(extra)}

    def _ler(self, r):
        trilha = self.a.passos.get((r["trajectory"], r["epoch"], r["role"]), {})
        ate = min(r.get("to", len(trilha)), len(trilha))
        passos = [trilha[i] for i in range(r["from"], ate)]
        cols = {"step_index": pa.array(range(r["from"], ate), pa.uint32()),
                "ts_capture_us": pa.array([p["ts"] for p in passos], pa.int64())}
        for nome in ("patches", "absent", "summary", "action_in", "proprio"):
            v = [p[nome] for p in passos]
            n = next((len(x) for x in v if x is not None), None)
            if n and (nome != "patches" or r["patches"]):
                tipo = pa.array(next(x for x in v if x is not None)).type
                cols[nome] = pa.array([None if x is None else x for x in v], pa.list_(tipo, n))
        t = pa.RecordBatch.from_pydict(cols).replace_schema_metadata(self._esquema(r["epoch"], r["role"]))
        partes = [t.slice(i, self.linhas) for i in range(0, t.num_rows, self.linhas)]
        return flight.GeneratorStream(t.schema, iter(partes))

    def _lotes(self, b, tabela):
        n, feitos = b["first_batch"], 0
        while "batches" not in b or feitos < b["batches"]:
            if self.derrubar_lotes == feitos:
                self.derrubar_lotes = None
                raise flight.FlightUnavailableError("conexão perdida")
            lote = self._lote(b, tabela, n)
            for i in range(0, lote.num_rows, self.linhas):
                yield lote.slice(i, self.linhas)
            n, feitos = n + b["stride"], feitos + 1

    def _lote(self, b, tabela, numero):
        janelas, q, nome = tabela
        r = np.random.default_rng([int(nome[:12], 16), b["seed"], numero])
        quais = r.choice(len(janelas), b["batch_size"], p=q)
        w, d = b["window"], self.a.epocas[b["epoch"] - 1]
        forma = (d["grid"][0] * d["grid"][1], d["dim"])
        t = [janelas[i][0] for i in quais]
        passos = [[self.a.passos[janelas[i][0], b["epoch"], b["role"]][janelas[i][1] + k] for k in range(w)]
                  for i in quais]
        cols = {
            "batch": pa.array([numero] * len(quais), pa.uint64()),
            "trajectory": pa.array(t, pa.uint64()),
            "first_step": pa.array([janelas[i][1] for i in quais], pa.uint32()),
            "probability": pa.array(q[quais], pa.float64()),
            "weight": pa.array(1 / len(janelas) / q[quais], pa.float64()),
            "ts_capture_us": _lista([[p["ts"] for p in j] for j in passos], np.int64),
            "summary": _lista([[_media(p, forma) for p in j] for j in passos]),
            "err_rel_max": pa.array(np.zeros(len(quais)), pa.float32()),
        }
        if b["patches"]:
            cols["patches"] = _lista([[p["patches"] for p in j] for j in passos])
        acao = next((len(p["action_in"]) for j in passos for p in j if p["action_in"] is not None), 0)
        if acao:
            tem = [[p["action_in"] is not None for p in j] for j in passos]
            cols["has_action"] = _lista(tem, bool)
            cols["action_in"] = _lista(
                [[np.zeros(acao) if p["action_in"] is None else p["action_in"] for p in j] for j in passos], np.float32)
        return pa.RecordBatch.from_pydict(cols).replace_schema_metadata(
            self._esquema(b["epoch"], b["role"], {b"jepadb.table": nome.encode(), b"jepadb.lsn": str(b["lsn"]).encode()}))


def _media(p, forma):
    return p["summary"] if p["summary"] is not None else p["patches"].reshape(forma).mean(0, dtype=np.float32).astype(
        p["patches"].dtype)


def _lista(linhas, tipo=None):
    x = np.asarray(linhas, tipo).reshape(len(linhas), -1)
    return pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1)), x.shape[1])


def _iguais(a, b):
    return all((a[k] is None) == (b[k] is None) and np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in b)
