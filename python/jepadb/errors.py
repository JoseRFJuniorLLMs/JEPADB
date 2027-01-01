"""Os erros do JEPADB. O programa compara `code`, nunca o texto."""

import re

import pyarrow as pa
from pyarrow import flight

WIRE = (pa.ArrowException, OSError)
"""O que o `pyarrow` levanta numa chamada. Nem todo erro do servidor vem como
`FlightError`: "não achei" vira `KeyError`, e "pedido errado" vira `ValueError`."""


class JepaError(Exception):
    """Erro com o código estável `JEPA_E_*` que o servidor mandou."""

    def __init__(self, code, detail=None):
        if detail is None:
            # O `DataLoader` refaz o erro de um processo só com o texto dele.
            detail, code = code, (re.findall(r"JEPA_E_[A-Z_]+", code) or ["JEPA_E_IO"])[-1]
            super().__init__(detail)
        else:
            super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail

    def __reduce__(self):
        return type(self), (self.code, self.detail)


class Busy(JepaError):
    """Fila cheia. Nada foi aceito; o cliente espera `retry_after` segundos e reenvia."""

    @property
    def retry_after(self):
        ms = re.search(r"(\d+) ms", self.detail)
        return int(ms[1]) / 1000 if ms else 0.05


class Unreachable(JepaError):
    """Ninguém respondeu: servidor fora do ar ou conexão perdida."""


class TableChanged(JepaError):
    """A tabela de replay não existe mais, e a refeita não é igual.

    Seguir com ela mudaria a sequência de lotes sem quem treina saber.
    """


def translate(e):
    """Um erro do Flight no erro do JEPADB."""
    text = str(e)
    found = re.search(r"(JEPA_E_[A-Z_]+): (.*?)(?:\. (?:gRPC client debug context|Client context|Detail):|$)", text, re.S)
    if found:
        kind = Busy if found[1] == "JEPA_E_BUSY" else JepaError
        return kind(found[1], found[2].strip())
    gone = (flight.FlightUnavailableError, flight.FlightTimedOutError, flight.FlightCancelledError)
    if isinstance(e, gone) or "Socket closed" in text or "Connection reset" in text:
        return Unreachable("JEPA_E_UNREACHABLE", text)
    return JepaError("JEPA_E_IO", text)
