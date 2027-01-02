#!/usr/bin/env python3
"""Confere o regras.py. python3 teste_regras.py"""
import regras


def test_jepa_0010_r6_teste_cita_requisito_que_existe():
    # montado aos pedaços, para o regras.py não ler estes nomes como citações deste arquivo
    nome = "f" + "n jepa_0006_r9_r10_jepa_0007_r13_quarentena() {}"
    citados = regras.citados_em(nome)
    assert citados == ["JEPA-0006-R9", "JEPA-0006-R10", "JEPA-0007-R13"]


if __name__ == "__main__":
    test_jepa_0010_r6_teste_cita_requisito_que_existe()
