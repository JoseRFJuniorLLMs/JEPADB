#!/usr/bin/env python3
"""Confere o regras.py. python3 teste_regras.py"""
import regras


def test_jepa_0010_r6_teste_cita_requisito_que_existe():
    # montado aos pedaços, para o regras.py não ler estes nomes como citações deste arquivo
    nome = "f" + "n jepa_0006_r9_r10_jepa_0007_r13_quarentena() {}"
    citados = regras.citados_em(nome)
    assert citados == ["JEPA-0006-R9", "JEPA-0006-R10", "JEPA-0007-R13"]
    onde = {r: "a.rs" for r in citados}
    assert regras.julgar(onde, set(citados)) == ([], [])
    erros, avisos = regras.julgar(onde, set(citados[:1]) | {"JEPA-0007-R1"})
    assert len(erros) == 2 and not avisos and "JEPA-0006-R10" in erros[0]
    # a spec que ainda não tem requisito nenhum só avisa
    assert [len(x) for x in regras.julgar(onde, set(citados[:2]))] == [0, 1]


if __name__ == "__main__":
    test_jepa_0010_r6_teste_cita_requisito_que_existe()
