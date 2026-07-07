"""
Testes do Módulo 1 — Rede Bayesiana (estimativa de gravidade).
"""

import numpy as np
import pytest

from src.bayesian_network import (
    GRAVIDADE_STATES,
    PARENT_ORDER,
    build_gravidade_cpt_values,
    build_network,
)


def test_estrutura_do_modelo_e_valida():
    """A rede montada deve passar na checagem de consistência do pgmpy."""
    model = build_network()
    assert model.check_model()
    # 6 pais + o nó Gravidade
    assert set(model.nodes()) == set(PARENT_ORDER) | {"Gravidade"}


def test_cpt_gravidade_tem_shape_e_colunas_normalizadas():
    """A CPT deve ter 3 linhas (baixa/media/alta) x 486 combinações de pais,
    e cada coluna (uma distribuição de probabilidade) deve somar 1."""
    values = build_gravidade_cpt_values()
    assert values.shape == (3, 486)  # 3*3*3*3*3*2 = 486
    somas = values.sum(axis=0)
    assert np.allclose(somas, 1.0)
    assert np.all(values >= 0.0)


def test_exemplo_do_enunciado_secao_2_4(bn):
    """Reproduz o exemplo ilustrativo do PDF (~0.05 / 0.19 / 0.76)."""
    evidencia = {
        "Febre": "febre_alta",
        "SaturacaoO2": "reduzida",
        "PressaoArterial": "baixa",
        "NivelDor": "intensa",
        "IdadeDoencaCronica": "alto_risco",
    }
    r = bn.infer_gravity(evidencia)
    assert r["baixa"] == pytest.approx(0.0549, abs=1e-3)
    assert r["media"] == pytest.approx(0.1870, abs=1e-3)
    assert r["alta"] == pytest.approx(0.7581, abs=1e-3)


def test_distribuicao_sempre_soma_um(bn):
    evidencia = {"Febre": "normal", "SaturacaoO2": "normal"}
    r = bn.infer_gravity(evidencia)
    assert set(r.keys()) == set(GRAVIDADE_STATES)
    assert sum(r.values()) == pytest.approx(1.0)


def test_suporta_evidencia_parcial(bn):
    """Seção 2.1: variáveis não informadas são marginalizadas automaticamente."""
    completa = {p: VALORES_NORMAIS[p] for p in PARENT_ORDER}
    parcial = {"Febre": "febre_alta"}  # só um sintoma informado
    r_completa = bn.infer_gravity(completa)
    r_parcial = bn.infer_gravity(parcial)
    assert sum(r_completa.values()) == pytest.approx(1.0)
    assert sum(r_parcial.values()) == pytest.approx(1.0)


def test_paciente_grave_tem_p_alta_maior_que_paciente_normal(bn):
    """Sanidade: quanto mais crítico o quadro, maior P(Gravidade=alta)."""
    normal = {p: VALORES_NORMAIS[p] for p in PARENT_ORDER}
    grave = {
        "Febre": "febre_alta",
        "SaturacaoO2": "critica",
        "PressaoArterial": "baixa",
        "FrequenciaCardiaca": "bradicardia",
        "NivelDor": "intensa",
        "IdadeDoencaCronica": "alto_risco",
    }
    assert bn.infer_gravity(grave)["alta"] > bn.infer_gravity(normal)["alta"]


def test_inferencia_e_deterministica(bn):
    evidencia = {"Febre": "febre_baixa", "NivelDor": "moderada"}
    assert bn.infer_gravity(evidencia) == bn.infer_gravity(evidencia)


def test_chaves_de_evidencia_desconhecidas_sao_ignoradas(bn):
    """Uma chave que não é um pai da rede não deve quebrar a inferência."""
    r = bn.infer_gravity({"Febre": "normal", "VariavelInexistente": "xyz"})
    assert sum(r.values()) == pytest.approx(1.0)


# Estado "normal" de cada variável, para montar um paciente saudável de referência.
VALORES_NORMAIS = {
    "Febre": "normal",
    "SaturacaoO2": "normal",
    "PressaoArterial": "normal",
    "FrequenciaCardiaca": "normal",
    "NivelDor": "leve",
    "IdadeDoencaCronica": "baixo_risco",
}
