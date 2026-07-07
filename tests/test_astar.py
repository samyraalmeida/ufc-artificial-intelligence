"""
Testes do Módulo 2 — Busca A* e estratégias de ordenação.

O teste central compara o resultado do A* com o ÓTIMO REAL, obtido por força
bruta (enumeração de todas as n! ordens possíveis) para cenários pequenos.

Nota importante sobre otimalidade
----------------------------------
A heurística usada é exatamente a definida no enunciado:

    h(n) = soma dos riscos atuais de todos os pacientes ainda na fila.

Essa heurística NÃO é admissível no modelo de risco linear (ela inclui o risco
já acumulado, que não faz parte do custo restante), então o A* não tem garantia
de otimalidade nesse modelo — e a comparação com força bruta abaixo confirma
isso empiricamente. No modelo exponencial, nos cenários testados, o A* coincide
com o ótimo. Ver a seção "Limitações conhecidas" do README.
"""

import pytest

from src.risk import LinearRisk, ExponentialRisk
from src.strategies import (
    astar_schedule,
    fifo_schedule,
    greedy_schedule,
    total_risk_for_order,
)


# Cenários pequenos (n! calculável por força bruta) sorteados do pool.
CENARIOS = [(3, 11), (4, 9), (5, 5), (6, 3), (7, 1)]


# ---------------------------------------------------------------------------
# Invariantes estruturais (valem sempre)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n,seed", CENARIOS)
def test_astar_retorna_permutacao_completa(scenario_factory, n, seed):
    """A ordem devolvida deve conter cada paciente exatamente uma vez."""
    patients = scenario_factory(n, seed)
    ordem, _, _ = astar_schedule(patients, LinearRisk())
    assert sorted(p.id for p in ordem) == sorted(p.id for p in patients)


@pytest.mark.parametrize("n,seed", CENARIOS)
def test_custo_reportado_bate_com_a_ordem(scenario_factory, n, seed):
    """O custo devolvido pelo A* deve ser exatamente o custo da ordem devolvida."""
    patients = scenario_factory(n, seed)
    rm = LinearRisk()
    ordem, custo, _ = astar_schedule(patients, rm)
    assert custo == pytest.approx(total_risk_for_order(ordem, rm))


@pytest.mark.parametrize("n,seed", [(7, 1), (25, 2)])
def test_astar_vence_baselines_nos_cenarios_do_relatorio(scenario_factory, n, seed):
    """Nos cenários apresentados no relatório (pequeno n=7 e médio n=25), o A*
    de fato tem risco menor que FIFO e Gulosa — é o resultado exibido na seção 5."""
    patients = scenario_factory(n, seed)
    rm = LinearRisk()
    _, custo_astar, _ = astar_schedule(patients, rm)
    _, custo_fifo = fifo_schedule(patients, rm)
    _, custo_gulosa = greedy_schedule(patients, rm)
    assert custo_astar <= custo_fifo + 1e-6
    assert custo_astar <= custo_gulosa + 1e-6


def test_astar_pode_perder_para_gulosa_com_heuristica_nao_admissivel(scenario_factory):
    """Contraexemplo documentado (n=3, seed=11): como a heurística do enunciado
    não é admissível, o A* pode até ficar ACIMA da estratégia Gulosa. Este teste
    fixa esse comportamento; se a heurística for corrigida, ele falha e avisa."""
    patients = scenario_factory(3, 11)
    rm = LinearRisk()
    _, custo_astar, _ = astar_schedule(patients, rm)
    _, custo_gulosa = greedy_schedule(patients, rm)
    assert custo_astar > custo_gulosa + 1e-6


def test_lista_vazia():
    ordem, custo, expansoes = astar_schedule([], LinearRisk())
    assert ordem == [] and custo == 0.0 and expansoes == 0


# ---------------------------------------------------------------------------
# Otimalidade vs. força bruta
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n,seed", CENARIOS)
def test_astar_otimo_exponencial(scenario_factory, brute_force_optimum, n, seed):
    """No modelo exponencial, o A* coincide com o ótimo (força bruta)."""
    patients = scenario_factory(n, seed)
    rm = ExponentialRisk(tau=30.0)
    _, custo_astar, _ = astar_schedule(patients, rm)
    _, custo_otimo = brute_force_optimum(patients, rm)
    assert custo_astar == pytest.approx(custo_otimo, abs=1e-6)


@pytest.mark.parametrize("n,seed", CENARIOS)
@pytest.mark.xfail(
    reason="Heurística do enunciado (soma dos riscos atuais) não é admissível "
           "no modelo linear => A* não garante o ótimo. Ver README. "
           "Comparação com força bruta mantida para documentar o comportamento.",
    strict=False,
)
def test_astar_otimo_linear(scenario_factory, brute_force_optimum, n, seed):
    """No modelo linear, comparamos com força bruta. Alguns cenários NÃO batem
    (xfail esperado) por causa da heurística não-admissível especificada."""
    patients = scenario_factory(n, seed)
    rm = LinearRisk()
    _, custo_astar, _ = astar_schedule(patients, rm)
    _, custo_otimo = brute_force_optimum(patients, rm)
    assert custo_astar == pytest.approx(custo_otimo, abs=1e-6)


def test_gap_de_otimalidade_linear_documentado(scenario_factory, brute_force_optimum):
    """Regressão que FIXA o gap conhecido no cenário pequeno (n=7, seed=1):
    o A* devolve 94.57, mas o ótimo real (força bruta) é 94.52. Se um dia a
    heurística for corrigida para admissível, este teste falha e lembra de
    atualizar a documentação."""
    patients = scenario_factory(7, 1)
    rm = LinearRisk()
    _, custo_astar, _ = astar_schedule(patients, rm)
    _, custo_otimo = brute_force_optimum(patients, rm)
    assert custo_astar > custo_otimo + 1e-6          # existe um gap
    assert custo_astar == pytest.approx(94.57, abs=0.1)
    assert custo_otimo == pytest.approx(94.52, abs=0.1)
