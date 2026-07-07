"""
Fixtures compartilhadas pelos testes.

Construir a Rede Bayesiana e gerar o pool de pacientes é caro (486 combinações
de CPT + inferência para cada paciente), então essas fixtures têm escopo de
sessão: são criadas uma única vez e reaproveitadas por todos os testes.
"""

import itertools
import sys
from pathlib import Path

import pytest

# Garante que `import src...` funcione ao rodar pytest da raiz do repositório
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bayesian_network import TriageBayesianNetwork
from src.patients import generate_patient_pool, make_scenario
from src.strategies import total_risk_for_order


@pytest.fixture(scope="session")
def bn():
    return TriageBayesianNetwork()


@pytest.fixture(scope="session")
def pool(bn):
    # mesma base usada em src/main.py (seed fixa => reprodutível)
    return generate_patient_pool(n=80, bn=bn, seed=42)


@pytest.fixture(scope="session")
def scenario_factory(pool):
    """Devolve uma função (n, seed) -> lista de Patient prontos para o A*."""
    def _make(n, seed):
        return [r.to_astar_patient() for r in make_scenario(pool, n=n, seed=seed)]
    return _make


@pytest.fixture(scope="session")
def brute_force_optimum():
    """Devolve uma função (patients, risk_model) -> (ordem_otima, custo_otimo)
    que enumera todas as n! ordens (só para n pequeno)."""
    def _optimum(patients, risk_model):
        melhor_custo = float("inf")
        melhor_ordem = None
        for perm in itertools.permutations(patients):
            custo = total_risk_for_order(list(perm), risk_model)
            if custo < melhor_custo:
                melhor_custo = custo
                melhor_ordem = perm
        return list(melhor_ordem), melhor_custo
    return _optimum
