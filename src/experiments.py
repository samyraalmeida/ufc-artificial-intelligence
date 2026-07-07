"""
Experimentos da seção 5 do enunciado: compara FIFO, Gulosa e A*, medindo o
risco acumulado total ao final do atendimento de todos os pacientes.

Este módulo é PURO: apenas calcula e devolve os resultados em estruturas de
dados. Toda a apresentação (impressão em tela, gráficos) fica em
`reporting.py`, de modo que os experimentos podem ser reaproveitados em
testes automatizados sem poluir a saída.
"""

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from .models import Patient, SimulatedPatientRecord
from .risk import RiskModel
from .strategies import astar_schedule, fifo_schedule, greedy_schedule


@dataclass
class StrategyResult:
    nome: str
    ordem: List[Patient]
    custo: float
    tempo_exec: float
    expansoes: Optional[int] = None  # preenchido apenas pelo A*


@dataclass
class ComparisonResult:
    label: str
    risk_model_name: str
    n_pacientes: int
    resultados: Dict[str, StrategyResult]

    @property
    def melhor(self) -> StrategyResult:
        return min(self.resultados.values(), key=lambda r: r.custo)

    @property
    def astar_e_otimo_entre_baselines(self) -> bool:
        """A* tem risco <= FIFO e <= Gulosa (checagem de sanidade)."""
        astar = self.resultados["A*"].custo
        return all(
            astar <= self.resultados[nome].custo + 1e-6
            for nome in ("FIFO", "Gulosa")
        )


def compare_strategies(records: List[SimulatedPatientRecord], label: str,
                       risk_model: RiskModel) -> ComparisonResult:
    """Roda as três estratégias sobre o mesmo cenário e devolve os resultados."""
    patients = [r.to_astar_patient() for r in records]
    resultados: Dict[str, StrategyResult] = {}

    t0 = time.perf_counter()
    ordem_fifo, custo_fifo = fifo_schedule(patients, risk_model)
    resultados["FIFO"] = StrategyResult("FIFO", ordem_fifo, custo_fifo,
                                        time.perf_counter() - t0)

    t0 = time.perf_counter()
    ordem_gulosa, custo_gulosa = greedy_schedule(patients, risk_model)
    resultados["Gulosa"] = StrategyResult("Gulosa", ordem_gulosa, custo_gulosa,
                                          time.perf_counter() - t0)

    t0 = time.perf_counter()
    ordem_astar, custo_astar, expansoes = astar_schedule(patients, risk_model)
    resultados["A*"] = StrategyResult("A*", ordem_astar, custo_astar,
                                      time.perf_counter() - t0, expansoes=expansoes)

    return ComparisonResult(
        label=label,
        risk_model_name=risk_model.name,
        n_pacientes=len(patients),
        resultados=resultados,
    )
