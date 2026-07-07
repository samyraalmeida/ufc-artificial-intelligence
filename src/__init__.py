"""
Sistema Inteligente de Triagem em Pronto-Socorro.

Pacote com os dois módulos do trabalho e sua integração:
  - Módulo 1 (Rede Bayesiana): `bayesian_network`
  - Módulo 2 (Busca A*):        `strategies`
  - Integração / base simulada: `patients`
  - Modelos de risco:           `risk`
  - Experimentos e relatório:   `experiments`, `reporting`
"""

from .bayesian_network import TriageBayesianNetwork
from .models import Patient, SimulatedPatientRecord
from .risk import RiskModel, LinearRisk, ExponentialRisk
from .patients import generate_patient_pool, make_scenario
from .strategies import astar_schedule, fifo_schedule, greedy_schedule
from .experiments import compare_strategies, ComparisonResult, StrategyResult
from .reporting import print_report, plot_comparison

__all__ = [
    "TriageBayesianNetwork",
    "Patient",
    "SimulatedPatientRecord",
    "RiskModel",
    "LinearRisk",
    "ExponentialRisk",
    "generate_patient_pool",
    "make_scenario",
    "astar_schedule",
    "fifo_schedule",
    "greedy_schedule",
    "compare_strategies",
    "ComparisonResult",
    "StrategyResult",
    "print_report",
    "plot_comparison",
]
