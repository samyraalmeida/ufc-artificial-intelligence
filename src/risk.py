"""
Modelos de risco (seção 3.3 do enunciado) — padrão *Strategy*.

O enunciado propõe dois modelos para o risco de um paciente que espera:

    linear      : risco(p, t) = P_alta(p) * t
    exponencial : risco(p, t) = P_alta(p) * e^(t/tau)

No notebook original, a escolha do modelo era feita por uma string
`risk_model="linear"` testada com `if` espalhados em três lugares diferentes
(custo de ação, custo total de uma ordem e heurística). Aqui isso vira uma
hierarquia de classes: cada modelo sabe calcular (a) o risco instantâneo de um
paciente e (b) o custo de uma ação de atendimento. As estratégias de
ordenação (`strategies.py`) e a busca A* recebem um objeto `RiskModel` e não
precisam mais saber qual fórmula está em uso — acrescentar um terceiro modelo
é criar uma nova subclasse, sem tocar no resto do código.
"""

import math
from abc import ABC, abstractmethod
from typing import List, Sequence

from .models import Patient


class RiskModel(ABC):
    """Interface comum aos modelos de risco."""

    name: str = "abstrato"

    def baseline(self, patients: Sequence[Patient]) -> float:
        """Parcela FIXA do risco total (independe da ordem de atendimento):
        risco já existente devido ao tempo de espera inicial de cada paciente.

        É calculada de forma linear em ambos os modelos: representa o risco
        acumulado *antes* do início da simulação (t=0), que serve de ponto de
        partida comum para comparar as estratégias de forma justa.
        """
        return sum(p.p_alta * p.tempo_esperando_inicial for p in patients)

    @abstractmethod
    def instantaneous_risk(self, patient: Patient, elapsed: float) -> float:
        """Risco do paciente no instante atual (tempo `elapsed` já decorrido
        desde t=0). Usado pela heurística do A*."""

    @abstractmethod
    def action_cost(self, chosen: Patient, others: Sequence[Patient], t0: float) -> float:
        """Custo de atender `chosen` enquanto os pacientes em `others`
        continuam esperando, começando no instante `t0`."""


class LinearRisk(RiskModel):
    """risco(p, t) = P_alta(p) * t.

    Custo de ação tem forma fechada: durante `duracao(chosen)`, cada paciente
    que continua esperando acumula risco à taxa constante P_alta, logo o custo
    é `duracao(chosen) * soma(P_alta dos que esperam)` — não depende de `t0`.
    """

    name = "linear"

    def instantaneous_risk(self, patient: Patient, elapsed: float) -> float:
        return patient.p_alta * (patient.tempo_esperando_inicial + elapsed)

    def action_cost(self, chosen: Patient, others: Sequence[Patient], t0: float) -> float:
        soma_p_alta_outros = sum(o.p_alta for o in others)
        return chosen.duracao_atendimento * soma_p_alta_outros


class ExponentialRisk(RiskModel):
    """risco(p, t) = P_alta(p) * e^(t/tau).

    Sem forma fechada simples, então o custo de ação é obtido por integração
    numérica (regra do trapézio) de risco(q, t) para t em
    [t0, t0 + duracao(chosen)], somada sobre os pacientes que continuam
    esperando durante esse intervalo.
    """

    name = "exponencial"

    def __init__(self, tau: float, n_steps: int = 20):
        self.tau = tau
        self.n_steps = n_steps

    def instantaneous_risk(self, patient: Patient, elapsed: float) -> float:
        return patient.p_alta * math.exp(
            (patient.tempo_esperando_inicial + elapsed) / self.tau
        )

    def action_cost(self, chosen: Patient, others: Sequence[Patient], t0: float) -> float:
        t1 = t0 + chosen.duracao_atendimento
        others = list(others)
        if not others or t1 == t0:
            return 0.0
        dt = (t1 - t0) / self.n_steps
        total = 0.0
        for q in others:
            acc = 0.0
            for i in range(self.n_steps):
                ta = t0 + i * dt
                tb = ta + dt
                fa = q.p_alta * math.exp((q.tempo_esperando_inicial + ta) / self.tau)
                fb = q.p_alta * math.exp((q.tempo_esperando_inicial + tb) / self.tau)
                acc += (fa + fb) / 2 * dt
            total += acc
        return total
