"""
Módulo 2 — Estratégias de ordenação de atendimento (FIFO, Gulosa e A*).

Formulação da busca A* (idêntica à seção 3.2 do enunciado):
  Estado inicial : todos os pacientes na fila, ninguém atendido.
  Ação           : escolher o próximo paciente a ser atendido (remove-o da fila).
  Custo de ação  : risco acumulado de todos os pacientes que continuam esperando.
  Objetivo       : fila vazia.
  Heurística h(n): soma dos riscos atuais de todos os pacientes ainda na fila.

Modelagem do estado
--------------------
Um estado é representado apenas pelo conjunto (bitmask) de pacientes AINDA NA
FILA. Isso é suficiente porque o tempo total já decorrido para se chegar a um
estado é sempre a soma das durações de atendimento dos pacientes já atendidos
— e essa soma não depende da ORDEM em que eles foram atendidos, só de QUAIS já
foram atendidos. Isso permite tratar o problema como um grafo de estados (um
por subconjunto restante) e resolvê-lo com A* de forma exata, em vez de
enumerar as n! ordens possíveis.

Custo, baseline e heurística são delegados a um objeto `RiskModel`
(ver `risk.py`), de modo que estas funções funcionam sem alteração tanto para
o modelo linear quanto para o exponencial.
"""

import heapq
import math
from dataclasses import dataclass, field
from typing import List, Tuple

from .models import Patient
from .risk import RiskModel
from .config import MAX_EXPANSOES


def elapsed_time_for_state(mask_served: int, patients: List[Patient]) -> float:
    """Tempo total decorrido = soma das durações de quem já foi atendido."""
    total = 0.0
    for p in patients:
        if not (mask_served & (1 << p.id)):
            continue
        total += p.duracao_atendimento
    return total


@dataclass(order=True)
class _PQItem:
    f: float
    counter: int
    mask_remaining: int = field(compare=False)
    g: float = field(compare=False)
    order: Tuple[int, ...] = field(compare=False)


def astar_schedule(patients: List[Patient], risk_model: RiskModel,
                   max_expansions: int = MAX_EXPANSOES):
    """
    Executa A* sobre o espaço de subconjuntos (bitmask) de pacientes restantes.

    Retorna:
        ordem (lista de Patient na ordem ótima de atendimento),
        custo_total (baseline + custo da sequência, em "unidades de risco"),
        nos_expandidos (para fins de análise de desempenho)
    """
    n = len(patients)
    if n == 0:
        return [], 0.0, 0
    if n > 22 and max_expansions >= 2 ** n:
        # segurança: 2^n cresce rápido demais para busca exata em Python puro
        max_expansions = 1_500_000

    patients_by_id = {p.id: p for p in patients}
    full_mask = (1 << n) - 1
    baseline = risk_model.baseline(patients)

    def heuristic(mask_remaining: int) -> float:
        if mask_remaining == 0:
            return 0.0
        elapsed = elapsed_time_for_state(full_mask & ~mask_remaining, patients)
        h = 0.0
        for p in patients:
            if mask_remaining & (1 << p.id):
                h += risk_model.instantaneous_risk(p, elapsed)
        return h

    best_g = {full_mask: 0.0}
    counter = 0
    start_item = _PQItem(f=heuristic(full_mask), counter=counter,
                         mask_remaining=full_mask, g=0.0, order=())
    frontier = [start_item]
    expansions = 0

    while frontier:
        item = heapq.heappop(frontier)
        mask = item.mask_remaining

        if item.g > best_g.get(mask, math.inf) + 1e-9:
            continue  # entrada obsoleta (já encontramos caminho melhor para este estado)

        if mask == 0:
            ordem = [patients_by_id[pid] for pid in item.order]
            return ordem, baseline + item.g, expansions

        expansions += 1
        if expansions > max_expansions:
            raise RuntimeError(
                f"A* excedeu o limite de {max_expansions} expansões "
                f"(n={n} pacientes gera até 2^{n} estados). Reduza o tamanho do cenário."
            )

        remaining = [p for p in patients if mask & (1 << p.id)]
        t0 = elapsed_time_for_state(full_mask & ~mask, patients)

        for chosen in remaining:
            others = [q for q in remaining if q.id != chosen.id]
            cost = risk_model.action_cost(chosen, others, t0)

            new_mask = mask & ~(1 << chosen.id)
            new_g = item.g + cost

            if new_g < best_g.get(new_mask, math.inf) - 1e-9:
                best_g[new_mask] = new_g
                counter += 1
                new_order = item.order + (chosen.id,)
                h = heuristic(new_mask)
                heapq.heappush(frontier, _PQItem(f=new_g + h, counter=counter,
                                                 mask_remaining=new_mask, g=new_g, order=new_order))

    raise RuntimeError("A* não encontrou solução (isso não deveria acontecer).")


def total_risk_for_order(patients_ordered: List[Patient], risk_model: RiskModel) -> float:
    """
    Calcula o risco acumulado total de uma ordem de atendimento já definida,
    usando o mesmo `risk_model` do A*, para que a comparação entre estratégias
    seja sempre justa (mesma métrica).
    """
    total = risk_model.baseline(patients_ordered)
    t0 = 0.0
    for i, chosen in enumerate(patients_ordered):
        others = patients_ordered[i + 1:]
        total += risk_model.action_cost(chosen, others, t0)
        t0 += chosen.duracao_atendimento
    return total


def fifo_schedule(patients: List[Patient], risk_model: RiskModel):
    """Atende na ordem de chegada (maior tempo de espera inicial primeiro), ignora gravidade."""
    ordem = sorted(patients, key=lambda p: -p.tempo_esperando_inicial)
    return ordem, total_risk_for_order(ordem, risk_model)


def greedy_schedule(patients: List[Patient], risk_model: RiskModel):
    """Atende sempre quem tem maior P(gravidade_alta), ignora tempo de espera."""
    ordem = sorted(patients, key=lambda p: -p.p_alta)
    return ordem, total_risk_for_order(ordem, risk_model)
