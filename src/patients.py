"""
Integração — geração de uma base simulada de pacientes.

Para cada paciente sorteamos sintomas/sinais vitais, alimentamos a Rede
Bayesiana (Módulo 1) com essas evidências, e o P(Gravidade=alta) resultante é
anexado ao paciente como o dado que o A* (Módulo 2) vai consumir para calcular
custo/risco — exatamente o fluxo descrito na seção 4 do enunciado.

Como não há uma base de dados real disponível, seguimos a dica da seção 9:
"simulem uma base de 50-100 pacientes com distribuições plausíveis" — os
sintomas são sorteados com probabilidades que favorecem estados normais
(refletindo que a maioria dos pacientes de um PS não está em estado crítico),
com uma cauda de casos graves.
"""

import random
from typing import List

from .bayesian_network import PARENT_ORDER, VARIABLES, TriageBayesianNetwork
from .models import SimulatedPatientRecord


NOMES = [
    "Ana", "Bruno", "Carla", "Diego", "Elaine", "Fábio", "Gabriela", "Heitor",
    "Isabela", "João", "Karina", "Lucas", "Maria", "Nelson", "Otávio", "Paula",
    "Quintino", "Rafaela", "Sérgio", "Tatiane", "Ubiratan", "Vanessa", "Wesley",
    "Ximena", "Yasmin", "Zeca", "Aline", "Bento", "Camila", "Danilo", "Edna",
    "Felipe", "Giovana", "Hugo", "Iara", "Jorge", "Kelly", "Leandro", "Marcia",
    "Nicolas", "Olívia", "Pedro", "Quezia", "Ricardo", "Sabrina", "Tiago",
    "Uiara", "Vitor", "Wanessa", "Yago", "Alícia", "Breno", "Cíntia", "Douglas",
    "Eduarda", "Fernando", "Glória", "Henrique", "Ingrid", "Jonas", "Kauê",
    "Larissa", "Mateus", "Natália", "Osvaldo", "Priscila", "Quênia", "Renato",
    "Simone", "Thiago", "Ursula", "Valentina", "William", "Xavier", "Yuri",
    "Zilda", "Amanda", "Bernardo", "Clarice", "Diogo", "Estela", "Flávio",
    "Gustavo", "Helena", "Ivan", "Júlia", "Kevin", "Letícia", "Murilo", "Noemi",
    "Otília", "Patrícia", "Queiroz", "Rogério", "Sônia", "Túlio", "Valéria",
    "Wagner", "Yolanda", "Zenaide",
]


# Distribuições plausíveis: peso maior = estado mais provável de ocorrer na
# população simulada. A maioria dos pacientes tem sinais vitais normais;
# uma minoria apresenta quadros graves (cauda longa), como esperado num PS real.
STATE_SAMPLING_WEIGHTS = {
    "Febre": [0.60, 0.28, 0.12],
    "SaturacaoO2": [0.70, 0.20, 0.10],
    "PressaoArterial": [0.55, 0.25, 0.20],
    "FrequenciaCardiaca": [0.65, 0.22, 0.13],
    "NivelDor": [0.45, 0.35, 0.20],
    "IdadeDoencaCronica": [0.70, 0.30],
}


def _sample_symptoms(rng: random.Random) -> dict:
    evidence = {}
    for var in PARENT_ORDER:
        states = VARIABLES[var]["states"]
        weights = STATE_SAMPLING_WEIGHTS[var]
        evidence[var] = rng.choices(states, weights=weights, k=1)[0]
    return evidence


def generate_patient_pool(n: int, bn: TriageBayesianNetwork, seed: int = 42) -> List[SimulatedPatientRecord]:
    """
    Gera uma base de `n` pacientes simulados (recomendado 50-100, seção 9),
    já com a inferência de gravidade feita pela Rede Bayesiana (Módulo 1).
    """
    rng = random.Random(seed)
    pool = []
    nomes_disponiveis = NOMES.copy()
    rng.shuffle(nomes_disponiveis)

    for i in range(n):
        symptoms = _sample_symptoms(rng)
        probs = bn.infer_gravity(symptoms)

        # tempo de espera inicial (minutos) e duração de atendimento (minutos):
        # simulados com distribuições plausíveis para um cenário de PS.
        tempo_esperando_inicial = rng.uniform(0, 90)
        duracao_atendimento = rng.uniform(5, 25)

        nome = nomes_disponiveis[i % len(nomes_disponiveis)]
        if i >= len(nomes_disponiveis):
            nome = f"{nome} {i}"

        pool.append(SimulatedPatientRecord(
            id=i,
            name=nome,
            symptoms=symptoms,
            p_alta=probs["alta"],
            p_media=probs["media"],
            p_baixa=probs["baixa"],
            tempo_esperando_inicial=tempo_esperando_inicial,
            duracao_atendimento=duracao_atendimento,
        ))
    return pool


def make_scenario(pool: List[SimulatedPatientRecord], n: int, seed: int = 7) -> List[SimulatedPatientRecord]:
    """Sorteia um subconjunto de `n` pacientes do pool, com IDs renumerados de 0..n-1
    (necessário para o A* usar bitmasks compactos)."""
    rng = random.Random(seed)
    escolhidos = rng.sample(pool, n)
    renumerados = []
    for new_id, rec in enumerate(escolhidos):
        renumerados.append(SimulatedPatientRecord(
            id=new_id,
            name=rec.name,
            symptoms=rec.symptoms,
            p_alta=rec.p_alta,
            p_media=rec.p_media,
            p_baixa=rec.p_baixa,
            tempo_esperando_inicial=rec.tempo_esperando_inicial,
            duracao_atendimento=rec.duracao_atendimento,
        ))
    return renumerados
