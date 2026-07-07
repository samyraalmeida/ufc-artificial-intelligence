"""
Módulo 1 — Rede Bayesiana para estimativa de gravidade do paciente.

Estrutura (conforme especificado no enunciado):

    Febre ────────────────────────────────┐
    Saturação de O2 ──────────────────────┤
    Pressão Arterial ─────────────────────┼──► Gravidade
    Frequência Cardíaca ──────────────────┤
    Nível de Dor ─────────────────────────┤
    Idade + Doença Crônica ───────────────┘

A variável central "Gravidade" tem 3 estados: baixa, media, alta.
O "Risco de Deterioração" (seta que sai de Gravidade no diagrama do PDF) não é
modelado como um nó discreto adicional da rede bayesiana: ele é calculado no
Módulo 2 (A*) a partir de P(Gravidade=alta) e do tempo de espera, exatamente
como descrito na seção 3.3 do enunciado. Isso é o que conecta os dois módulos.

Como as 6 variáveis-pai têm juntas 3*3*3*3*3*2 = 486 combinações possíveis,
preencher a CPT de Gravidade "na mão" (linha a linha) seria inviável e pouco
transparente. Em vez disso, cada estado de cada variável recebe um peso
clínico (quanto maior o peso, mais o estado empurra o paciente para
"gravidade alta"), inspirado em critérios do Protocolo de Manchester
(dessaturação, hipotensão, taquicardia/bradicardia extremas, dor intensa,
idade avançada + comorbidade). Os pesos são combinados com uma função
logística (softmax) para gerar P(Gravidade | pais) para cada uma das 486
combinações, e essa tabela completa é o que é entregue ao pgmpy como
TabularCPD. Isso substitui a digitação manual mas o resultado é uma CPT tão
válida e auditável quanto uma feita à mão — e fica documentado aqui, como o
enunciado permite ("se o grupo não encontrar fontes, pode estimar valores
plausíveis e declarar isso").
"""

import itertools

import numpy as np
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

from .config import GRAVIDADE_THRESHOLDS, SOFTMAX_ESCALA


# ---------------------------------------------------------------------------
# 1. Definição das variáveis e seus estados
# ---------------------------------------------------------------------------

# Cada variável-pai: (nome, [estados...], [peso_clinico_por_estado...])
# Peso clínico: 0 = normal/sem risco, valores maiores = mais grave.
VARIABLES = {
    "Febre": {
        "states": ["normal", "febre_baixa", "febre_alta"],
        "weights": [0.0, 1.0, 2.2],
    },
    "SaturacaoO2": {
        # Faixas do próprio enunciado (seção 2.3)
        "states": ["normal", "reduzida", "critica"],  # >=95%, 90-94%, <90%
        "weights": [0.0, 1.8, 3.6],
    },
    "PressaoArterial": {
        "states": ["normal", "baixa", "alta"],
        "weights": [0.0, 2.0, 1.3],
    },
    "FrequenciaCardiaca": {
        "states": ["normal", "taquicardia", "bradicardia"],
        "weights": [0.0, 1.4, 1.9],
    },
    "NivelDor": {
        "states": ["leve", "moderada", "intensa"],  # 0-3, 4-6, 7-10
        "weights": [0.0, 0.8, 1.6],
    },
    "IdadeDoencaCronica": {
        "states": ["baixo_risco", "alto_risco"],  # idoso e/ou doença crônica
        "weights": [0.0, 1.5],
    },
}

PARENT_ORDER = ["Febre", "SaturacaoO2", "PressaoArterial",
                "FrequenciaCardiaca", "NivelDor", "IdadeDoencaCronica"]

GRAVIDADE_STATES = ["baixa", "media", "alta"]


# ---------------------------------------------------------------------------
# 2. Geração automática e documentada da CPT de "Gravidade"
# ---------------------------------------------------------------------------

def _score_to_distribution(total_weight):
    """
    Converte a soma dos pesos clínicos de uma combinação de evidências em uma
    distribuição de probabilidade sobre [baixa, media, alta], via softmax
    sobre "limiares" de gravidade. Isso garante que:
      - soma de pesos baixa  -> P(baixa) alta
      - soma de pesos alta   -> P(alta) alta
      - transições são suaves (sem cortes abruptos), como esperado de uma
        rede bayesiana probabilística.

    Os limiares (config.GRAVIDADE_THRESHOLDS) foram calibrados para que o
    exemplo do enunciado (febre alta + sat reduzida + PA baixa + dor intensa +
    idade/doença alto risco) resulte em P(baixa)=0.05 / P(media)=0.19 /
    P(alta)=0.76, muito próximo do exemplo ilustrativo do PDF.
    """
    thresholds = np.array(GRAVIDADE_THRESHOLDS)  # limiares de baixa, media, alta
    logits = -np.abs(total_weight - thresholds) * SOFTMAX_ESCALA
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def build_gravidade_cpt_values():
    """
    Gera a matriz de valores da CPT de Gravidade (3 x 486), varrendo todas as
    combinações de estados dos 6 pais, na ordem exigida pelo pgmpy
    (itertools.product respeitando evidence_card).
    """
    state_lists = [VARIABLES[p]["states"] for p in PARENT_ORDER]
    weight_lists = [VARIABLES[p]["weights"] for p in PARENT_ORDER]

    columns = []
    for combo_idx in itertools.product(*[range(len(s)) for s in state_lists]):
        total_weight = sum(weight_lists[i][combo_idx[i]] for i in range(len(combo_idx)))
        dist = _score_to_distribution(total_weight)
        columns.append(dist)

    # pgmpy espera shape (n_estados_da_variavel, n_combinacoes_dos_pais)
    values = np.array(columns).T
    return values


# ---------------------------------------------------------------------------
# 3. Construção do modelo (estrutura + CPTs) e utilitário de inferência
# ---------------------------------------------------------------------------

def build_network():
    """Monta a DiscreteBayesianNetwork completa: estrutura + todas as CPTs."""
    edges = [(parent, "Gravidade") for parent in PARENT_ORDER]
    model = DiscreteBayesianNetwork(edges)

    # CPTs "raiz" para cada variável-pai: assumimos priors uniformes (não há
    # dado epidemiológico de prevalência no enunciado; poderia ser recalibrado
    # com dados reais de admissão hospitalar).
    parent_cpds = []
    for parent in PARENT_ORDER:
        n_states = len(VARIABLES[parent]["states"])
        cpd = TabularCPD(
            variable=parent,
            variable_card=n_states,
            values=[[1.0 / n_states] for _ in range(n_states)],
            state_names={parent: VARIABLES[parent]["states"]},
        )
        parent_cpds.append(cpd)

    gravidade_values = build_gravidade_cpt_values()
    gravidade_cpd = TabularCPD(
        variable="Gravidade",
        variable_card=3,
        values=gravidade_values,
        evidence=PARENT_ORDER,
        evidence_card=[len(VARIABLES[p]["states"]) for p in PARENT_ORDER],
        state_names={
            "Gravidade": GRAVIDADE_STATES,
            **{p: VARIABLES[p]["states"] for p in PARENT_ORDER},
        },
    )

    model.add_cpds(*parent_cpds, gravidade_cpd)
    assert model.check_model(), "Modelo bayesiano inválido (CPTs inconsistentes)."
    return model


class TriageBayesianNetwork:
    """Wrapper simples para inferência de gravidade dado um conjunto de evidências."""

    def __init__(self):
        self.model = build_network()
        self.infer = VariableElimination(self.model)

    def infer_gravity(self, evidence: dict) -> dict:
        """
        evidence: dict com um subconjunto (ou todas) as chaves de PARENT_ORDER.
        Retorna: {"baixa": p, "media": p, "alta": p}
        Suporta evidência parcial/faltante (característica citada na seção 2.1
        do enunciado): variáveis não informadas são simplesmente omitidas do
        dict de evidência e a rede faz marginalização automática sobre elas.
        """
        valid_evidence = {k: v for k, v in evidence.items() if k in PARENT_ORDER}
        result = self.infer.query(
            variables=["Gravidade"], evidence=valid_evidence, show_progress=False
        )
        probs = result.values
        return {state: float(probs[i]) for i, state in enumerate(GRAVIDADE_STATES)}
