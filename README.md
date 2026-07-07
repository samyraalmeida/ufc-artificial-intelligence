# Sistema Inteligente de Triagem em Pronto-Socorro

Trabalho final de Inteligência Artificial — UFC.

**Equipe:** Maria Vitória Alves da Silva · Samyra Vitoria Lima de Almeida

O sistema decide **quem atender primeiro** num pronto-socorro combinando dois módulos de IA:

1. **Rede Bayesiana (Módulo 1)** — estima a probabilidade de gravidade de cada paciente a partir de sinais vitais e sintomas (com suporte a dados faltantes).
2. **Busca A\* (Módulo 2)** — usa `P(Gravidade = alta)` e o tempo de espera para calcular o *risco de deterioração* e encontrar a **ordem de atendimento** que minimiza o risco acumulado total.

A saída é comparada com duas estratégias de referência — **FIFO** (ordem de chegada) e **Gulosa** (maior gravidade primeiro).

---

## Estrutura do projeto

```
├── src/                        ← código-fonte modularizado
│   ├── __init__.py             ← API pública do pacote
│   ├── config.py               ← constantes e parâmetros (seeds, TAU, limiares…)
│   ├── models.py               ← dataclasses de dados: Patient, SimulatedPatientRecord
│   ├── risk.py                 ← modelos de risco (Strategy): RiskModel, LinearRisk, ExponentialRisk
│   ├── bayesian_network.py     ← Módulo 1: rede bayesiana e inferência de gravidade
│   ├── patients.py             ← Integração: gera base simulada de pacientes
│   ├── strategies.py           ← Módulo 2: A*, FIFO e Gulosa
│   ├── experiments.py          ← comparação entre estratégias (cálculo puro)
│   ├── reporting.py            ← impressão e gráfico dos resultados (I/O)
│   └── main.py                 ← ponto de entrada (orquestra tudo)
├── tests/
│   ├── conftest.py             ← fixtures (rede, pool, ótimo por força bruta)
│   ├── test_bayesian.py        ← testes do Módulo 1
│   └── test_astar.py           ← testes do Módulo 2 (inclui comparação vs. força bruta)
├── docs/                       ← enunciado do trabalho (PDF)
├── notebooks/
│   ├── Trabalho_Final_IA.ipynb              ← versão original monolítica (fonte)
│   └── Trabalho_Final_IA_modularizado.ipynb ← executa o projeto usando o pacote src/
├── reports/                    ← saída de gráficos/relatórios
├── requirements.txt            ← dependências (para quem usa pip)
└── README.md                   ← este arquivo
```

### Grafo de dependências (acíclico)

```
config
  └─► models ─► risk ──────────────┐
        │         │                │
        ▼         ▼                ▼
  bayesian_network ─► patients ─► strategies ─► experiments ─► reporting ─► main
```

Cada arquivo só importa de camadas anteriores, sem ciclos. `models.py` guarda apenas
**dados** (nenhuma lógica), o que evita a dependência circular entre "quem produz pacientes"
(rede bayesiana) e "quem os consome" (A\*).

---

## Módulo 1 — Rede Bayesiana (`bayesian_network.py`)

Estrutura da rede (6 variáveis-pai → nó central `Gravidade`):

```
Febre ────────────────────────────────┐
Saturação de O2 ──────────────────────┤
Pressão Arterial ─────────────────────┼──► Gravidade  (baixa | media | alta)
Frequência Cardíaca ──────────────────┤
Nível de Dor ─────────────────────────┤
Idade + Doença Crônica ───────────────┘
```

- A CPT de `Gravidade` tem **486 combinações** (3·3·3·3·3·2). Em vez de digitá-las à mão,
  cada estado recebe um **peso clínico** (inspirado no Protocolo de Manchester) e uma função
  **softmax** sobre limiares converte a soma dos pesos numa distribuição `[baixa, media, alta]`.
  Os limiares (`config.GRAVIDADE_THRESHOLDS`) foram calibrados para reproduzir o exemplo do
  enunciado (seção 2.4): `P(baixa)=0.05 / P(media)=0.19 / P(alta)=0.76`.
- **Dados faltantes** são suportados: variáveis não informadas são omitidas da evidência e a
  rede marginaliza automaticamente sobre elas (`VariableElimination` do `pgmpy`).

## Módulo 2 — Busca A\* (`strategies.py`)

- **Estado:** conjunto (bitmask) de pacientes ainda na fila. O tempo decorrido depende só de
  *quais* já foram atendidos, não da ordem — por isso o problema vira um grafo de subconjuntos
  resolvível por A\* de forma exata, sem enumerar as `n!` ordens.
- **Custo de ação:** ao atender um paciente, todos os que continuam esperando acumulam risco
  durante a duração daquele atendimento.
- **Heurística (conforme o enunciado):** `h(n) = soma dos riscos atuais de todos os pacientes
  ainda na fila`.
- **Modelos de risco** (`risk.py`, padrão *Strategy*): `LinearRisk` (`risco = P_alta · t`) e
  `ExponentialRisk` (`risco = P_alta · e^{t/τ}`). As estratégias recebem um objeto `RiskModel` e
  não precisam saber qual fórmula está em uso.

## Integração (`patients.py`)

Gera uma base simulada de pacientes (padrão: 80). Para cada um, sorteia sinais vitais com
distribuições plausíveis (maioria normal, cauda de casos graves), roda a rede bayesiana e anexa
`P(Gravidade = alta)` — o dado que o A\* consome.

---

## Como executar

Pré-requisito: **Python ≥ 3.13**. O projeto usa [`uv`](https://docs.astral.sh/uv/) (recomendado),
mas também funciona com `pip`.

### Com `uv` (recomendado)

A partir da **raiz do repositório** (onde ficam `pyproject.toml` e `uv.lock`):

```bash
uv sync --group dev        # instala dependências + pytest
uv run python -m src.main  # roda a simulação completa
```

### Com `pip` / virtualenv

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.main
```

> Execute sempre como **módulo** (`python -m src.main`),
> para que os imports relativos do pacote (`from .config import ...`) funcionem.

O `main` monta a rede, gera a base, e imprime a comparação FIFO × Gulosa × A\* nos cenários
pequeno (7 pacientes), médio (25 pacientes) e no cenário pequeno com risco exponencial.
Para gerar o gráfico comparativo, descomente a chamada a `plot_comparison` em `src/main.py`.

---

## Testes

```bash
uv run python -m pytest tests/ -v        # com uv
# ou, com o venv do pip ativo:
pytest tests/ -v
```

Cobrem:

- **Rede bayesiana:** estrutura válida, CPTs normalizadas, reprodução do exemplo do enunciado,
  suporte a evidência parcial, monotonicidade (quadro mais grave ⇒ maior `P(alta)`) e determinismo.
- **A\*:** devolve permutação completa, custo consistente com a ordem, e **comparação com o ótimo
  real por força bruta** (todas as `n!` ordens) para cenários pequenos.

---

## Limitações conhecidas

A heurística usada é a **definida no enunciado**: `h(n) = soma dos riscos atuais de todos os
pacientes ainda na fila`. Essa heurística **não é admissível** no modelo de risco **linear** —
ela conta o risco já acumulado, que não faz parte do custo *restante* — então o A\* **não tem
garantia de otimalidade** nesse modelo. Verificamos por força bruta que:

| Cenário | A\* | Ótimo (força bruta) |
|---|---:|---:|
| Pequeno n=7 (linear) | 94.57 | **94.52** |
| n=5 (linear) | 69.70 | **69.44** |
| n=3, seed=11 (linear) | 21.55 | **21.02** (aqui o A\* fica até acima da Gulosa) |
| Pequeno n=7 (exponencial) | 276.15 | 276.15 ✓ |

Esse comportamento está **documentado nos testes** (`test_astar.py`): a comparação linear com
força bruta é marcada como `xfail` (falha esperada) e há um teste que fixa explicitamente o gap
conhecido. No modelo exponencial, nos cenários testados, o A\* coincide com o ótimo.

Para tornar o A\* comprovadamente ótimo bastaria usar uma heurística admissível — por exemplo
`h(n) = 0` (busca de custo uniforme / Dijkstra) ou uma cota inferior par-a-par. Optou-se por
manter a heurística do enunciado; a correção fica registrada aqui como trabalho futuro.
