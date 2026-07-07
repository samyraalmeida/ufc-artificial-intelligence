"""
Script principal: monta a Rede Bayesiana (Módulo 1), gera a base de pacientes
simulados, integra com o A* (Módulo 2) e roda os experimentos comparando
FIFO, Gulosa e A* nos cenários pequeno e médio (seção 5), além de um teste
com o modelo de risco exponencial.

Uso (a partir da raiz do repositório):
    python -m src.main
"""

from .config import CENARIO_MEDIO, CENARIO_PEQUENO, POOL_SIZE, SEED, TAU
from .bayesian_network import TriageBayesianNetwork
from .patients import generate_patient_pool, make_scenario
from .risk import LinearRisk, ExponentialRisk
from .experiments import compare_strategies
from .reporting import print_report, plot_comparison


def main():
    print("Construindo a Rede Bayesiana (Módulo 1)...")
    bn = TriageBayesianNetwork()

    print("\nExemplo de inferência (seção 2.4 do enunciado):")
    exemplo = {
        "Febre": "febre_alta",
        "SaturacaoO2": "reduzida",
        "PressaoArterial": "baixa",
        "NivelDor": "intensa",
        "IdadeDoencaCronica": "alto_risco",
    }
    for k, v in bn.infer_gravity(exemplo).items():
        print(f"  P(Gravidade = {k}) = {v:.4f}")

    print("\nGerando base simulada de pacientes (seção 9: 50-100 pacientes)...")
    pool = generate_patient_pool(n=POOL_SIZE, bn=bn, seed=SEED)
    print(f"Base gerada: {len(pool)} pacientes, cada um com P(gravidade_alta) "
          f"calculada pela rede bayesiana a partir de seus sintomas.")

    linear = LinearRisk()
    exponencial = ExponentialRisk(tau=TAU)

    # Cenário pequeno (5-8 pacientes) e médio (20-30 pacientes) — seção 5.
    n_peq, seed_peq = CENARIO_PEQUENO
    n_med, seed_med = CENARIO_MEDIO

    cenario_pequeno = make_scenario(pool, n=n_peq, seed=seed_peq)
    cenario_medio = make_scenario(pool, n=n_med, seed=seed_med)

    comparacoes = []
    comparacoes.append(compare_strategies(
        cenario_pequeno, label=f"Pequeno ({n_peq} pacientes)", risk_model=linear))
    comparacoes.append(compare_strategies(
        cenario_medio, label=f"Médio ({n_med} pacientes)", risk_model=linear))
    comparacoes.append(compare_strategies(
        cenario_pequeno,
        label=f"Pequeno ({n_peq} pacientes) — risco exponencial",
        risk_model=exponencial))

    for comp in comparacoes:
        print_report(comp)

    # Descomente para gerar o gráfico comparativo (requer matplotlib):
    # plot_comparison(comparacoes, salvar_em="reports/comparacao.png")


if __name__ == "__main__":
    main()
