"""
Apresentação dos resultados dos experimentos: impressão formatada em tela e
(opcionalmente) gráfico comparativo. Separado de `experiments.py` para manter
a computação livre de efeitos colaterais de I/O.
"""

from typing import List

from .experiments import ComparisonResult


def print_report(comp: ComparisonResult) -> None:
    """Imprime o relatório de um cenário no mesmo formato do notebook original."""
    print(f"\n{'=' * 70}")
    print(f"Cenário: {comp.label}  ({comp.n_pacientes} pacientes, "
          f"modelo de risco: {comp.risk_model_name})")
    print(f"{'=' * 70}")

    print(f"\n{'Estratégia':<10} {'Risco acumulado total':>22} {'Tempo (s)':>12}")
    print("-" * 46)
    for nome, r in comp.resultados.items():
        extra = f"   (nós expandidos: {r.expansoes})" if r.expansoes is not None else ""
        print(f"{nome:<10} {r.custo:>22.2f} {r.tempo_exec:>12.4f}{extra}")

    melhor = comp.melhor
    print(f"\n-> Estratégia com menor risco acumulado: {melhor.nome} "
          f"(risco = {melhor.custo:.2f})")

    if comp.astar_e_otimo_entre_baselines:
        print("   ✓ Confirmado: A* produziu o menor (ou igual) risco acumulado "
              "que FIFO e Gulosa.")
    else:
        print("   ⚠ ATENÇÃO: A* não produziu o menor risco entre as três. "
              "Revisar modelagem.")

    print("\nOrdem de atendimento definida pelo A*:")
    for pos, p in enumerate(comp.resultados["A*"].ordem, start=1):
        print(f"  {pos:>2}. {p.name:<12} P(alta)={p.p_alta:.2f}  "
              f"espera_inicial={p.tempo_esperando_inicial:.1f}min  "
              f"duração={p.duracao_atendimento:.1f}min")


def plot_comparison(comparacoes: List[ComparisonResult], salvar_em: str = None) -> None:
    """
    Gráfico de barras do risco acumulado por estratégia, um grupo por cenário.
    Requer matplotlib; se não estiver instalado, apenas avisa e retorna.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib não instalado — pulei o gráfico "
              "(instale com `pip install matplotlib`).")
        return

    estrategias = ["FIFO", "Gulosa", "A*"]
    labels = [c.label for c in comparacoes]
    x = range(len(comparacoes))
    largura = 0.25

    fig, ax = plt.subplots(figsize=(max(6, 2 * len(comparacoes)), 4))
    for i, est in enumerate(estrategias):
        valores = [c.resultados[est].custo for c in comparacoes]
        ax.bar([p + i * largura for p in x], valores, largura, label=est)

    ax.set_ylabel("Risco acumulado total")
    ax.set_title("Comparação de estratégias de atendimento")
    ax.set_xticks([p + largura for p in x])
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.legend()
    fig.tight_layout()

    if salvar_em:
        fig.savefig(salvar_em, dpi=150)
        print(f"Gráfico salvo em {salvar_em}")
    else:
        plt.show()
