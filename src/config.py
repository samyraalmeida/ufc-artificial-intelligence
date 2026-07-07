"""
Constantes e parâmetros de configuração do sistema de triagem.

Centralizar aqui (em vez de espalhar "números mágicos" pelo código) facilita a
calibração e deixa explícito quais valores foram estimados — como o enunciado
permite ("se o grupo não encontrar fontes, pode estimar valores plausíveis e
declarar isso").
"""

# ---------------------------------------------------------------------------
# Reprodutibilidade / geração da base simulada
# ---------------------------------------------------------------------------
SEED = 42                 # semente da geração do pool de pacientes
POOL_SIZE = 80            # tamanho da base simulada (seção 9: 50-100 pacientes)

# Cenários de comparação (seção 5): (n_pacientes, semente_do_sorteio)
CENARIO_PEQUENO = (5, 1)   # 5-8 pacientes
CENARIO_MEDIO = (20, 2)    # 20-30 pacientes

# ---------------------------------------------------------------------------
# Modelo de risco
# ---------------------------------------------------------------------------
TAU = 30.0                # constante de tempo do modelo de risco exponencial

# ---------------------------------------------------------------------------
# Rede Bayesiana — calibração da CPT de Gravidade (ver bayesian_network.py)
# ---------------------------------------------------------------------------
# Limiares de referência (soma de pesos clínicos) para baixa / media / alta.
# Calibrados para reproduzir o exemplo ilustrativo do enunciado (seção 2.4).
GRAVIDADE_THRESHOLDS = [1.0, 4.5, 8.5]
SOFTMAX_ESCALA = 0.35     # suavidade das transições entre níveis de gravidade

# ---------------------------------------------------------------------------
# Busca A*
# ---------------------------------------------------------------------------
MAX_EXPANSOES = 2_000_000  # trava de segurança para o crescimento de 2^n estados
