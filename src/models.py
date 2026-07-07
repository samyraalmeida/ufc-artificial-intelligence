"""
Estruturas de dados (dataclasses) compartilhadas entre os módulos.

Este arquivo contém apenas DADOS, sem lógica de negócio: a inferência de
gravidade vive em `bayesian_network.py`, o cálculo de risco em `risk.py` e a
ordenação em `strategies.py`. Manter `Patient` num módulo neutro evita
dependências circulares (a rede bayesiana produz pacientes e o A* os consome,
mas nenhum dos dois precisa importar o outro).
"""

from dataclasses import dataclass


@dataclass
class Patient:
    """Paciente já pronto para o A* (Módulo 2).

    O campo `p_alta` = P(Gravidade = alta) vem da Rede Bayesiana (Módulo 1) e é
    o elo entre os dois módulos.
    """

    id: int
    name: str
    p_alta: float                    # P(Gravidade = alta), vinda da rede bayesiana
    tempo_esperando_inicial: float   # minutos já esperados até o instante da simulação (t=0)
    duracao_atendimento: float       # minutos que o atendimento desse paciente consome


@dataclass
class SimulatedPatientRecord:
    """Registro completo de um paciente simulado (Integração — seção 4).

    Guarda os sintomas sorteados e a distribuição de gravidade completa
    (baixa/media/alta) inferida pela rede, além dos tempos. `to_astar_patient`
    projeta esse registro rico no `Patient` enxuto que o A* precisa.
    """

    id: int
    name: str
    symptoms: dict
    p_alta: float
    p_media: float
    p_baixa: float
    tempo_esperando_inicial: float
    duracao_atendimento: float

    def to_astar_patient(self) -> Patient:
        return Patient(
            id=self.id,
            name=self.name,
            p_alta=self.p_alta,
            tempo_esperando_inicial=self.tempo_esperando_inicial,
            duracao_atendimento=self.duracao_atendimento,
        )
