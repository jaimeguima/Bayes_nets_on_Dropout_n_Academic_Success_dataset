"""
Trabalho Prático III - Redes Bayesianas (Fundamentos de Inteligência Artificial - UFMG)
Parte 2: Elicitação manual da estrutura da rede (Tarefa 2).

A estrutura abaixo foi definida a partir de conhecimento de domínio, ANTES de qualquer
aprendizado estrutural automático. Os dados são usados apenas para obter a cardinalidade
de cada variável (número de estados) e, com ela, o número de parâmetros livres das CPTs.

Saídas:
    data/arestas_elicitadas.csv      -> lista de arestas com bloco e justificativa
    data/resumo_dag_elicitado.csv    -> grau de entrada, cardinalidade e parâmetros por nó
    figures/dag_elicitado.png        -> desenho do DAG (também copiado para latex/figures)
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
FIG_DIR = ROOT_DIR / "figures"
LATEX_FIG_DIR = ROOT_DIR / "latex" / "figures"

TARGET = "Situacao_Final"

# Ordenação temporal (camadas). Uma aresta só pode ir de uma camada para outra igual ou posterior.
CAMADAS: dict[str, int] = {
    # T0 - características pré-ingresso e contexto exógeno
    "Genero": 0,
    "Faixa_Etaria": 0,
    "Escolaridade_Mae": 0,
    "Taxa_Desemprego": 0,
    # T1 - ingresso e contexto do estudante na matrícula
    "Deslocado": 1,
    "Modo_Ingresso": 1,
    "Area_Curso": 1,
    "Bolsista": 1,
    "Turno": 2,
    "Nota_Admissao": 2,
    # T2 - situação financeira durante o curso
    "Devedor": 2,
    "Mensalidades_Em_Dia": 3,
    # T3/T4 - desempenho acadêmico nos semestres
    "Aprovacoes_1Sem": 3,
    "Nota_1Sem": 4,
    "Aprovacoes_2Sem": 4,
    "Nota_2Sem": 5,
    # T5 - desfecho
    TARGET: 6,
}

BLOCOS: dict[str, str] = {
    "Genero": "Demográfico",
    "Faixa_Etaria": "Demográfico",
    "Deslocado": "Demográfico",
    "Escolaridade_Mae": "Demográfico",
    "Area_Curso": "Ingresso",
    "Turno": "Ingresso",
    "Modo_Ingresso": "Ingresso",
    "Nota_Admissao": "Ingresso",
    "Bolsista": "Financeiro",
    "Devedor": "Financeiro",
    "Mensalidades_Em_Dia": "Financeiro",
    "Aprovacoes_1Sem": "Acadêmico",
    "Nota_1Sem": "Acadêmico",
    "Aprovacoes_2Sem": "Acadêmico",
    "Nota_2Sem": "Acadêmico",
    "Taxa_Desemprego": "Macroeconômico",
    TARGET: "Alvo",
}

# (origem, destino, relação, justificativa)
ARESTAS_ELICITADAS: list[tuple[str, str, str, str]] = [
    # --- Perfil de ingresso ---
    ("Faixa_Etaria", "Modo_Ingresso", "Ingresso",
     "O regime Maiores_23 só é acessível a candidatos com mais de 23 anos."),
    ("Faixa_Etaria", "Turno", "Ingresso",
     "Estudantes mais velhos tendem a trabalhar e a escolher o turno noturno."),
    ("Faixa_Etaria", "Deslocado", "Ingresso",
     "Jovens recém-saídos do secundário saem de casa para estudar; adultos já estão fixados."),
    ("Genero", "Area_Curso", "Ingresso",
     "A escolha da área de formação é segmentada por gênero (ex.: Saúde x Engenharia)."),
    ("Area_Curso", "Turno", "Ingresso",
     "Apenas alguns cursos são oferecidos no turno noturno."),
    ("Modo_Ingresso", "Nota_Admissao", "Ingresso",
     "Cada regime de acesso usa critérios e escalas de seleção diferentes."),
    ("Escolaridade_Mae", "Nota_Admissao", "Ingresso",
     "O capital cultural familiar influencia a preparação pré-universitária."),
    # --- Bloco financeiro ---
    ("Escolaridade_Mae", "Bolsista", "Financeiro",
     "A escolaridade dos pais é proxy de renda; a bolsa é concedida por carência econômica."),
    ("Taxa_Desemprego", "Bolsista", "Financeiro",
     "Desemprego alto reduz a renda das famílias e aumenta o número de candidatos elegíveis à bolsa."),
    ("Faixa_Etaria", "Bolsista", "Financeiro",
     "A elegibilidade depende do agregado familiar: jovens pela renda dos pais, adultos pela própria."),
    ("Bolsista", "Devedor", "Financeiro",
     "A bolsa reduz a chance de o estudante acumular dívidas com a instituição."),
    ("Deslocado", "Devedor", "Financeiro",
     "Morar fora de casa acrescenta custos de alojamento e transporte."),
    ("Taxa_Desemprego", "Devedor", "Financeiro",
     "Desemprego alto reduz a renda familiar e dificulta o pagamento de obrigações."),
    ("Bolsista", "Mensalidades_Em_Dia", "Financeiro",
     "A bolsa é paga em dinheiro; seu valor mínimo é calculado a partir da propina."),
    ("Devedor", "Mensalidades_Em_Dia", "Financeiro",
     "Endividamento é sinal de restrição financeira que leva ao atraso das propinas."),
    # --- Desempenho acadêmico ---
    ("Nota_Admissao", "Aprovacoes_1Sem", "Acadêmico",
     "Melhor preparação prévia leva a mais unidades curriculares aprovadas."),
    ("Nota_Admissao", "Nota_1Sem", "Acadêmico",
     "Melhor preparação prévia leva a notas mais altas no 1º semestre."),
    ("Area_Curso", "Aprovacoes_1Sem", "Acadêmico",
     "Número de unidades e grau de dificuldade variam entre áreas."),
    ("Turno", "Aprovacoes_1Sem", "Acadêmico",
     "Alunos do noturno conciliam trabalho e estudo e aprovam menos unidades."),
    ("Faixa_Etaria", "Aprovacoes_1Sem", "Acadêmico",
     "Alunos mais velhos estão há mais tempo fora da escola e dividem o tempo com trabalho e família."),
    ("Aprovacoes_1Sem", "Nota_1Sem", "Acadêmico",
     "A média é calculada sobre unidades aprovadas: sem aprovações, a nota é zero."),
    ("Aprovacoes_1Sem", "Aprovacoes_2Sem", "Acadêmico",
     "Persistência temporal do ritmo de aprovação entre semestres."),
    ("Nota_1Sem", "Nota_2Sem", "Acadêmico",
     "Persistência temporal do nível de desempenho entre semestres."),
    ("Aprovacoes_2Sem", "Nota_2Sem", "Acadêmico",
     "Mesma relação mecânica entre aprovações e média observada no 1º semestre."),
    # --- Desfecho ---
    ("Aprovacoes_2Sem", TARGET, "Desfecho",
     "Sem aprovações no 2º semestre o estudante tende a evadir; com poucas, a atrasar."),
    ("Nota_2Sem", TARGET, "Desfecho",
     "Notas altas indicam progressão regular e conclusão no prazo."),
    ("Mensalidades_Em_Dia", TARGET, "Desfecho",
     "A falta de pagamento das propinas pode levar à anulação da matrícula."),
    ("Faixa_Etaria", TARGET, "Desfecho",
     "Estudantes adultos têm mais compromissos externos (trabalho, família) e evadem mais."),
]


def build_elicited_dag() -> nx.DiGraph:
    """Monta o DAG elicitado e valida aciclicidade e consistência com a ordem temporal."""
    dag = nx.DiGraph()
    dag.add_nodes_from(CAMADAS)
    for origem, destino, _, _ in ARESTAS_ELICITADAS:
        if origem not in CAMADAS or destino not in CAMADAS:
            raise ValueError(f"Variável desconhecida na aresta {origem} -> {destino}")
        if CAMADAS[origem] > CAMADAS[destino]:
            raise ValueError(f"Aresta {origem} -> {destino} viola a ordem temporal")
        dag.add_edge(origem, destino)
    if not nx.is_directed_acyclic_graph(dag):
        raise ValueError("A estrutura elicitada contém ciclos")
    return dag


def find_v_structures(dag: nx.DiGraph) -> list[tuple[str, str, str]]:
    """Retorna as v-estruturas (A -> C <- B com A e B não adjacentes)."""
    v_structs = []
    for child in dag.nodes:
        for a, b in combinations(sorted(dag.predecessors(child)), 2):
            if not dag.has_edge(a, b) and not dag.has_edge(b, a):
                v_structs.append((a, child, b))
    return v_structs


def reversible_edges(dag: nx.DiGraph) -> list[tuple[str, str]]:
    """Arestas não orientadas no CPDAG: a direção delas não é identificável a partir dos dados."""
    from pgmpy.base import DAG

    pdag = DAG(list(dag.edges)).to_pdag()
    return sorted({tuple(sorted(e)) for e in pdag.undirected_edges})


def markov_blanket(dag: nx.DiGraph, node: str) -> set[str]:
    """Pais, filhos e co-pais (outros pais dos filhos) do nó."""
    parents = set(dag.predecessors(node))
    children = set(dag.successors(node))
    co_parents = {p for c in children for p in dag.predecessors(c)} - {node}
    return parents | children | co_parents


def summarize_dag(dag: nx.DiGraph, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Calcula, por nó, grau de entrada, cardinalidade e número de parâmetros livres da CPT."""
    card = {col: int(df[col].nunique()) for col in dag.nodes}
    rows = []
    for node in nx.topological_sort(dag):
        parents = sorted(dag.predecessors(node))
        configs = 1
        for p in parents:
            configs *= card[p]
        rows.append({
            "no": node,
            "bloco": BLOCOS[node],
            "estados": card[node],
            "pais": ", ".join(parents) if parents else "-",
            "grau_entrada": len(parents),
            "configuracoes_pais": configs,
            "parametros_livres": (card[node] - 1) * configs,
        })
    resumo = pd.DataFrame(rows)

    joint = 1
    for c in card.values():
        joint *= c
    totals = {
        "n_nos": dag.number_of_nodes(),
        "n_arestas": dag.number_of_edges(),
        "grau_entrada_max": int(resumo["grau_entrada"].max()),
        "parametros_rede": int(resumo["parametros_livres"].sum()),
        "parametros_conjunta": joint - 1,
    }
    return resumo, totals


# Posições fixas (x, y) do desenho: o tempo avança da esquerda para a direita, o bloco
# acadêmico fica na parte superior e o bloco financeiro na inferior. As mesmas coordenadas
# são usadas na figura TikZ do relatório (girada: lá o tempo avança de cima para baixo).
POSICOES: dict[str, tuple[float, float]] = {
    "Genero": (0.0, 6.2),
    "Escolaridade_Mae": (0.0, 4.0),
    "Faixa_Etaria": (0.0, 1.8),
    "Taxa_Desemprego": (0.0, -1.0),
    "Area_Curso": (3.6, 6.2),
    "Modo_Ingresso": (3.6, 3.0),
    "Deslocado": (3.6, 1.1),
    "Bolsista": (3.6, -0.3),
    "Turno": (7.2, 6.2),
    "Nota_Admissao": (7.2, 3.8),
    "Devedor": (7.2, -1.0),
    "Aprovacoes_1Sem": (10.8, 5.4),
    "Mensalidades_Em_Dia": (10.8, -0.3),
    "Aprovacoes_2Sem": (14.2, 5.4),
    "Nota_1Sem": (14.2, 3.0),
    "Nota_2Sem": (17.2, 3.0),
    TARGET: (20.4, 1.8),
}

CORES_BLOCOS: dict[str, str] = {
    "Demográfico": "#cfe2f3",
    "Ingresso": "#d9ead3",
    "Financeiro": "#fce5cd",
    "Acadêmico": "#e6d7f0",
    "Macroeconômico": "#e0e0e0",
    "Alvo": "#f4cccc",
}


def plot_dag(dag: nx.DiGraph, out_dirs: list[Path]) -> None:
    """Desenha o DAG com posições fixas por camada temporal, colorido por bloco."""
    fig, ax = plt.subplots(figsize=(17, 7.5))
    caixas = {}
    for node, (x, y) in POSICOES.items():
        caixas[node] = ax.text(
            x, y, node, ha="center", va="center", fontsize=9, family="monospace",
            fontweight="bold" if node == TARGET else "normal",
            bbox=dict(boxstyle="round,pad=0.4", fc=CORES_BLOCOS[BLOCOS[node]],
                      ec="#a61c00" if node == TARGET else "#333333",
                      lw=2.0 if node == TARGET else 0.9),
            zorder=3,
        )
    fig.canvas.draw()  # necessário para que as caixas tenham tamanho antes de recortar as setas
    for origem, destino in dag.edges:
        ax.annotate(
            "", xy=POSICOES[destino], xytext=POSICOES[origem],
            arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.2, mutation_scale=14,
                            shrinkA=2, shrinkB=2,
                            patchA=caixas[origem].get_bbox_patch(),
                            patchB=caixas[destino].get_bbox_patch()),
            zorder=2,
        )
    handles = [plt.Line2D([0], [0], marker="s", ls="", ms=12, mfc=c, mec="#333333", label=b)
               for b, c in CORES_BLOCOS.items()]
    ax.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
              bbox_to_anchor=(0.5, -0.08), fontsize=10)
    ax.set_xlim(-1.4, 21.8)
    ax.set_ylim(-1.6, 6.8)
    ax.axis("off")
    fig.tight_layout()
    for out_dir in out_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "dag_elicitado.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_part2() -> dict[str, object]:
    df = pd.read_csv(DATA_DIR / "processed_bn.csv")
    dag = build_elicited_dag()

    missing = set(df.columns) ^ set(dag.nodes)
    if missing:
        raise ValueError(f"Variáveis divergentes entre o DAG e processed_bn.csv: {missing}")

    resumo, totals = summarize_dag(dag, df)
    v_structs = find_v_structures(dag)
    mb_target = markov_blanket(dag, TARGET)
    reversiveis = reversible_edges(dag)

    arestas_df = pd.DataFrame(ARESTAS_ELICITADAS, columns=["origem", "destino", "relacao", "justificativa"])
    arestas_df.to_csv(DATA_DIR / "arestas_elicitadas.csv", index=False)
    resumo.to_csv(DATA_DIR / "resumo_dag_elicitado.csv", index=False)
    plot_dag(dag, [FIG_DIR, LATEX_FIG_DIR])

    print(f"Nós: {totals['n_nos']} | Arestas: {totals['n_arestas']} | "
          f"Grau de entrada máximo: {totals['grau_entrada_max']}")
    print(f"Parâmetros livres da rede elicitada: {totals['parametros_rede']}")
    print(f"Parâmetros livres da distribuição conjunta completa: {totals['parametros_conjunta']:,}")
    print(f"\nV-estruturas ({len(v_structs)}):")
    for a, c, b in v_structs:
        print(f"  {a} -> {c} <- {b}")
    print(f"\nArestas reversíveis na classe de equivalência (CPDAG) ({len(reversiveis)}):")
    for a, b in reversiveis:
        print(f"  {a} -- {b}")
    print(f"\nMarkov blanket de {TARGET}: {sorted(mb_target)}")
    print("\nResumo por nó:")
    print(resumo.to_string(index=False))

    return {"dag": dag, "resumo": resumo, "totais": totals,
            "v_estruturas": v_structs, "arestas_reversiveis": reversiveis,
            "markov_blanket_alvo": mb_target}


if __name__ == "__main__":
    run_part2()
