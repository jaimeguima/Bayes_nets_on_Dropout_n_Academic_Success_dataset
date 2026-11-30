"""TP III — Tarefa 3: Hill-Climbing/BIC e Chow-Liu.
Executar: python src/parte3_aprendizado_estrutural.py
Resultados anteriores do PC são preservados.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from pgmpy.base import DAG
from pgmpy.causal_discovery import HillClimbSearch
from pgmpy.structure_score import BIC
from sklearn.metrics import mutual_info_score

from parte2_estrutura_elicitada import (
    CAMADAS, BLOCOS, POSICOES, CORES_BLOCOS, TARGET,
    summarize_dag, markov_blanket, find_v_structures,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / 'data'
FIG_DIR = ROOT_DIR / 'figures'
LATEX_FIG_DIR = ROOT_DIR / 'latex' / 'figures'


def load_data():
    df = pd.read_csv(DATA_DIR / 'processed_bn.csv')
    if set(df.columns) != set(CAMADAS) or df.isna().any().any() or (df.nunique() < 2).any():
        raise ValueError('Dataset incompatível, incompleto ou com coluna constante.')
    print(f'=== DATASET: {len(df)} registros, {len(df.columns)} variáveis ===')
    print(df.nunique().to_string())
    return df


def validate_structure(dag, df):
    if set(dag.nodes()) != set(df.columns) or not nx.is_directed_acyclic_graph(dag):
        raise ValueError('DAG inválido ou nós incompatíveis.')


def load_elicited_dag(df):
    edges = pd.read_csv(DATA_DIR / 'arestas_elicitadas.csv')
    dag = DAG()
    dag.add_nodes_from(df.columns)
    dag.add_edges_from(edges[['origem', 'destino']].itertuples(index=False, name=None))
    validate_structure(dag, df)
    return dag


def learn_hill_climbing(df):
    start = perf_counter()
    estimator = HillClimbSearch(scoring_method='bic-d', return_type='dag',
        max_indegree=4, tabu_length=100, epsilon=1e-4, max_iter=10000, show_progress=True)
    estimator.fit(df)
    dag = estimator.causal_graph_
    validate_structure(dag, df)
    print(f'\nHill-Climbing: {perf_counter()-start:.2f}s; {dag.number_of_edges()} arestas')
    return dag


def learn_chow_liu(df, root='Faixa_Etaria'):
    """Árvore geradora máxima por informação mútua (em nats)."""
    start = perf_counter()
    if root not in df.columns:
        raise ValueError(f'Raiz desconhecida: {root}')
    complete = nx.Graph()
    complete.add_nodes_from(sorted(df.columns))
    rows = []
    for a, b in combinations(sorted(df.columns), 2):
        weight = float(mutual_info_score(df[a], df[b]))
        complete.add_edge(a, b, weight=weight)
        rows.append((a, b, weight))
    tree = nx.maximum_spanning_tree(complete, algorithm='kruskal')
    if not nx.is_tree(tree):
        raise ValueError('Chow-Liu não retornou uma árvore.')
    dag = DAG()
    dag.add_nodes_from(df.columns)
    dag.add_edges_from(nx.bfs_edges(tree, root))
    validate_structure(dag, df)
    if dag.number_of_edges() != len(df.columns)-1 or max(dict(dag.in_degree()).values()) > 1:
        raise ValueError('Árvore direcionada inválida.')
    weights = pd.DataFrame(rows, columns=['variavel_a', 'variavel_b', 'informacao_mutua'])
    weights['selecionada'] = [tree.has_edge(a,b) for a,b,_ in rows]
    weights.sort_values('informacao_mutua', ascending=False).to_csv(DATA_DIR/'informacao_mutua_chow_liu.csv', index=False)
    print(f'\nChow-Liu: {perf_counter()-start:.2f}s; {dag.number_of_edges()} arestas; raiz={root}')
    return dag


def edge_sets(graph):
    # No PDAG uma aresta não orientada pode ser armazenada em ambos os sentidos.
    if hasattr(graph, 'undirected_edges'):
        return set(graph.directed_edges), {tuple(sorted(e)) for e in graph.undirected_edges}
    return set(graph.edges()), set()


def skeleton(graph):
    d, u = edge_sets(graph)
    return {tuple(sorted(e)) for e in d} | u


def colliders(graph):
    d, _ = edge_sets(graph)
    adj = skeleton(graph)
    g = nx.DiGraph()
    g.add_nodes_from(graph.nodes())
    g.add_edges_from(d)
    return {(a, c, b) for c in g for a, b in combinations(sorted(g.predecessors(c)), 2)
            if (a, b) not in adj}


def export_edges(graph, filename, mixed=False):
    d, u = edge_sets(graph)
    rows = [(a,b,'direcionada') for a,b in sorted(d)] + [(a,b,'nao_orientada') for a,b in sorted(u)]
    out = pd.DataFrame(rows, columns=['origem','destino','tipo'])
    if not mixed:
        out = out.drop(columns='tipo')
    out.to_csv(DATA_DIR / filename, index=False)


def compute_metrics(graph, df, name):
    d, u = edge_sets(graph)
    n = len(graph.nodes())
    row = dict(estrutura=name, n_nos=n, n_arestas=len(d)+len(u),
               n_direcionadas=len(d), n_nao_orientadas=len(u),
               densidade=(len(d)+len(u))/(n*(n-1)),
               v_estruturas=len(colliders(graph)),
               violacoes_temporais=sum(CAMADAS[a]>CAMADAS[b] for a,b in d),
               grau_entrada_max=None, parametros_livres=None, bic=None, markov_blanket=None)
    if not u:
        dag = DAG()
        dag.add_nodes_from(graph.nodes())
        dag.add_edges_from(d)
        validate_structure(dag, df)
        _, totals = summarize_dag(dag, df)
        row.update(grau_entrada_max=totals['grau_entrada_max'],
                   parametros_livres=totals['parametros_rede'], bic=BIC(df).score(dag),
                   markov_blanket=', '.join(sorted(markov_blanket(dag, TARGET))))
    return row


def compare_structures(reference, learned, name):
    rd, ru = edge_sets(reference)
    ld, lu = edge_sets(learned)
    rs, ls = skeleton(reference), skeleton(learned)
    def direction(pair, d, u):
        a,b = pair
        if pair in u: return 'nao_orientada'
        if (a,b) in d: return f'{a} -> {b}'
        if (b,a) in d: return f'{b} -> {a}'
        return 'ausente'
    rows = []
    for pair in sorted(rs | ls):
        r, l = direction(pair,rd,ru), direction(pair,ld,lu)
        if pair not in rs: status='adicional'
        elif pair not in ls: status='ausente'
        elif 'nao_orientada' in (r,l): status='orientacao_indefinida'
        elif r == l: status='coincidente'
        else: status='invertida'
        rows.append(dict(comparacao=name, no_a=pair[0], no_b=pair[1], referencia=r, aprendida=l, status=status))
    counts = pd.Series([r['status'] for r in rows]).value_counts()
    shared = len(rs & ls)
    metrics = dict(comparacao=name, adjacencias_comuns=shared,
        jaccard=shared/len(rs|ls) if rs|ls else 1.0,
        distancia_esqueleto=len(rs^ls),
        shd=None if ru or lu else len(rs^ls)+int(counts.get('invertida',0)))
    for status in ['coincidente','invertida','adicional','ausente','orientacao_indefinida']:
        metrics[status]=int(counts.get(status,0))
    return rows, metrics


def plot_structure(graph, filename, title):
    fig, ax = plt.subplots(figsize=(17,7.5))
    ax.set_xlim(-1.4,21.8); ax.set_ylim(-1.6,6.8); ax.axis('off')
    boxes = {}
    for node,(x,y) in POSICOES.items():
        boxes[node]=ax.text(x,y,node,ha='center',va='center',fontsize=9,family='monospace',
            fontweight='bold' if node==TARGET else 'normal',zorder=3,
            bbox=dict(boxstyle='round,pad=0.4',fc=CORES_BLOCOS[BLOCOS[node]],
                      ec='#a61c00' if node==TARGET else '#333333'))
    fig.canvas.draw()
    d,u=edge_sets(graph)
    for a,b in sorted(d|u):
        unoriented=(a,b) in u
        violation=not unoriented and CAMADAS[a]>CAMADAS[b]
        ax.annotate('',xy=POSICOES[b],xytext=POSICOES[a],zorder=2,
            arrowprops=dict(arrowstyle='-' if unoriented else '-|>',
            color='#2471a3' if unoriented else '#c0392b' if violation else '#444444',
            linestyle=':' if unoriented else '--' if violation else '-',lw=1.2,mutation_scale=14,
            patchA=boxes[a].get_bbox_patch(),patchB=boxes[b].get_bbox_patch(),shrinkA=2,shrinkB=2))
    handles=[plt.Line2D([0],[0],marker='s',ls='',ms=10,mfc=c,mec='#333333',label=b) for b,c in CORES_BLOCOS.items()]
    handles.append(plt.Line2D([0],[0],color='#c0392b',ls='--',label='Contra a ordem proposta'))
    if u: handles.append(plt.Line2D([0],[0],color='#2471a3',ls=':',label='Não orientada'))
    ax.legend(handles=handles,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,-.12))
    ax.set_title(title,fontsize=14,fontweight='bold'); fig.tight_layout()
    for folder in [FIG_DIR,LATEX_FIG_DIR]:
        folder.mkdir(parents=True,exist_ok=True)
        fig.savefig(folder/filename,dpi=300,bbox_inches='tight')
    plt.close(fig)


def run_part3():
    df=load_data()
    elicited=load_elicited_dag(df)
    hc=learn_hill_climbing(df)
    export_edges(hc,'arestas_hill_climbing.csv')
    plot_structure(hc,'dag_hill_climbing.png','Estrutura Aprendida — Hill-Climbing + BIC')
    summarize_dag(hc,df)[0].to_csv(DATA_DIR/'resumo_dag_hill_climbing.csv',index=False)
    cl=learn_chow_liu(df)
    export_edges(cl,'arestas_chow_liu.csv')
    plot_structure(cl,'dag_chow_liu.png','Estrutura Aprendida — Chow-Liu')
    summarize_dag(cl,df)[0].to_csv(DATA_DIR/'resumo_dag_chow_liu.csv',index=False)
    graphs=[('Elicitado',elicited),('Hill-Climbing',hc),('Chow-Liu',cl)]
    metrics=pd.DataFrame([compute_metrics(g,df,n) for n,g in graphs])
    metrics.to_csv(DATA_DIR/'metricas_estruturais.csv',index=False)
    rows, comparisons=[],[]
    pairs=[(elicited,hc,'Elicitado x HC'),(elicited,cl,'Elicitado x Chow-Liu'),(hc,cl,'HC x Chow-Liu')]
    for a,b,name in pairs:
        detail,summary=compare_structures(a,b,name)
        rows.extend(detail); comparisons.append(summary)
    details=pd.DataFrame(rows); comparison=pd.DataFrame(comparisons)
    details.to_csv(DATA_DIR/'comparacao_arestas.csv',index=False)
    comparison.to_csv(DATA_DIR/'comparacao_estruturas.csv',index=False)
    print('\n=== MÉTRICAS ===\n',metrics.round(4).to_string(index=False))
    print('\n=== COMPARAÇÃO ===\n',comparison.round(4).to_string(index=False))
    for name,g in graphs:
        d,u=edge_sets(g)
        print(f'\n=== {name} ===')
        for a,b in sorted(d): print(f'  {a} -> {b}')
        for a,b in sorted(u): print(f'  {a} -- {b}')
    return dict(elicited_dag=elicited,hc_dag=hc,chow_liu_dag=cl,metrics=metrics,comparison=comparison,details=details)


if __name__ == '__main__':
    run_part3()