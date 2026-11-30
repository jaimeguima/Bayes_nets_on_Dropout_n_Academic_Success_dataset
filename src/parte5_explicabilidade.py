"""TP III — Tarefa 5: explicação de uma predição da rede.

Executar: python src/parte5_explicabilidade.py

Usa a mesma rede da Tarefa 4 (DAG do Hill-Climbing de referência + CPTs BDeu, ESS=10).
O caso explicado é um estudante real da base, com o perfil da pergunta 3
(adulto, ingresso Maiores_23, turno noturno), que evadiu.

Saídas:
    data/explic_caso.csv                -> evidências do estudante e posterior da rede
    data/explic_markov_blanket.csv      -> papel de cada variável do blanket do alvo
    data/explic_d_separacao.csv         -> conferência de independência dado o blanket
    data/explic_fatores.csv             -> decomposição da posterior em fatores das CPTs
    data/explic_leave_one_out.csv       -> efeito de remover cada evidência
    data/explic_sensibilidade.csv       -> P(Evadido) variando cada variável do blanket
    data/explic_mudanca_minima.csv      -> menores mudanças que alteram a classe prevista
    data/explic_caminhos.csv            -> caminhos ativos no cenário de ingresso (pergunta 3)
    data/explic_intervencoes.csv        -> observar x intervir (do) nas redes HC e elicitada
    data/explic_texto.txt               -> explicação em linguagem natural
    figures/explic_*.png (copiadas para latex/figures)
"""
from __future__ import annotations

from itertools import combinations, product

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from pgmpy.base import DAG
from pgmpy.inference import CausalInference, VariableElimination

from parte4_parametros_inferencia import (
    CLASSES, CORES, DATA_DIR, TARGET, bdeu, build_model, load_data, load_hc_edges,
    save, state_names,
)

ESS = 10
ALVO_CLASSE = 'Evadido'
PERFIL_P3 = {'Faixa_Etaria': 'Adulto', 'Modo_Ingresso': 'Maiores_23', 'Turno': 'Noturno'}
# Variáveis do blanket que podem mudar durante o curso (a faixa etária não é acionável).
ACIONAVEIS = ['Aprovacoes_1Sem', 'Aprovacoes_2Sem', 'Nota_2Sem', 'Mensalidades_Em_Dia', 'Bolsista']


# ----------------------------------------------------------------------------
# Rede e caso
# ----------------------------------------------------------------------------
def load_networks():
    df = load_data()
    states = state_names(df)
    hc = build_model(df, load_hc_edges(df), bdeu(states, ESS))
    elic_edges = pd.read_csv(DATA_DIR / 'arestas_elicitadas.csv')[['origem', 'destino']]
    elic = build_model(df, list(elic_edges.itertuples(index=False, name=None)), bdeu(states, ESS))
    return df, states, hc, elic


def posterior(ve, evidence: dict) -> dict[str, float]:
    f = ve.query([TARGET], evidence=evidence or None, show_progress=False)
    return {s: float(p) for s, p in zip(f.state_names[TARGET], f.values)}


def choose_case(df: pd.DataFrame) -> int:
    """Primeiro estudante (menor índice) com o perfil da pergunta 3, desempenho baixo,
    nota média no 2º semestre, mensalidades em dia, sem bolsa e que evadiu.
    É um caso de predição incerta, o que torna a explicação mais informativa."""
    filtro = {**PERFIL_P3, 'Aprovacoes_1Sem': 'Baixo', 'Aprovacoes_2Sem': 'Baixo',
              'Nota_2Sem': 'Medio', 'Mensalidades_Em_Dia': 'Sim', 'Bolsista': 'Nao',
              TARGET: 'Evadido'}
    mask = np.logical_and.reduce([df[k].eq(v) for k, v in filtro.items()])
    return int(df.index[mask][0])


def case_evidence(df, idx) -> dict:
    return {k: v for k, v in df.loc[idx].items() if k != TARGET}


# ----------------------------------------------------------------------------
# 1. Markov blanket e d-separação
# ----------------------------------------------------------------------------
def blanket_roles(model) -> pd.DataFrame:
    pais = set(model.get_parents(TARGET))
    filhos = set(model.get_children(TARGET))
    copais = {p for c in filhos for p in model.get_parents(c)} - {TARGET}
    rows = []
    for v in sorted(model.get_markov_blanket(TARGET)):
        papeis = [n for n, s in [('pai', pais), ('filho', filhos), ('co-pai', copais)] if v in s]
        rows.append(dict(variavel=v, papel=' e '.join(papeis),
                         pais_da_variavel=', '.join(sorted(model.get_parents(v)))))
    return pd.DataFrame(rows)


def check_blanket(model, df, evidence) -> tuple[pd.DataFrame, dict, dict]:
    """Mostra que, dado o blanket, nenhuma outra variável é d-conectada ao alvo,
    e que a posterior com todas as evidências é igual à posterior só com o blanket."""
    mb = set(model.get_markov_blanket(TARGET))
    rows = [dict(variavel=v, d_conectada_ao_alvo_dado_blanket=model.is_dconnected(v, TARGET, observed=list(mb)))
            for v in df.columns if v not in mb | {TARGET}]
    ve = VariableElimination(model)
    full = posterior(ve, evidence)
    only_mb = posterior(ve, {k: evidence[k] for k in mb})
    return pd.DataFrame(rows), full, only_mb


# ----------------------------------------------------------------------------
# 2. Decomposição da posterior
# ----------------------------------------------------------------------------
def factor_decomposition(model, evidence) -> pd.DataFrame:
    """P(T | blanket) ∝ P(T | pais(T)) · Π_{C filho de T} P(C | pais(C)).

    Cada linha é um fator avaliado nas evidências do caso, para cada classe do alvo.
    A coluna log_razao_E_G mostra quanto o fator empurra para 'Evadido' contra 'Graduado'."""
    def factor_values(node):
        cpd = model.get_cpds(node)
        vals = {}
        for c in CLASSES:
            assign = {**evidence, TARGET: c}
            idx = tuple(cpd.state_names[v].index(assign[v]) for v in cpd.variables)
            vals[c] = float(cpd.values[idx])
        pais = [p for p in cpd.variables[1:]]
        desc = f'P({node}={evidence.get(node, "·")} | {", ".join(pais)})' if node != TARGET \
            else f'P({TARGET} | {", ".join(pais)})'
        return desc, vals

    rows = []
    for node in [TARGET, *sorted(model.get_children(TARGET))]:
        desc, vals = factor_values(node)
        rows.append(dict(fator=desc, tipo='pais do alvo' if node == TARGET else 'filho do alvo',
                         **{c: vals[c] for c in CLASSES},
                         log_razao_E_G=np.log(vals['Evadido'] / vals['Graduado']),
                         log_razao_E_M=np.log(vals['Evadido'] / vals['Matriculado'])))
    out = pd.DataFrame(rows)
    prod = out[CLASSES].prod()
    post = prod / prod.sum()
    total = dict(fator='Produto normalizado = posterior', tipo='resultado', **post.to_dict(),
                 log_razao_E_G=out.log_razao_E_G.sum(), log_razao_E_M=out.log_razao_E_M.sum())
    return pd.concat([out, pd.DataFrame([total])], ignore_index=True)


# ----------------------------------------------------------------------------
# 3. Sensibilidade
# ----------------------------------------------------------------------------
def leave_one_out(ve, evidence) -> pd.DataFrame:
    base = posterior(ve, evidence)[ALVO_CLASSE]
    rows = []
    for v in evidence:
        p = posterior(ve, {k: x for k, x in evidence.items() if k != v})[ALVO_CLASSE]
        rows.append(dict(variavel_removida=v, valor=evidence[v], P_Evadido_sem_ela=p,
                         variacao_pp=100 * (p - base)))
    return pd.DataFrame(rows).sort_values('variacao_pp', key=abs, ascending=False).reset_index(drop=True)


def state_sensitivity(ve, model, states, evidence) -> pd.DataFrame:
    mb = sorted(model.get_markov_blanket(TARGET))
    ev_mb = {k: evidence[k] for k in mb}
    rows = []
    for v in mb:
        for s in states[v]:
            p = posterior(ve, {**ev_mb, v: s})
            rows.append(dict(variavel=v, estado=s, atual=(s == evidence[v]), **p))
    return pd.DataFrame(rows)


def minimal_changes(ve, model, states, evidence, max_changes=2) -> pd.DataFrame:
    """Menores alterações nas variáveis acionáveis do blanket que mudam a classe prevista.

    É um 'e se' observacional: compara estudantes que diferem nessas variáveis,
    não o que aconteceria ao forçar a mudança neste estudante."""
    mb = sorted(model.get_markov_blanket(TARGET))
    ev_mb = {k: evidence[k] for k in mb}
    base = posterior(ve, ev_mb)
    base_class = max(base, key=base.get)
    rows = []
    for k in range(1, max_changes + 1):
        for vars_ in combinations(ACIONAVEIS, k):
            options = [[s for s in states[v] if s != evidence[v]] for v in vars_]
            for new in product(*options):
                p = posterior(ve, {**ev_mb, **dict(zip(vars_, new))})
                cls = max(p, key=p.get)
                if cls != base_class:
                    rows.append(dict(n_mudancas=k,
                                     mudancas='; '.join(f'{v}: {evidence[v]} → {s}' for v, s in zip(vars_, new)),
                                     nova_classe=cls, **p))
    out = pd.DataFrame(rows)
    return out.sort_values(['n_mudancas', ALVO_CLASSE]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# 4. Caminhos de influência (cenário de ingresso da pergunta 3)
# ----------------------------------------------------------------------------
def path_is_active(dag: nx.DiGraph, path, observed: set) -> bool:
    for a, b, c in zip(path, path[1:], path[2:]):
        collider = dag.has_edge(a, b) and dag.has_edge(c, b)
        if collider:
            if not ({b} | nx.descendants(dag, b)) & observed:
                return False
        elif b in observed:
            return False
    return True


def arrow_path(dag, path) -> str:
    txt = path[0]
    for a, b in zip(path, path[1:]):
        txt += f' → {b}' if dag.has_edge(a, b) else f' ← {b}'
    return txt


def active_paths(model, evidence: dict, max_len=5) -> pd.DataFrame:
    dag = nx.DiGraph(model.edges())
    dag.add_nodes_from(model.nodes())
    und = dag.to_undirected()
    rows = []
    for v in evidence:
        observed = set(evidence) - {v}
        for path in nx.all_simple_paths(und, v, TARGET, cutoff=max_len):
            active = path_is_active(dag, path, observed)
            bloqueio = '' if active else next(
                (b for a, b, c in zip(path, path[1:], path[2:])
                 if (b in observed and not (dag.has_edge(a, b) and dag.has_edge(c, b)))
                 or (dag.has_edge(a, b) and dag.has_edge(c, b)
                     and not ({b} | nx.descendants(dag, b)) & observed)), '')
            rows.append(dict(evidencia=v, caminho=arrow_path(dag, path), comprimento=len(path) - 1,
                             ativo=active, bloqueado_em=bloqueio))
    return pd.DataFrame(rows).sort_values(['evidencia', 'ativo', 'comprimento'],
                                          ascending=[True, False, True]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# 5. Observar x intervir
# ----------------------------------------------------------------------------
def interventions(df, hc, elic) -> pd.DataFrame:
    rows = []
    for nome, model in [('Hill-Climbing', hc), ('Elicitada', elic)]:
        ve, ci = VariableElimination(model), CausalInference(model)
        for var in ['Aprovacoes_2Sem', 'Mensalidades_Em_Dia']:
            ancestral = var in nx.ancestors(nx.DiGraph(model.edges()), TARGET)
            for estado in sorted(df[var].unique()):
                obs = posterior(ve, {var: estado})
                if ancestral:
                    f = ci.query([TARGET], do={var: estado}, show_progress=False)
                    do = {s: float(p) for s, p in zip(f.state_names[TARGET], f.values)}
                    ajuste = ', '.join(sorted(min(ci.get_all_backdoor_adjustment_sets(var, TARGET),
                                                  key=len, default=frozenset()))) or '∅'
                else:
                    # Intervir em um não ancestral não altera o alvo: P(T | do(X)) = P(T).
                    do, ajuste = posterior(ve, {}), 'não é ancestral do alvo'
                rows.append(dict(rede=nome, variavel=var, estado=estado, ajuste_backdoor=ajuste,
                                 P_Evadido_observar=obs['Evadido'], P_Evadido_intervir=do['Evadido'],
                                 P_Graduado_observar=obs['Graduado'], P_Graduado_intervir=do['Graduado']))
    return pd.DataFrame(rows)


def reversible_edges_near_target(model) -> list[tuple[str, str]]:
    dag = DAG(model.edges())
    pdag = dag.to_pdag()
    return sorted(e for e in pdag.undirected_edges if TARGET in e)


# ----------------------------------------------------------------------------
# 6. Texto
# ----------------------------------------------------------------------------
def pct(x):
    return f'{100 * x:.1f}%'.replace('.', ',')


def pp(x):
    return f'{x:+.1f}'.replace('.', ',') + ' p.p.'


def describe_factor(row, evidence) -> str:
    """Frase curta para um fator da decomposição, sempre comparando Evadido com Graduado."""
    if row.tipo == 'pais do alvo':
        cond = ', '.join(f'{v} = {evidence[v]}' for v in ('Aprovacoes_2Sem', 'Nota_2Sem'))
        return (f'o desempenho no 2º semestre ({cond}), para o qual a CPT do alvo dá '
                f'{pct(row.Evadido)} de evasão e {pct(row.Graduado)} de graduação')
    var = row.fator[2:row.fator.index('=')]
    outros = [p.strip() for p in row.fator[row.fator.index('|') + 1:-1].split(',') if p.strip() != TARGET]
    cond = (' com ' + ', '.join(f'{p} = {evidence[p]}' for p in outros)) if outros else ''
    return (f'{var} = {evidence[var]} (entre os evadidos{cond}, {pct(row.Evadido)} têm esse valor; '
            f'entre os graduados{cond}, {pct(row.Graduado)})')


def natural_language(idx, evidence, post, factors, loo, changes, prior) -> str:
    cls = max(post, key=post.get)
    n_relevantes = int((loo.variacao_pp.abs() > 1e-9).sum())
    fat = factors[factors.tipo.ne('resultado')]
    a_favor = fat[fat.log_razao_E_G > 0].sort_values('log_razao_E_G', ascending=False)
    contra = fat[fat.log_razao_E_G < 0].sort_values('log_razao_E_G')
    primeira = changes.iloc[0] if len(changes) else None

    partes = [
        f'O estudante nº {idx} é um adulto que ingressou pelo regime Maiores_23 e estuda no turno noturno. '
        f'A rede estima {pct(post["Evadido"])} de chance de evasão, {pct(post["Matriculado"])} de continuar matriculado '
        f'e {pct(post["Graduado"])} de se graduar. A classe mais provável é "{cls}", que coincide com o desfecho real. '
        f'Na população inteira, a evasão é de {pct(prior["Evadido"])}.',
        f'Das 16 evidências disponíveis, só {n_relevantes} alteram a predição, e todas pertencem ao Markov blanket '
        f'do alvo. As demais são d-separadas de Situacao_Final por esse conjunto e poderiam ter qualquer valor '
        f'sem mudar o resultado.',
    ]
    if len(a_favor):
        partes.append('Empurram a predição para a evasão, do fator mais forte para o mais fraco: '
                      + '; '.join(describe_factor(r, evidence) for r in a_favor.itertuples()) + '.')
    if len(contra):
        partes.append('Pesam contra a evasão: '
                      + '; '.join(describe_factor(r, evidence) for r in contra.itertuples()) + '.')
    top = loo.iloc[0]
    partes.append(f'Se não soubéssemos que {top.variavel_removida} = {top.valor}, a probabilidade de evasão passaria '
                  f'a {pct(top.P_Evadido_sem_ela)} ({pp(top.variacao_pp)}), a maior variação entre as evidências.')
    if primeira is not None:
        partes.append(f'A menor mudança que altera a classe prevista é {primeira.mudancas}, que leva a predição para '
                      f'"{primeira.nova_classe}" (evasão de {pct(primeira["Evadido"])}). Essa comparação é '
                      f'observacional: descreve estudantes com esse perfil, não garante o efeito de uma intervenção.')
    return '\n\n'.join(partes)


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------
def plot_blanket(model, roles, name='explic_markov_blanket.png'):
    nodes = [TARGET, *roles.variavel]
    g = nx.DiGraph([(a, b) for a, b in model.edges() if a in nodes and b in nodes])
    g.add_nodes_from(nodes)
    cor = {'pai': '#264653', 'filho': '#e9c46a', 'co-pai': '#a8dadc'}
    pos = {TARGET: (0, 0), 'Aprovacoes_2Sem': (-1.3, 1.1), 'Nota_2Sem': (1.3, 1.1),
           'Aprovacoes_1Sem': (-2.6, 0.0), 'Faixa_Etaria': (-1.2, -1.2),
           'Bolsista': (0.3, -2.1), 'Mensalidades_Em_Dia': (1.6, -1.1)}
    pos = {n: pos.get(n, (0, 0)) for n in g}
    colors = []
    for n in g:
        if n == TARGET:
            colors.append(CORES['Evadido'])
        else:
            papel = roles.set_index('variavel').papel[n]
            colors.append(cor['pai'] if 'pai' in papel and 'co-pai' not in papel else
                          cor['filho'] if 'filho' in papel else cor['co-pai'])
    fig, ax = plt.subplots(figsize=(9, 5.2))
    nx.draw_networkx_edges(g, pos, ax=ax, arrowsize=16, edge_color='#555', node_size=3200,
                           connectionstyle='arc3,rad=0.06')
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=colors, node_size=3200, edgecolors='#333')
    labels = {n: n.replace('_', '\n', 1) for n in g}
    txt_col = {n: 'white' if c in ('#264653', CORES['Evadido']) else 'black' for n, c in zip(g, colors)}
    for n, (x, y) in pos.items():
        ax.text(x, y, labels[n], ha='center', va='center', fontsize=7.5, color=txt_col[n])
    for papel, c in cor.items():
        ax.scatter([], [], s=120, color=c, edgecolors='#333', label=papel)
    ax.legend(frameon=False, loc='lower left', title='Papel no blanket')
    ax.set_xlim(-3.3, 2.4); ax.set_ylim(-2.7, 1.7)
    ax.axis('off')
    save(fig, name)
    return fig


def plot_factors(factors, name='explic_fatores.png'):
    f = factors[factors.tipo.ne('resultado')].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    cores = [CORES['Evadido'] if v > 0 else CORES['Graduado'] for v in f.log_razao_E_G]
    ax.barh(f.fator, f.log_razao_E_G, color=cores)
    ax.axvline(0, color='#333', lw=0.8)
    ax.set_xlabel('log[ P(fator | Evadido) / P(fator | Graduado) ]   (> 0 favorece evasão)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(axis='y', labelsize=8)
    save(fig, name)
    return fig


def plot_sensitivity(sens, base, name='explic_sensibilidade.png'):
    agg = sens.groupby('variavel').agg(minimo=(ALVO_CLASSE, 'min'), maximo=(ALVO_CLASSE, 'max'))
    agg['amplitude'] = agg.maximo - agg.minimo
    agg = agg.sort_values('amplitude')
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.barh(agg.index, agg.maximo - agg.minimo, left=agg.minimo, color='#bfc5cf')
    for y, var in enumerate(agg.index):
        pontos = sens[sens.variavel.eq(var)].sort_values(ALVO_CLASSE)
        for k, (_, r) in enumerate(pontos.iterrows()):
            ax.plot(r[ALVO_CLASSE], y, 'o', color=CORES['Evadido'] if r.atual else '#555',
                    ms=8 if r.atual else 5, zorder=3)
            ax.annotate(r.estado, (r[ALVO_CLASSE], y), textcoords='offset points',
                        xytext=(0, 7 if k % 2 == 0 else -13), ha='center', fontsize=6.5)
    ax.axvline(base, color=CORES['Evadido'], ls='--', lw=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel('P(Evadido) ao trocar o estado de uma variável (demais fixas)')
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, name)
    return fig


def plot_interventions(inter, name='explic_intervencoes.png'):
    sub = inter[(inter.variavel.eq('Mensalidades_Em_Dia') & inter.estado.eq('Nao')) |
                (inter.variavel.eq('Aprovacoes_2Sem') & inter.estado.eq('Alto'))]
    labels = [f'{r.rede}\n{r.variavel}={r.estado}' for r in sub.itertuples()]
    col = ['P_Evadido_observar' if 'Mensal' in l else 'P_Graduado_observar' for l in labels]
    colm = [c.replace('observar', 'intervir') for c in col]
    obs = [sub.iloc[i][c] for i, c in enumerate(col)]
    do = [sub.iloc[i][c] for i, c in enumerate(colm)]
    x = np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(x - 0.2, obs, 0.4, color='#8d99ae', label='observar  P(Y | X = x)')
    ax.bar(x + 0.2, do, 0.4, color='#264653', label='intervir  P(Y | do(X = x))')
    ax.set_xticks(x, labels, fontsize=7.5)
    ax.set_ylabel('P(Evadido) ou P(Graduado)')
    for i, l in enumerate(labels):
        ax.text(i, 1.02, 'Y = Evadido' if 'Mensal' in l else 'Y = Graduado', ha='center', fontsize=7)
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0, -0.18), ncol=2)
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, name)
    return fig


# ----------------------------------------------------------------------------
def run_part5():
    df, states, hc, elic = load_networks()
    ve = VariableElimination(hc)
    idx = choose_case(df)
    evidence = case_evidence(df, idx)
    prior = posterior(ve, {})

    roles = blanket_roles(hc)
    dsep, post, post_mb = check_blanket(hc, df, evidence)
    assert all(np.isclose(post[c], post_mb[c]) for c in CLASSES)
    assert not dsep.d_conectada_ao_alvo_dado_blanket.any()

    factors = factor_decomposition(hc, evidence)
    assert all(np.isclose(factors.iloc[-1][c], post[c]) for c in CLASSES)
    loo = leave_one_out(ve, evidence)
    sens = state_sensitivity(ve, hc, states, evidence)
    changes = minimal_changes(ve, hc, states, evidence)

    perfil_post = posterior(ve, PERFIL_P3)
    paths = active_paths(hc, PERFIL_P3)
    perfil_loo = leave_one_out(ve, PERFIL_P3)

    inter = interventions(df, hc, elic)
    reversiveis = reversible_edges_near_target(hc)
    texto = natural_language(idx, evidence, post, factors, loo, changes, prior)

    caso = pd.DataFrame([{'indice': idx, **df.loc[idx].to_dict(),
                          **{f'P({c})': post[c] for c in CLASSES}}])
    for data, fname in [(caso, 'explic_caso.csv'), (roles, 'explic_markov_blanket.csv'),
                        (dsep, 'explic_d_separacao.csv'), (factors, 'explic_fatores.csv'),
                        (loo, 'explic_leave_one_out.csv'), (sens, 'explic_sensibilidade.csv'),
                        (changes, 'explic_mudanca_minima.csv'), (paths, 'explic_caminhos.csv'),
                        (inter, 'explic_intervencoes.csv')]:
        data.to_csv(DATA_DIR / fname, index=False)
    (DATA_DIR / 'explic_texto.txt').write_text(texto, encoding='utf-8')

    plot_blanket(hc, roles); plot_factors(factors)
    plot_sensitivity(sens, post[ALVO_CLASSE]); plot_interventions(inter)
    plt.close('all')

    return dict(df=df, model=hc, elic=elic, idx=idx, evidence=evidence, prior=prior, post=post,
                post_mb=post_mb, roles=roles, dsep=dsep, factors=factors, loo=loo, sens=sens,
                changes=changes, perfil_post=perfil_post, paths=paths, perfil_loo=perfil_loo,
                inter=inter, reversiveis=reversiveis, texto=texto)


if __name__ == '__main__':
    r = run_part5()
    pd.set_option('display.width', 220, 'display.max_colwidth', 120)
    print('Caso:', r['idx'], {k: round(v, 3) for k, v in r['post'].items()})
    print(r['roles'].to_string(index=False), '\n')
    print(r['factors'].round(3).to_string(index=False), '\n')
    print(r['loo'].round(3).to_string(index=False), '\n')
    print(r['changes'].head(10).round(3).to_string(index=False), '\n')
    print('Perfil P3:', {k: round(v, 3) for k, v in r['perfil_post'].items()})
    print(r['perfil_loo'].round(3).to_string(index=False))
    print(r['paths'][r['paths'].ativo].to_string(index=False), '\n')
    print(r['inter'].round(3).to_string(index=False))
    print('Arestas reversíveis ligadas ao alvo:', r['reversiveis'], '\n')
    print(r['texto'])
