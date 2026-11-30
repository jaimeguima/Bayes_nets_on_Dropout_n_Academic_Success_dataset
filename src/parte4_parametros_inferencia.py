"""TP III — Tarefa 4: estimação de parâmetros (CPTs) e inferência.

Executar: python src/parte4_parametros_inferencia.py

Estrutura usada: o DAG do Hill-Climbing registrado em data/comparacao_arestas.csv,
que é o mesmo da Tabela de métricas do relatório (BIC = -54.894,71; 253 parâmetros).

Saídas:
    data/comparacao_estimadores.csv   -> log-verossimilhança em validação cruzada (MLE x BDeu)
    data/configuracoes_pais.csv       -> nº de registros por configuração de pais (menor por nó)
    data/inferencia_cenarios.csv      -> tabela principal (priori x perguntas 1-3)
    data/inferencia_pergunta1.csv     -> decomposição das evidências da pergunta 1
    data/inferencia_pergunta2.csv     -> bolsista x turno x escolaridade da mãe
    data/inferencia_pergunta3.csv     -> perfil não tradicional com e sem fatores de proteção
    data/inferencia_diagnostica.csv   -> P(variável | Situacao_Final) para as variáveis do blanket
    data/acuracia_validacao.csv       -> acurácia por fold ao prever Situacao_Final
    figures/*.png (copiadas para latex/figures)
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pgmpy.base import DAG
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.parameter_estimator import DiscreteBayesianEstimator, DiscreteMLE
from pgmpy.structure_score import BIC
from sklearn.model_selection import KFold

warnings.filterwarnings('ignore', category=FutureWarning)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / 'data'
FIG_DIR = ROOT_DIR / 'figures'
LATEX_FIG_DIR = ROOT_DIR / 'latex' / 'figures'

TARGET = 'Situacao_Final'
CLASSES = ['Graduado', 'Evadido', 'Matriculado']
BIC_REFERENCIA = -54894.7070044723
SEED = 42
ESS_CANDIDATOS = [1, 5, 10, 20, 50]


# ----------------------------------------------------------------------------
# Dados e estrutura
# ----------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / 'processed_bn.csv')
    assert df.shape == (4424, 17) and not df.isna().any().any()
    return df


def state_names(df: pd.DataFrame) -> dict[str, list[str]]:
    """Fixa os estados de cada variável, para que folds sem algum estado não alterem as CPTs."""
    return {c: sorted(df[c].unique()) for c in df.columns}


def load_hc_edges(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Arestas do Hill-Climbing da execução de referência e conferência pelo BIC."""
    details = pd.read_csv(DATA_DIR / 'comparacao_arestas.csv')
    rows = details[details.comparacao.eq('Elicitado x HC')].aprendida
    edges = [tuple(s.split(' -> ')) for s in rows if ' -> ' in s]
    dag = DAG()
    dag.add_nodes_from(df.columns)
    dag.add_edges_from(edges)
    bic = BIC(df).score(dag)
    if not np.isclose(bic, BIC_REFERENCIA):
        raise ValueError(f'DAG diferente da execução de referência (BIC {bic:.2f}).')
    return edges


def build_model(df: pd.DataFrame, edges, estimator) -> DiscreteBayesianNetwork:
    model = DiscreteBayesianNetwork(edges)
    model.add_nodes_from(df.columns)
    model = model.fit(df, estimator=estimator)
    model.check_model()
    return model


def mle(states):
    return DiscreteMLE(state_names=states)


def bdeu(states, ess):
    return DiscreteBayesianEstimator(state_names=states, prior_type='BDeu',
                                     equivalent_sample_size=ess)


# ----------------------------------------------------------------------------
# Estimação de parâmetros
# ----------------------------------------------------------------------------
def log_likelihood(model, data: pd.DataFrame) -> np.ndarray:
    """log P(x) de cada linha, somando log P(X_i | Pa(X_i)) sobre as CPTs."""
    total = np.zeros(len(data))
    for cpd in model.get_cpds():
        idx = tuple(data[v].map({s: i for i, s in enumerate(cpd.state_names[v])}).to_numpy()
                    for v in cpd.variables)
        with np.errstate(divide='ignore'):
            total += np.log(cpd.values[idx])
    return total


def parent_configurations(model, df: pd.DataFrame, states) -> pd.DataFrame:
    rows = []
    for node in df.columns:
        parents = sorted(model.get_parents(node))
        if not parents:
            continue
        counts = df.groupby(parents).size()
        rows.append(dict(no=node, pais=', '.join(parents),
                         configuracoes=int(np.prod([len(states[p]) for p in parents])),
                         configuracoes_observadas=len(counts),
                         menor_contagem=int(counts.min()),
                         configuracao_mais_rara=' / '.join(np.atleast_1d(counts.idxmin()))))
    return pd.DataFrame(rows).sort_values('menor_contagem').reset_index(drop=True)


def compare_estimators(df, edges, states, folds=5) -> pd.DataFrame:
    """Log-verossimilhança média por registro em validação cruzada (dados não vistos)."""
    candidatos = [('MLE', None)] + [(f'BDeu (ESS={e})', e) for e in ESS_CANDIDATOS]
    kf = KFold(folds, shuffle=True, random_state=SEED)
    rows = []
    for nome, ess in candidatos:
        ll, zeros = [], 0
        for tr, te in kf.split(df):
            est = mle(states) if ess is None else bdeu(states, ess)
            m = build_model(df.iloc[tr], edges, est)
            l = log_likelihood(m, df.iloc[te])
            zeros += int(np.isinf(l).sum())
            ll.append(l.mean())
        finitos = [x for x in ll if np.isfinite(x)]
        rows.append(dict(estimador=nome, ess=ess,
                         loglik_medio=np.mean(ll),
                         loglik_medio_sem_zeros=np.mean(finitos) if finitos else np.nan,
                         registros_teste_prob_zero=zeros))
    return pd.DataFrame(rows)


def choose_ess(comparison: pd.DataFrame) -> int:
    bayes = comparison.dropna(subset=['ess'])
    return int(bayes.loc[bayes.loglik_medio.idxmax(), 'ess'])


def cpd_table(model, node: str) -> pd.DataFrame:
    """CPT em formato de tabela: uma linha por configuração dos pais."""
    cpd = model.get_cpds(node)
    parents = cpd.variables[1:]
    values = cpd.values.reshape(cpd.cardinality[0], -1).T
    index = pd.MultiIndex.from_product([cpd.state_names[p] for p in parents], names=parents)
    return pd.DataFrame(values, index=index, columns=cpd.state_names[node])


# ----------------------------------------------------------------------------
# Inferência
# ----------------------------------------------------------------------------
def query(ve, df, evidence: dict, label: str = '') -> dict:
    """Posterior de Situacao_Final pela rede e frequência observada no mesmo subgrupo."""
    f = ve.query([TARGET], evidence=evidence or None, show_progress=False)
    post = dict(zip(f.state_names[TARGET], f.values))
    mask = np.ones(len(df), dtype=bool)
    for k, v in evidence.items():
        mask &= df[k].eq(v).to_numpy()
    freq = df.loc[mask, TARGET].value_counts(normalize=True)
    row = {'cenario': label, 'evidencia': ', '.join(f'{k}={v}' for k, v in evidence.items()) or '(nenhuma)'}
    row.update({f'P({c})': post[c] for c in CLASSES})
    row['n_registros'] = int(mask.sum())
    row.update({f'freq({c})': freq.get(c, 0.0) if mask.any() else np.nan for c in CLASSES})
    return row


def question1(ve, df) -> pd.DataFrame:
    cenarios = [
        ('Priori', {}),
        ('Só mensalidades atrasadas', {'Mensalidades_Em_Dia': 'Nao'}),
        ('Só desempenho baixo no 1º sem.', {'Aprovacoes_1Sem': 'Baixo', 'Nota_1Sem': 'Baixo'}),
        ('Pergunta 1 (todas)', {'Mensalidades_Em_Dia': 'Nao', 'Aprovacoes_1Sem': 'Baixo',
                                'Nota_1Sem': 'Baixo'}),
    ]
    return pd.DataFrame([query(ve, df, ev, nome) for nome, ev in cenarios])


def question2(ve, df, states) -> pd.DataFrame:
    rows = []
    for turno in states['Turno']:
        for esc in states['Escolaridade_Mae']:
            for bolsista in ['Nao', 'Sim']:
                ev = {'Bolsista': bolsista, 'Turno': turno, 'Escolaridade_Mae': esc}
                r = query(ve, df, ev)
                rows.append(dict(Turno=turno, Escolaridade_Mae=esc, Bolsista=bolsista,
                                 P_Graduado=r['P(Graduado)'], n_registros=r['n_registros'],
                                 freq_Graduado=r['freq(Graduado)']))
    long = pd.DataFrame(rows)
    wide = long.pivot_table(index=['Turno', 'Escolaridade_Mae'], columns='Bolsista',
                            values=['P_Graduado', 'n_registros', 'freq_Graduado'])
    wide.columns = [f'{a}_{b}' for a, b in wide.columns]
    wide['diferenca_pp'] = 100 * (wide.P_Graduado_Sim - wide.P_Graduado_Nao)
    return wide.reset_index()


def question3(ve, df) -> pd.DataFrame:
    perfil = {'Faixa_Etaria': 'Adulto', 'Modo_Ingresso': 'Maiores_23', 'Turno': 'Noturno'}
    extras = [
        ('Perfil (adulto, Maiores_23, noturno)', {}),
        ('+ mensalidades em dia', {'Mensalidades_Em_Dia': 'Sim'}),
        ('+ aprovações altas no 1º sem.', {'Aprovacoes_1Sem': 'Alto'}),
        ('+ aprovações e nota altas no 1º sem.', {'Aprovacoes_1Sem': 'Alto', 'Nota_1Sem': 'Alto'}),
        ('+ bom 1º sem. e mensalidades em dia', {'Aprovacoes_1Sem': 'Alto', 'Nota_1Sem': 'Alto',
                                                 'Mensalidades_Em_Dia': 'Sim'}),
        ('Contraste: 1º sem. baixo e atrasos', {'Aprovacoes_1Sem': 'Baixo', 'Nota_1Sem': 'Baixo',
                                                'Mensalidades_Em_Dia': 'Nao'}),
    ]
    out = pd.DataFrame([query(ve, df, {**perfil, **ev}, nome) for nome, ev in extras])
    base = out.loc[0, 'P(Evadido)']
    out['reducao_risco_pp'] = 100 * (base - out['P(Evadido)'])
    out['reducao_risco_relativa_%'] = 100 * (1 - out['P(Evadido)'] / base)
    return out


def summary_table(q1, q2, q3) -> pd.DataFrame:
    """Linhas que preenchem a Tabela tab:inferencia_resultados do relatório."""
    p2 = q2.query("Turno == 'Diurno' and Escolaridade_Mae == 'Basico'").iloc[0]
    rows = [q1.iloc[0], q1.iloc[3]]
    rows = [dict(r) for r in rows]
    rows[0]['cenario'], rows[1]['cenario'] = 'Sem evidências (priori)', 'Pergunta 1'
    return pd.concat([
        pd.DataFrame(rows),
        pd.DataFrame([dict(cenario='Pergunta 2 (bolsista, diurno, mãe básico)',
                           evidencia='Bolsista=Sim, Turno=Diurno, Escolaridade_Mae=Basico',
                           **{'P(Graduado)': p2.P_Graduado_Sim})]),
        q3.iloc[[0, 4]].assign(cenario=['Pergunta 3 (perfil)', 'Pergunta 3 (+ fatores de proteção)']),
    ], ignore_index=True)[['cenario', 'evidencia', *[f'P({c})' for c in CLASSES], 'n_registros']]


def complete_summary(ve, df, table) -> pd.DataFrame:
    """Completa as probabilidades das três classes na linha da pergunta 2."""
    ev = {'Bolsista': 'Sim', 'Turno': 'Diurno', 'Escolaridade_Mae': 'Basico'}
    r = query(ve, df, ev)
    for c in CLASSES:
        table.loc[2, f'P({c})'] = r[f'P({c})']
    table.loc[2, 'n_registros'] = r['n_registros']
    return table


def diagnostic_queries(ve, model) -> pd.DataFrame:
    """Inferência no sentido contrário: perfil esperado das variáveis do blanket dado o desfecho."""
    rows = []
    for var in sorted(model.get_markov_blanket(TARGET)):
        for classe in CLASSES:
            f = ve.query([var], evidence={TARGET: classe}, show_progress=False)
            for estado, p in zip(f.state_names[var], f.values):
                rows.append(dict(variavel=var, Situacao_Final=classe, estado=estado, prob=p))
    return pd.DataFrame(rows)


def predict_target(model, data: pd.DataFrame) -> pd.Series:
    """Classe de maior posterior usando todas as variáveis menos o alvo.

    Pela d-separação, só o Markov blanket importa; agrupar por ele evita consultas repetidas.
    """
    ve = VariableElimination(model)
    blanket = sorted(model.get_markov_blanket(TARGET))
    pred = pd.Series(index=data.index, dtype=object)
    for key, group in data.groupby(blanket):
        f = ve.query([TARGET], evidence=dict(zip(blanket, key)), show_progress=False)
        pred.loc[group.index] = f.state_names[TARGET][int(np.argmax(f.values))]
    return pred


def cross_validated_accuracy(df, edges, states, ess, folds=5) -> pd.DataFrame:
    kf = KFold(folds, shuffle=True, random_state=SEED)
    rows = []
    for i, (tr, te) in enumerate(kf.split(df), start=1):
        train, test = df.iloc[tr], df.iloc[te]
        m = build_model(train, edges, bdeu(states, ess))
        pred = predict_target(m, test)
        majority = train[TARGET].mode()[0]
        rows.append(dict(fold=i, acuracia_rede=(pred == test[TARGET]).mean(),
                         acuracia_classe_majoritaria=(test[TARGET] == majority).mean()))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------
CORES = {'Graduado': '#2a9d8f', 'Evadido': '#e76f51', 'Matriculado': '#8d99ae'}


def save(fig, name):
    for folder in (FIG_DIR, LATEX_FIG_DIR):
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / name, dpi=300, bbox_inches='tight')


def plot_scenarios(table: pd.DataFrame, name='inferencia_cenarios.png'):
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(table) + 1.2))
    left = np.zeros(len(table))
    for c in CLASSES:
        vals = table[f'P({c})'].to_numpy()
        ax.barh(table.cenario, vals, left=left, color=CORES[c], label=c)
        for y, (l, v) in enumerate(zip(left, vals)):
            if v > 0.06:
                ax.text(l + v / 2, y, f'{100*v:.0f}%', ha='center', va='center', color='white', fontsize=9)
        left += vals
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel('Probabilidade posterior')
    ax.legend(ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, name)
    return fig


def plot_question2(q2: pd.DataFrame, name='inferencia_pergunta2.png'):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (turno, g) in zip(axes, q2.groupby('Turno')):
        x = np.arange(len(g))
        ax.bar(x - 0.2, g.P_Graduado_Nao, 0.4, color='#bfc5cf', label='Não bolsista')
        ax.bar(x + 0.2, g.P_Graduado_Sim, 0.4, color=CORES['Graduado'], label='Bolsista')
        ax.set_xticks(x, g.Escolaridade_Mae.str.replace('_', '\n'), fontsize=8)
        ax.set_title(f'Turno {turno}'); ax.set_ylim(0, 1)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('P(Graduado | evidências)')
    axes[0].legend(frameon=False)
    save(fig, name)
    return fig


# ----------------------------------------------------------------------------
def run_part4():
    df = load_data()
    states = state_names(df)
    edges = load_hc_edges(df)

    comparison = compare_estimators(df, edges, states)
    ess = choose_ess(comparison)
    model = build_model(df, edges, bdeu(states, ess))
    model_mle = build_model(df, edges, mle(states))
    configs = parent_configurations(model, df, states)

    ve = VariableElimination(model)
    q1, q2, q3 = question1(ve, df), question2(ve, df, states), question3(ve, df)
    table = complete_summary(ve, df, summary_table(q1, q2, q3))
    diag = diagnostic_queries(ve, model)
    acc = cross_validated_accuracy(df, edges, states, ess)

    for data, name in [(comparison, 'comparacao_estimadores.csv'), (configs, 'configuracoes_pais.csv'),
                       (table, 'inferencia_cenarios.csv'), (q1, 'inferencia_pergunta1.csv'),
                       (q2, 'inferencia_pergunta2.csv'), (q3, 'inferencia_pergunta3.csv'),
                       (diag, 'inferencia_diagnostica.csv'), (acc, 'acuracia_validacao.csv')]:
        data.to_csv(DATA_DIR / name, index=False)
    plot_scenarios(table); plot_question2(q2); plt.close('all')

    return dict(df=df, states=states, edges=edges, ess=ess, model=model, model_mle=model_mle,
                comparison=comparison, configs=configs, q1=q1, q2=q2, q3=q3, table=table,
                diag=diag, acc=acc)


if __name__ == '__main__':
    r = run_part4()
    pd.set_option('display.width', 200)
    print(r['comparison'].round(4).to_string(index=False))
    print(f"\nESS escolhido: {r['ess']}\n")
    print(r['table'].round(3).to_string(index=False))
    print('\nAcurácia média:', r['acc'].mean(numeric_only=True).round(3).to_dict())
