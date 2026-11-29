"""
Trabalho Prático III - Redes Bayesianas (Fundamentos de Inteligência Artificial - UFMG)
Parte 1: Exploração, Auditoria, Discretização por Quantis, Codificação e Seleção de Variáveis.

Dataset: Predict Students' Dropout and Academic Success (UCI ID 697)
Fonte: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
"""

from __future__ import annotations

import os
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/697/"
    "predict+students+dropout+and+academic+success.zip"
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
FIG_DIR = ROOT_DIR / "figures"
LATEX_FIG_DIR = ROOT_DIR / "latex" / "figures"


def ensure_dataset(data_dir: Path = DATA_DIR) -> Path:
    """Garante que o arquivo data.csv do repositório UCI esteja disponível localmente."""
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "data.csv"
    if csv_path.exists():
        return csv_path

    zip_path = data_dir / "dataset_697.zip"
    print(f"Baixando dataset UCI 697 para {zip_path}...")
    urllib.request.urlretrieve(UCI_DATASET_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    return csv_path


def load_raw_data(csv_path: Path) -> pd.DataFrame:
    """Carrega o dataset bruto e remove espaços/tabulações residuais nos nomes das colunas."""
    df = pd.read_csv(csv_path, sep=";")
    df.columns = df.columns.str.strip()
    return df


def audit_data(df: pd.DataFrame) -> dict[str, object]:
    """Audita dimensões, valores ausentes explícitos e códigos implícitos de ausência."""
    explicit_na = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())
    implicit_unknown = {
        "Mother's qualification == 34 (Unknown)": int((df["Mother's qualification"] == 34).sum()),
        "Father's qualification == 34 (Unknown)": int((df["Father's qualification"] == 34).sum()),
        "Mother's occupation == 99 (blank)": int((df["Mother's occupation"] == 99).sum()),
        "Father's occupation == 99 (blank)": int((df["Father's occupation"] == 99).sum()),
    }
    return {
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
        "explicit_na": explicit_na,
        "duplicates": duplicates,
        "implicit_unknown": implicit_unknown,
        "target_counts": df["Target"].value_counts().to_dict(),
    }


def _map_course_area(code: int) -> str:
    """Agrupa os 17 cursos da base em 4 áreas acadêmicas macro."""
    if code in {9500, 9085, 9556}:
        return "Saude"
    if code in {9119, 33, 9003, 9130}:
        return "Engenharia_Agrarias"
    if code in {9147, 9991, 9254, 9670}:
        return "Gestao_Negocios"
    return "Comunicacao_Artes_Educacao"


def _map_application_mode(code: int) -> str:
    """Agrupa os 18 modos de ingresso em 4 categorias semânticas."""
    if code in {1, 17, 18}:
        return "Contingente_Geral"
    if code == 39:
        return "Maiores_23"
    if code in {7, 42, 43, 51, 57}:
        return "Transferencia_Mudanca"
    return "Especial_Diploma_Outro"


def _map_parent_qualification(code: int) -> str:
    """Agrupa escolaridade parental em 4 níveis (preservando código 34 como Desconhecido)."""
    if code == 34:
        return "Desconhecido"
    if code in {11, 19, 26, 29, 30, 35, 36, 37, 38}:
        return "Basico"
    if code in {1, 9, 10, 12, 13, 14, 15, 18, 20, 22, 25, 27, 31, 33, 39, 42}:
        return "Secundario_Tecnico"
    return "Superior"


def _map_previous_qualification(code: int) -> str:
    """Agrupa a qualificação prévia do estudante em 3 níveis."""
    if code == 1:
        return "Secundario"
    if code in {9, 10, 12, 14, 15, 19, 38}:
        return "Basico_Incompleto"
    return "Superior_Tecnico"


def _map_marital_status(code: int) -> str:
    """Agrupa estado civil em 3 categorias para evitar esparsidade nas CPTs."""
    if code == 1:
        return "Solteiro"
    if code in {2, 5}:
        return "Casado_Uniao"
    return "Divorciado_Viuvo"


def _map_application_order(order: int) -> str:
    """Agrupa ordem de preferência do curso na candidatura."""
    if order <= 1:
        return "Primeira_Opcao"
    if order <= 3:
        return "Segunda_Terceira"
    return "Quarta_ou_Mais"


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Codifica variáveis binárias e agrupa categóricas de alta cardinalidade."""
    out = pd.DataFrame(index=df.index)

    binary_yes_no = {0: "Nao", 1: "Sim"}
    out["Deslocado"] = df["Displaced"].map(binary_yes_no)
    out["Devedor"] = df["Debtor"].map(binary_yes_no)
    out["Mensalidades_Em_Dia"] = df["Tuition fees up to date"].map(binary_yes_no)
    out["Bolsista"] = df["Scholarship holder"].map(binary_yes_no)
    out["Necessidades_Especiais"] = df["Educational special needs"].map(binary_yes_no)
    out["Internacional"] = df["International"].map(binary_yes_no)
    out["Genero"] = df["Gender"].map({0: "Feminino", 1: "Masculino"})
    out["Turno"] = df["Daytime/evening attendance"].map({0: "Noturno", 1: "Diurno"})

    out["Area_Curso"] = df["Course"].map(_map_course_area)
    out["Modo_Ingresso"] = df["Application mode"].map(_map_application_mode)
    out["Ordem_Opcao"] = df["Application order"].map(_map_application_order)
    out["Estado_Civil"] = df["Marital status"].map(_map_marital_status)
    out["Qualificacao_Previa"] = df["Previous qualification"].map(_map_previous_qualification)
    out["Escolaridade_Mae"] = df["Mother's qualification"].map(_map_parent_qualification)
    out["Escolaridade_Pai"] = df["Father's qualification"].map(_map_parent_qualification)

    out["Situacao_Final"] = df["Target"].map({
        "Dropout": "Evadido",
        "Enrolled": "Matriculado",
        "Graduate": "Graduado",
    })
    return out


def discretize_continuous_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Discretiza variáveis contínuas/numéricas em 3 faixas por quantis (tercis: Baixo, Medio, Alto).
    Retorna o DataFrame discretizado e uma tabela resumo com os limites dos quantis.
    """
    continuous_mapping = {
        "Previous qualification (grade)": "Nota_Qualif_Previa",
        "Admission grade": "Nota_Admissao",
        "Age at enrollment": "Faixa_Etaria",
        "Curricular units 1st sem (approved)": "Aprovacoes_1Sem",
        "Curricular units 1st sem (grade)": "Nota_1Sem",
        "Curricular units 2nd sem (approved)": "Aprovacoes_2Sem",
        "Curricular units 2nd sem (grade)": "Nota_2Sem",
        "Unemployment rate": "Taxa_Desemprego",
        "Inflation rate": "Taxa_Inflacao",
        "GDP": "PIB",
    }

    labels_by_col = {
        "Age at enrollment": ["Jovem", "Jovem_Adulto", "Adulto"],
    }

    disc_df = pd.DataFrame(index=df.index)
    summary_rows: list[dict[str, object]] = []

    for orig_col, clean_col in continuous_mapping.items():
        labels = labels_by_col.get(orig_col, ["Baixo", "Medio", "Alto"])
        binned, edges = pd.qcut(
            df[orig_col],
            q=3,
            labels=labels,
            retbins=True,
            duplicates="drop",
        )
        disc_df[clean_col] = binned.astype(str)
        counts = binned.value_counts().to_dict()
        summary_rows.append(
            {
                "variavel_original": orig_col,
                "variavel_discretizada": clean_col,
                "min": round(float(edges[0]), 2),
                "q33": round(float(edges[1]), 2),
                "q67": round(float(edges[2]), 2),
                "max": round(float(edges[3]), 2),
                "faixa_1": f"{labels[0]} ({counts.get(labels[0], 0)})",
                "faixa_2": f"{labels[1]} ({counts.get(labels[1], 0)})",
                "faixa_3": f"{labels[2]} ({counts.get(labels[2], 0)})",
            }
        )

    return disc_df, pd.DataFrame(summary_rows)


def compute_mutual_information(df_processed: pd.DataFrame, target_col: str = "Situacao_Final") -> pd.DataFrame:
    """Calcula a Informação Mútua entre cada atributo discreto e a variável-alvo."""
    features = [c for c in df_processed.columns if c != target_col]
    encoded = pd.DataFrame(index=df_processed.index)
    for col in features:
        encoded[col] = df_processed[col].astype("category").cat.codes
    y = df_processed[target_col].astype("category").cat.codes

    mi_scores = mutual_info_classif(encoded, y, discrete_features=True, random_state=42)
    mi_df = (
        pd.DataFrame({"variavel": features, "informacao_mutua": mi_scores})
        .sort_values("informacao_mutua", ascending=False)
        .reset_index(drop=True)
    )
    return mi_df


def select_bn_variables(df_processed: pd.DataFrame) -> pd.DataFrame:
    """
    Seleciona um subconjunto parcimonioso e balanceado de variáveis para a Rede Bayesiana:
    - Remove variáveis quase constantes (Internacional ~97.5% Não, Necessidades_Especiais ~98.8% Não)
    - Evita redundância excessiva mantendo variáveis demográficas, socioeconômicas, financeiras,
      de ingresso, desempenho acadêmico (1º e 2º semestres) e contexto macroeconômico.
    """
    selected_cols = [
        "Faixa_Etaria",
        "Genero",
        "Deslocado",
        "Escolaridade_Mae",
        "Area_Curso",
        "Turno",
        "Modo_Ingresso",
        "Nota_Admissao",
        "Bolsista",
        "Devedor",
        "Mensalidades_Em_Dia",
        "Aprovacoes_1Sem",
        "Nota_1Sem",
        "Aprovacoes_2Sem",
        "Nota_2Sem",
        "Taxa_Desemprego",
        "Situacao_Final",
    ]
    return df_processed[selected_cols].copy()


def generate_exploratory_plots(
    raw_df: pd.DataFrame,
    proc_df: pd.DataFrame,
    mi_df: pd.DataFrame,
    output_dirs: list[Path],
) -> None:
    """Gera e salva os gráficos exploratórios da Parte 1 em alta resolução."""
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#444444"})

    # 1. Distribuição da variável alvo
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    counts = proc_df["Situacao_Final"].value_counts().reindex(["Graduado", "Evadido", "Matriculado"])
    colors = ["#2a9d8f", "#e76f51", "#e9c46a"]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="#222222", linewidth=0.8)
    total = counts.sum()
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 45,
            f"{val} ({val / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylim(0, counts.max() * 1.16)
    ax.set_ylabel("Número de Estudantes")
    ax.set_title("Distribuição da Variável-Alvo (Situação Final)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    for out_dir in output_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "distribuicao_target.png", dpi=300)
    plt.close(fig)

    # 2. Exemplo de discretização por quantis (4 variáveis contínuas representativas)
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.2))
    sample_vars = [
        ("Admission grade", "Nota de Admissão"),
        ("Age at enrollment", "Idade na Matrícula"),
        ("Curricular units 1st sem (grade)", "Média de Notas (1º Semestre)"),
        ("Curricular units 2nd sem (approved)", "Unidades Aprovadas (2º Semestre)"),
    ]
    for ax, (col, title) in zip(axes.flat, sample_vars):
        series = raw_df[col]
        q33, q67 = series.quantile([1 / 3, 2 / 3]).values
        ax.hist(series, bins=25, color="#457b9d", alpha=0.82, edgecolor="white")
        ax.axvline(q33, color="#d62828", linestyle="--", linewidth=1.6, label=f"Q33 = {q33:.2f}")
        ax.axvline(q67, color="#f77f00", linestyle="-.", linewidth=1.6, label=f"Q67 = {q67:.2f}")
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel("Frequência")
        ax.legend(fontsize=8.5, frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.suptitle("Discretização em Três Faixas por Quantis (Tercis)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    for out_dir in output_dirs:
        fig.savefig(out_dir / "discretizacao_quantis.png", dpi=300)
    plt.close(fig)

    # 3. Ranking de Informação Mútua
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    top_mi = mi_df.sort_values("informacao_mutua", ascending=True)
    ax.barh(top_mi["variavel"], top_mi["informacao_mutua"], color="#264653", edgecolor="#111111", linewidth=0.5)
    ax.set_xlabel("Informação Mútua com Situação Final (nats)")
    ax.set_title("Relevância das Variáveis Pré-processadas (Informação Mútua)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    for out_dir in output_dirs:
        fig.savefig(out_dir / "informacao_mutua_features.png", dpi=300)
    plt.close(fig)


def run_part1() -> None:
    """Executa todo o pipeline da Parte 1 e salva os artefatos processados."""
    csv_path = ensure_dataset()
    raw_df = load_raw_data(csv_path)

    audit = audit_data(raw_df)
    print("=== AUDITORIA INICIAL ===")
    print(f"Instâncias: {audit['n_rows']} | Colunas: {audit['n_cols']}")
    print(f"Valores ausentes explícitos (NaN): {audit['explicit_na']}")
    print(f"Linhas duplicadas: {audit['duplicates']}")
    print("Códigos implícitos de desconhecimento/branco:", audit["implicit_unknown"])
    print("Distribuição do Target:", audit["target_counts"])

    cat_df = encode_categorical_features(raw_df)
    disc_df, disc_summary = discretize_continuous_features(raw_df)

    processed_full = pd.concat([cat_df.drop(columns=["Situacao_Final"]), disc_df, cat_df[["Situacao_Final"]]], axis=1)
    mi_df = compute_mutual_information(processed_full)
    processed_bn = select_bn_variables(processed_full)

    processed_full.to_csv(DATA_DIR / "processed_full.csv", index=False)
    processed_bn.to_csv(DATA_DIR / "processed_bn.csv", index=False)
    disc_summary.to_csv(DATA_DIR / "resumo_discretizacao.csv", index=False)
    mi_df.to_csv(DATA_DIR / "ranking_informacao_mutua.csv", index=False)

    generate_exploratory_plots(raw_df, processed_full, mi_df, [FIG_DIR, LATEX_FIG_DIR])

    print("\n=== RESUMO DA DISCRETIZAÇÃO (3 QUANTIS) ===")
    print(disc_summary.to_string(index=False))
    print("\n=== TOP 12 VARIÁVEIS POR INFORMAÇÃO MÚTUA ===")
    print(mi_df.head(12).to_string(index=False))
    print(f"\nDataset para Rede Bayesiana salvo em: {DATA_DIR / 'processed_bn.csv'} (shape={processed_bn.shape})")


if __name__ == "__main__":
    run_part1()
