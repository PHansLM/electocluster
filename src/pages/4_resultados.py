"""
Pagina 4 - Resultados y reportes.

Lista ejecuciones persistidas, muestra metricas, perfiles y visualizaciones, y
genera reportes comparativos para el Capitulo 8.
"""

import json
import sys
from html import escape
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.evaluation.execution import load_processed_dataset
from src.evaluation.comparability import assess_run_comparability, run_evaluation_summary
from src.evaluation.provenance import sha256_file, stored_dataset_sha256
from src.evaluation.report_generator import ReportGenerator
from src.evaluation.results_manager import ResultsManager
from src.preprocessing.profile_metadata import load_profile_metadata, unverified_profile_metadata
from src.ui import apply_app_shell
from src.utils.constants import PROCESSED_DATA_PATH
from src.visualization.plotly_config import (
    ALGORITHM_COLOR_MAP,
    HEATMAP_PLOT_CONFIG_ES,
    PLOT_CONFIG_ES,
    apply_plotly_theme,
    cluster_color_map,
)
from src.visualization.profile_differences import (
    cluster_difference_summaries,
    difference_heatmap,
    pair_difference_details,
    pair_difference_summaries,
    profile_difference_rows,
)
from src.visualization import (
    PROFILE_METADATA_COLUMNS,
    build_semantic_profile_export,
    cluster_dimension_scores,
    cluster_distribution,
    cluster_profile_distance_matrix,
    cluster_profiles,
    cluster_semantic_profiles,
    feature_display_name,
    interpret_feature_value,
    pca_projection,
    build_pca_projection_png,
    build_run_figures_zip,
    semantic_profile_heatmap,
)


st.set_page_config(page_title="Resultados · ElectoCluster", layout="wide")
apply_app_shell("Resultados")
ACTIVE_THEME = st.context.theme.type

st.title("Resultados y reportes")
st.markdown(
    "Explora ejecuciones guardadas, compara métricas y exporta evidencia "
    "para la redacción del capítulo 8."
)

rm = ResultsManager()
runs = rm.list_runs()

if not runs:
    st.info("Aun no hay ejecuciones guardadas. Ejecuta un algoritmo en la pagina de Ejecucion.")
    st.stop()

runs_df = pd.DataFrame(runs)
runs_df["timestamp"] = pd.to_datetime(runs_df["timestamp"], errors="coerce")


def _format_metric(value, precision: int):
    if value is None:
        return "N/A"
    return f"{value:.{precision}f}"


def _format_detail_value(value) -> str:
    """Convierte valores tecnicos en texto breve para tablas de trazabilidad."""
    if value is None:
        return "No registrado"
    if isinstance(value, bool):
        return "Sí" if value else "No"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(_format_detail_value(item) for item in value)
    return str(value)


def _details_table(details: dict) -> pd.DataFrame:
    """Aplana un diccionario para evitar mostrar JSON crudo en la interfaz."""
    rows = []

    def add_rows(prefix: str, value) -> None:
        if isinstance(value, dict):
            for key, child_value in value.items():
                name = f"{prefix} · {key}" if prefix else str(key)
                add_rows(name, child_value)
            return
        rows.append({"Campo": prefix, "Valor": _format_detail_value(value)})

    add_rows("", details or {})
    return pd.DataFrame(rows, columns=["Campo", "Valor"])


def _comparison_summary_table(report: dict) -> pd.DataFrame:
    """Prepara el resultado comparativo para una lectura directa en pantalla."""
    summary = pd.DataFrame(report.get("summary", []))
    if summary.empty:
        return summary
    columns = [
        "algorithm", "n_clusters", "n_evaluated", "coverage_percentage",
        "n_noise", "silhouette", "davies_bouldin", "calinski_harabasz",
    ]
    return summary[[column for column in columns if column in summary.columns]].rename(
        columns={
            "algorithm": "Algoritmo",
            "n_clusters": "Clusters",
            "n_evaluated": "Registros evaluados",
            "coverage_percentage": "Cobertura (%)",
            "n_noise": "Ruido",
            "silhouette": "Silhouette",
            "davies_bouldin": "Davies-Bouldin",
            "calinski_harabasz": "Calinski-Harabasz",
        }
    )


def _format_run_label(runs_df: pd.DataFrame, run_id: str) -> str:
    row = runs_df[runs_df["run_id"] == run_id].iloc[0]
    timestamp = row["timestamp"]
    stamp = timestamp.strftime("%d/%m/%Y %H:%M") if pd.notna(timestamp) else "sin fecha"
    return f"{row['algorithm']} - {stamp} - {run_id}"


METRIC_SPECS = {
    "silhouette": {
        "label": "Silhouette",
        "precision": 4,
        "direction": "mayor",
        "description": "Mayor es mejor. Rango teorico aproximado: -1 a 1.",
    },
    "davies_bouldin": {
        "label": "Davies-Bouldin",
        "precision": 4,
        "direction": "menor",
        "description": "Menor es mejor. Evalua separacion y compacidad.",
    },
    "calinski_harabasz": {
        "label": "Calinski-Harabasz",
        "precision": 2,
        "direction": "mayor",
        "description": "Mayor es mejor. Suele operar en una escala mucho mas amplia.",
    },
}

SEMANTIC_TYPE_LABELS = {
    "numerico": "Numericas e indices",
    "categorico_ordinal": "Ordinales",
    "categorico_nominal": "Nominales",
    "binario": "Binarias",
}

SEMANTIC_TYPE_ORDER = [
    "numerico",
    "categorico_nominal",
    "categorico_ordinal",
    "binario",
]


def _comparison_label(row: pd.Series) -> str:
    timestamp = row["timestamp"]
    stamp = timestamp.strftime("%d/%m %H:%M") if pd.notna(timestamp) else "sin fecha"
    return f"{row['algorithm']} | {stamp}"


def _dimension_detail(feature_codes: str) -> str:
    codes = [code.strip() for code in str(feature_codes).split(",") if code.strip()]
    return ", ".join(feature_display_name(code) for code in codes)


def _dimension_reading(row: pd.Series) -> str:
    deviation = float(row["deviation"])
    if abs(deviation) < 1e-9:
        direction = "igual a la referencia"
    else:
        direction = "por encima" if deviation > 0 else "por debajo"
    return (
        f"{abs(deviation):.3f} {direction} · grupo {float(row['cluster_value']):.3f} "
        f"frente a {float(row['global_value']):.3f} global"
    )


def _dimension_difference_percentage(row: pd.Series) -> float:
    reference = float(row["global_value"])
    if abs(reference) < 1e-12:
        return float("nan")
    return float(row["deviation"]) / abs(reference) * 100


def _render_feature_explanation_table(feature_rows: pd.DataFrame) -> None:
    """Muestra una referencia común dentro de la tabla sin repetirla por grupo."""
    rows = feature_rows.sort_values("cluster_id")
    rowspan = len(rows)
    body = []
    for index, row in enumerate(rows.itertuples()):
        reference_cell = ""
        if index == 0:
            reference_cell = (
                f"<td rowspan='{rowspan}' class='merged-reference'>"
                f"{escape(str(row.practical_reference))}</td>"
            )
        intensity = float(row.intensity)
        body.append(
            "<tr>"
            f"<td>Grupo {escape(str(row.cluster_id))}</td>"
            f"<td>{escape(str(row.practical_value))}</td>"
            + reference_cell
            + f"<td>{escape(str(row.reading))}</td>"
            + (
                "<td class='intensity-cell'>"
                f"<span>{intensity:.1f}%</span>"
                "<span class='intensity-track'>"
                f"<span style='width:{max(0.0, min(100.0, intensity)):.1f}%'></span>"
                "</span></td>"
            )
            + "</tr>"
        )

    html = """
    <div class="merged-table-wrap">
      <table class="merged-table feature-explanation-table">
        <thead><tr>
          <th>Grupo</th><th>Perfil del grupo</th><th>Referencia común</th>
          <th>Diferencia</th><th>Intensidad</th>
        </tr></thead>
        <tbody>{body}</tbody>
      </table>
    </div>
    {styles}
    """.format(body="".join(body), styles=_merged_table_styles())
    st.markdown(html, unsafe_allow_html=True)


def _render_dimension_section_table(dimension_rows: pd.DataFrame) -> None:
    """Muestra una dimensión manteniendo su referencia global como celda fusionada."""
    rows = dimension_rows.sort_values("cluster_id")
    rowspan = len(rows)
    body = []
    for index, row in enumerate(rows.itertuples()):
        reference_cell = ""
        if index == 0:
            reference_cell = (
                f"<td rowspan='{rowspan}' class='merged-reference number'>"
                f"{float(row.global_value):.3f}</td>"
            )
        percentage = float(row.difference_percentage)
        percentage_text = (
            "N/A" if not np.isfinite(percentage) else f"{percentage:+.1f}%"
        )
        body.append(
            "<tr>"
            f"<td>Grupo {escape(str(row.cluster))}</td>"
            + reference_cell
            + f"<td class='number'>{float(row.cluster_value):.3f}</td>"
            + (
                "<td class='number difference'>"
                f"{float(row.deviation):+.3f} <span>({escape(percentage_text)})</span>"
                "</td>"
            )
            + "</tr>"
        )

    html = """
    <div class="merged-table-wrap">
      <table class="merged-table dimension-section-table">
        <thead><tr>
          <th>Grupo</th><th>Referencia global</th>
          <th>Valor del grupo</th><th>Diferencia</th>
        </tr></thead>
        <tbody>{body}</tbody>
      </table>
    </div>
    {styles}
    """.format(body="".join(body), styles=_merged_table_styles())
    st.markdown(html, unsafe_allow_html=True)


def _merged_table_styles() -> str:
    return """
    <style>
      .merged-table-wrap {
        overflow-x: auto;
        border: 1px solid color-mix(in srgb, var(--text-color) 18%, transparent);
        border-radius: 8px;
        background: var(--background-color);
      }
      .merged-table {
        width: 100%; border-collapse: collapse; table-layout: fixed;
        font-size: 0.86rem;
      }
      .merged-table th {
        padding: 8px; text-align: left;
        background: var(--secondary-background-color); color: var(--text-color);
        border-bottom: 1px solid color-mix(in srgb, var(--text-color) 22%, transparent);
      }
      .merged-table td {
        padding: 8px; vertical-align: middle;
        border-bottom: 1px solid color-mix(in srgb, var(--text-color) 12%, transparent);
        border-right: 1px solid color-mix(in srgb, var(--text-color) 10%, transparent);
      }
      .merged-table tbody tr:nth-child(even) td:not([rowspan]) {
        background: color-mix(in srgb, var(--secondary-background-color) 45%, transparent);
      }
      .merged-table .merged-reference {
        vertical-align: top; padding-top: 11px; font-weight: 600;
        background: color-mix(in srgb, var(--secondary-background-color) 72%, transparent);
      }
      .merged-table .number {
        text-align: right; font-variant-numeric: tabular-nums;
      }
      .merged-table .difference { white-space: nowrap; }
      .merged-table .difference span { opacity: 0.72; }
      .feature-explanation-table th:nth-child(1) { width: 9%; }
      .feature-explanation-table th:nth-child(2) { width: 20%; }
      .feature-explanation-table th:nth-child(3) { width: 20%; }
      .feature-explanation-table th:nth-child(4) { width: 36%; }
      .feature-explanation-table th:nth-child(5) { width: 15%; }
      .dimension-section-table th { width: 25%; }
      .intensity-cell { font-variant-numeric: tabular-nums; }
      .intensity-track {
        display: block; height: 5px; margin-top: 5px; overflow: hidden;
        border-radius: 999px;
        background: color-mix(in srgb, var(--text-color) 12%, transparent);
      }
      .intensity-track > span {
        display: block; height: 100%; border-radius: inherit;
        background: var(--primary-color);
      }
    </style>
    """


def _format_profile_raw(value) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(numeric - round(numeric)) < 1e-9:
        return str(int(round(numeric)))
    return f"{numeric:.4f}"


def _format_profile_metadata(column: str, value) -> str:
    if column == "percentage":
        return f"{float(value):.2f}%"
    if column in {"cluster", "size"}:
        return str(int(value))
    return str(value)


def _render_profiles_table(profiles: pd.DataFrame, feature_metadata=None):
    columns = profiles.columns.tolist()
    header_cells = []
    for column in columns:
        label = column if column in PROFILE_METADATA_COLUMNS else feature_display_name(column)
        css_class = " class='profile-meta-header'" if column in PROFILE_METADATA_COLUMNS else ""
        header_cells.append(f"<th{css_class}>{escape(str(label))}</th>")

    body_rows = []
    for _, row in profiles.iterrows():
        cells = []
        for column in columns:
            value = row[column]
            if column in PROFILE_METADATA_COLUMNS:
                cells.append(f"<td class='profile-meta'>{escape(_format_profile_metadata(column, value))}</td>")
                continue

            interpretation = interpret_feature_value(column, value, feature_metadata)
            raw_value = _format_profile_raw(interpretation.raw_value)
            cells.append(
                "<td>"
                f"<div class='profile-meaning'>{escape(interpretation.text)}</div>"
                f"<div class='profile-raw'>({escape(raw_value)})</div>"
                "</td>"
            )
        body_rows.append("<tr>" + "".join(cells) + "</tr>")

    html = """
    <div class="profile-table-wrap">
      <table class="profile-table">
        <thead>
          <tr>{headers}</tr>
        </thead>
        <tbody>
          {rows}
        </tbody>
      </table>
    </div>
    <style>
      .profile-table-wrap {{
        overflow-x: auto;
        border: 1px solid color-mix(in srgb, var(--text-color) 18%, transparent);
        border-radius: 8px;
        background: var(--background-color);
      }}
      .profile-table {{
        width: max-content;
        min-width: 100%;
        border-collapse: collapse;
        font-size: 0.84rem;
      }}
      .profile-table th {{
        position: sticky;
        top: 0;
        z-index: 2;
        text-align: left;
        padding: 9px 10px;
        border-bottom: 1px solid color-mix(in srgb, var(--text-color) 22%, transparent);
        background: var(--secondary-background-color);
        color: var(--text-color);
        white-space: nowrap;
      }}
      .profile-table td {{
        min-width: 145px;
        max-width: 230px;
        vertical-align: top;
        padding: 9px 10px;
        border-bottom: 1px solid color-mix(in srgb, var(--text-color) 12%, transparent);
        border-right: 1px solid color-mix(in srgb, var(--text-color) 10%, transparent);
      }}
      .profile-table tbody tr:nth-child(odd) td {{
        background: var(--background-color);
      }}
      .profile-table tbody tr:nth-child(even) td {{
        background: color-mix(in srgb, var(--secondary-background-color) 55%, transparent);
      }}
      .profile-table th:first-child,
      .profile-table td:first-child {{
        position: sticky;
        left: 0;
      }}
      .profile-table th:first-child {{
        z-index: 3;
      }}
      .profile-table td:first-child {{
        z-index: 1;
      }}
      .profile-table tbody tr:last-child td {{
        border-bottom: none;
      }}
      .profile-meta-header {{
        text-align: right !important;
      }}
      .profile-meta {{
        min-width: 70px !important;
        text-align: right;
        color: var(--text-color);
        font-variant-numeric: tabular-nums;
        font-weight: 620;
      }}
      .profile-table td:first-child {{
        text-align: center;
        color: var(--text-color);
      }}
      .profile-meaning {{
        color: var(--text-color);
        font-weight: 520;
        line-height: 1.4;
      }}
      .profile-raw {{
        margin-top: 0.25rem;
        color: color-mix(in srgb, var(--text-color) 64%, transparent);
        font-size: 0.78rem;
        line-height: 1.35;
      }}
    </style>
    """.format(headers="".join(header_cells), rows="".join(body_rows))
    st.markdown(html, unsafe_allow_html=True)


def _descriptive_profiles_export(profiles: pd.DataFrame, feature_metadata=None) -> pd.DataFrame:
    """Replica en CSV la lectura descriptiva de la tabla de perfiles."""
    export = pd.DataFrame(index=profiles.index)
    for column in profiles.columns:
        if column in PROFILE_METADATA_COLUMNS:
            labels = {
                "cluster": "Cluster",
                "size": "Registros",
                "percentage": "Porcentaje",
            }
            export[labels.get(column, column)] = profiles[column].map(
                lambda value: _format_profile_metadata(column, value)
            )
            continue

        export[feature_display_name(column)] = profiles[column].map(
            lambda value: (
                f"{interpret_feature_value(column, value, feature_metadata).text} "
                f"({_format_profile_raw(interpret_feature_value(column, value, feature_metadata).raw_value)})"
            )
        )
    return export


def _top_features_display(top_features: pd.DataFrame) -> pd.DataFrame:
    if top_features.empty:
        return top_features
    display = top_features[
        [
            "cluster",
            "rank",
            "feature_name",
            "cluster_interpretation",
            "global_interpretation",
            "deviation",
        ]
    ].copy()
    display = display.rename(columns={
        "cluster": "cluster",
        "rank": "orden",
        "feature_name": "variable",
        "cluster_interpretation": "perfil del cluster",
        "global_interpretation": "promedio global",
        "deviation": "diferencia",
    })
    display["diferencia"] = display["diferencia"].round(4)
    return display


def _dimension_scores_display(dimension_scores: pd.DataFrame) -> pd.DataFrame:
    if dimension_scores.empty:
        return dimension_scores
    display = dimension_scores[
        ["cluster", "dimension", "cluster_value", "global_value", "deviation", "features"]
    ].copy()
    display = display.rename(columns={
        "dimension": "dimension",
        "cluster_value": "valor cluster",
        "global_value": "valor global",
        "deviation": "diferencia",
        "features": "variables",
    })
    for column in ["valor cluster", "valor global", "diferencia"]:
        display[column] = display[column].round(4)
    return display


def _semantic_summary_display(
    summaries: pd.DataFrame,
    feature_type: str,
) -> pd.DataFrame:
    if summaries.empty:
        return summaries

    common = ["feature_name", "valid_count", "missing_count"]
    type_columns = {
        "numerico": [
            "mean",
            "median",
            "std",
            "q1",
            "q3",
            "minimum",
            "maximum",
            "global_reference",
            "difference_from_global",
        ],
        "categorico_ordinal": [
            "representative_label",
            "median",
            "q1",
            "q3",
            "global_reference_label",
            "difference_from_global",
        ],
        "categorico_nominal": [
            "representative_label",
            "representative_percentage",
            "global_reference_label",
            "global_reference_percentage",
            "category_mapping_status",
        ],
        "binario": [
            "representative_label",
            "representative_percentage",
            "global_reference_percentage",
            "difference_from_global",
            "category_mapping_status",
        ],
    }
    selected_columns = common + type_columns[feature_type]
    display = summaries[selected_columns].copy()
    display = display.rename(
        columns={
            "feature_name": "variable",
            "valid_count": "datos validos",
            "missing_count": "datos faltantes",
            "representative_label": "valor representativo",
            "representative_percentage": "porcentaje representativo",
            "mean": "media",
            "median": "mediana",
            "std": "desviacion estandar",
            "q1": "Q1",
            "q3": "Q3",
            "minimum": "minimo",
            "maximum": "maximo",
            "global_reference": "referencia total",
            "global_reference_label": "referencia total",
            "global_reference_percentage": "porcentaje total",
            "difference_from_global": "diferencia frente al total",
            "category_mapping_status": "trazabilidad de categorias",
        }
    )
    numeric_columns = display.select_dtypes(include="number").columns
    display[numeric_columns] = display[numeric_columns].round(4)
    for percentage_column in (
        "porcentaje representativo",
        "porcentaje total",
    ):
        if percentage_column in display:
            display[percentage_column] = display[percentage_column].map(
                lambda value: f"{value:.2f}%" if pd.notna(value) else "N/A"
            )
    if "trazabilidad de categorias" in display:
        display["trazabilidad de categorias"] = display[
            "trazabilidad de categorias"
        ].map(
            {
                "configured_exact": "categorias verificadas",
                "processed_only": "solo valor procesado",
                "not_applicable": "no aplica",
            }
        )
    return display


def _semantic_distribution_display(distribution: pd.DataFrame) -> pd.DataFrame:
    display = distribution[
        [
            "category_label",
            "count",
            "percentage",
            "global_percentage",
            "percentage_point_difference",
        ]
    ].copy()
    display = display.rename(
        columns={
            "category_label": "categoria",
            "count": "registros",
            "percentage": "porcentaje del cluster",
            "global_percentage": "porcentaje total",
            "percentage_point_difference": "diferencia en puntos porcentuales",
        }
    )
    numeric_columns = display.select_dtypes(include="number").columns
    display[numeric_columns] = display[numeric_columns].round(2)
    for percentage_column in (
        "porcentaje del cluster",
        "porcentaje total",
    ):
        display[percentage_column] = display[percentage_column].map(
            lambda value: f"{value:.2f}%" if pd.notna(value) else "N/A"
        )
    display["diferencia en puntos porcentuales"] = display[
        "diferencia en puntos porcentuales"
    ].map(lambda value: f"{value:+.2f} pp" if pd.notna(value) else "N/A")
    return display


st.markdown("### Ejecuciones guardadas")
st.dataframe(
    runs_df.sort_values("timestamp", ascending=False),
    width="stretch",
    height=190,
    row_height=34,
    hide_index=True,
    column_config={
        "run_id": st.column_config.TextColumn(
            "Identificador",
            width="large",
            pinned=True,
            help="Identificador completo y único de la ejecución.",
        ),
        "algorithm": st.column_config.TextColumn("Algoritmo", width="medium", pinned=True),
        "timestamp": st.column_config.DatetimeColumn(
            "Fecha",
            format="DD/MM/YYYY HH:mm:ss",
            width="medium",
        ),
        "silhouette": st.column_config.NumberColumn("Silhouette", format="%.4f"),
        "davies_bouldin": st.column_config.NumberColumn("Davies-Bouldin", format="%.4f"),
        "calinski_harabasz": st.column_config.NumberColumn(
            "Calinski-Harabasz",
            format="%.2f",
        ),
        "coverage_percentage": st.column_config.NumberColumn("Cobertura (%)", format="%.2f"),
        "noise_percentage": st.column_config.NumberColumn("Ruido (%)", format="%.2f"),
    },
)

suites = rm.list_suites()
with st.expander("Evidencia integrada de la bateria canonica", expanded=False):
    if not suites:
        st.caption(
            "Aun no existe una bateria integrada. En Ejecucion, selecciona los tres "
            "algoritmos y usa sus configuraciones canonicas."
        )
    else:
        suite_options = [suite["suite_id"] for suite in suites]
        default_suite = st.session_state.get("last_canonical_suite_id")
        suite_index = suite_options.index(default_suite) if default_suite in suite_options else 0
        selected_suite_id = st.selectbox(
            "Bateria canonica consolidada",
            options=suite_options,
            index=suite_index,
        )
        suite = rm.load_suite(selected_suite_id)
        regression = suite.get("regression", {})
        comparability = suite.get("comparability", {})
        state_col, comparison_col = st.columns(2)
        state_col.metric(
            "Control historico",
            "Conforme" if regression.get("all_passed") else "Revisar",
        )
        comparison_col.metric(
            "Comparabilidad", comparability.get("status", "no registrada")
        )
        if not comparability.get("directly_comparable"):
            st.info(
                "La bateria conserva cobertura y ruido por algoritmo, pero no genera un "
                "ranking global cuando los espacios o poblaciones de evaluacion difieren.",
                icon=":material/info:",
            )
        suite_table = pd.DataFrame([
            {
                "algoritmo": item.get("algorithm"),
                "run_id": item.get("run_id"),
                "clusters": item.get("n_clusters"),
                "evaluadas": item.get("evaluation", {}).get("n_evaluated"),
                "cobertura (%)": item.get("evaluation", {}).get("coverage_percentage"),
                "ruido": item.get("n_noise"),
                "silhouette": item.get("metrics", {}).get("silhouette"),
                "tiempo (s)": item.get("elapsed_seconds"),
                "regresion": item.get("regression", {}).get("status"),
            }
            for item in suite.get("runs", [])
        ])
        st.dataframe(suite_table, width="stretch", hide_index=True)

run_options = runs_df["run_id"].tolist()
default_run = st.session_state.get("last_run_id")
default_index = run_options.index(default_run) if default_run in run_options else 0

selected_run_id = st.selectbox(
    "Selecciona una ejecucion",
    options=run_options,
    index=default_index,
    format_func=lambda run_id: _format_run_label(runs_df, run_id),
)

run = rm.load_run(selected_run_id)
try:
    labels = rm.load_assignments(selected_run_id)
    assignments_csv = (rm.results_path / "assignments" / f"{selected_run_id}.csv").read_bytes()
except FileNotFoundError:
    st.warning("No se encuentra el archivo de asignaciones de esta ejecución.")
    st.stop()
try:
    df = load_processed_dataset()
except (ValueError, OSError) as exc:
    st.error(f"No se pueden consultar los resultados: {exc} Revisa Preprocesamiento antes de continuar.",
             icon=":material/error:")
    st.stop()
stored_dataset_hash = stored_dataset_sha256(run)
current_dataset_hash = sha256_file(PROCESSED_DATA_PATH)

if stored_dataset_hash is None:
    st.warning(
        "Ejecucion historica sin hash de dataset. La coincidencia solo puede "
        "comprobarse por cantidad de registros.",
        icon=":material/history:",
    )
elif stored_dataset_hash != current_dataset_hash:
    st.error(
        "El dataset procesado actual no coincide con el que produjo esta ejecucion. "
        "Carga el dataset correcto o selecciona otro run.",
        icon=":material/fingerprint_off:",
    )
    st.stop()
else:
    st.caption(f"Dataset verificado por SHA-256: `{current_dataset_hash[:12]}...`")

if len(labels) != len(df):
    st.error(
        "Las asignaciones no tienen el mismo numero de registros que el dataset procesado. "
        "Reejecuta el experimento con el dataset actual."
    )
    st.stop()

st.divider()
st.markdown("### Detalle de la ejecución")
evaluation_summary = run_evaluation_summary(run)
st.caption(f"Algoritmo: **{run.get('algorithm')}**")
metric_row_1 = st.columns(3)
metric_row_2 = st.columns(3)
metrics = run.get("metrics", {})
coverage_percentage = evaluation_summary["coverage_percentage"]
coverage_label = "N/A" if coverage_percentage is None else f"{coverage_percentage:.1f}%"
metric_row_1[0].metric("Clusters", run.get("n_clusters"))
metric_row_1[1].metric(
    "Evaluadas",
    f"{evaluation_summary['n_evaluated']}/{evaluation_summary['n_total']}",
)
metric_row_1[2].metric("Cobertura", coverage_label)
metric_row_2[0].metric("Ruido", run.get("n_noise"))
metric_row_2[1].metric("Silhouette", _format_metric(metrics.get("silhouette"), 4))
metric_row_2[2].metric("Davies-Bouldin", _format_metric(metrics.get("davies_bouldin"), 4))

with st.expander("Trazabilidad técnica de la ejecución", expanded=False):
    st.caption(
        "Consulta aquí la configuración que produjo el resultado. La lectura principal "
        "permanece en métricas, perfiles y diferencias."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Parámetros usados**")
        st.dataframe(_details_table(run.get("params", {})), hide_index=True)
        st.markdown("**Datos de la ejecución**")
        st.dataframe(_details_table(run.get("metadata", {})), hide_index=True)
    with c2:
        st.markdown("**Pesos usados**")
        st.dataframe(_details_table(run.get("weights_snapshot", {})), hide_index=True)
        st.download_button(
            "Descargar registro técnico JSON",
            data=json.dumps(run, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name=f"{selected_run_id}.json",
            mime="application/json",
            icon=":material/download:",
            width="stretch",
        )

distribution = cluster_distribution(labels)
profile_feature_metadata = load_profile_metadata(PROCESSED_DATA_PATH, run)
if not profile_feature_metadata:
    st.info("Esta ejecución no dispone de la información de transformación necesaria para recuperar etiquetas y unidades originales. Se muestran los valores procesados.")
    profile_feature_metadata = unverified_profile_metadata(df.columns)
df.attrs["feature_metadata"] = profile_feature_metadata
profiles = cluster_profiles(df, labels)
projection = pca_projection(df, labels)
profile_distances = cluster_profile_distance_matrix(df, labels)
dimension_scores = cluster_dimension_scores(df, labels)
semantic_profiles = cluster_semantic_profiles(df, labels, feature_metadata=profile_feature_metadata)
semantic_differences = profile_difference_rows(semantic_profiles)
cluster_summaries = cluster_difference_summaries(semantic_differences)

(
    tab_summary,
    tab_comparison,
    tab_dimensions,
    tab_compare,
) = st.tabs(
    [
        "Resumen y perfiles",
        "Comparación de perfiles",
        "Dimensiones",
        "Comparación métrica",
    ],
    key="results_main_view",
    on_change="rerun",
)

with tab_summary:
    tab_dist, tab_profile_analysis, tab_projection = st.tabs(
        ["Resumen de grupos", "Detalle por grupo", "Proyección PCA"]
    )

with tab_comparison:
    tab_heatmap, tab_deviation, tab_distances = st.tabs(
        [
            "Frente al total · Vista relativa",
            "Frente al total · Magnitudes reales",
            "Entre grupos",
        ]
    )

with tab_dist:
    distribution["semantic_summary"] = distribution["cluster_id"].map(
        lambda cluster_id: cluster_summaries.get(
            int(cluster_id), "Observaciones no asignadas" if int(cluster_id) < 0 else "Sin resumen disponible"
        )
    )
    fig_dist = px.bar(
        distribution,
        x="cluster",
        y="size",
        color="cluster",
        color_discrete_map=cluster_color_map(distribution["cluster"]),
        text="percentage",
        custom_data=["semantic_summary"],
        labels={"cluster": "Cluster", "size": "Registros"},
        title="Distribucion de registros por cluster",
    )
    fig_dist.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        hovertemplate=(
            "<b>%{x}</b><br>Registros: %{y}<br>Proporción: %{text:.1f}%<br>"
            "%{customdata[0]}<extra></extra>"
        ),
    )
    fig_dist.update_layout(showlegend=False)
    apply_plotly_theme(
        fig_dist, ACTIVE_THEME, margin={"l": 20, "r": 20, "t": 55, "b": 45}
    )
    st.plotly_chart(fig_dist, width="stretch", config=PLOT_CONFIG_ES)
    st.markdown("#### Perfiles descriptivos por cluster")
    st.caption(
        "La tabla integra tamaño, porcentaje e interpretacion de variables, por lo que "
        "sustituye el resumen tabular simple de distribucion."
    )
    if profiles.empty:
        st.warning("No hay perfiles disponibles para este run.")
    else:
        visible_profiles = pd.DataFrame()
        profile_cluster_options = profiles["cluster"].tolist()
        profile_feature_options = [
            column for column in profiles.columns
            if column not in PROFILE_METADATA_COLUMNS
        ]
        with st.popover(
            "Configurar tabla",
            icon=":material/tune:",
            help="Agrega u oculta grupos y características en la tabla de perfiles.",
        ):
            st.caption(
                "La selección cambia tanto la tabla como los campos incluidos en los CSV."
            )
            selected_profile_clusters = st.multiselect(
                "Grupos visibles",
                options=profile_cluster_options,
                default=profile_cluster_options,
                format_func=lambda value: f"Grupo {int(value)}",
                key=f"profile_clusters_{selected_run_id}",
            )
            selected_profile_features = st.multiselect(
                "Características visibles",
                options=profile_feature_options,
                default=profile_feature_options,
                format_func=feature_display_name,
                key=f"profile_features_{selected_run_id}",
            )
        st.caption(
            f"Mostrando {len(selected_profile_clusters)} grupos y "
            f"{len(selected_profile_features)} características."
        )
        if not selected_profile_clusters or not selected_profile_features:
            st.warning(
                "Selecciona al menos un grupo y una característica en Configurar tabla."
            )
        else:
            visible_profiles = profiles[
                profiles["cluster"].isin(selected_profile_clusters)
            ][
                [
                    column for column in profiles.columns
                    if column in PROFILE_METADATA_COLUMNS
                    or column in selected_profile_features
                ]
            ]
            _render_profiles_table(visible_profiles, profile_feature_metadata)
            st.caption(
                "Los CSV exportados mostrarán exactamente los grupos y características "
                "que se ven en esta tabla."
            )
        descriptive_csv = _descriptive_profiles_export(visible_profiles, profile_feature_metadata).to_csv(
            index=False
        ).encode("utf-8")
        values_csv = visible_profiles.to_csv(index=False).encode("utf-8")
    profile_export_col, figure_export_col = st.columns(2)
    with profile_export_col:
        if not profiles.empty:
            profile_descriptive, profile_values = st.columns(2)
            profile_descriptive.download_button(
                "Descargar perfiles descriptivos CSV",
                data=descriptive_csv,
                file_name=f"{selected_run_id}_perfiles.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                disabled=visible_profiles.empty,
            )
            profile_values.download_button(
                "Descargar valores CSV",
                data=values_csv,
                file_name=f"{selected_run_id}_perfiles_valores.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                disabled=visible_profiles.empty,
            )

    def figures_zip_for_download():
        return build_run_figures_zip(df, labels, selected_run_id)

    figure_export_col.download_button(
        "Descargar figuras exportables (ZIP)",
        data=figures_zip_for_download,
        file_name=f"{selected_run_id}_figuras.zip",
        mime="application/zip",
        icon=":material/download:",
        help="Incluye la proyección, la distribución y, si aplica, el perfil por cluster.",
        on_click="ignore",
        width="stretch",
    )
    figure_export_col.download_button(
        "Descargar asignaciones CSV",
        data=assignments_csv,
        file_name=f"{selected_run_id}_asignaciones.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
        width="stretch",
    )

with tab_projection:
    st.markdown("#### Proyeccion de apoyo")
    st.caption(
        "Proyeccion de apoyo. En 28 variables, la interpretacion principal debe "
        "venir de perfiles, diferencias y distancias entre perfiles."
    )
    axis_profiles = projection.attrs["axis_profiles"]
    st.markdown("##### Lectura de los ejes")
    pc1_column, pc2_column = st.columns(2)
    for column, component in ((pc1_column, "PC1"), (pc2_column, "PC2")):
        profile = axis_profiles[component]
        with column.container(border=True):
            st.markdown(f"**{component} — {profile['dimension']}**")
            st.caption(
                f"Extremo de menor valor: {profile['low_values']} · "
                f"Extremo de mayor valor: {profile['high_values']}"
            )
    st.caption(
        "Los valores próximos a 0 reflejan un perfil intermedio, sin rasgos claramente "
        "distintivos en estas dimensiones."
    )
    projection["semantic_summary"] = projection["cluster_id"].map(
        lambda cluster_id: cluster_summaries.get(
            int(cluster_id), "Observaciones no asignadas" if int(cluster_id) < 0 else "Sin resumen disponible"
        )
    )
    fig_projection = px.scatter(
        projection,
        x="PC1",
        y="PC2",
        color="cluster",
        color_discrete_map=cluster_color_map(projection["cluster"]),
        custom_data=["cluster_id", "semantic_summary"],
        title="Proyeccion PCA 2D de clusters",
    )
    fig_projection.update_traces(
        hovertemplate=(
            "<b>%{fullData.name}</b><br>Componente 1: %{x:.3f}<br>"
            "Componente 2: %{y:.3f}<br>%{customdata[1]}<extra></extra>"
        )
    )
    apply_plotly_theme(
        fig_projection, ACTIVE_THEME, margin={"l": 25, "r": 20, "t": 55, "b": 45}
    )
    st.plotly_chart(fig_projection, width="stretch", config=PLOT_CONFIG_ES)

    def pca_projection_for_download():
        return build_pca_projection_png(df, labels, selected_run_id)

    st.download_button(
        "Descargar proyección PCA 2D (PNG)",
        data=pca_projection_for_download,
        file_name=f"{selected_run_id}_pca_clusters.png",
        mime="image/png",
        icon=":material/download:",
        help="Descarga la proyección de esta pestaña con sus notas de interpretación.",
        on_click="ignore",
        width="stretch",
    )

with tab_heatmap:
    st.markdown("#### ¿En qué características destaca cada grupo?")
    st.write(
        "Este mapa de colores permite reconocer el perfil de cada grupo de un vistazo. "
        "Cada fila es una característica y cada columna es un grupo. La referencia es "
        "el conjunto de personas asignadas a grupos; las observaciones de ruido quedan fuera."
    )
    st.info(
        "Rojo: por encima de la referencia · Azul: por debajo · Blanco: cerca de ella. "
        "Lee una fila de izquierda a derecha para comparar los grupos. "
        "Estos colores no significan mejor o peor."
    )
    heatmap = semantic_profile_heatmap(semantic_profiles, top_n=10)
    if heatmap.matrix.empty:
        st.warning("No hay suficientes perfiles semanticamente comparables para el heatmap.")
    else:
        st.write(
            "**Atención a la intensidad:** se ajusta por separado en cada fila para destacar "
            "sus diferencias. Dos celdas de rojo intenso en filas distintas no implican "
            "diferencias del mismo tamaño. Para ver cuánto cambia realmente, pasa el cursor "
            "por una celda o consulta la explicación debajo."
        )
        semantic_codes = heatmap.features["feature_code"].tolist()
        semantic_rows = semantic_differences.copy()
        semantic_rows = semantic_rows[semantic_rows.feature.isin(semantic_codes)].copy()
        semantic_rows["raw_deviation"] = semantic_rows["deviation"]
        semantic_rows["deviation"] = [
            heatmap.matrix.loc[f"Cluster {int(row.cluster_id)}", row.feature]
            for row in semantic_rows.itertuples()
        ]
        fig_heatmap = difference_heatmap(semantic_rows, semantic_codes)
        fig_heatmap.update_traces(zmin=-1, zmax=1, colorbar_title="Por variable",
                                  colorbar_tickvals=[-1, 0, 1])
        apply_plotly_theme(
            fig_heatmap,
            ACTIVE_THEME,
            margin={"l": 24, "r": 90, "t": 24, "b": 55},
            font_size=14,
        )
        st.plotly_chart(fig_heatmap, width="stretch", config=HEATMAP_PLOT_CONFIG_ES,
                        key=f"semantic_heatmap_{selected_run_id}")
        st.markdown("##### Leer una característica paso a paso")
        semantic_feature = st.selectbox(
            "Característica para explicar", options=semantic_codes,
            format_func=feature_display_name, key="semantic_map_feature",
        )
        feature_explanation = semantic_rows[
            semantic_rows.feature == semantic_feature
        ].sort_values("cluster_id").copy()
        feature_explanation["intensity"] = (
            feature_explanation["deviation"].abs() * 100
        )
        _render_feature_explanation_table(feature_explanation)
        with st.expander("Ejemplo de lectura y detalles del cálculo"):
            st.write(
                "Ejemplo ilustrativo: si una característica aparece en el 60 % de un grupo "
                "y en el 40 % de la referencia, la diferencia es de 20 puntos porcentuales "
                "y la celda será roja. No significa que el grupo sea un 20 % mejor."
            )
            st.write(
                "Se muestran hasta diez variables, seleccionadas por la dispersión de sus "
                "diferencias entre grupos. Se usan medias para variables numéricas, medianas "
                "para categorías ordenadas y porcentajes para respuestas binarias. "
                "Las medias y medianas están en la escala procesada, no en años o bolivianos. "
                "En cada fila, las diferencias se dividen por la mayor diferencia absoluta "
                "de esa variable: el resultado va de −1 a 1. No mide significación estadística."
            )
            if heatmap.excluded_nominal_features:
                st.write(
                    "Aquí se omiten categorías sin orden, como religión u ocupación, porque "
                    "sus códigos no indican más o menos. Sus porcentajes pueden consultarse "
                    "en Detalle por grupo y Magnitudes reales. Variables omitidas: "
                    + ", ".join(feature_display_name(code)
                                for code in heatmap.excluded_nominal_features) + "."
                )

with tab_profile_analysis:
    summaries = semantic_profiles.summaries
    semantic_distributions = semantic_profiles.distributions
    if summaries.empty:
        st.warning("No hay perfiles semanticos disponibles para este run.")
    else:
        semantic_clusters = sorted(summaries["cluster_id"].unique().tolist())
        available_types = [
            feature_type
            for feature_type in SEMANTIC_TYPE_ORDER
            if feature_type in set(summaries["feature_type"])
        ]
        st.markdown("#### Grupo")
        selected_semantic_cluster = st.selectbox(
            "Grupo",
            options=semantic_clusters,
            format_func=lambda cluster_id: f"Cluster {cluster_id}",
            label_visibility="collapsed",
        )

        st.markdown("#### Descripción del perfil del grupo")
        detail_profile = profiles[
            profiles["cluster"] == selected_semantic_cluster
        ].copy()
        detail_feature_options = [
            column for column in profiles.columns
            if column not in PROFILE_METADATA_COLUMNS
        ]
        with st.popover(
            "Configurar tabla",
            icon=":material/tune:",
            help="Selecciona las variables visibles en el perfil de este grupo.",
        ):
            st.caption(
                "Por defecto se muestran todas las variables. La selección solo cambia "
                "la vista de este perfil."
            )
            selected_detail_features = st.multiselect(
                "Características visibles",
                options=detail_feature_options,
                default=detail_feature_options,
                format_func=feature_display_name,
                key=f"detail_profile_features_{selected_run_id}",
            )

        if not selected_detail_features:
            st.warning("Selecciona al menos una característica en Configurar tabla.")
        else:
            detail_profile = detail_profile[
                [
                    column for column in profiles.columns
                    if column in PROFILE_METADATA_COLUMNS
                    or column in selected_detail_features
                ]
            ]
            _render_profiles_table(detail_profile, profile_feature_metadata)
            st.caption(
                f"Mostrando {len(selected_detail_features)} de "
                f"{len(detail_feature_options)} características del grupo seleccionado."
            )

        st.markdown("#### Estadísticas según el tipo de variable")
        st.caption(
            "Vista aditiva calculada sobre los mismos datos procesados y etiquetas del run. "
            "No recalcula el clustering ni reemplaza los perfiles promedio históricos."
        )
        selected_semantic_type = st.selectbox(
            "Tipo de variable del perfil semántico",
            options=available_types,
            format_func=lambda feature_type: SEMANTIC_TYPE_LABELS[feature_type],
        )

        selected_summaries = summaries[
            (summaries["cluster_id"] == selected_semantic_cluster)
            & (summaries["feature_type"] == selected_semantic_type)
        ].sort_values("feature_name")

        cluster_size = int(selected_summaries["cluster_size"].iloc[0])
        semantic_metric_cluster, semantic_metric_type, semantic_metric_features = st.columns(3)
        semantic_metric_cluster.metric("Cluster", selected_semantic_cluster)
        with semantic_metric_type:
            st.markdown("**Tipo**")
            st.write(SEMANTIC_TYPE_LABELS[selected_semantic_type])
        semantic_metric_features.metric("Variables", len(selected_summaries))
        st.caption(
            f"Estadisticas calculadas sobre {cluster_size} registros asignados al cluster."
        )

        ambiguous_features = selected_summaries[
            selected_summaries["category_mapping_status"] == "processed_only"
        ]["feature_code"].tolist()
        if ambiguous_features:
            st.warning(
                "No existe una correspondencia verificable entre todos los valores "
                "procesados y las categorias configuradas para: "
                + ", ".join(f"`{feature}`" for feature in ambiguous_features)
                + ". Se muestran los valores procesados sin inferir etiquetas.",
                icon=":material/info:",
            )

        st.dataframe(
            _semantic_summary_display(selected_summaries, selected_semantic_type),
            width="stretch",
            hide_index=True,
        )

        if selected_semantic_type == "numerico":
            st.caption(
                "Las diferencias se expresan en la escala procesada: valor positivo "
                "indica una media superior al total analizado."
            )
            difference_data = selected_summaries[
                ["feature_name", "difference_from_global"]
            ].copy()
            difference_data["direccion"] = difference_data[
                "difference_from_global"
            ].map(lambda value: "Sobre el total" if value >= 0 else "Bajo el total")
            fig_semantic_numeric = px.bar(
                difference_data,
                x="feature_name",
                y="difference_from_global",
                color="direccion",
                color_discrete_map={
                    "Sobre el total": "#2563eb",
                    "Bajo el total": "#f97316",
                },
                labels={
                    "feature_name": "Variable",
                    "difference_from_global": "Diferencia frente al total",
                    "direccion": "Direccion",
                },
                title="Diferencia de medias frente al total analizado",
            )
            apply_plotly_theme(
                fig_semantic_numeric,
                ACTIVE_THEME,
                margin={"l": 30, "r": 20, "t": 55, "b": 80},
            )
            st.plotly_chart(fig_semantic_numeric, width="stretch", config=PLOT_CONFIG_ES)
        else:
            feature_options = selected_summaries["feature_code"].tolist()
            selected_semantic_feature = st.selectbox(
                "Variable para inspeccionar su distribucion",
                options=feature_options,
                format_func=lambda feature_code: feature_display_name(feature_code),
            )
            selected_distribution = semantic_distributions[
                (semantic_distributions["cluster_id"] == selected_semantic_cluster)
                & (semantic_distributions["feature_code"] == selected_semantic_feature)
            ].sort_values("category_value")

            if selected_distribution.empty:
                st.warning("No hay distribucion disponible para esta variable.")
            else:
                distribution_chart = selected_distribution[
                    ["category_label", "percentage", "global_percentage"]
                ].melt(
                    id_vars="category_label",
                    value_vars=["percentage", "global_percentage"],
                    var_name="population",
                    value_name="percentage_value",
                )
                distribution_chart["population"] = distribution_chart["population"].map(
                    {
                        "percentage": f"Cluster {selected_semantic_cluster}",
                        "global_percentage": "Total analizado",
                    }
                )
                fig_semantic_distribution = px.bar(
                    distribution_chart,
                    x="category_label",
                    y="percentage_value",
                    color="population",
                    barmode="group",
                    labels={
                        "category_label": "Categoria",
                        "percentage_value": "Porcentaje",
                        "population": "Poblacion",
                    },
                    title=f"Distribucion de {feature_display_name(selected_semantic_feature)}",
                )
                apply_plotly_theme(
                    fig_semantic_distribution,
                    ACTIVE_THEME,
                    margin={"l": 30, "r": 20, "t": 55, "b": 70},
                )
                st.plotly_chart(fig_semantic_distribution, width="stretch",
                                config=PLOT_CONFIG_ES)
                st.dataframe(
                    _semantic_distribution_display(selected_distribution),
                    width="stretch",
                    hide_index=True,
                )

        provenance = run.get("metadata", {}).get("provenance", {})
        execution_sha256 = provenance.get("configuration", {}).get(
            "execution_sha256"
        )
        semantic_export = build_semantic_profile_export(
            semantic_profiles,
            run_id=selected_run_id,
            algorithm=run.get("algorithm"),
            run_timestamp=run.get("timestamp"),
            dataset_sha256=current_dataset_hash,
            execution_sha256=execution_sha256,
            exclude_noise=True,
        )
        semantic_json = json.dumps(
            semantic_export,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

        st.markdown("#### Descargar evidencia")
        st.caption(
            "Los CSV incluyen todos los clusters y variables, en tablas listas para "
            "analizar."
        )
        export_summary, export_distributions = st.columns(2)
        with export_summary:
            st.download_button(
                "Resumen semantico CSV",
                data=summaries.to_csv(index=False).encode("utf-8"),
                file_name=f"{selected_run_id}_perfiles_semanticos_resumen.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        with export_distributions:
            st.download_button(
                "Distribuciones semanticas CSV",
                data=semantic_distributions.to_csv(index=False).encode("utf-8"),
                file_name=f"{selected_run_id}_perfiles_semanticos_distribuciones.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        with st.expander("Trazabilidad técnica de perfiles", expanded=False):
            st.caption(
                "El JSON conserva el detalle estructurado del run y del dataset para "
                "reproducibilidad; no es necesario para interpretar los perfiles."
            )
            st.download_button(
                "Descargar perfiles semánticos JSON",
                data=semantic_json,
                file_name=f"{selected_run_id}_perfiles_semanticos.json",
                mime="application/json",
                icon=":material/download:",
                width="stretch",
            )

with tab_deviation:
    st.markdown("#### ¿Qué distingue a cada grupo?")
    st.caption(
        "Compara cada grupo con el conjunto de observaciones agrupadas. "
        "Los puntos de ruido quedan fuera de esta referencia."
    )
    st.info(
        "**Rojo: por encima de la referencia · Azul: por debajo · Blanco: cerca de ella.** "
        "Un color más intenso indica una diferencia mayor; no significa un resultado mejor o peor. "
        "Pasa el cursor por una celda para ver el valor del grupo, la referencia y una explicación."
    )
    differences = semantic_differences
    if differences.empty:
        st.warning("No hay diferencias de perfil disponibles para este run.")
    else:
        feature_scores = (
            differences.assign(magnitude=differences.deviation.abs())
            .groupby("feature", sort=False)["magnitude"]
            .max()
            .sort_values(ascending=False)
        )
        max_features = len(feature_scores)
        default_features = min(12, max_features)
        n_features = st.slider(
            "Variables a mostrar en el heatmap",
            min_value=1,
            max_value=max_features,
            value=default_features,
        ) if max_features > 1 else 1
        selected_features = feature_scores.head(n_features).index.tolist()
        fig_deviation = difference_heatmap(differences, selected_features)
        apply_plotly_theme(
            fig_deviation,
            ACTIVE_THEME,
            margin={"l": 24, "r": 90, "t": 24, "b": 55},
            font_size=14,
        )
        st.plotly_chart(fig_deviation, width="stretch", config=HEATMAP_PLOT_CONFIG_ES,
                        key=f"profile_differences_{selected_run_id}")
        with st.expander("Cómo se calculan las diferencias"):
            st.markdown(
                "- **Numéricas:** media del grupo frente a la media de referencia.\n"
                "- **Ordinales:** mediana del grupo frente a la mediana de referencia.\n"
                "- **Binarias:** porcentaje de la categoría indicada.\n"
                "- **Nominales:** porcentaje de una categoría, indicada al pasar el cursor. "
                "Se elige la categoría que más cambia entre grupos y se mantiene la misma en toda la fila.\n\n"
                "Ejemplo: **60 % frente a 40 % = 20 puntos porcentuales por encima**, "
                "no un aumento del 20 %. Para el color, esa diferencia se representa como 0,20. "
                "Las medias y medianas se expresan en la escala procesada; no en años ni bolivianos. "
                "Compara principalmente los grupos dentro de una misma fila."
            )
        st.markdown("#### Diferencias explicadas por grupo")
        group = st.selectbox("Grupo para interpretar", differences.sort_values("cluster_id").group.unique())
        explained = differences[differences.group == group].copy()
        explained["magnitude"] = explained.deviation.abs()
        explained = explained.sort_values("magnitude", ascending=False)
        top_feature_option = st.segmented_control(
            "Características a detallar",
            options=["3", "5", "10", "Todas"],
            default="5",
            key="explained_feature_count",
        )
        detail_count = (
            len(explained)
            if top_feature_option == "Todas"
            else int(top_feature_option)
        )
        explained = explained.head(detail_count).copy()
        largest_magnitude = float(explained["magnitude"].max()) if not explained.empty else 0.0
        explained["separation"] = (
            explained["magnitude"] / largest_magnitude * 100
            if largest_magnitude
            else 0.0
        )
        explained.insert(0, "rank", range(1, len(explained) + 1))
        st.dataframe(
            explained[
                [
                    "rank",
                    "variable",
                    "practical_value",
                    "practical_reference",
                    "value",
                    "reference",
                    "reading",
                    "separation",
                ]
            ].rename(columns={
                "rank": "Posición",
                "variable": "Variable",
                "practical_value": "Perfil práctico del grupo",
                "practical_reference": "Perfil práctico de referencia",
                "value": "Valor del grupo",
                "reference": "Valor de referencia",
                "reading": "Diferencia técnica",
                "separation": "Separación relativa",
            }),
            width="stretch",
            hide_index=True,
            column_config={
                "Posición": st.column_config.NumberColumn(width="small"),
                "Variable": st.column_config.TextColumn(pinned=True, width="medium"),
                "Perfil práctico del grupo": st.column_config.TextColumn(width="large"),
                "Perfil práctico de referencia": st.column_config.TextColumn(width="large"),
                "Separación relativa": st.column_config.ProgressColumn(
                    help=(
                        "Contraste normalizado dentro del grupo seleccionado; no es el "
                        "peso de la variable en el algoritmo."
                    ),
                    min_value=0,
                    max_value=100,
                    format="%.0f %",
                ),
            },
        )

with tab_distances:
    st.markdown("#### ¿Qué grupos tienen perfiles promedio más parecidos?")
    st.write(
        "Esta vista resume en un solo número la diferencia entre dos perfiles promedio. "
        "Busca un grupo en la fila y otro en la columna: la celda donde se cruzan "
        "muestra su distancia."
    )
    st.info(
        "Azul claro y número menor: perfiles más parecidos. Azul oscuro y número mayor: "
        "perfiles más diferentes. La diagonal vale cero porque compara cada grupo consigo "
        "mismo. Solo se muestra la mitad inferior del mapa para no repetir comparaciones."
    )
    if profile_distances.empty:
        st.warning("No hay distancias entre perfiles disponibles para este run.")
    else:
        pair_summaries = pair_difference_summaries(semantic_differences)
        distance_display = profile_distances.rename(
            index=lambda value: f"Grupo {value}", columns=lambda value: f"Grupo {value}"
        )
        pairs = [
            {"first_id": int(profile_distances.index[i]),
             "second_id": int(profile_distances.columns[j]),
             "Primer grupo": distance_display.index[i],
             "Segundo grupo": distance_display.columns[j],
             "Distancia": float(distance_display.iloc[i, j])}
            for i in range(len(distance_display)) for j in range(i + 1, len(distance_display))
        ]
        pair_table = pd.DataFrame(pairs)
        if not pair_table.empty:
            pair_table = pair_table.sort_values("Distancia", kind="stable")
            nearest, farthest = pair_table.iloc[0], pair_table.iloc[-1]
            nearest_value = f"{nearest['Distancia']:.3f}".replace(".", ",")
            farthest_value = f"{farthest['Distancia']:.3f}".replace(".", ",")
            st.write(
                f"**Una pareja con la menor distancia:** {nearest['Primer grupo']} y "
                f"{nearest['Segundo grupo']} ({nearest_value}). "
                f"**Una pareja con la mayor distancia:** {farthest['Primer grupo']} y "
                f"{farthest['Segundo grupo']} ({farthest_value})."
            )
            if len(pair_table) == 1:
                st.caption("Solo hay dos grupos: existe una única pareja para comparar.")
        else:
            st.caption("Se necesitan al menos dos grupos para comparar perfiles diferentes.")
        lower_triangle = np.tril(
            np.ones(distance_display.shape, dtype=bool), k=0
        )
        distance_plot = distance_display.where(lower_triangle)
        fig_distances = px.imshow(
            distance_plot,
            color_continuous_scale="Blues",
            zmin=0,
            aspect="auto",
            text_auto=".2f",
            labels={
                "x": "",
                "y": "",
                "color": "Distancia",
            },
        )
        fig_distances.update_layout(height=max(460, len(distance_display) * 42 + 120),
                                    dragmode=False, font_size=15)
        fig_distances.update_xaxes(type="category", fixedrange=True, tickmode="array",
                                  tickvals=distance_display.columns.tolist())
        fig_distances.update_yaxes(type="category", fixedrange=True, tickmode="array",
                                  tickvals=distance_display.index.tolist())
        distance_custom = []
        for row_label in profile_distances.index:
            custom_row = []
            for column_label in profile_distances.columns:
                first, second = sorted((int(row_label), int(column_label)))
                if first == second:
                    custom_row.append("Mismo grupo: la distancia consigo mismo es cero")
                elif int(row_label) < int(column_label):
                    custom_row.append("")
                else:
                    custom_row.append(
                        pair_summaries.get((first, second), "Sin detalle disponible")
                    )
            distance_custom.append(custom_row)
        fig_distances.update_traces(
            customdata=distance_custom,
            hovertemplate=(
                "<b>%{y} y %{x}</b><br>Distancia: %{z:.3f}<br>"
                "Contrastes destacados:%{customdata}<extra></extra>"
            ),
        )
        apply_plotly_theme(
            fig_distances,
            ACTIVE_THEME,
            margin={"l": 70, "r": 80, "t": 20, "b": 55},
            font_size=14,
        )
        st.plotly_chart(fig_distances, width="stretch", config=HEATMAP_PLOT_CONFIG_ES,
                        key=f"profile_distances_{selected_run_id}")
        if not pair_table.empty:
            pair_options = [
                (int(row.first_id), int(row.second_id))
                for row in pair_table.itertuples()
            ]
            selected_pair = st.selectbox(
                "Pareja para detallar",
                options=pair_options,
                format_func=lambda pair: f"Grupo {pair[0]} y Grupo {pair[1]}",
                key="distance_pair_detail",
            )
            pair_detail = pair_difference_details(
                semantic_differences,
                selected_pair[0],
                selected_pair[1],
                top_n=3,
            )
            if not pair_detail.empty:
                st.markdown("##### Contrastes destacados de la pareja")
                st.dataframe(
                    pair_detail.drop(columns="contraste_relativo"),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "variable": st.column_config.TextColumn(
                            "Variable", pinned=True, width="medium"
                        ),
                        "intensidad": st.column_config.ProgressColumn(
                            "Intensidad relativa",
                            help="Contraste normalizado entre los dos grupos seleccionados.",
                            min_value=0,
                            max_value=100,
                            format="%.0f %",
                        ),
                    },
                )
        st.write(
            "**¿Qué puedo concluir?** Una distancia menor indica mayor semejanza entre "
            "los promedios en esta ejecución. No significa que todas las personas de ambos "
            "grupos sean iguales, ni que los grupos deban unirse. Consulta la vista "
            "Frente al total para entender qué características los separan."
        )
        with st.expander("Ver todas las parejas y cómo se calcula la distancia"):
            st.write(
                "Se calcula la distancia euclidiana entre las medias de las variables "
                "procesadas, sin aplicar aquí los pesos del algoritmo. No es una distancia "
                "geográfica, un porcentaje ni necesariamente la distancia usada para formar "
                "los grupos. No existe un umbral universal de cerca o lejos."
            )
            st.write(
                "Ejemplo ilustrativo: 0,2 indica más semejanza que 0,8 dentro de una misma "
                "ejecución, pero no equivale a un 80 % de semejanza. Esta vista incluye "
                "promedios de códigos de categorías sin orden; por eso es un resumen "
                "exploratorio y debe acompañarse de sus distribuciones por categoría. "
                "Las observaciones de ruido no se incluyen."
            )
            if not pair_table.empty:
                st.dataframe(
                    pair_table.drop(columns=["first_id", "second_id"]),
                    hide_index=True,
                    width="stretch",
                )

with tab_dimensions:
    st.caption(
        "Agrupa variables en dimensiones conceptuales para lectura global. Es una "
        "vista explicativa, no una metrica de validacion."
    )
    if dimension_scores.empty:
        st.warning("No hay dimensiones agregadas disponibles para este run.")
    else:
        dimension_scores = dimension_scores.copy()
        dimension_scores["dimension_detail"] = dimension_scores["features"].map(
            _dimension_detail
        )
        dimension_scores["reading"] = dimension_scores.apply(
            _dimension_reading, axis=1
        )
        dimension_scores["difference_percentage"] = dimension_scores.apply(
            _dimension_difference_percentage, axis=1
        )
        tab_radar, tab_dimension_map = st.tabs(["Radar", "Mapa de diferencias"])
        cluster_options = sorted(
            dimension_scores["cluster"].unique().tolist(),
            key=lambda value: int(value),
        )
        with tab_radar:
            st.caption(
                "Pasa el cursor por un punto para ver qué variables forman la dimensión "
                "y cómo se compara el grupo con la referencia global."
            )
            selected_clusters = st.multiselect(
                "Clusters a mostrar en radar",
                options=cluster_options,
                default=cluster_options[: min(4, len(cluster_options))],
            )
            if selected_clusters:
                radar_data = dimension_scores[
                    dimension_scores["cluster"].isin(selected_clusters)
                ]
                fig_radar = px.line_polar(
                    radar_data,
                    r="cluster_value",
                    theta="dimension",
                    color="cluster",
                    color_discrete_map=cluster_color_map(radar_data["cluster"]),
                    custom_data=["global_value", "reading", "dimension_detail"],
                    line_close=True,
                    range_r=[0, 1],
                    labels={
                        "cluster_value": "Valor agregado",
                        "dimension": "Dimension",
                        "cluster": "Cluster",
                    },
                    title="Radar de dimensiones agregadas",
                )
                fig_radar.update_traces(
                    mode="lines+markers",
                    line={"width": 2.5},
                    hovertemplate=(
                        "<b>%{fullData.name} · %{theta}</b><br>"
                        "Valor agregado: %{r:.3f}<br>%{customdata[1]}<br>"
                        "Incluye: %{customdata[2]}<extra></extra>"
                    ),
                )
                apply_plotly_theme(
                    fig_radar,
                    ACTIVE_THEME,
                    margin={"l": 50, "r": 50, "t": 60, "b": 35},
                    polar=True,
                )
                st.plotly_chart(fig_radar, width="stretch", config=PLOT_CONFIG_ES)
            else:
                st.warning("Selecciona al menos un cluster para el radar.", icon=":material/warning:")

        with tab_dimension_map:
            st.caption(
                "Rojo indica un valor agregado por encima de la referencia global y azul "
                "uno por debajo. No implica una valoración positiva o negativa."
            )
            dimension_order = dimension_scores["dimension"].drop_duplicates().tolist()
            cluster_order = cluster_options
            dimension_heatmap = dimension_scores.pivot_table(
                index="dimension",
                columns="cluster",
                values="deviation",
                aggfunc="mean",
            ).reindex(index=dimension_order, columns=cluster_order)
            dimension_lookup = dimension_scores.set_index(["dimension", "cluster"])
            dimension_custom = [
                [
                    [
                        dimension_lookup.loc[(dimension, cluster), "reading"],
                        dimension_lookup.loc[(dimension, cluster), "dimension_detail"],
                    ]
                    for cluster in cluster_order
                ]
                for dimension in dimension_order
            ]
            finite_values = dimension_heatmap.to_numpy()
            finite_values = finite_values[pd.notna(finite_values)]
            dimension_bound = (
                max(float(abs(finite_values).max()), 0.01)
                if finite_values.size
                else 1.0
            )
            fig_dimensions = go.Figure(
                go.Heatmap(
                    z=dimension_heatmap.to_numpy(),
                    x=[f"Grupo {cluster}" for cluster in cluster_order],
                    y=dimension_order,
                    customdata=dimension_custom,
                    colorscale="RdBu_r",
                    zmin=-dimension_bound,
                    zmax=dimension_bound,
                    zmid=0,
                    colorbar={"title": "Diferencia"},
                    hovertemplate=(
                        "<b>%{y} · %{x}</b><br>%{customdata[0]}<br>"
                        "Incluye: %{customdata[1]}<extra></extra>"
                    ),
                )
            )
            fig_dimensions.update_layout(
                title="Diferencia de dimensiones frente al promedio global",
                height=max(440, len(dimension_order) * 55 + 150),
                dragmode=False,
            )
            apply_plotly_theme(
                fig_dimensions,
                ACTIVE_THEME,
                margin={"l": 30, "r": 75, "t": 60, "b": 55},
            )
            st.plotly_chart(
                fig_dimensions, width="stretch", config=HEATMAP_PLOT_CONFIG_ES
            )
            st.markdown("##### Resultados por dimensión")
            st.caption(
                "Cada panel mantiene las variables fuera de la tabla y muestra una sola "
                "referencia global común a todos sus grupos."
            )
            for dimension_index, dimension in enumerate(dimension_order):
                dimension_rows = dimension_scores[
                    dimension_scores["dimension"] == dimension
                ].sort_values("cluster_id")
                feature_detail = dimension_rows["dimension_detail"].iloc[0]
                with st.expander(
                    dimension,
                    icon=":material/category:",
                    expanded=dimension_index == 0,
                ):
                    st.caption(f"Incluye: {feature_detail}")
                    _render_dimension_section_table(dimension_rows)

with tab_compare:
    compare_ids = st.multiselect(
        "Selecciona ejecuciones para comparar",
        options=run_options,
        default=run_options[: min(3, len(run_options))],
        format_func=lambda run_id: _format_run_label(runs_df, run_id),
    )

    if compare_ids:
        selected_runs = [rm.load_run(run_id) for run_id in compare_ids]
        comparability = assess_run_comparability(selected_runs)
        if comparability["directly_comparable"]:
            st.success(
                "Comparacion directa habilitada: dataset, espacio y poblacion coinciden.",
                icon=":material/verified:",
            )
        else:
            st.warning(
                "Ranking deshabilitado. " + " ".join(comparability["reasons"]),
                icon=":material/compare_arrows:",
            )

        comparison_df = runs_df[runs_df["run_id"].isin(compare_ids)].copy()
        comparison_df["run_label"] = comparison_df.apply(_comparison_label, axis=1)

        metric_labels = [spec["label"] for spec in METRIC_SPECS.values()]
        selected_metric_label = st.segmented_control(
            "Métrica para comparar",
            options=metric_labels,
            default=metric_labels[0],
            key="comparison_metric",
        )
        metric_key, spec = next(
            (key, value)
            for key, value in METRIC_SPECS.items()
            if value["label"] == selected_metric_label
        )
        metric_df = comparison_df[
            ["run_id", "algorithm", "run_label", metric_key]
        ].copy()
        metric_df = metric_df.dropna(subset=[metric_key])

        if metric_df.empty:
            st.warning(
                f"No hay valores validos para {spec['label']} en los runs seleccionados.",
                icon=":material/warning:",
            )
        else:
            ascending = spec["direction"] == "menor"
            metric_df = metric_df.sort_values(metric_key, ascending=ascending)
            if comparability["directly_comparable"]:
                best_row = metric_df.iloc[0]
                col_best, col_note = st.columns([1, 2])
                col_best.metric(
                    f"Mejor {spec['label']}",
                    _format_metric(best_row[metric_key], spec["precision"]),
                    best_row["algorithm"],
                )
                col_note.caption(spec["description"])
                comparison_reading = "Ejecuciones comparables; se puede identificar el mejor valor."
            else:
                st.caption(spec["description"] + " Se muestra sin declarar un ganador.")
                comparison_reading = "Lectura descriptiva; estas ejecuciones no son comparables directamente."

            metric_df["metric_description"] = spec["description"]
            metric_df["comparison_reading"] = comparison_reading
            fig_metric = px.bar(
                metric_df,
                x="run_label",
                y=metric_key,
                color="algorithm",
                color_discrete_map=ALGORITHM_COLOR_MAP,
                category_orders={"algorithm": list(ALGORITHM_COLOR_MAP)},
                custom_data=["run_id", "metric_description", "comparison_reading"],
                text=metric_key,
                labels={
                    "run_label": "Ejecucion",
                    metric_key: spec["label"],
                    "algorithm": "Algoritmo",
                },
                title=f"Comparacion individual: {spec['label']}",
            )
            fig_metric.update_traces(
                texttemplate=f"%{{text:.{spec['precision']}f}}",
                textposition="outside",
                hovertemplate=(
                    f"<b>%{{x}}</b><br>{spec['label']}: %{{y:.{spec['precision']}f}}<br>"
                    "Run: %{customdata[0]}<br>%{customdata[1]}<br>"
                    "%{customdata[2]}<extra></extra>"
                ),
            )
            apply_plotly_theme(
                fig_metric,
                ACTIVE_THEME,
                margin={"l": 30, "r": 20, "t": 55, "b": 90},
            )
            fig_metric.update_layout(xaxis_tickangle=-25)
            st.plotly_chart(fig_metric, width="stretch", config=PLOT_CONFIG_ES)

        comparison_columns = [
            column for column in (
                "algorithm",
                "timestamp",
                metric_key,
                "coverage_percentage",
                "noise_percentage",
            )
            if column in comparison_df.columns
        ]
        comparison_display = comparison_df[comparison_columns].copy()
        comparison_display["comparability"] = (
            "Comparables"
            if comparability["directly_comparable"]
            else "Solo lectura descriptiva"
        )
        comparison_display = comparison_display.rename(columns={
            "algorithm": "Algoritmo",
            "timestamp": "Fecha",
            metric_key: spec["label"],
            "coverage_percentage": "Cobertura (%)",
            "noise_percentage": "Ruido (%)",
            "comparability": "Comparabilidad",
        })
        st.dataframe(
            comparison_display,
            width="stretch",
            hide_index=True,
            column_config={
                "Algoritmo": st.column_config.TextColumn(pinned=True),
                "Fecha": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"),
                spec["label"]: st.column_config.NumberColumn(
                    format=f"%.{spec['precision']}f"
                ),
                "Cobertura (%)": st.column_config.NumberColumn(format="%.2f"),
                "Ruido (%)": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        with st.expander("Identificadores y detalle técnico"):
            technical_columns = [
                column for column in (
                    "run_id",
                    "algorithm",
                    "timestamp",
                    "n_clusters",
                    "n_noise",
                )
                if column in comparison_df.columns
            ]
            st.dataframe(
                comparison_df[technical_columns],
                width="stretch",
                hide_index=True,
            )

    if len(compare_ids) >= 2:
        if st.button(
            "Generar reporte comparativo",
            type="primary",
            icon=":material/description:",
        ):
            report = ReportGenerator(rm).compare_runs(compare_ids)
            st.session_state["latest_comparison_report"] = report

        report = st.session_state.get("latest_comparison_report")
        if report and set(report.get("runs_compared", [])) == set(compare_ids):
            st.success(
                f"Reporte comparativo generado: {report['report_name']}",
                icon=":material/check_circle:",
            )
            st.markdown("#### Lectura del reporte")
            st.caption(
                "Compara las ejecuciones con las mismas condiciones. Si no son "
                "comparables, esta tabla sigue siendo descriptiva, no un ranking."
            )
            comparison_report_table = _comparison_summary_table(report)
            st.dataframe(
                comparison_report_table,
                hide_index=True,
                column_config={
                    "Cobertura (%)": st.column_config.NumberColumn(format="%.2f"),
                    "Silhouette": st.column_config.NumberColumn(format="%.4f"),
                    "Davies-Bouldin": st.column_config.NumberColumn(format="%.4f"),
                    "Calinski-Harabasz": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            comparability = report.get("comparability", {})
            if comparability.get("directly_comparable"):
                best = report.get("best_by_metric", {})
                st.info(
                    "Mejor valor por métrica: "
                    f"Silhouette — {best.get('silhouette', 'No disponible')}; "
                    f"Davies-Bouldin — {best.get('davies_bouldin', 'No disponible')}; "
                    f"Calinski-Harabasz — {best.get('calinski_harabasz', 'No disponible')}."
                )
            else:
                reasons = comparability.get("reasons", [])
                st.warning(
                    "No se establece un ranking porque las ejecuciones no son "
                    "directamente comparables. " + " ".join(reasons),
                    icon=":material/info:",
                )
            download_csv, download_json = st.columns(2)
            with download_csv:
                st.download_button(
                    "Descargar comparación métrica CSV",
                    data=comparison_report_table.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"{report['report_name']}.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    width="stretch",
                )
            with download_json:
                with st.expander("JSON técnico", expanded=False):
                    st.download_button(
                        "Descargar trazabilidad JSON",
                        data=json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"),
                        file_name=f"{report['report_name']}.json",
                        mime="application/json",
                        icon=":material/download:",
                        width="stretch",
                    )
    else:
        st.caption("Selecciona al menos dos ejecuciones para generar un reporte comparativo.")
