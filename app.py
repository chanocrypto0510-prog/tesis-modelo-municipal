from pathlib import Path
import re
import html

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import caso_optimizado


DATA = Path(__file__).resolve().parent / "data"
BASE_PATH = DATA / "dataset_base_municipal_2020_2025.csv"
GENERIC_PATH = DATA / "gasto_generica_2020_2025.csv"
CATEGORY_PATH = DATA / "categorias_modelo_2020_2025.csv"
RESULT_PATH = DATA / "resultado_modelo_2020_2025.csv"
METRICS_PATH = DATA / "metricas_modelo_2020_2025.csv"
DETAIL_PATH = DATA / "propuesta_modelo_2020_2025.csv"
HERO_PATH = Path(__file__).parent / "assets" / "portada_modelo_municipal.png"

st.set_page_config(page_title="Modelo municipal 2020–2025", page_icon="📊", layout="wide")
st.markdown(
    """
    <style>
    .percentage-kpi { min-height: 5.3rem; padding-top: 0.15rem; }
    .percentage-kpi-label { color: rgba(250,250,250,.92); font-size: .88rem; font-weight: 600; margin-bottom: .2rem; }
    .percentage-kpi-value { display: inline-block; color: rgb(250,250,250); font-size: 2rem; line-height: 1.2; cursor: help; border-bottom: 1px dotted rgba(124,196,255,.78); }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Cargando datos municipales…")
def load_data():
    base = pd.read_csv(BASE_PATH, dtype={"idmunici": str})
    generic = pd.read_csv(GENERIC_PATH, dtype={"idmunici": str})
    category = pd.read_csv(CATEGORY_PATH, dtype={"idmunici": str})
    result = pd.read_csv(RESULT_PATH, dtype={"idmunici": str})
    metrics = pd.read_csv(METRICS_PATH)
    detail = pd.read_csv(DETAIL_PATH, dtype={"idmunici": str})
    for frame in (base, generic, category, result, detail):
        frame["idmunici"] = frame["idmunici"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    # Alias de presentación: los archivos multianuales usan pim y devengado.
    base["pim_agregado"] = base["pim"]
    base["devengado_agregado"] = base["devengado"]
    base["ci_valido"] = base["ci_municipal"].notna()
    base["senal_equipos_mayores_personal"] = base["computadoras_operativas"] > base["personal_total"]
    mediana_pt = base.groupby("anio")["pt"].transform("median")
    base["senal_proporcion_tecnica_baja"] = base["pt"] < mediana_pt
    base["senal_desalineacion_capacidad"] = base["senal_equipos_mayores_personal"] & base["senal_proporcion_tecnica_baja"]
    base["datos_capacitacion_suficientes"] = base[["personal_total", "personal_tecnico"]].notna().all(axis=1) & (base["personal_total"] > 0)
    base["datos_soporte_suficientes"] = base[["computadoras_operativas", "computadoras_con_internet"]].notna().all(axis=1) & (base["computadoras_operativas"] > 0)
    base["datos_equipos_suficientes"] = base[["personal_total", "computadoras_operativas"]].notna().all(axis=1) & (base["personal_total"] > 0)
    base["brecha_conectividad_limitada"] = (base["computadoras_operativas"] > 0) & ((base["computadoras_con_internet"] / base["computadoras_operativas"]).fillna(1) < 0.5)
    generic = generic.rename(columns={"GENERICA_NOMBRE": "generica_nombre", "pim": "pim_agregado", "devengado": "devengado_agregado"})
    detail = detail.rename(columns={"pim": "pim_categoria", "devengado": "devengado_categoria"})
    return base, generic, category, result, metrics, detail


def money(value):
    if pd.isna(value):
        return "No disponible"
    value = float(value)
    if abs(value) >= 1_000_000_000:
        return f"S/ {value / 1_000_000_000:.2f} mil millones"
    if abs(value) >= 1_000_000:
        return f"S/ {value / 1_000_000:.2f} millones"
    if abs(value) >= 1_000:
        return f"S/ {value / 1_000:.1f} mil"
    return f"S/ {value:,.0f}"


def money_with_pim_share(value, pim):
    """Presenta un saldo en monto y como proporción del PIM del mismo ámbito."""
    share = float(value) / float(pim) if pd.notna(pim) and float(pim) else 0
    return f"{money(value)} · {share:.2%} del PIM"


def share_pct(value, total):
    """Porcentaje seguro para tarjetas y gráficos de resultados."""
    return 100 * float(value) / float(total) if pd.notna(total) and float(total) else 0.0


def pim_percentage_metric(container, label, value, pim, *, base_label="PIM"):
    """Tarjeta que prioriza el porcentaje y conserva el importe en el tooltip."""
    visible_label = html.escape(f"{label} (% del {base_label})")
    tooltip = html.escape(f"Valor absoluto: {money(value)}.", quote=True)
    container.markdown(
        f'<div class="percentage-kpi"><div class="percentage-kpi-label">{visible_label}</div>'
        f'<span class="percentage-kpi-value" title="{tooltip}">{share_pct(value, pim):.2f}%</span></div>',
        unsafe_allow_html=True,
    )


def count_percentage_metric(container, label, count, total):
    """Tarjeta de señal: porcentaje visible y número de municipalidades al pasar el cursor."""
    visible_label = html.escape(f"{label} (% de municipalidades)")
    tooltip = html.escape(f"Municipalidades que cumplen esta condición: {int(count):,} de {int(total):,}.", quote=True)
    container.markdown(
        f'<div class="percentage-kpi"><div class="percentage-kpi-label">{visible_label}</div>'
        f'<span class="percentage-kpi-value" title="{tooltip}">{share_pct(count, total):.2f}%</span></div>',
        unsafe_allow_html=True,
    )


def money_table(frame, columns):
    return frame.style.format({column: money for column in columns if column in frame.columns})


def filtered_data(base):
    st.sidebar.header("Filtros")
    years = sorted(base["anio"].dropna().astype(int).unique())
    year = st.sidebar.selectbox("Año", years, index=len(years) - 1)
    base = base.loc[base["anio"] == year]
    department = st.sidebar.selectbox("Departamento", ["Todos"] + sorted(base["Departamento"].dropna().unique()))
    data = base if department == "Todos" else base.loc[base["Departamento"] == department]
    province = st.sidebar.selectbox("Provincia", ["Todas"] + sorted(data["Provincia"].dropna().unique()))
    data = data if province == "Todas" else data.loc[data["Provincia"] == province]
    municipality_options = data.sort_values("municipalidad_mef")["idmunici"].tolist()
    labels = dict(zip(data["idmunici"], data["municipalidad_mef"]))
    municipality = st.sidebar.selectbox(
        "Municipalidad", ["Todas"] + municipality_options,
        format_func=lambda item: "Todas" if item == "Todas" else labels.get(item, item),
    )
    return data if municipality == "Todas" else data.loc[data["idmunici"] == municipality]


def story_header(question, answer):
    st.subheader(question)
    st.info(answer)


def registration_data(base):
    """Prepara los registros con una numeración estable para las tres fichas."""
    records = base.sort_values(["anio", "municipalidad_mef", "idmunici"]).reset_index(drop=True).copy()
    records.insert(0, "N°", range(1, len(records) + 1))
    records["pim_total_anual"] = records.groupby("anio")["pim"].transform("sum")
    records["participacion_presupuestal"] = records["pim"] / records["pim_total_anual"]
    return records


def registration_filters(records, key_prefix):
    """Filtros equivalentes a los de una tabla: solo año y municipalidad."""
    years = sorted(records["anio"].dropna().astype(int).unique())
    municipalities = sorted(records["municipalidad_mef"].dropna().unique())
    left, right = st.columns(2)
    with left:
        chosen_years = st.multiselect(
            "Filtrar por año",
            years,
            default=years,
            key=f"{key_prefix}_years",
            help="Seleccione uno o más años. Por defecto se muestran todos.",
        )
    with right:
        chosen_municipalities = st.multiselect(
            "Filtrar por municipalidad",
            municipalities,
            key=f"{key_prefix}_municipalities",
            placeholder="Todas las municipalidades",
            help="Deje este campo vacío para mostrar todas las municipalidades.",
        )

    filtered = records.loc[records["anio"].isin(chosen_years)].copy()
    if chosen_municipalities:
        filtered = filtered.loc[filtered["municipalidad_mef"].isin(chosen_municipalities)].copy()
    return filtered


def show_registration_table(frame, column_map, formats):
    """Muestra 15 filas aproximadamente y conserva desplazamiento para el resto."""
    display = frame.loc[:, list(column_map)].rename(columns=column_map)
    st.caption(
        f"Se muestran {len(display):,} registros. La tabla presenta aproximadamente 15 filas a la vez; "
        "utilice la barra de desplazamiento vertical para revisar los demás registros."
    )
    st.dataframe(
        display.style.format({column_map[source]: formatter for source, formatter in formats.items()}),
        use_container_width=True,
        hide_index=True,
        height=600,
    )


def formula_tooltips(items):
    """Muestra nombres breves; la fórmula completa aparece al pasar el cursor por el ícono."""
    st.markdown(
        """
        <style>
        .formula-chip {
            display: inline-block;
            margin: 0.15rem 0 0.45rem 0;
            padding: 0.45rem 0.65rem;
            border: 1px solid rgba(151, 166, 195, 0.42);
            border-radius: 0.45rem;
            color: #f7f7f7;
            background: rgba(35, 44, 61, 0.55);
            cursor: help;
        }
        .formula-icon { color: #7cc4ff; font-weight: 700; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Pase el cursor sobre ⓘ para ver la fórmula o la definición del componente.")
    columns = st.columns(min(3, len(items)))
    for index, (label, formula) in enumerate(items):
        with columns[index % len(columns)]:
            safe_label = html.escape(label)
            safe_formula = html.escape(formula, quote=True)
            st.markdown(
                f'<span class="formula-chip" title="{safe_formula}"><strong>{safe_label}</strong> <span class="formula-icon">ⓘ</span></span>',
                unsafe_allow_html=True,
            )


def registration_sheet(base, sheet):
    """Fichas literales de registro con los campos y fórmulas usados en el estudio."""
    records = registration_data(base)

    if sheet == "Ficha de registro 1: Eficiencia presupuestal":
        st.subheader("Ficha de registro 1 — Eficiencia presupuestal")
        st.caption("Fuente: Open Data - MEF | Periodo: 2020–2025 | Escala: razón")
        st.write("**Indicadores:** PIM, monto devengado y porcentaje de ejecución presupuestal.")
        st.markdown("#### Fórmulas de la ficha")
        formula_tooltips(
            [
                ("PIM municipal", "Suma del Presupuesto Institucional Modificado registrado por MEF para cada municipalidad y año."),
                ("Monto devengado", "Suma del gasto devengado registrado por MEF para cada municipalidad y año."),
                ("Ejecución presupuestal (%)", "(Monto devengado / PIM) × 100."),
            ]
        )
        filtered = registration_filters(records, "ficha_eficiencia")
        show_registration_table(
            filtered,
            {
                "N°": "N°",
                "municipalidad_mef": "Municipalidad",
                "anio": "Año",
                "pim": "PIM",
                "devengado": "Monto devengado",
                "ejecucion_presupuestal_pct": "Ejecución presupuestal (%)",
            },
            {"N°": "{:,.0f}", "anio": "{:.0f}", "pim": money, "devengado": money, "ejecucion_presupuestal_pct": "{:.2f}%"},
        )
    elif sheet == "Ficha de registro 2: Capacidad institucional":
        st.subheader("Ficha de registro 2 — Capacidad institucional")
        st.caption("Fuente: RENAMU | Periodo: 2020–2025 | Escala: razón")
        st.write("**Indicadores:** proporción de personal técnico (PT), gestión administrativa (GA), capacidad tecnológica (CT) y capacidad institucional (CI).")
        st.markdown("#### Fórmulas de la ficha")
        formula_tooltips(
            [
                ("PT - Proporción de personal técnico", "PT = (P19_2_T + P19_3_T) / P19D_T. P19D_T es el personal total."),
                ("GA - Gestión administrativa", "GA = [(P16_4 = 4) + (P16_5 = 5) + (P17_2 = 2) + (P17_3 = 3) + (P17_4 = 4) + (P17_5 = 5) + (P17_6 = 6)] / 7. Cada condición cumplida vale 1; las demás, 0."),
                ("CT - Capacidad tecnológica", "CT = [min(1, computadoras operativas / personal total) + min(1, computadoras con internet / computadoras operativas)] / 2."),
                ("CI - Capacidad institucional", "CI = (PT + GA + CT) / 3. Si un denominador es 0, el componente se muestra como No calculable."),
            ]
        )
        filtered = registration_filters(records, "ficha_capacidad_registro")
        show_registration_table(
            filtered,
            {
                "N°": "N°",
                "municipalidad_mef": "Municipalidad",
                "anio": "Año",
                "pt": "PT",
                "ga": "GA",
                "ct": "CT",
                "ci_municipal": "CI",
            },
            {"N°": "{:,.0f}", "anio": "{:.0f}", "pt": "{:.2%}", "ga": "{:.2%}", "ct": "{:.2%}", "ci_municipal": "{:.2%}"},
        )
    else:
        st.subheader("Ficha de registro 3 — Distribución presupuestal")
        st.caption("Fuente: Open Data - MEF | Periodo: 2020–2025 | Escala: razón")
        st.write("**Indicadores:** PIM municipal, PIM total de municipalidades analizadas y participación presupuestal.")
        st.markdown("#### Fórmulas de la ficha")
        formula_tooltips(
            [
                ("PIM municipal", "Suma del PIM de la municipalidad en el año analizado."),
                ("PIM total municipal del año", "Σ PIM de todas las municipalidades incluidas en el mismo año."),
                ("Participación presupuestal (%)", "(PIM municipal / PIM total municipal del año) × 100."),
            ]
        )
        filtered = registration_filters(records, "ficha_distribucion_registro")
        show_registration_table(
            filtered,
            {
                "N°": "N°",
                "municipalidad_mef": "Municipalidad",
                "anio": "Año",
                "pim": "PIM municipal",
                "pim_total_anual": "PIM total municipal del año",
                "participacion_presupuestal": "Participación presupuestal (%)",
            },
            {"N°": "{:,.0f}", "anio": "{:.0f}", "pim": money, "pim_total_anual": money, "participacion_presupuestal": "{:.4%}"},
        )


def go_to_section(section):
    """Cambia de la portada a la sección elegida sin perder la navegación lateral."""
    st.session_state["section"] = section


def home_view():
    """Portada del sistema: presenta el propósito antes de entrar a los dashboards."""
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        if HERO_PATH.exists():
            st.image(str(HERO_PATH), use_container_width=True)
        else:
            st.info("La imagen de portada no está disponible todavía.")
    with right:
        st.title("Modelo de programación lineal para optimizar la distribución y ejecución de los recursos públicos en municipalidades del Perú, 2026")
        st.markdown("#### Sistema de apoyo para el análisis municipal")
        st.write(
            "Explora los indicadores construidos con MEF y RENAMU para el periodo 2020–2025, "
            "la validación del modelo y el escenario de priorización del saldo no ejecutado."
        )
        st.caption("La programación lineal prioriza una parte del saldo no ejecutado bajo reglas verificables; no modifica el gasto histórico ni transfiere recursos entre municipalidades.")
        st.markdown("### ¿Qué deseas revisar?")
        st.button(
            "Fichas de registro",
            help="Indicadores de capacidad institucional, eficiencia y distribución presupuestal.",
            use_container_width=True,
            type="primary",
            on_click=go_to_section,
            args=("Ficha de registros",),
        )
        st.button(
            "Métricas de calidad",
            help="Validación teórica frente a los resultados empíricos del modelo.",
            use_container_width=True,
            on_click=go_to_section,
            args=("Métricas de calidad",),
        )
        st.button(
            "Resultado de la investigación",
            help="Situación real, escenario optimizado y comparación por categoría.",
            use_container_width=True,
            on_click=go_to_section,
            args=("Resultado de la investigación",),
        )

    st.divider()
    st.markdown("### Enfoque de investigación")
    objective, independent, dependent = st.columns([1.35, 1, 1])
    with objective:
        st.markdown("**Objetivo del modelo**")
        st.write("Optimizar la distribución y ejecución de los recursos públicos en municipalidades del Perú, 2026, mediante un modelo de programación lineal.")
    with independent:
        st.markdown("**Variable independiente**")
        st.write("Modelo basado en programación lineal")
    with dependent:
        st.markdown("**Variable dependiente**")
        st.write("Distribución y ejecución de los recursos públicos")


def capacity_view(data, full_base):
    story_header("¿Con qué capacidad institucional cuentan las municipalidades?", "Este panel integra personal técnico, gestión administrativa y tecnología. La capacidad institucional es un índice de 0 a 1; un valor mayor representa mayor capacidad relativa.")
    reference = full_base.loc[full_base["anio"].isin(data["anio"].unique())]
    technical_median = reference["pt"].median()
    internet_ratio = (data["computadoras_con_internet"].sum() / data["computadoras_operativas"].sum()) if data["computadoras_operativas"].sum() else 0
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Municipalidades analizadas", f"{len(data):,}")
    k2.metric("Capacidad institucional promedio", f"{data['ci_municipal'].mean():.3f}")
    k3.metric("Proporción técnica promedio", f"{data['pt'].mean():.1%}")
    k4.metric("Equipos con internet", f"{internet_ratio:.1%}")

    b1, b2, b3 = st.columns(3)
    if b1.button("Ver componentes", key="cap_componentes", use_container_width=True):
        st.session_state["ficha_capacidad"] = "componentes"
    if b2.button("Ver señales de revisión", key="cap_senales", use_container_width=True):
        st.session_state["ficha_capacidad"] = "senales"
    if b3.button("Ver detalle municipal", key="cap_detalle", use_container_width=True):
        st.session_state["ficha_capacidad"] = "detalle"
    view = st.session_state.get("ficha_capacidad", "componentes")

    if view == "componentes":
        components = pd.DataFrame({"Componente": ["Personal técnico (PT)", "Gestión administrativa (GA)", "Capacidad tecnológica (CT)"], "Porcentaje": [100 * data["pt"].mean(), 100 * data["ga"].mean(), 100 * data["ct"].mean()]})
        figure = px.bar(components, x="Componente", y="Porcentaje", range_y=[0, 100], color="Componente", text="Porcentaje", title="¿Cuál componente explica la capacidad institucional?")
        figure.update_traces(texttemplate="%{text:.1f}%", hovertemplate="<b>%{x}</b><br>Valor promedio: %{y:.1f}%<extra></extra>")
        figure.update_layout(yaxis_title="Porcentaje")
        st.plotly_chart(figure, use_container_width=True)
        st.caption("CI = (PT + GA + CT) / 3. El gráfico permite identificar cuál de los tres componentes requiere mayor atención en el ámbito filtrado.")
    elif view == "senales":
        equipment_over_staff = int((data["computadoras_operativas"] > data["personal_total"]).sum())
        low_technical = int((data["pt"] < technical_median).sum())
        combined = int(data["senal_desalineacion_capacidad"].sum())
        a, b, c = st.columns(3)
        a.metric("Equipos > personal", f"{equipment_over_staff:,}")
        b.metric("Proporción técnica baja", f"{low_technical:,}")
        c.metric("Señal combinada", f"{combined:,}")
        st.warning(f"La proporción técnica baja se identifica frente a la mediana nacional del año ({technical_median:.1%}). Son señales para revisión; no prueban mal gasto.")
    else:
        fields = ["municipalidad_mef", "Departamento", "Provincia", "personal_total", "personal_tecnico", "computadoras_operativas", "computadoras_con_internet", "pt", "ga", "ct", "ci_municipal"]
        detail = data[fields].sort_values("ci_municipal")
        st.dataframe(detail.style.format({"personal_total": "{:,.0f}", "personal_tecnico": "{:,.0f}", "computadoras_operativas": "{:,.0f}", "computadoras_con_internet": "{:,.0f}", "pt": "{:.1%}", "ga": "{:.1%}", "ct": "{:.1%}", "ci_municipal": "{:.3f}"}), use_container_width=True, hide_index=True)


def execution_view(data, generic):
    story_header("¿Cómo se utilizó el presupuesto?", "La ejecución histórica muestra cuánto se presupuestó, cuánto se devengó y qué saldo quedó sin ejecutar.")
    total_pim = data["pim_agregado"].sum()
    total_dev = data["devengado_agregado"].sum()
    total_balance = max(0, total_pim - total_dev)
    execution_rate = total_dev / total_pim if total_pim else 0
    cols = st.columns(4)
    cols[0].metric("PIM", money(total_pim))
    cols[1].metric("Devengado", money(total_dev))
    cols[2].metric("Saldo no ejecutado", money_with_pim_share(total_balance, total_pim))
    cols[3].metric("Ejecución presupuestal", f"{execution_rate:.2%}")
    selected_keys = data[["anio", "idmunici"]].drop_duplicates()
    chart = generic.merge(selected_keys, on=["anio", "idmunici"], how="inner").groupby("generica_nombre", as_index=False)[["pim_agregado", "devengado_agregado"]].sum()
    b1, b2 = st.columns(2)
    if b1.button("Ver resumen PIM, devengado y saldo", key="ejec_resumen", use_container_width=True):
        st.session_state["ficha_ejecucion"] = "resumen"
    if b2.button("Ver gasto por categoría MEF", key="ejec_mef", use_container_width=True):
        st.session_state["ficha_ejecucion"] = "mef"
    if st.session_state.get("ficha_ejecucion", "resumen") == "resumen":
        summary = pd.DataFrame({"Etapa": ["PIM asignado", "Devengado real", "Saldo no ejecutado"], "Monto": [total_pim, total_dev, total_balance]})
        summary["Monto legible"] = summary["Monto"].map(money)
        summary.loc[summary["Etapa"] == "Saldo no ejecutado", "Monto legible"] = money_with_pim_share(total_balance, total_pim)
        figure = px.bar(summary, x="Etapa", y="Monto", color="Etapa", text="Monto legible", custom_data=["Monto legible"], title="Del PIM al saldo no ejecutado")
        figure.update_traces(texttemplate="%{text}", hovertemplate="<b>%{x}</b><br>Monto: %{customdata[0]}<extra></extra>")
        st.plotly_chart(figure, use_container_width=True)
        st.info("El saldo no ejecutado no significa automáticamente mal uso: es el monto que requiere revisión antes de que el modelo pueda priorizar una parte bajo reglas verificables.")
    else:
        chart = chart.melt(id_vars="generica_nombre", var_name="Momento", value_name="Monto")
        chart["Monto legible"] = chart["Monto"].map(money)
        figure = px.bar(chart, x="generica_nombre", y="Monto", color="Momento", barmode="group", custom_data=["Monto legible"], title="Presupuesto y devengado por genérica de gasto MEF")
        figure.update_traces(hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{customdata[0]}<extra></extra>")
        st.plotly_chart(figure, use_container_width=True)
        st.caption("Este detalle permite observar en qué genéricas MEF se concentró el presupuesto y el gasto real.")


def distribution_view(data, full_base):
    story_header("¿Cómo se distribuye el presupuesto asignado?", "La distribución presupuestal mide qué participación del PIM de las municipalidades analizadas corresponde a cada municipalidad o territorio, dentro del mismo año.")
    reference = full_base.loc[full_base["anio"].isin(data["anio"].unique())]
    reference_pim = reference["pim_agregado"].sum()
    selected_pim = data["pim_agregado"].sum()
    participation = selected_pim / reference_pim if reference_pim else 0
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("PIM del ámbito seleccionado", money(selected_pim))
    k2.metric("PIM total municipal analizado", money(reference_pim))
    k3.metric("Participación presupuestal", f"{participation:.2%}")
    k4.metric("Municipalidades incluidas", f"{len(data):,}")
    b1, b2, b3 = st.columns(3)
    if b1.button("Ver distribución territorial", key="dist_territorial", use_container_width=True):
        st.session_state["ficha_distribucion"] = "territorial"
    if b2.button("Ver participación municipal", key="dist_municipal", use_container_width=True):
        st.session_state["ficha_distribucion"] = "municipal"
    if b3.button("Ver fórmula e interpretación", key="dist_formula", use_container_width=True):
        st.session_state["ficha_distribucion"] = "formula"
    view = st.session_state.get("ficha_distribucion", "territorial")
    if view == "territorial":
        territorial = data.groupby("Departamento", as_index=False)["pim_agregado"].sum()
        territorial["Participación"] = territorial["pim_agregado"] / reference_pim
        territorial["Monto legible"] = territorial["pim_agregado"].map(money)
        territorial["Participación legible"] = territorial["Participación"].map(lambda value: f"{value:.2%}")
        figure = px.bar(territorial.sort_values("pim_agregado"), x="pim_agregado", y="Departamento", orientation="h", text="Monto legible", custom_data=["Monto legible", "Participación legible"], title="¿En qué departamentos se concentra el PIM?")
        figure.update_traces(texttemplate="%{text}", hovertemplate="<b>%{y}</b><br>PIM: %{customdata[0]}<br>Participación: %{customdata[1]}<extra></extra>")
        st.plotly_chart(figure, use_container_width=True)
    elif view == "municipal":
        municipal = data[["municipalidad_mef", "Departamento", "pim_agregado"]].copy()
        municipal["Participación presupuestal"] = municipal["pim_agregado"] / reference_pim
        municipal = municipal.sort_values("pim_agregado", ascending=False)
        st.dataframe(municipal.style.format({"pim_agregado": money, "Participación presupuestal": "{:.3%}"}), use_container_width=True, hide_index=True)
    else:
        st.info("**Fórmula:** Participación presupuestal (%) = PIM de la municipalidad / Σ PIM de las municipalidades analizadas en el mismo año × 100. No evalúa si la asignación es suficiente o justa; muestra cómo se concentra el presupuesto dentro del conjunto analizado.")


def metric_filters(base):
    """Filtros locales para las métricas: permiten comparar varios territorios a la vez."""
    st.sidebar.header("Filtros de métricas")
    years = sorted(base["anio"].dropna().astype(int).unique())
    selected_years = st.sidebar.multiselect("Año", years, default=[max(years)], key="metric_years")
    data = base.loc[base["anio"].isin(selected_years or years)].copy()

    departments = sorted(data["Departamento"].dropna().unique())
    selected_departments = st.sidebar.multiselect("Departamento", departments, key="metric_departments", placeholder="Todos los departamentos")
    if selected_departments:
        data = data.loc[data["Departamento"].isin(selected_departments)]

    provinces = sorted(data["Provincia"].dropna().unique())
    selected_provinces = st.sidebar.multiselect("Provincia", provinces, key="metric_provinces", placeholder="Todas las provincias")
    if selected_provinces:
        data = data.loc[data["Provincia"].isin(selected_provinces)]

    municipality_lookup = data[["idmunici", "municipalidad_mef"]].drop_duplicates("idmunici").sort_values("municipalidad_mef")
    municipality_labels = municipality_lookup.set_index("idmunici")["municipalidad_mef"].to_dict()
    selected_municipalities = st.sidebar.multiselect(
        "Municipalidad", municipality_lookup["idmunici"].tolist(),
        key="metric_municipalities", placeholder="Todas las municipalidades",
        format_func=lambda item: municipality_labels.get(item, item),
    )
    if selected_municipalities:
        data = data.loc[data["idmunici"].isin(selected_municipalities)]
    return data


def metric_scope(data, result, detail):
    """Calcula las métricas solo para el ámbito seleccionado en los filtros."""
    keys = data[["anio", "idmunici"]].drop_duplicates()
    scenario = result.merge(keys, on=["anio", "idmunici"], how="inner")
    category = detail.merge(keys, on=["anio", "idmunici"], how="inner")
    total_pim = scenario["pim"].sum()
    total_dev = scenario["devengado"].sum()
    total_saldo = scenario["saldo_ejecucion"].sum()
    total_proposed = scenario["monto_propuesto_total"].sum()
    total_review = scenario["saldo_no_recomendado"].sum()
    balance_error = abs(total_saldo - total_proposed - total_review)
    balance_pct = 100 if total_saldo == 0 else max(0, 100 * (1 - balance_error / total_saldo))

    category_checks = category.merge(
        data[["anio", "idmunici", "datos_capacitacion_suficientes", "datos_soporte_suficientes", "datos_equipos_suficientes", "brecha_conectividad_limitada"]],
        on=["anio", "idmunici"], how="left",
    )
    data_column = category_checks["categoria"].map({
        "Capacitación": "datos_capacitacion_suficientes",
        "Soporte y sistemas": "datos_soporte_suficientes",
        "Equipos y comunicaciones": "datos_equipos_suficientes",
    })
    required_data = pd.Series([category_checks.iloc[index][column] for index, column in enumerate(data_column)], index=category_checks.index).fillna(False)
    nonnegative = category_checks["monto_propuesto"] >= -0.01
    within_category_balance = category_checks["monto_propuesto"] <= category_checks["saldo_categoria"] + 0.01
    data_eligibility = required_data | (category_checks["monto_propuesto"] <= 0.01)
    category_with_saldo = category_checks.merge(scenario[["anio", "idmunici", "saldo_ejecucion"]], on=["anio", "idmunici"], how="left")
    concentration = category_with_saldo["monto_propuesto"] <= 0.70 * category_with_saldo["saldo_ejecucion"] + 0.01
    municipal_balance = (scenario["saldo_ejecucion"] - scenario["monto_propuesto_total"] - scenario["saldo_no_recomendado"]).abs() <= 0.01
    protected = data.loc[data["senal_desalineacion_capacidad"], ["anio", "idmunici"]]
    equipment = category.loc[category["categoria"] == "Equipos y comunicaciones"].merge(protected, on=["anio", "idmunici"], how="inner")
    protection = equipment["monto_propuesto"] <= 0.01
    category_wide = category_checks.pivot_table(index=["anio", "idmunici", "brecha_conectividad_limitada"], columns="categoria", values="monto_propuesto", aggfunc="sum", fill_value=0).reset_index()
    limited_connectivity = category_wide.loc[category_wide["brecha_conectividad_limitada"]]
    connectivity_first = limited_connectivity.get("Equipos y comunicaciones", pd.Series(dtype=float)) <= limited_connectivity.get("Soporte y sistemas", pd.Series(dtype=float)) + 0.01
    checks = pd.concat([nonnegative, within_category_balance, data_eligibility, concentration, municipal_balance, protection, connectivity_first], ignore_index=True)
    restrictions_pct = 100 * checks.mean() if len(checks) else 100.0

    historical_index = category["indice_historico"].sum()
    scenario_index = category["indice_escenario"].sum()
    improvement = 100 * (scenario_index - historical_index) / historical_index if historical_index else float("nan")
    categories = category.groupby("categoria", as_index=False).agg(
        **{"Índice histórico": ("indice_historico", "sum"), "Índice escenario": ("indice_escenario", "sum"), "Saldo priorizado": ("monto_propuesto", "sum")}
    )
    return {
        "scenario": scenario, "category": category, "total_pim": total_pim, "total_dev": total_dev,
        "total_saldo": total_saldo, "total_proposed": total_proposed, "total_review": total_review,
        "balance_pct": balance_pct, "checks": checks, "restrictions_pct": restrictions_pct,
        "historical_index": historical_index, "scenario_index": scenario_index,
        "improvement": improvement, "categories": categories,
    }


def metric_matrix(scope):
    improvement = scope["improvement"]
    return pd.DataFrame([
        [1, "Cumplimiento del balance presupuestal", "El saldo no ejecutado queda explicado entre saldo priorizado y saldo para revisión.", "100%", f"{scope['balance_pct']:.2f}%", "V" if scope["balance_pct"] >= 99.99 else "No cumple", "Conserva el saldo disponible; no crea presupuesto."],
        [2, "Cumplimiento de restricciones", "Verifica límites por categoría, datos mínimos, balance municipal, conectividad y protección de equipos.", "100%", f"{scope['restrictions_pct']:.2f}%", "V" if scope["restrictions_pct"] >= 99.99 else "No cumple", "Las asignaciones son factibles bajo las reglas definidas."],
        [3, "Mejora de priorización", "Compara el índice de prioridad histórico con el índice logrado por el escenario.", "> 0%", f"{improvement:.2f}%" if pd.notna(improvement) else "No calculable", "V" if pd.notna(improvement) and improvement > 0 else "No cumple", "Mide la reorientación del saldo hacia brechas; no predice gasto futuro."],
    ], columns=["N.°", "Métrica", "Significado", "Valor teórico", "Valor empírico", "Valor de verdad", "Interpretación"])


def priority_result_explanation(scope):
    """Traduce los casos límite de la métrica para evitar un 0% ambiguo."""
    improvement = scope["improvement"]
    if not pd.notna(improvement):
        return (
            "info",
            "**No calculable:** el ámbito seleccionado no tiene un Índice de Prioridad histórico mayor que cero. "
            "Por ello no es posible dividir y comparar la mejora porcentual. Tampoco se identificó saldo priorizable en las categorías evaluadas.",
        )
    if abs(improvement) < 0.005:
        return (
            "warning",
            "**Mejora de 0.00%:** existe un índice histórico, pero el escenario no logró aumentarlo. "
            "Esto puede ocurrir porque no hay saldo elegible, no se activaron brechas compatibles o las restricciones impidieron una nueva asignación.",
        )
    if improvement < 0:
        return (
            "warning",
            "**Mejora negativa:** el índice del escenario es menor que el histórico. Este ámbito debe revisarse antes de utilizar la propuesta.",
        )
    return (
        "success",
        "**Mejora positiva:** el escenario incrementa el Índice de Prioridad Presupuestal respecto al uso histórico, sin modificar el gasto ya ejecutado.",
    )


def thesis_metrics_view(base, result, detail):
    title, choice = st.columns([2, 1])
    title.title("Métricas de calidad")
    selected = choice.selectbox("Seleccione la hipótesis", ["A", "B", "C", "General"], key="thesis_metric_choice")
    st.caption("Resultados nacionales de la tesis · 2020–2025 · 11,295 registros municipalidad-año. Los valores indicados como reportados proceden del informe y no se recalculan con filtros.")
    st.info("Los resultados del escenario son propuestas del modelo; no representan gasto realmente ejecutado.")
    cols = ["Métrica", "Significado", "Criterio de cumplimiento", "Valor obtenido", "Valor de verdad", "Interpretación"]
    a = [
        ["Ejecución presupuestal potencial", "PIM que podría ejecutarse con la propuesta.", "Mayor que 72.96% histórico", "73.12%", "Verdadero", "Supera el escenario histórico en 0.16 puntos porcentuales."],
        ["Municipalidades-año con mejora potencial", "Registros cuya ejecución potencial supera la histórica.", "Mayor que 0%", "4,634 de 11,295 (41.03%)", "Verdadero", "La mejora alcanza a 4,634 registros, no necesariamente a municipalidades distintas."],
        ["Wilcoxon unilateral", "Contrasta las diferencias pareadas; valor reportado en la tesis.", "p ajustado < 0.05", "Z = 58.96; p ajustado < 0.001", "Verdadero", "Resultado nacional reportado en el informe, no recalculado aquí."],
    ]
    b = [
        ["Saldo priorizado con capacidad institucional", "Saldo propuesto utilizando los indicadores institucionales.", "Mayor que S/ 80.45 millones del escenario base", "S/ 485.08 millones", "Verdadero", "La tesis reporta S/ 80.45 millones sin capacidad institucional."],
        ["Municipalidades-año con incremento de priorización", "Registros con incremento al incorporar capacidad institucional.", "Mayor que 0%", "4,332 de 11,295 (38.35%)", "Verdadero", "Valor nacional reportado en la tesis."],
        ["Municipalidades-año sin disminución", "Registros sin reducción frente al escenario base.", "100%", "11,295 de 11,295 (100%)", "Verdadero", "Valor nacional reportado en la tesis."],
        ["Wilcoxon unilateral", "Contrasta ambos escenarios pareados; valor reportado en la tesis.", "p ajustado < 0.05", "Z = 57.00; p ajustado < 0.001", "Verdadero", "Resultado nacional reportado en el informe, no recalculado aquí."],
    ]
    c = [
        ["Índice del escenario modelado", "Índice ponderado histórico más la propuesta.", "Mayor que 1,298,641,002.42", "1,615,115,589.79", "Verdadero", "El índice modelado supera la referencia histórica."],
        ["Mejora del índice de prioridad", "Variación porcentual respecto al índice histórico.", "Mayor que 0%", "24.37%", "Verdadero", "Aumento del índice definido para el modelo."],
        ["Pares con mejora de prioridad", "Registros comparables con índice modelado mayor al histórico.", "Mayor que 0%", "4,634 de 10,008 (46.30%)", "Verdadero", "Los demás pares comparables no presentaron aumento."],
        ["Wilcoxon unilateral", "Contrasta los índices pareados; valor reportado en la tesis.", "p ajustado < 0.05", "p ajustado < 0.001", "Verdadero", "Resultado nacional reportado en el informe, no recalculado aquí."],
    ]
    general = [
        ["A · Eficiencia presupuestal", "Ejecución presupuestal potencial.", "Mayor que 72.96%", "73.12%", "Verdadero", "Supera la ejecución histórica."],
        ["B · Capacidad institucional", "Saldo priorizado con capacidad institucional.", "Mayor que S/ 80.45 millones", "S/ 485.08 millones", "Verdadero", "Comparación nacional reportada en la tesis."],
        ["C · Distribución presupuestal", "Índice de prioridad modelado.", "Mayor que 1,298,641,002.42", "1,615,115,589.79", "Verdadero", "El índice modelado supera el histórico."],
    ]
    info = {
        "A": ("Eficiencia presupuestal", "Evalúa cuánto del presupuesto se utiliza y cuánto podría aprovecharse en el escenario propuesto."),
        "B": ("Capacidad institucional", "Examina cómo los indicadores de personal, gestión y tecnología participan en la priorización del modelo."),
        "C": ("Distribución presupuestal", "Evalúa cómo se orienta el saldo disponible hacia categorías según los puntajes de prioridad."),
        "General": ("Evaluación general", "Reúne los resultados de las hipótesis específicas A, B y C presentados en la tesis."),
    }
    heading, status = st.columns([3, 1])
    heading.subheader(info[selected][0])
    heading.write(info[selected][1])
    status.metric("Estado de cumplimiento del indicador", "Cumple", help="Estado nacional reportado en la tesis para los criterios indicados.")
    rows = {"A": a, "B": b, "C": c, "General": general}[selected]
    st.dataframe(pd.DataFrame(rows, columns=cols), use_container_width=True, hide_index=True)
    if selected in ("B", "General"):
        st.caption("La comparación sin capacidad institucional se muestra como resultado reportado en la tesis; su escenario base aún no está disponible para recalcularlo en el dashboard.")
    if selected == "General":
        st.subheader("Conjunción lógica")
        st.write("La conjunción lógica reúne varias condiciones y es verdadera cuando todas ellas se cumplen. Aquí resume los resultados nacionales de A, B y C según los criterios establecidos en la tesis.")
        st.code("A ∧ B ∧ C = V ∧ V ∧ V = V", language=None)
        st.success("Resultado de la conjunción: verdadero, según la evaluación reportada en la tesis para el escenario modelado.")
def metrics_view(base, result, detail):
    thesis_metrics_view(base, result, detail)
    return
    st.title("Métricas de calidad")
    st.caption("Validación del escenario de programación lineal. Seleccione una métrica para analizarla con filtros territoriales y temporales.")
    pages = ["Resumen ejecutivo", "Balance presupuestal", "Restricciones", "Priorización"]
    current = st.session_state.get("metric_page", pages[0])
    buttons = st.columns(4)
    labels = ["Resumen ejecutivo", "Balance presupuestal", "Restricciones", "Mejora de priorización"]
    for column, page, label in zip(buttons, pages, labels):
        if column.button(label, key=f"metric_page_{page}", use_container_width=True, type="primary" if current == page else "secondary"):
            st.session_state["metric_page"] = page
            current = page

    data = metric_filters(base)
    if data.empty:
        st.warning("No hay registros para la combinación de filtros elegida.")
        return
    scope = metric_scope(data, result, detail)
    coverage = 100 * data["ci_valido"].mean()
    period = ", ".join(map(str, sorted(data["anio"].unique())))
    st.caption(f"Ámbito: {period} · {len(data):,} municipalidades-año. Los resultados se recalculan con los filtros laterales.")

    if current == "Resumen ejecutivo":
        st.subheader("¿El escenario es válido y agrega prioridad en este ámbito?")
        c1, c2, c3 = st.columns(3)
        c1.metric("Balance presupuestal", f"{scope['balance_pct']:.2f}%", help="Referencia teórica: 100%.")
        c2.metric("Restricciones cumplidas", f"{scope['restrictions_pct']:.2f}%", help="Referencia teórica: 100%.")
        c3.metric("Mejora de priorización", f"{scope['improvement']:.2f}%" if pd.notna(scope["improvement"]) else "No calculable", help="Referencia teórica: mayor que 0%.")
        st.info("Lectura ejecutiva: el balance y las restricciones confirman que la propuesta es factible; la mejora de priorización indica cuánto aumenta el índice definido para dirigir el saldo hacia las brechas consideradas.")
        message_type, message = priority_result_explanation(scope)
        getattr(st, message_type)(message)
        st.markdown("#### Matriz de validación")
        st.dataframe(metric_matrix(scope), use_container_width=True, hide_index=True)
        st.markdown("#### Contexto de los datos usados")
        a, b, c = st.columns(3)
        a.metric("PIM del ámbito", money(scope["total_pim"]))
        b.metric("Saldo no ejecutado", money_with_pim_share(scope["total_saldo"], scope["total_pim"]))
        c.metric("Cobertura de capacidad institucional", f"{coverage:.2f}%", help="Es cobertura de información para calcular las brechas, no una métrica de calidad del modelo.")
        return

    if st.button("← Volver al resumen ejecutivo", key="metric_back"):
        st.session_state["metric_page"] = "Resumen ejecutivo"
        st.rerun()

    if current == "Balance presupuestal":
        st.subheader("Cumplimiento del balance presupuestal")
        st.write("Comprueba que el modelo explique todo el saldo no ejecutado: una parte se prioriza y la otra queda explícitamente para revisión.")
        st.code("Cumplimiento = [1 − |Saldo no ejecutado − (Saldo priorizado + Saldo para revisión)| / Saldo no ejecutado] × 100", language=None)
        a, b, c, d = st.columns(4)
        a.metric("Valor teórico", "100%")
        b.metric("Valor empírico", f"{scope['balance_pct']:.2f}%")
        c.metric("Ejecución real", f"{scope['total_dev'] / scope['total_pim']:.2%}" if scope["total_pim"] else "No calculable")
        d.metric("Saldo no ejecutado", money_with_pim_share(scope["total_saldo"], scope["total_pim"]))
        flow = pd.DataFrame({"Etapa": ["Saldo no ejecutado", "Saldo priorizado", "Saldo para revisión"], "Monto": [scope["total_saldo"], scope["total_proposed"], scope["total_review"]]})
        flow["Monto legible"] = flow["Monto"].map(money)
        fig = px.bar(flow, x="Etapa", y="Monto", color="Etapa", text="Monto legible", title="¿Cómo queda explicado el saldo no ejecutado?")
        fig.update_traces(texttemplate="%{text}", hovertemplate="<b>%{x}</b><br>Monto: %{customdata[0]}<extra></extra>", customdata=flow[["Monto legible"]])
        st.plotly_chart(fig, use_container_width=True)
        st.caption("El saldo no ejecutado equivale a la suma de lo priorizado por el modelo y de lo que requiere revisión. No representa dinero adicional.")

    elif current == "Restricciones":
        st.subheader("Cumplimiento de restricciones")
        st.write("Verifica que la solución sea factible: el modelo no propone valores negativos, no supera el saldo de cada categoría, conserva el saldo municipal, exige datos mínimos y protege conectividad y equipamiento cuando corresponde.")
        st.code("Cumplimiento = (restricciones cumplidas / restricciones evaluadas) × 100", language=None)
        a, b, c = st.columns(3)
        a.metric("Valor teórico", "100%")
        b.metric("Valor empírico", f"{scope['restrictions_pct']:.2f}%")
        c.metric("Condiciones evaluadas", f"{len(scope['checks']):,}")
        checks = pd.DataFrame([
            ["No negatividad", "Monto propuesto ≥ 0"],
            ["Límite por categoría", "Monto propuesto ≤ saldo de la misma categoría"],
            ["Datos mínimos", "Sin datos suficientes para una categoría, no se genera recomendación en ella"],
            ["Tope de concentración", "Una categoría no recibe más del 70% del saldo no ejecutado municipal"],
            ["Balance municipal", "Priorizado + revisión = saldo no ejecutado"],
            ["Conectividad antes de equipos", "Si menos del 50% de equipos tiene internet, lo propuesto en Equipos no puede superar lo propuesto en Soporte"],
            ["Protección de equipos", "Si hay más equipos que personal y poco personal técnico, no se recomienda comprar más equipos"],
        ], columns=["Restricción", "Regla evaluada"])
        checks["Estado"] = "Cumple" if scope["restrictions_pct"] >= 99.99 else "Revisar"
        st.dataframe(checks, use_container_width=True, hide_index=True)
        st.caption("La no transferencia se garantiza porque cada balance se resuelve independientemente por municipalidad y año.")

    else:
        st.subheader("Mejora de priorización")
        st.write("Mide el cambio del Índice de Prioridad Presupuestal al sumar el saldo propuesto en categorías compatibles con las brechas institucionales definidas.")
        st.code("Mejora = [(Índice del escenario − Índice histórico) / Índice histórico] × 100", language=None)
        a, b, c = st.columns(3)
        a.metric("Valor teórico", "> 0%")
        b.metric("Valor empírico", f"{scope['improvement']:.2f}%" if pd.notna(scope["improvement"]) else "No calculable")
        c.metric("Saldo priorizado", money_with_pim_share(scope["total_proposed"], scope["total_pim"]))
        message_type, message = priority_result_explanation(scope)
        getattr(st, message_type)(message)
        comparison = scope["categories"].melt(id_vars="categoria", value_vars=["Índice histórico", "Índice escenario"], var_name="Momento", value_name="Índice")
        fig = px.bar(comparison, x="categoria", y="Índice", color="Momento", barmode="group", title="Índice histórico frente al escenario por categoría")
        fig.update_layout(yaxis_title="Índice de prioridad")
        st.plotly_chart(fig, use_container_width=True)
        display = scope["categories"].copy()
        display["Saldo priorizado"] = display["Saldo priorizado"].map(money)
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.caption("Una mejora positiva no prueba que el gasto futuro ocurra: muestra que, con las reglas del modelo, el saldo se orienta a categorías con mayor prioridad relativa.")


def priority_plane(detail_case, case):
    """Proyección en dos ejes del PL: muestra las dos prioridades más altas de un caso."""
    if "Estado para el gráfico" in detail_case.columns:
        eligible = detail_case.loc[detail_case["Estado para el gráfico"] == "Elegible"].copy()
    else:
        eligible = detail_case.loc[(detail_case["peso_prioridad"] > 0) & (detail_case["saldo_categoria"] > 0)].copy()
    eligible["límite_para_gráfico"] = np.minimum(eligible["saldo_categoria"], 0.70 * float(case["saldo_ejecucion"]))
    ranked = eligible.loc[eligible["límite_para_gráfico"] > 0].sort_values("peso_prioridad", ascending=False).reset_index(drop=True)
    if len(ranked) < 2:
        available = ", ".join(eligible["categoria"].tolist()) or "ninguna categoría"
        st.warning(
            f"No se muestra un plano de dos ejes para este caso porque solo hay saldo factible en {available}. "
            "No sería correcto inventar una segunda variable solo para dibujar el gráfico. Seleccione otra municipalidad para ver una proyección bidimensional."
        )
        return
    first, second = ranked.iloc[0], ranked.iloc[1]
    saldo = max(0.0, float(case["saldo_ejecucion"]))
    first_limit, second_limit = float(first["límite_para_gráfico"]), float(second["límite_para_gráfico"])

    x_values = np.linspace(0, first_limit, 300)
    lower = np.zeros_like(x_values)
    upper = np.minimum(second_limit, np.maximum(0, saldo - x_values))
    first_is_equipment = first["categoria"] == "Equipos y comunicaciones"
    second_is_equipment = second["categoria"] == "Equipos y comunicaciones"
    first_is_support = first["categoria"] == "Soporte y sistemas"
    second_is_support = second["categoria"] == "Soporte y sistemas"
    limited_connectivity = bool(case.get("brecha_conectividad_limitada", False))
    if limited_connectivity and first_is_equipment and second_is_support:
        lower = x_values
    elif limited_connectivity and first_is_support and second_is_equipment:
        upper = np.minimum(upper, x_values)
    feasible = upper >= lower
    x_values, lower, upper = x_values[feasible], lower[feasible], upper[feasible]
    if len(x_values) == 0:
        st.info("Las restricciones activas no dejan una región visible para estas dos categorías.")
        return

    polygon_x = np.concatenate([x_values, x_values[::-1]])
    polygon_y = np.concatenate([upper, lower[::-1]])
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=polygon_x, y=polygon_y, fill="toself", mode="lines", line={"color": "#5ca9e6"},
        fillcolor="rgba(92,169,230,0.22)", name="Región factible",
        hoverinfo="skip",
    ))
    figure.add_vline(x=first_limit, line_dash="dot", line_color="#91a4bb", annotation_text="R1: límite categoría X", annotation_position="top right")
    figure.add_hline(y=second_limit, line_dash="dot", line_color="#91a4bb", annotation_text="R2: límite categoría Y", annotation_position="top left")
    if saldo <= first_limit + second_limit:
        budget_x = np.linspace(max(0, saldo - second_limit), min(first_limit, saldo), 80)
        budget_y = saldo - budget_x
        figure.add_trace(go.Scatter(x=budget_x, y=budget_y, mode="lines", line={"color": "#d98c4a", "width": 2}, name="R3: saldo municipal", hoverinfo="skip"))
    if limited_connectivity and ((first_is_equipment and second_is_support) or (first_is_support and second_is_equipment)):
        diagonal_max = min(first_limit, second_limit)
        figure.add_trace(go.Scatter(x=[0, diagonal_max], y=[0, diagonal_max], mode="lines", line={"color": "#9c7be8", "width": 2}, name="R4: conectividad antes de equipos", hoverinfo="skip"))
    optimized_x, optimized_y = float(first["monto_propuesto"]), float(second["monto_propuesto"])
    figure.add_trace(go.Scatter(
        x=[optimized_x], y=[optimized_y], mode="markers+text", text=["Solución del modelo"], textposition="top center",
        marker={"size": 14, "color": "#ff4b4b", "symbol": "star"}, name="Solución optimizada",
        hovertemplate=(f"<b>Solución del modelo</b><br>{first['categoria']}: %{{x:,.0f}}<br>{second['categoria']}: %{{y:,.0f}}<extra></extra>"),
    ))
    score_x, score_y = float(first["peso_prioridad"]), float(second["peso_prioridad"])
    if score_x > 0 and score_y > 0:
        objective = score_x * optimized_x + score_y * optimized_y
        line_x = np.linspace(x_values.min(), x_values.max(), 200)
        line_y = (objective - score_x * line_x) / score_y
        lower_line = np.interp(line_x, x_values, lower)
        upper_line = np.interp(line_x, x_values, upper)
        valid = (line_y >= lower_line - 1e-6) & (line_y <= upper_line + 1e-6)
        figure.add_trace(go.Scatter(x=line_x[valid], y=line_y[valid], mode="lines", line={"dash": "dash", "color": "#ffd166", "width": 3}, name="Z: línea de nivel del objetivo", hoverinfo="skip"))
    figure.update_layout(
        title="Región factible y solución del modelo (proyección de dos categorías)",
        xaxis_title=f"Monto propuesto: {first['categoria']} (S/)",
        yaxis_title=f"Monto propuesto: {second['categoria']} (S/)",
        legend_title_text="Elementos del gráfico",
    )
    st.plotly_chart(figure, use_container_width=True)
    third = ranked.iloc[2] if len(ranked) > 2 else None
    remaining = money(float(case["saldo_no_recomendado"]))
    third_text = f"La tercera categoría, **{third['categoria']}**, recibe {money(third['monto_propuesto'])}. " if third is not None else ""
    st.caption(
        f"La zona sombreada reúne las combinaciones que respetan los límites del caso. R1 y R2 son límites por categoría; R3 aparece si el saldo municipal limita ambas categorías; R4 aparece cuando aplica la regla de conectividad. La estrella es la solución elegida. "
        f"{third_text}El saldo que permanece para revisión es {remaining}. Esta figura es una proyección de dos variables: el modelo completo conserva las tres categorías y el saldo de revisión."
    )


def linear_programming_section(result, detail, full_base, default_year):
    """Panel autónomo para explicar un caso municipal-año sin alterar filtros globales."""
    st.markdown("#### Gráfico de programación lineal")
    st.caption("Este panel tiene filtros propios y no modifica los filtros generales del dashboard. Seleccione un caso municipal-año para ver cómo se forma su solución.")
    st.info("**Búsqueda rápida:** abra cualquier filtro territorial y escriba parte del nombre. Por ejemplo, escriba **Li** en Departamento para encontrar **LIMA**. Los filtros se aplican en orden: año, departamento, provincia y municipalidad.")
    years = sorted(result["anio"].dropna().astype(int).unique())
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        year = st.selectbox("Año del gráfico", years, index=years.index(default_year) if default_year in years else len(years) - 1, key="lp_graph_year")
    scoped = result.loc[result["anio"] == year].copy()
    with c2:
        department = st.selectbox("Departamento del gráfico", ["Todos"] + sorted(scoped["Departamento"].dropna().unique()), key="lp_graph_department", help="Puede escribir una parte del nombre para buscar, por ejemplo: Li.")
    if department != "Todos":
        scoped = scoped.loc[scoped["Departamento"] == department]
    with c3:
        province = st.selectbox("Provincia del gráfico", ["Todas"] + sorted(scoped["Provincia"].dropna().unique()), key="lp_graph_province", help="Puede escribir una parte del nombre para buscar.")
    if province != "Todas":
        scoped = scoped.loc[scoped["Provincia"] == province]
    municipality_lookup = scoped[["idmunici", "municipalidad_mef"]].drop_duplicates("idmunici").sort_values("municipalidad_mef")
    municipality_labels = municipality_lookup.set_index("idmunici")["municipalidad_mef"].to_dict()
    with c4:
        municipality = st.selectbox(
            "Municipalidad del gráfico", [None] + municipality_lookup["idmunici"].tolist(),
            index=0, key="lp_graph_municipality", help="Puede escribir una parte del nombre de la municipalidad para buscar.",
            format_func=lambda item: "Seleccione una municipalidad" if item is None else municipality_labels.get(item, item),
        )
    if municipality is None:
        st.info("Seleccione una municipalidad para habilitar la escala de prioridades y el gráfico de programación lineal.")
        return

    case = scoped.loc[scoped["idmunici"] == municipality].iloc[0]
    detail_case = detail.loc[(detail["anio"] == case["anio"]) & (detail["idmunici"] == case["idmunici"])].copy()
    base_case = full_base.loc[(full_base["anio"] == case["anio"]) & (full_base["idmunici"] == case["idmunici"]), [
        "anio", "idmunici", "datos_capacitacion_suficientes", "datos_soporte_suficientes", "datos_equipos_suficientes",
    ]]
    detail_case = detail_case.merge(base_case, on=["anio", "idmunici"], how="left")
    data_columns = detail_case["categoria"].map({
        "Capacitación": "datos_capacitacion_suficientes",
        "Soporte y sistemas": "datos_soporte_suficientes",
        "Equipos y comunicaciones": "datos_equipos_suficientes",
    })
    detail_case["Datos mínimos"] = pd.Series(
        [detail_case.iloc[i][column] for i, column in enumerate(data_columns)], index=detail_case.index
    ).fillna(False).astype(bool)
    detail_case["Límite factible"] = np.minimum(detail_case["saldo_categoria"], 0.70 * float(case["saldo_ejecucion"]))
    detail_case["Estado para el gráfico"] = np.where(
        (detail_case["peso_prioridad"] > 0) & detail_case["Datos mínimos"] & (detail_case["Límite factible"] > 0),
        "Elegible", "No elegible",
    )
    detail_case["Motivo"] = np.select(
        [detail_case["peso_prioridad"] <= 0, ~detail_case["Datos mínimos"], detail_case["Límite factible"] <= 0],
        ["Puntaje igual a 0: no existe prioridad activa.", "No cuenta con los datos mínimos requeridos.", "No existe saldo factible en la categoría."],
        default="Puntaje mayor que 0, datos mínimos y saldo factible.",
    )
    detail_case = detail_case.sort_values("peso_prioridad", ascending=False).reset_index(drop=True)
    detail_case["Posición"] = detail_case.index + 1
    eligible = detail_case.loc[detail_case["Estado para el gráfico"] == "Elegible"].head(2)
    selected_names = ", ".join(eligible["categoria"].tolist())
    st.markdown(f"**Caso analizado:** {case['municipalidad_mef']} · {int(case['anio'])}")
    st.markdown("##### Puntajes de prioridad: las tres categorías evaluadas")
    st.caption("**Regla de elegibilidad:** una categoría puede ingresar al gráfico cuando su **puntaje es mayor que 0**, tiene los **datos mínimos** para calcularlo y conserva un **límite factible mayor que S/ 0**. El límite factible es el menor valor entre el saldo de la categoría y el 70% del saldo no ejecutado municipal; así se evita concentrar la propuesta en una sola categoría.")
    display = detail_case[["Posición", "categoria", "peso_prioridad", "saldo_categoria", "monto_propuesto", "Estado para el gráfico", "Motivo"]].rename(columns={
        "categoria": "Categoría", "peso_prioridad": "Puntaje", "saldo_categoria": "Saldo disponible en categoría", "monto_propuesto": "Monto propuesto",
    })
    st.dataframe(display.style.format({"Puntaje": "{:.3f}", "Saldo disponible en categoría": money, "Monto propuesto": money}), use_container_width=True, hide_index=True)
    if len(eligible) == 2:
        st.success(f"Para el plano se seleccionan **{selected_names}**: son las dos categorías con mayor puntaje entre las que cumplen todos los criterios de elegibilidad.")
    else:
        st.warning("No existen dos categorías elegibles en este caso. Se muestran los puntajes completos, pero no se dibuja un plano de dos ejes porque sería engañoso.")
    with st.expander("Ver cómo se calcula el puntaje de cada categoría"):
        f1, f2, f3 = st.columns(3)
        f1.markdown("**Capacitación**  \nPuntaje = brecha de personal técnico + refuerzos.  \n+0.25 por ejecución baja; +0.50 por PIM relevante y ejecución baja; +0.50 por capacidad institucional baja.")
        f2.markdown("**Soporte y sistemas**  \nPuntaje = brecha de conectividad + refuerzos.  \n+0.50 por conectividad limitada; +0.25 por capacidad institucional baja.")
        f3.markdown("**Equipos y comunicaciones**  \nPuntaje = brecha de equipos operativos respecto al personal.  \nSe bloquea si hay más equipos que personal y poco personal técnico.")
        st.caption("Un puntaje más alto da mayor peso a la categoría en la función objetivo. No reemplaza las restricciones: saldo disponible, datos mínimos, concentración y conectividad siguen limitando el monto final.")
    if len(eligible) == 2:
        priority_plane(detail_case, case)


def results_view(data, result, detail, full_base, generic):
    st.title("Resultado de la investigación")
    st.markdown("### Modelo de programación lineal para optimizar la distribución y ejecución de los recursos públicos en municipalidades del Perú, 2026")
    period = ", ".join(map(str, sorted(data["anio"].unique())))
    department_values = sorted(data["Departamento"].dropna().unique())
    province_values = sorted(data["Provincia"].dropna().unique())
    department_scope = department_values[0] if len(department_values) == 1 else f"{len(department_values):,} departamentos"
    province_scope = province_values[0] if len(province_values) == 1 else f"{len(province_values):,} provincias"
    st.markdown("#### Totales del ámbito filtrado")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Municipalidades seleccionadas", f"{len(data):,}")
    c2.metric("Presupuesto asignado (PIM)", money(data["pim_agregado"].sum()))
    c3.metric("Período analizado", period)
    c4.metric("Capacidad institucional calculable", f"{100 * data['ci_valido'].mean():.2f}%")
    st.caption(f"Ámbito analizado: {period} · {department_scope} · {province_scope} · {len(data):,} municipalidades. Los totales y gráficos se recalculan con los filtros laterales.")
    st.markdown("#### La historia que revelan los datos")
    st.write("1. Situación observada: se contrasta la ejecución presupuestal con la capacidad institucional.  2. Señal para revisión: equipos por encima del personal junto con baja proporción técnica no prueba mal gasto, pero sugiere revisar la pertinencia de seguir priorizando equipos.  3. Escenario optimizado: el modelo prioriza el uso del saldo histórico disponible y deja explícito el saldo que requiere revisión.")
    story = data.merge(result[["anio", "idmunici", "monto_propuesto_total", "saldo_ejecucion", "saldo_no_recomendado", "motivo_saldo"]], on=["anio", "idmunici"], how="left")
    tab_real, tab_modelo, tab_comparativo = st.tabs(["1. Situación real", "2. Escenario optimizado", "3. Comparativo"])
    with tab_real:
        st.subheader(f"¿Qué ocurrió con el presupuesto en {period}?")
        real_pim = story["pim_agregado"].sum()
        real_devengado = story["devengado_agregado"].sum()
        real_saldo = story["saldo_ejecucion"].sum()
        a, b, c = st.columns(3)
        pim_percentage_metric(a, "PIM asignado", real_pim, real_pim)
        pim_percentage_metric(b, "Gasto real devengado", real_devengado, real_pim)
        pim_percentage_metric(c, "Saldo no ejecutado", real_saldo, real_pim)
        real_flow = go.Figure(go.Waterfall(
            orientation="v", measure=["absolute", "relative", "total"],
            x=["PIM asignado", "Gasto real devengado", "Saldo no ejecutado"],
            y=[100, -share_pct(real_devengado, real_pim), 0],
            text=["100.00%", f"− {share_pct(real_devengado, real_pim):.2f}%", f"{share_pct(real_saldo, real_pim):.2f}%"], textposition="outside",
            customdata=[[money(real_pim), "100.00%"], [money(real_devengado), f"{share_pct(real_devengado, real_pim):.2f}%"], [money(real_saldo), f"{share_pct(real_saldo, real_pim):.2f}%"]],
            hovertemplate="<b>%{x}</b><br>% del PIM: %{customdata[1]}<br>Valor absoluto: %{customdata[0]}<extra></extra>",
            connector={"line": {"color": "#aab4c8"}},
            increasing={"marker": {"color": "#6bb5e9"}}, decreasing={"marker": {"color": "#f4a1a1"}}, totals={"marker": {"color": "#2085d5"}},
        ))
        real_flow.update_layout(title="La situación real: del PIM asignado al saldo no ejecutado", yaxis_title="% del PIM", showlegend=False)
        st.plotly_chart(real_flow, use_container_width=True)
        st.caption("Lectura: el PIM es el punto de partida; al descontar el gasto real devengado se obtiene el saldo no ejecutado que será evaluado por el modelo.")
        selected_keys = data[["anio", "idmunici"]].drop_duplicates()
        selected_detail = detail.merge(selected_keys, on=["anio", "idmunici"], how="inner")
        real_categories = selected_detail.groupby("categoria", as_index=False).agg(**{"Gasto real devengado": ("devengado_categoria", "sum")})
        real_categories["% del PIM"] = 100 * real_categories["Gasto real devengado"] / real_pim if real_pim else 0
        real_categories["Monto legible"] = real_categories["Gasto real devengado"].map(money)
        real_categories["Etiqueta"] = real_categories["% del PIM"].map(lambda value: f"{value:.2f}%")
        category_figure = px.bar(real_categories.sort_values("% del PIM"), x="% del PIM", y="categoria", orientation="h", text="Etiqueta", custom_data=["Monto legible"], title="¿En qué categorías se utilizó realmente el dinero?")
        category_figure.update_traces(texttemplate="%{text}", hovertemplate="<b>%{y}</b><br>% del PIM: %{x:.2f}%<br>Devengado real: %{customdata[0]}<extra></extra>")
        st.plotly_chart(category_figure, use_container_width=True)
        st.caption("El gráfico usa exclusivamente MONTO DEVENGADO: dinero ejecutado realmente en las categorías disponibles para el modelo. No representa todo el gasto municipal.")
        selected_generic = generic.merge(selected_keys, on=["anio", "idmunici"], how="inner").groupby("generica_nombre", as_index=False)["devengado_agregado"].sum()
        selected_generic["% del PIM"] = 100 * selected_generic["devengado_agregado"] / real_pim if real_pim else 0
        selected_generic["Monto legible"] = selected_generic["devengado_agregado"].map(money)
        generic_figure = px.bar(selected_generic.sort_values("% del PIM"), x="% del PIM", y="generica_nombre", orientation="h", custom_data=["Monto legible"], text_auto=".2f", title="Gasto real por genérica de gasto MEF")
        generic_figure.update_traces(texttemplate="%{x:.2f}%", hovertemplate="<b>%{y}</b><br>% del PIM: %{x:.2f}%<br>Devengado real: %{customdata[0]}<extra></extra>")
        st.plotly_chart(generic_figure, use_container_width=True)
        st.caption("Este desglose sí representa la clasificación completa disponible en MEF: bienes y servicios, activos no financieros, personal, deuda, transferencias, entre otras.")
        st.markdown("#### Señales que requieren revisión")
        median_pt = full_base.loc[full_base["anio"].isin(data["anio"].unique()), "pt"].median()
        equipment_over_staff = (data["computadoras_operativas"] > data["personal_total"]).sum()
        low_technical = (data["pt"] < median_pt).sum()
        combined = data["senal_desalineacion_capacidad"].sum()
        r1, r2, r3, r4 = st.columns(4)
        count_percentage_metric(r1, "Municipalidades analizadas", len(data), len(data))
        count_percentage_metric(r2, "Equipos > personal", equipment_over_staff, len(data))
        count_percentage_metric(r3, "Proporción técnica baja", low_technical, len(data))
        count_percentage_metric(r4, "Señal combinada", combined, len(data))
        st.caption(f"Equipos > personal: computadoras operativas mayores que el total de personal. Proporción técnica baja: menor a la mediana observada ({median_pt:.2%}). Señal combinada: ambas condiciones a la vez. Son alertas para revisar, no pruebas de mal gasto.")
        signals_by_department = data.groupby("Departamento", as_index=False).agg(
            **{"Municipalidades con señal combinada": ("senal_desalineacion_capacidad", "sum"), "Municipalidades analizadas": ("idmunici", "count")}
        )
        signals_by_department["% con señal combinada"] = 100 * signals_by_department["Municipalidades con señal combinada"] / signals_by_department["Municipalidades analizadas"]
        signals_by_department = signals_by_department.loc[signals_by_department["Municipalidades con señal combinada"] > 0].sort_values("% con señal combinada").tail(10)
        if not signals_by_department.empty:
            signal_chart = px.bar(signals_by_department, x="% con señal combinada", y="Departamento", orientation="h", text_auto=".2f", custom_data=["Municipalidades con señal combinada", "Municipalidades analizadas"], title="¿Dónde se concentran las señales combinadas de revisión?")
            signal_chart.update_traces(texttemplate="%{x:.2f}%", hovertemplate="<b>%{y}</b><br>Municipalidades con señal: %{customdata[0]} de %{customdata[1]}<br>Porcentaje: %{x:.2f}%<extra></extra>")
            st.plotly_chart(signal_chart, use_container_width=True)
        with st.expander("Ver datos y criterios utilizados en estas señales"):
            st.markdown("**Equipos:** se usa el total consolidado de `computadoras_operativas` de RENAMU. La base integrada no desagrega todavía el conteo por tipo específico de equipo.")
            st.markdown("**Personal:** se compara `personal_total` con `personal_tecnico`; la proporción técnica es `personal_tecnico / personal_total`.")
            st.markdown("**Ejecución:** se usa el total municipal MEF: `devengado_agregado / pim_agregado × 100`. No corresponde a un único rubro de gasto.")
            criteria = pd.DataFrame([
                ["Equipos > personal", "computadoras_operativas y personal_total", "Computadoras operativas mayores que el total de personal."],
                ["Proporción técnica baja", "personal_tecnico y personal_total", "Menor a la mediana nacional observada: 46.95%."],
                ["Señal combinada", "Las cuatro variables anteriores", "Se cumplen simultáneamente equipos > personal y proporción técnica baja."],
            ], columns=["Señal", "Datos usados", "Criterio"])
            st.dataframe(criteria, use_container_width=True, hide_index=True)
        st.markdown("#### Otras alertas para mejorar el modelo en una siguiente versión")
        reference_base = full_base.loc[full_base["anio"].isin(data["anio"].unique())]
        execution_threshold = reference_base["ejecucion_presupuestal_pct"].quantile(0.25)
        capacity_threshold = reference_base["ci_municipal"].quantile(0.25)
        low_execution = data["ejecucion_presupuestal_pct"] < execution_threshold
        relevant_budget_low_execution = low_execution & (data["pim_agregado"] >= reference_base["pim_agregado"].median())
        connectivity_ratio = data["computadoras_con_internet"] / data["computadoras_operativas"]
        limited_connectivity = (data["computadoras_operativas"] > 0) & (connectivity_ratio < 0.5)
        low_capacity = data["ci_municipal"] < capacity_threshold
        s1, s2, s3, s4 = st.columns(4)
        count_percentage_metric(s1, "Ejecución baja", low_execution.sum(), len(data))
        count_percentage_metric(s2, "PIM relevante y ejecución baja", relevant_budget_low_execution.sum(), len(data))
        count_percentage_metric(s3, "Conectividad limitada", limited_connectivity.sum(), len(data))
        count_percentage_metric(s4, "Capacidad institucional baja", low_capacity.sum(), len(data))
        st.caption(f"Ejecución baja: menor al percentil 25 nacional ({execution_threshold:.2f}%). PIM relevante: PIM igual o mayor a la mediana nacional. Conectividad limitada: menos del 50% de equipos operativos con internet. Capacidad baja: índice menor al percentil 25 nacional ({capacity_threshold:.3f}). Estas alertas pueden convertirse en prioridades o restricciones cuando se validen las reglas de una siguiente versión del modelo.")
        with st.expander("Ver datos y criterios de las alertas adicionales"):
            additional = pd.DataFrame([
                ["Ejecución baja", "MONTO_DEVENGADO y MONTO_PIM de MEF", f"Devengado / PIM menor a {execution_threshold:.2f}% (percentil 25 nacional)."],
                ["PIM relevante y ejecución baja", "PIM y ejecución presupuestal", "Ejecución baja y PIM igual o mayor a la mediana nacional."],
                ["Conectividad limitada", "computadoras_con_internet y computadoras_operativas de RENAMU", "Menos del 50% de computadoras operativas con internet."],
                ["Capacidad institucional baja", "Personal técnico, gestión administrativa y capacidad tecnológica de RENAMU", f"Índice menor a {capacity_threshold:.3f} (percentil 25 nacional)."],
            ], columns=["Alerta", "Datos usados", "Criterio"])
            st.dataframe(additional, use_container_width=True, hide_index=True)
    with tab_modelo:
        caso_optimizado.show(full_base, result, detail)
    with tab_comparativo:
        st.subheader("Comparativo: ¿qué porcentaje del PIM se ejecutó y qué porcentaje quedó disponible?")
        total_pim = story["pim_agregado"].sum()
        total_devengado = story["devengado_agregado"].sum()
        total_saldo = story["saldo_ejecucion"].sum()
        total_priorizado = story["monto_propuesto_total"].sum()
        total_revision = story["saldo_no_recomendado"].sum()
        c1, c2, c3, c4 = st.columns(4)
        pim_percentage_metric(c1, "PIM asignado", total_pim, total_pim)
        pim_percentage_metric(c2, "Gasto real ejecutado", total_devengado, total_pim)
        pim_percentage_metric(c3, "Saldo no ejecutado", total_saldo, total_pim)
        pim_percentage_metric(c4, "Saldo priorizado por el modelo", total_priorizado, total_pim)
        composition = pd.DataFrame({
            "Componente": ["Gasto real ejecutado", "Saldo priorizado", "Saldo para revisión"],
            "Porcentaje del PIM": [100 * total_devengado / total_pim if total_pim else 0, 100 * total_priorizado / total_pim if total_pim else 0, 100 * total_revision / total_pim if total_pim else 0],
            "Monto": [total_devengado, total_priorizado, total_revision],
        })
        composition["Etiqueta"] = composition["Porcentaje del PIM"].map(lambda value: f"{value:.2f}%")
        composition["Monto legible"] = composition["Monto"].map(money)
        composition_figure = px.bar(composition, x=["PIM asignado"] * len(composition), y="Porcentaje del PIM", color="Componente", text="Etiqueta", custom_data=["Monto legible"], title="Composición del PIM: ejecución real y saldo del escenario", labels={"x": "", "Porcentaje del PIM": "% del PIM"})
        composition_figure.update_layout(barmode="stack", yaxis_range=[0, 100], legend_title_text="Componente")
        composition_figure.update_traces(texttemplate="%{text}", hovertemplate="<b>%{fullData.name}</b><br>% del PIM: %{y:.2f}%<br>Valor absoluto: %{customdata[0]}<extra></extra>")
        st.plotly_chart(composition_figure, use_container_width=True)
        st.caption("El 100% del PIM se interpreta así: gasto real ya ejecutado + saldo que el modelo prioriza + saldo que queda para revisión.")
        st.markdown("#### Comparación por categorías consideradas por el modelo")
        st.caption("Las categorías comparadas son las existentes en los datos usados por el modelo: Capacitación, Soporte y sistemas, y Equipos y comunicaciones.")
        selected_detail = detail.merge(data[["anio", "idmunici"]].drop_duplicates(), on=["anio", "idmunici"], how="inner")
        comparison_base = selected_detail.groupby("categoria", as_index=False).agg(
            **{"Uso real devengado": ("devengado_categoria", "sum"), "Saldo priorizado por el modelo": ("monto_propuesto", "sum")}
        )
        comparison_base["Uso en escenario optimizado"] = comparison_base["Uso real devengado"] + comparison_base["Saldo priorizado por el modelo"]
        comparison_base["Uso real (% PIM)"] = comparison_base["Uso real devengado"] / total_pim if total_pim else 0
        comparison_base["Saldo priorizado (% PIM)"] = comparison_base["Saldo priorizado por el modelo"] / total_pim if total_pim else 0
        comparison_base["Escenario (% PIM)"] = comparison_base["Uso en escenario optimizado"] / total_pim if total_pim else 0
        slope = go.Figure()
        for _, row in comparison_base.iterrows():
            slope.add_shape(type="line", x0=100 * row["Uso real (% PIM)"], x1=100 * row["Escenario (% PIM)"], y0=row["categoria"], y1=row["categoria"], line={"color": "#94a3b8", "width": 3})
        slope.add_trace(go.Scatter(x=100 * comparison_base["Uso real (% PIM)"], y=comparison_base["categoria"], mode="markers", marker={"size": 13, "color": "#7ab8e8"}, name="Uso real devengado", customdata=[[money(value)] for value in comparison_base["Uso real devengado"]], hovertemplate="<b>%{y}</b><br>Uso real: %{x:.2f}% del PIM<br>Valor absoluto: %{customdata[0]}<extra></extra>"))
        slope.add_trace(go.Scatter(x=100 * comparison_base["Escenario (% PIM)"], y=comparison_base["categoria"], mode="markers", marker={"size": 13, "color": "#1677c8"}, name="Uso en escenario optimizado", customdata=[[money(value)] for value in comparison_base["Uso en escenario optimizado"]], hovertemplate="<b>%{y}</b><br>Escenario: %{x:.2f}% del PIM<br>Valor absoluto: %{customdata[0]}<extra></extra>"))
        slope.update_layout(title="Antes y después: uso real frente al escenario optimizado", xaxis_title="% del PIM", yaxis_title="Categoría", legend_title_text="Perspectiva")
        st.plotly_chart(slope, use_container_width=True)
        comparison_table = comparison_base.rename(columns={"categoria": "Categoría"})
        st.dataframe(
            comparison_table.style.format({
                "Uso real devengado": money,
                "Saldo priorizado por el modelo": money,
                "Uso en escenario optimizado": money,
                "Uso real (% PIM)": "{:.2%}",
                "Saldo priorizado (% PIM)": "{:.2%}",
                "Escenario (% PIM)": "{:.2%}",
            }),
            use_container_width=True, hide_index=True,
        )
        st.caption("El uso en escenario optimizado equivale al gasto real devengado más el saldo que el modelo prioriza ejecutar. La diferencia entre ambas barras es el aporte de la programación lineal; no modifica el gasto ya realizado.")


def main():
    base, generic, category, result, metrics, detail = load_data()
    sections = ["Inicio", "Ficha de registros", "Métricas de calidad", "Resultado de la investigación"]
    if "section" not in st.session_state:
        st.session_state["section"] = "Inicio"
    section = st.session_state["section"]

    # La portada queda limpia: la navegación lateral aparece solo dentro de los dashboards.
    if section != "Inicio":
        st.sidebar.title("Modelo municipal 2020–2025")
        st.sidebar.button(
            "← Volver al inicio",
            use_container_width=True,
            on_click=go_to_section,
            args=("Inicio",),
        )
        st.sidebar.divider()
        section = st.sidebar.radio("Menú", sections[1:], key="section")

    if section == "Inicio":
        home_view()
    elif section == "Ficha de registros":
        st.title("Fichas de registro")
        st.caption("Cada ficha reproduce los registros usados en el estudio. Los filtros de esta sección solo actúan sobre año y municipalidad, como en una tabla de Excel.")
        sheet = st.selectbox(
            "Seleccione una ficha",
            [
                "Ficha de registro 1: Eficiencia presupuestal",
                "Ficha de registro 2: Capacidad institucional",
                "Ficha de registro 3: Distribución presupuestal",
            ],
        )
        registration_sheet(base, sheet)
    elif section == "Métricas de calidad":
        metrics_view(base, result, detail)
    else:
        results_view(filtered_data(base), result, detail, base, generic)


if __name__ == "__main__":
    main()
