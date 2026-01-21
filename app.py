import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

def validar_entrada(fila: dict):
    """
    Devuelve (errores, warnings)
    - errores: bloquea predicción (st.stop)
    - warnings: solo avisa, pero deja continuar
    """
    errores = []
    warnings = []

    dias = int(fila["Dias Asistencia"])
    horas = int(fila["horas_estudio_smna"])
    tec = int(fila["Técnicas de estudio"])
    org = int(fila["Organización"])
    apo = int(fila["Apoyo"])

    # --- Reglas ATÍPICAS (bloquean) ---
    if horas == 0:
        errores.append("Horas de estudio = 0 (caso atípico).")

    if dias <= 5:
        errores.append("Asistencia muy baja (≤ 5 días).")

    # --- Reglas de INCONSISTENCIA (bloquean) ---
    # Si no estudia, no tiene sentido que declare hábitos altos.
    if horas == 0 and (tec >= 4 or org >= 4 or apo >= 4):
        errores.append("Inconsistencia: 0 horas de estudio pero hábitos (técnicas/organización/apoyo) muy altos (≥4).")

    # --- Warnings (no bloquean, solo avisan) ---
    if horas <= 2:
        warnings.append("Horas de estudio muy bajas (≤ 2).")
    if dias <= 20:
        warnings.append("Asistencia baja (≤ 20).")

    return errores, warnings


RECO_LABELS = {
    "Dias Asistencia": "Asistencia (días)",
    "horas_estudio_smna": "Horas de estudio por semana",
    "Técnicas de estudio": "Técnicas de estudio",
    "Organización": "Organización",
    "Apoyo": "Apoyo",
}

# Perfil objetivo (cluster con mejores hábitos)
CLUSTER_OBJETIVO = 0

def _tip_por_nivel(col, tu_val, gap):
    """
    Recomendaciones adaptativas:
    - Si gap es pequeño (décimas), sugiere "ajuste fino".
    - Para variables 1-5, da tips por nivel (1,2,3,4,5).
    - Para asistencia/horas, usa umbrales razonables.
    """
    col_norm = col.strip().lower()

    # Ajuste fino si solo faltan décimas
    if gap <= 0.5:
        return "Estás cerca del objetivo. Haz un ajuste pequeño y sostenido (7–14 días) para subir este indicador."

    # Variables tipo 1-5
    if col in ["Técnicas de estudio", "Organización"]:
        v = float(tu_val)

        if v <= 1.5:
            return "Nivel muy bajo: empieza con una rutina mínima (20–30 min) y sosténla 5 días."
        elif v <= 2.5:
            return "Nivel bajo: arma un plan semanal simple y usa checklist para cumplirlo."
        elif v <= 3.5:
            return "Nivel medio: agrega 2 acciones concretas por semana y evalúa qué funciona."
        else:
            return "Excelente: mantén el hábito y úsalo para impulsar otras áreas."

    # Asistencia (días)
    if col_norm in ["dias asistencia", "días asistencia"]:
        v = float(tu_val)
        if v <= 10:
            return "Asistencia muy baja: prioriza asistir (pon recordatorios y evita faltar)."
        elif v <= 25:
            return "Asistencia baja: reduce faltas a 0–1 por semana."
        elif v <= 40:
            return "Asistencia aceptable: intenta llegar a 4–5 asistencias por semana."
        else:
            return "Muy bien en asistencia: mantén la regularidad."
    
    if col == "Apoyo":
        v = float(tu_val)
        if v <= 1.5:
            return "Apoyo muy bajo: conversa con tu familia/tutor y pide un acuerdo básico (horario, espacio, menos interrupciones)."
        elif v <= 2.5:
            return "Apoyo bajo: busca un aliado (familiar, tutor o amigo) para seguimiento 1 vez por semana."
        elif v <= 3.5:
            return "Apoyo medio: mejora comunicación y define metas semanales con alguien que te supervise."
        elif v <= 4.5:
            return "Buen apoyo: mantén el soporte y organiza tu semana con anticipación."
        else:
            return "Excelente apoyo: aprovecha ese entorno para reforzar organización y práctica."

    # Horas de estudio por semana
    if col_norm == "horas_estudio_smna":
        v = float(tu_val)
        if v <= 2:
            return "Horas muy bajas: sube a 3–4 horas/semana (bloques de 30–45 min)."
        elif v <= 5:
            return "Horas bajas: sube 1–2 horas por semana y usa bloques fijos."
        elif v <= 8:
            return "Horas medias: mantén y mejora calidad (repaso + práctica)."
        else:
            return "Bien: mantén constancia y evita fatiga (descansos)."

    # Fallback
    return "Refuerza esta área con una acción concreta por semana y vuelve a evaluar en 1–2 semanas."


def generar_recomendaciones(df_in_cluster, cluster_means, cluster_id, cols_cluster, top_n=None):
    """
    - top_n=None => muestra todas las variables por debajo.
    - top_n=int  => muestra máximo top_n.
    """
    prom = cluster_means.loc[CLUSTER_OBJETIVO, cols_cluster]

    dif = (prom - df_in_cluster.iloc[0][cols_cluster]).sort_values(ascending=False)
    por_debajo = dif[dif > 0.001]

    if top_n is not None:
        por_debajo = por_debajo.head(top_n)

    if por_debajo.empty:
        return None, None

    filas = []
    for col, gap in por_debajo.items():
        tu_val = float(df_in_cluster.iloc[0][col])
        prom_val = float(prom[col])

        filas.append({
            "Variable": RECO_LABELS.get(col, col),
            "Tu valor": round(tu_val, 2),
            "Promedio del cluster": round(prom_val, 2),
            "Te falta aprox.": round(float(gap), 2),
            "Sugerencias": _tip_por_nivel(col, tu_val, float(gap))
        })

    return por_debajo, pd.DataFrame(filas)

def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    # Excel-friendly: separador ; y BOM UTF-8
    return df.to_csv(index=False, sep=";", encoding="utf-8-sig").encode("utf-8-sig")

def build_pdf_bytes(diag_df, recos_df, titulo="Diagnóstico del estudiante", chart_png: bytes | None = None) -> bytes:
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    y = height - 50
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, titulo)

    y -= 30
    c.setFont("Helvetica", 10)

    # --- Diagnóstico ---
    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, y, "1) Datos / diagnóstico")
    y -= 18
    c.setFont("Helvetica", 10)

    for col in diag_df.columns:
        txt = f"{col}: {diag_df.iloc[0][col]}"
        c.drawString(60, y, txt[:110])
        y -= 14
        if y < 80:
            c.showPage()
            y = height - 50

    # --- Recomendaciones ---
    y -= 10
    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, y, "2) Recomendaciones")
    y -= 18
    c.setFont("Helvetica", 10)

    if recos_df is None or recos_df.empty:
        c.drawString(60, y, "Sin recomendaciones (estás en o sobre el perfil objetivo).")
        y -= 14
    else:
        for _, row in recos_df.iterrows():
            linea = f"- {row['Variable']}: tu valor={row['Tu valor']} | objetivo={row['Promedio del cluster']} | falta={row['Te falta aprox.']}"
            c.drawString(60, y, linea[:110])
            y -= 14
            sug = str(row["Sugerencias"])
            c.drawString(70, y, ("Sugerencia: " + sug)[:105])
            y -= 14
            if y < 80:
                c.showPage()
                y = height - 50
                
        # --- Gráfica (si existe) ---
    if chart_png:
        y -= 10
        if y < 250:
            c.showPage()
            y = height - 50

        c.setFont("Helvetica-Bold", 11)
        c.drawString(50, y, "3) Gráfica (Tú vs Perfil Buen Estudiante)")
        y -= 15

        img = ImageReader(BytesIO(chart_png))
        # Ajusta tamaño según te convenga:
        c.drawImage(img, 50, y - 220, width=500, height=220, preserveAspectRatio=True, mask="auto")
        y -= 240

    c.save()
    buffer.seek(0)
    return buffer.getvalue()

def fig_to_png_bytes(fig) -> bytes:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


st.set_page_config(page_title="Predicción de rendimiento", page_icon="📌", layout="centered")

# --- Cargar modelos ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Clasificación (YA FUNCIONA)
pipe = joblib.load(MODEL_DIR / "pipeline_clasificacion.pkl")
cols_input = joblib.load(MODEL_DIR / "cols_input.pkl")  # lista en orden

# Clustering (NUEVO)
scaler_cluster = joblib.load(MODEL_DIR / "scaler_cluster.pkl")
kmeans_cluster = joblib.load(MODEL_DIR / "kmeans_cluster.pkl")
cols_cluster = joblib.load(MODEL_DIR / "cols_cluster.pkl")  # lista en orden
cluster_means = joblib.load(MODEL_DIR / "cluster_means.pkl")  # DataFrame o dict

# =========================
# NAVEGACIÓN (INICIO / VISTAS)
# =========================
if "vista" not in st.session_state:
    st.session_state.vista = "inicio"   # inicio | lote | individual
def limpiar_resultados():
    for k in ["mostrar_resultados", "diag_df", "recos_df", "pred", "p_bajo", "p_bueno", "cluster_id", "dashboard_fig"]:
        if k in st.session_state:
            del st.session_state[k]

def ir_a(vista_destino):
    if vista_destino == "inicio":
        limpiar_resultados()
    st.session_state.vista = vista_destino

col1, col2, col3 = st.columns([1.5, 5,1.5])

with col1:
    st.image("img/cepre-logo.jpeg", use_container_width=True)

with col2:
    st.markdown(
        "<h1 style='text-align:center; margin-bottom:0;'>Predicción de rendimiento</h1>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<p style='text-align:center; color:gray; margin-top:6px;'>"
        "Elige el tipo de evaluación: individual o por lote (Excel)."
        "</p>",
        unsafe_allow_html=True
    )
with col3:
    st.image("img/unu-logo.jpeg", use_container_width=True)

if st.session_state.vista == "inicio":
    st.markdown("---")
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.subheader("👤 Evaluación individual")
        st.write("Ingresa los datos de un estudiante y obtén BAJO o BUENO.")
        st.button("Ir a Individual", use_container_width=True, on_click=ir_a, args=("individual",))

    with c2:
        st.subheader("📄 Evaluación por lote (Excel)")
        st.write("Sube un Excel .xlsx con varios estudiantes y descarga resultados.")
        st.button("Ir a Lote", use_container_width=True, on_click=ir_a, args=("lote",))
        
    st.stop()  # IMPORTANTE: evita que se muestre todo debajo en la vista inicio

if st.session_state.vista == "lote":
    st.button("⬅️ Volver", on_click=ir_a, args=("inicio",))
    st.markdown("---")
    st.header("📄 Evaluación por lote (Excel)")


    BATCH_COLS = [
        "Edad",
        "Carrera Profesional",
        "Dias Asistencia",
        "horas_estudio_smna",
        "Técnicas de estudio",
        "Organización",
        "Apoyo",
    ]

    archivo = st.file_uploader("Sube un Excel (.xlsx) con varios estudiantes", type=["xlsx"])

    if archivo is not None:
        df_batch = pd.read_excel(archivo)

        # 1) Verificar columnas
        faltan = [c for c in BATCH_COLS if c not in df_batch.columns]
        if faltan:
            st.error(f"❌ Al Excel le faltan columnas: {faltan}")
            st.stop()

        df_batch = df_batch[BATCH_COLS].copy()

        # 2) Limpiar tipos (robusto ante vacíos)
        num_cols = [
            "Edad", "Dias Asistencia", "horas_estudio_smna",
            "Técnicas de estudio", "Organización", "Apoyo"
        ]

        # convertir a numérico sin romper (vacíos -> NaN)
        for col in num_cols:
            df_batch[col] = pd.to_numeric(df_batch[col], errors="coerce")

        df_batch["Carrera Profesional"] = df_batch["Carrera Profesional"].astype(str).str.strip()

        # marcar incompletos como error (sin romper)
        df_batch["errores"] = ""   # inicializa aquí para poder anexar mensajes
        df_batch["warnings"] = ""

        faltantes = df_batch[num_cols].isna().any(axis=1)
        df_batch.loc[faltantes, "errores"] = "Datos incompletos (celdas vacías o inválidas)"

        def _val_fila(row):
            if pd.isna(row[num_cols]).any():
                return ("", "")  # no sobreescribir el error "Datos incompletos..."

            fila_pred = {
                "Edad": row["Edad"],
                "Carrera Profesional": row["Carrera Profesional"],
                "Dias Asistencia": row["Dias Asistencia"],
                "horas_estudio_smna": row["horas_estudio_smna"],
                "Técnicas de estudio": row["Técnicas de estudio"],
                "Organización": row["Organización"],
                "Apoyo": row["Apoyo"],
            }
            errs, warns = validar_entrada(fila_pred)
            st.session_state["warnings"] = warns
            return (" | ".join(errs), " | ".join(warns))

        errs_warns = df_batch.apply(lambda r: pd.Series(_val_fila(r)), axis=1)
        errs_warns.columns = ["errores_val", "warnings_val"]

        # No borrar errores existentes (como "Datos incompletos...")
        df_batch.loc[df_batch["errores"].eq(""), "errores"] = errs_warns.loc[df_batch["errores"].eq(""), "errores_val"]
        df_batch["warnings"] = errs_warns["warnings_val"]

        # 4) Predicción SOLO para filas válidas (sin errores)
        df_ok = df_batch[df_batch["errores"].eq("")].copy()

        if df_ok.empty:
            st.warning("Todas las filas tienen errores (casos atípicos). Corrige el Excel y vuelve a subirlo.")
            st.dataframe(df_batch, width="stretch")
            st.stop()

        # Predicción (usa el pipeline entrenado)
        proba = pipe.predict_proba(df_ok[cols_input])
        clases = list(pipe.classes_)
        df_ok["proba_BAJO"] = proba[:, clases.index("BAJO")].astype(float)
        df_ok["proba_BUENO"] = proba[:, clases.index("BUENO")].astype(float)

        # Umbral (igual que tu UI)
        umbral_lote = st.slider("Umbral BUENO (para lote)", 0.3, 0.7, 0.5, 0.05)
        df_ok["pred_umbral"] = np.where(df_ok["proba_BUENO"] >= umbral_lote, "BUENO", "BAJO")

        # 5) Clustering (con tus cols_cluster)
        # OJO: tus cols_cluster actuales para clustering son:
        # ['Dias Asistencia','horas_estudio_smna','Técnicas de estudio','Organización','Apoyo']
        df_cl_batch = df_ok[cols_cluster].copy()
        Xc = scaler_cluster.transform(df_cl_batch)
        df_ok["cluster"] = kmeans_cluster.predict(Xc).astype(int)

        # 6) Recomendaciones (contra perfil objetivo cluster 0)
        def _reco_row(row):
            df_in_cluster = pd.DataFrame([row[cols_cluster].to_dict()], columns=cols_cluster)
            _, tabla = generar_recomendaciones(
                df_in_cluster=df_in_cluster,
                cluster_means=cluster_means,
                cluster_id=int(row["cluster"]),
                cols_cluster=cols_cluster,
                top_n=3  # cambia a None si quieres todas
            )
            if tabla is None or tabla.empty:
                return "OK (igual o por encima del objetivo)"
            # resumen en 1 línea
            return "; ".join([f"{v}: {s}" for v, s in zip(tabla["Variable"], tabla["Sugerencias"])])

        df_ok["recomendacion_resumen"] = df_ok.apply(_reco_row, axis=1)

        # 7) Unir válidas + inválidas
        df_out = df_batch.copy()
        df_out = df_out.merge(
            df_ok[BATCH_COLS + ["proba_BAJO","proba_BUENO","pred_umbral","cluster","recomendacion_resumen"]],
            on=BATCH_COLS,
            how="left"
        )

        st.success(f"✅ Procesadas {len(df_ok)} filas válidas. {len(df_batch)-len(df_ok)} con error.")
        st.dataframe(df_out, width="stretch")

        # 8) Descarga CSV
        csv_bytes = df_out.to_csv(index=False, sep=";").encode("utf-8-sig")
        st.download_button(
            "⬇️ Descargar resultados (CSV)",
            data=csv_bytes,
            file_name="resultados_lote.csv",
            mime="text/csv"
        )

elif st.session_state.vista == "individual":
    st.button("⬅️ Volver", on_click=ir_a, args=("inicio",))
    st.markdown("---")
    st.header("👤 Evaluación Individual")
    main_out = st.empty()
# --- Formulario ---
    if "mostrar_resultados" not in st.session_state:
        st.session_state.mostrar_resultados = False
    
    CARRERAS = [
    "AGRONOMÍA",
    "INGENIERÍA AGROINDUSTRIAL",
    "INGENIERÍA FORESTAL",
    "INGENIERÍA AMBIENTAL",
    "ENFERMERÍA",
    "PSICOLOGÍA",
    "MEDICINA HUMANA",
    "ADMINISTRACIÓN",
    "CONTABILIDAD",
    "ECONOMÍA Y NEGOCIOS INTERNACIONALES",
    "INGENIERÍA DE SISTEMAS",
    "INGENIERÍA CIVIL",
    "DERECHO",
    "EDUCACIÓN INICIAL",
    "EDUCACIÓN PRIMARIA",
    "EDUCACIÓN SECUNDARIA - ESPECIALIDAD IDIOMA INGLÉS",
    "EDUCACIÓN SECUNDARIA - ESPECIALIDAD LENGUA Y LITERATURA",
    "EDUCACIÓN SECUNDARIA - ESPECIALIDAD MATEMÁTICA, FÍSICA E INFORMÁTICA",
    "EDUCACIÓN SECUNDARIA - ESPECIALIDAD CIENCIAS NATURALES Y MEDIO AMBIENTE",
    "EDUCACIÓN SECUNDARIA - ESPECIALIDAD CIENCIAS SOCIALES Y EDUCACIÓN INTERCULTURAL",
    "CIENCIAS DE LA COMUNICACIÓN"
    ]

    with st.form("form_pred"):
        edad = st.number_input("Edad", min_value=10, max_value=80, value=18, step=1)

        carrera = st.selectbox("Carrera Profesional",options=CARRERAS,index=CARRERAS.index("INGENIERÍA DE SISTEMAS"))

        dias = st.number_input("Días Asistencia", min_value=0, max_value=48, value=40, step=1)

        horas = st.number_input(
            "Horas de estudio por semana (horas_estudio_smna)",
            min_value=0, max_value=40, value=6, step=1
        )

                # Técnicas
        st.markdown("**Técnicas de estudio**")
        c1, c2, c3 = st.columns([1, 6, 1])
        with c1: st.caption("Nunca")
        with c2:
            tecnicas = st.slider("", 1, 5, 3, step=1, label_visibility="collapsed", key="sl_tecnicas")
        with c3: st.caption("Siempre")

        # Organización
        st.markdown("**Organización**")
        c1, c2, c3 = st.columns([1, 6, 1])
        with c1: st.caption("Nunca")
        with c2:
            organizacion = st.slider("", 1, 5, 3, step=1, label_visibility="collapsed", key="sl_organizacion")
        with c3: st.caption("Siempre")

        # Apoyo
        st.markdown("**Apoyo**")
        c1, c2, c3 = st.columns([1, 6, 1])
        with c1: st.caption("Nunca")
        with c2:
            apoyo = st.slider("", 1, 5, 3, step=1, label_visibility="collapsed", key="sl_apoyo")
        with c3: st.caption("Siempre")

        submit = st.form_submit_button("🔎 Evaluar estudiante")
        # Mostrar warnings debajo del formulario (si existen)
    warnings = st.session_state.get("warnings", [])
    if warnings:
            st.subheader("⚠️ Observaciones")
    for w in warnings:
            st.info(f"• {w}")

    if submit:
        with st.spinner("Evaluando estudiante..."):
            fila_pred = {
                "Edad": int(edad),
                "Carrera Profesional": str(carrera).strip(),
                "Dias Asistencia": int(dias),
                "horas_estudio_smna": int(horas),
                "Técnicas de estudio": int(tecnicas),
                "Organización": int(organizacion),
                "Apoyo": int(apoyo),
            }

            errores, warnings = validar_entrada(fila_pred)

            # Si hay errores, sí puedes mostrar el aviso (porque no habrá modal)
            if errores:
                with main_out.container():
                    st.subheader("⚠️ Validación de datos")
                    st.warning("Caso atípico detectado. Se recomienda revisar los valores.")
                    for e in errores:
                        st.write(f"• {e}")
                st.stop()

            # Guardar warnings para mostrarlos dentro del modal
            st.session_state["warnings"] = warnings

            df_in = pd.DataFrame([fila_pred], columns=cols_input)

            pred = pipe.predict(df_in)[0]
            proba = pipe.predict_proba(df_in)[0]
            clases = list(pipe.classes_)

            p_bajo = float(proba[clases.index("BAJO")])
            p_bueno = float(proba[clases.index("BUENO")])

            # Clustering
            fila_cluster = {
                "Dias Asistencia": int(dias),
                "horas_estudio_smna": int(horas),
                "Técnicas de estudio": int(tecnicas),
                "Organización": int(organizacion),
                "Apoyo": int(apoyo),
            }
            df_cl = pd.DataFrame([fila_cluster], columns=cols_cluster)
            Xc = scaler_cluster.transform(df_cl)
            cluster_id = int(kmeans_cluster.predict(Xc)[0])

            # Recomendaciones
            df_in_cluster = df_in[cols_cluster]
            _, tabla_recos = generar_recomendaciones(
                df_in_cluster=df_in_cluster,
                cluster_id=cluster_id,
                cluster_means=cluster_means,
                cols_cluster=cols_cluster,
                top_n=None
            )

            # Dashboard
            perfil_obj = cluster_means.loc[0, cols_cluster]
            tu = df_in_cluster.iloc[0][cols_cluster]

            df_dash = pd.DataFrame({
                "Variable": [RECO_LABELS.get(c, c) for c in cols_cluster],
                "Tú": tu.values.astype(float),
                "Objetivo (Buen Estudiante)": perfil_obj.values.astype(float),
            })
            df_dash["Gap"] = df_dash["Objetivo (Buen Estudiante)"] - df_dash["Tú"]
            df_dash = df_dash.sort_values("Gap", ascending=True)

            fig, ax = plt.subplots(figsize=(8, 4 + 0.35 * len(cols_cluster)))
            y = np.arange(len(df_dash))
            ax.barh(y - 0.2, df_dash["Tú"], height=0.4, label="Tú")
            ax.barh(y + 0.2, df_dash["Objetivo (Buen Estudiante)"], height=0.4, label="Perfil objetivo")
            ax.set_yticks(y)
            ax.set_yticklabels(df_dash["Variable"])
            ax.set_xlabel("Valor")
            ax.set_title("Comparación: Tú vs Perfil objetivo (Buen Estudiante)")
            ax.legend()

            # Guardar en session_state
            if cluster_id == 0:
                etiqueta_cluster = "Rendimiento BUENO"
            else:
                etiqueta_cluster = "Rendimiento BAJO"
                
            diag_export = fila_pred.copy()
            diag_export["Rendimiento_predicho"] = pred
            diag_export["Probabilidad_BAJO"] = round(p_bajo, 4)
            diag_export["Probabilidad_BUENO"] = round(p_bueno, 4)
            diag_export["Cluster"] = cluster_id
            diag_export["Interpretación del cluster"] = etiqueta_cluster

            st.session_state["diag_df"] = pd.DataFrame([diag_export])
            st.session_state["recos_df"] = tabla_recos if tabla_recos is not None else pd.DataFrame()
            st.session_state["pred"] = pred
            st.session_state["p_bajo"] = p_bajo
            st.session_state["p_bueno"] = p_bueno
            st.session_state["cluster_id"] = cluster_id
            st.session_state["dashboard_fig"] = fig
            st.session_state["df_dash"] = df_dash  # opcional, para mostrar en el modal

            st.session_state.mostrar_resultados = True
            st.rerun()

@st.dialog("✅ Resultados del estudiante", width="large")
def modal_resultados():
    # Recuperar data guardada
    pred = st.session_state.get("pred")
    p_bajo = st.session_state.get("p_bajo")
    p_bueno = st.session_state.get("p_bueno")
    cluster_id = st.session_state.get("cluster_id")
    diag_df = st.session_state.get("diag_df")
    recos_df = st.session_state.get("recos_df")
    fig_export = st.session_state.get("dashboard_fig")
    
    tab1, tab2, tab3, tab4 = st.tabs(["✅ Predicción", "💡 Recomendaciones", "📊 Comparación con perfil objetivo", "📦 Exportar"])
    
    with tab1:
        st.subheader("✅ Resultado de predicción")
        st.write(f"**Rendimiento predicho:** {pred}")

        st.subheader("📊 Probabilidades")

        colA, colB = st.columns([1, 1.3])

        with colA:
            st.markdown("**Probabilidades de Rendimiento**")
            st.metric("BAJO", f"{float(p_bajo):.4f}")
            st.metric("BUENO", f"{float(p_bueno):.4f}")

        with colB:
            fig_pie, ax = plt.subplots(figsize=(1, 1))
            labels = ["Rendimiento Bajo", "Rendimiento Bueno"]
            sizes = [float(p_bajo), float(p_bueno)]

            fig_pie, ax = plt.subplots(figsize=(3, 3))

            labels = ["Rendimiento Bajo", "Rendimiento Bueno"]
            sizes = [float(p_bajo), float(p_bueno)]
            colors = ["#1f77b4", "#ff7f0e"]  # azul / naranja suaves
            wedges, texts, autotexts = ax.pie(
                sizes,
                labels=None,                 # ❌ sin texto pegado al gráfico
                autopct="%1.1f%%",           # ✅ solo porcentajes
                startangle=90,
                colors=colors,
                textprops={"fontsize": 9}
            )
            ax.axis("equal")
            # ✅ Leyenda
            ax.legend(
                wedges,
                labels,
                title="Clasificación",
                loc="center left",
                bbox_to_anchor=(1.0, 0.5),
                fontsize=9
            )
            st.pyplot(fig_pie)

    with tab2:
        st.subheader("🧩 Cluster")
        if cluster_id == 0:
            etiqueta = "🟢 Rendimiento BUENO"
        else:
            etiqueta = "🔴 Rendimiento BAJO"
        st.write(f"**Cluster asignado:** {cluster_id} — {etiqueta}")

        st.subheader("💡 Recomendaciones")
        if recos_df is None or (hasattr(recos_df, "empty") and recos_df.empty):
            st.success("Excelente. Estás igual o por encima del perfil objetivo.")
        else:
            st.dataframe(recos_df, width="stretch")

    with tab3:
        st.subheader("📊 Perfil del estudiante vs objetivo")
        if fig_export is not None:
            st.pyplot(fig_export)
        else:
            st.info("No hay gráfico aún.")

    with tab4:
        st.subheader("📦 Exportar resultados")
        if diag_df is None:
            st.info("Primero evalúa a un estudiante.")
            return

        diag_csv = df_to_csv_bytes(diag_df)
        recos_csv = df_to_csv_bytes(recos_df) if recos_df is not None else b""
        chart_png = fig_to_png_bytes(fig_export) if fig_export is not None else None
        pdf_bytes = build_pdf_bytes(diag_df, recos_df, titulo="Diagnóstico de rendimiento", chart_png=chart_png)

        c1, c2 = st.columns(2)
        with c1:
            st.download_button("⬇️ Diagnóstico (CSV)", data=diag_csv, file_name="diagnostico.csv", mime="text/csv")
            st.download_button("⬇️ Recomendaciones (CSV)", data=recos_csv, file_name="recomendaciones.csv", mime="text/csv")
        with c2:
            st.download_button("⬇️ Reporte (PDF)", data=pdf_bytes, file_name="reporte_diagnostico.pdf", mime="application/pdf")

    if st.button("Cerrar"):
        st.session_state.mostrar_resultados = False
        st.rerun()
if st.session_state.get("mostrar_resultados", False):
    modal_resultados()






