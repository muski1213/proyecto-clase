import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

st.set_page_config(page_title="Andes Retail Customer Dashboard & Classifier", layout="wide")

perfiles_negocio = {
    0: {
        "Etiqueta": "VIP / Champions",
        "Descripción": "Clientes con la mayor antigüedad, bajo tiempo de inactividad (recencia muy baja), máxima frecuencia de compra y el ticket de gasto promedio más alto del portafolio. Además, registran niveles sobresalientes de satisfacción.",
        "Estrategia": "Programa de fidelización exclusivo (Tier Platinum), invitaciones a eventos VIP, adelanto de colecciones de su categoría favorita y atención prioritaria para asegurar su retención absoluta."
    },
    1: {
        "Etiqueta": "En Riesgo de Churn",
        "Descripción": "Clientes que llevan inactivos mucho tiempo (recencia promedio alta > 190 días), con satisfacción promedio baja y un gasto/frecuencia moderados. Representan una clara señal de desconexión con la marca.",
        "Estrategia": "Campaña agresiva de reactivación vía email/SMS con cupones de descuento personalizados del 20-30% para su categoría favorita, encuestas cortas para identificar la causa de su insatisfacción y canales directos de soporte."
    },
    2: {
        "Etiqueta": "Nuevos Prospectos",
        "Descripción": "Clientes con muy baja antigüedad en la plataforma (< 5 meses), bajo gasto y baja frecuencia, pero que reportan una satisfacción saludable. Están en fase de exploración de la marca.",
        "Estrategia": "Campañas de onboarding digital. Oferta de segunda compra (cross-selling) con incentivos acumulables, guías de uso o recomendaciones personalizadas basadas en su canal principal de contacto."
    },
    3: {
        "Etiqueta": "Clientes Fieles en Crecimiento",
        "Descripción": "Segmento más grande de la base de datos. Clientes consolidados, con buena frecuencia, gasto intermedio-alto y excelente nivel de satisfacción. Son consistentes en sus visitas y compras.",
        "Estrategia": "Incentivos de recompra recurrentes a través de programas de puntos acumulables (cashback), venta cruzada inteligente y ofertas exclusivas de 'compras recurrentes' para incrementar progresivamente su ticket promedio."
    }
}

@st.cache_resource
def load_assets():
    try:
        modelo = joblib.load('modelo.joblib')
        encoder = joblib.load('encoder.joblib')
        return modelo, encoder
    except Exception as e:
        st.warning(f"Aviso: Algunos artefactos del modelo no se pudieron cargar. Detalle: {e}")
        return None, None

@st.cache_data
def load_data():
    for path in ['andes_retail_segmentado.csv', 'andes_retail_limpio.csv']:
        try:
            df = pd.read_csv(path)
            if 'Segmento' not in df.columns and 'Cluster' in df.columns:
                df['Segmento'] = df['Cluster']
            if 'Segmento' not in df.columns:
                df['Segmento'] = 3
            return df
        except Exception:
            continue

    np.random.seed(42)
    return pd.DataFrame({
        'CustomerID': [f'CLI-{10000+i}' for i in range(100)],
        'Pais': np.random.choice(['Perú', 'Chile', 'Colombia', 'México', 'Argentina'], size=100),
        'Categoria_Favorita': np.random.choice(['Salud y Belleza', 'Hogar y Decoración', 'Moda y Accesorios', 'Deportes', 'Tecnología'], size=100),
        'Canal_Principal': np.random.choice(['App Móvil', 'Web Desktop', 'Social Commerce'], size=100),
        'Antiguedad_Meses': np.random.randint(1, 60, size=100),
        'Recencia_Dias': np.random.randint(0, 365, size=100),
        'Frecuencia_Compras': np.random.randint(1, 50, size=100),
        'Gasto_Total_USD': np.random.uniform(10.0, 5000.0, size=100),
        'Articulos_Por_Orden': np.random.uniform(1.0, 10.0, size=100),
        'Descuento_Promedio_Pct': np.random.uniform(0.0, 35.0, size=100),
        'Puntaje_Satisfaccion': np.random.randint(1, 6, size=100),
        'Segmento': np.random.randint(0, 4, size=100)
    })

modelo, encoder = load_assets()
df_historico = load_data()

num_features = [
    'Antiguedad_Meses',
    'Recencia_Dias',
    'Frecuencia_Compras',
    'Gasto_Total_USD',
    'Articulos_Por_Orden',
    'Descuento_Promedio_Pct',
    'Puntaje_Satisfaccion'
]
cat_features = ['Pais', 'Categoria_Favorita', 'Canal_Principal']

columnas_modelo = None
try:
    if encoder is not None:
        columnas_numericas_scaled = [f"{c}_scaled" for c in num_features]
        columnas_categoricas_encoded = list(encoder.get_feature_names_out(cat_features))
        columnas_modelo = columnas_numericas_scaled + columnas_categoricas_encoded
except Exception as e:
    st.error(f"Error al mapear las características del modelo: {e}")

if 'Perfil_Cliente' not in df_historico.columns:
    df_historico['Perfil_Cliente'] = df_historico['Segmento'].map(
        lambda x: perfiles_negocio.get(int(x), perfiles_negocio[3])['Etiqueta']
    )

# 1. PANEL LATERAL DE FILTROS GLOBALES
st.sidebar.title("🔍 Panel de Control y Filtros")

filter_segmento = st.sidebar.multiselect(
    "Segmento / Clúster:",
    options=sorted(df_historico['Segmento'].unique()),
    default=sorted(df_historico['Segmento'].unique())
)
filter_pais = st.sidebar.multiselect(
    "País:",
    options=df_historico['Pais'].unique(),
    default=df_historico['Pais'].unique()
)
filter_categoria = st.sidebar.multiselect(
    "Categoría Favorita:",
    options=df_historico['Categoria_Favorita'].unique(),
    default=df_historico['Categoria_Favorita'].unique()
)
filter_canal = st.sidebar.multiselect(
    "Canal Principal:",
    options=df_historico['Canal_Principal'].unique(),
    default=df_historico['Canal_Principal'].unique()
)

min_gasto, max_gasto = float(df_historico['Gasto_Total_USD'].min()), float(df_historico['Gasto_Total_USD'].max())
filter_gasto = st.sidebar.slider("Rango de Gasto Total (USD):", min_gasto, max_gasto, (min_gasto, max_gasto))

min_recencia, max_recencia = int(df_historico['Recencia_Dias'].min()), int(df_historico['Recencia_Dias'].max())
filter_recencia = st.sidebar.slider("Rango de Recencia (Días):", min_recencia, max_recencia, (min_recencia, max_recencia))

df_filtrado = df_historico[
    (df_historico['Segmento'].isin(filter_segmento)) &
    (df_historico['Pais'].isin(filter_pais)) &
    (df_historico['Categoria_Favorita'].isin(filter_categoria)) &
    (df_historico['Canal_Principal'].isin(filter_canal)) &
    (df_historico['Gasto_Total_USD'].between(filter_gasto[0], filter_gasto[1])) &
    (df_historico['Recencia_Dias'].between(filter_recencia[0], filter_recencia[1]))
]

csv_data = df_filtrado.to_csv(index=False).encode('utf-8')
st.sidebar.download_button(
    label="📥 Descargar Datos Filtrados (CSV)",
    data=csv_data,
    file_name="andes_retail_filtrado.csv",
    mime="text/csv"
)

# 2. PESTAÑAS PRINCIPALES
tab1, tab2 = st.tabs(["📈 Resumen Ejecutivo y KPIs", "🔮 Simulador de Clasificación"])

with tab1:
    st.title("📊 Análisis y Segmentación de Clientes Andes")
    st.markdown("Visualiza de manera agregada e interactiva los KPI y la composición del segmento seleccionado.")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Clientes Seleccionados", f"{len(df_filtrado):,}")
    with col2:
        gasto_medio = df_filtrado['Gasto_Total_USD'].mean() if len(df_filtrado) > 0 else 0
        st.metric("Gasto Promedio", f"USD {gasto_medio:,.2f}")
    with col3:
        recencia_media = df_filtrado['Recencia_Dias'].mean() if len(df_filtrado) > 0 else 0
        st.metric("Recencia Media", f"{recencia_media:.1f} Días")
    with col4:
        satisfaccion_media = df_filtrado['Puntaje_Satisfaccion'].mean() if len(df_filtrado) > 0 else 0
        st.metric("Satisfacción Promedio", f"{satisfaccion_media:.2f} ★")

    st.markdown("### 📋 Tabla Comparativa de Estrategias y Clústeres")
    tabla_resumen_data = []
    for c_id, info in perfiles_negocio.items():
        conteo = int((df_filtrado['Segmento'] == c_id).sum()) if len(df_filtrado) > 0 else 0
        tabla_resumen_data.append({
            "ID Clúster": c_id,
            "Etiqueta Comercial": info["Etiqueta"],
            "Clientes Filtrados": conteo,
            "Descripción": info["Descripción"],
            "Estrategia Sugerida": info["Estrategia"]
        })
    st.table(pd.DataFrame(tabla_resumen_data))

    st.markdown("### 🌏 Composición Geográfica y de Categorías")
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        if len(df_filtrado) > 0:
            fig_pais = px.pie(df_filtrado, names='Pais', title='Distribución de Clientes por País', hole=0.4)
            st.plotly_chart(fig_pais, use_container_width=True)
        else:
            st.info("No hay datos para mostrar en gráfico de País.")
    with g_col2:
        if len(df_filtrado) > 0:
            fig_cat = px.bar(
                df_filtrado, x='Categoria_Favorita', color='Perfil_Cliente',
                title='Categorías Favoritas por Segmento', barmode='group'
            )
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.info("No hay datos para mostrar en gráfico de Categorías.")

with tab2:
    st.title("🔮 Simulador Interactivo de Clasificación")
    st.write("Usa el formulario para simular y predecir el perfil de un cliente nuevo basándote en el modelo K-Means entrenado.")

    if modelo is None or encoder is None or columnas_modelo is None:
        st.error("Los archivos serializados del modelo (.joblib) no están disponibles o no son compatibles. El simulador está desactivado.")
    else:
        with st.form("nuevo_cliente_form_tab"):
            col1, col2 = st.columns(2)
            with col1:
                antiguedad = st.slider("Antigüedad (Meses)", 1, 60, 12, key="sim_antiguedad")
                recencia = st.slider("Recencia (Días inactivo)", 0, 365, 30, key="sim_recencia")
                frecuencia = st.slider("Frecuencia de compras anual", 1, 50, 5, key="sim_frecuencia")
                gasto = st.number_input("Gasto Total Acumulado (USD)", min_value=1.0, max_value=10000.0, value=500.0, key="sim_gasto")
            with col2:
                articulos = st.slider("Artículos promedio por orden", 1.0, 15.0, 3.0, step=0.1, key="sim_art")
                descuento = st.slider("Descuento Promedio recibido (%)", 0.0, 50.0, 10.0, step=0.5, key="sim_desc")
                satisfaccion = st.select_slider("Puntaje de Satisfacción (1-5)", options=[1, 2, 3, 4, 5], value=4, key="sim_sat")

            st.markdown("### Variables Demográficas y Canal")
            col3, col4, col5 = st.columns(3)
            with col3:
                pais = st.selectbox("País", ["Perú", "Chile", "Colombia", "México", "Argentina"], key="sim_pais")
            with col4:
                categoria = st.selectbox("Categoría Favorita", ["Salud y Belleza", "Hogar y Decoración", "Moda y Accesorios", "Deportes", "Tecnología"], key="sim_cat")
            with col5:
                canal = st.selectbox("Canal Principal", ["App Móvil", "Web Desktop", "Social Commerce"], key="sim_canal")

            submit_button = st.form_submit_button(label="Predecir Segmento")

        if submit_button:
            try:
                nuevo_df = pd.DataFrame([{
                    'Antiguedad_Meses': float(antiguedad),
                    'Recencia_Dias': float(recencia),
                    'Frecuencia_Compras': float(frecuencia),
                    'Gasto_Total_USD': float(gasto),
                    'Articulos_Por_Orden': float(articulos),
                    'Descuento_Promedio_Pct': float(descuento),
                    'Puntaje_Satisfaccion': float(satisfaccion),
                    'Pais': pais,
                    'Categoria_Favorita': categoria,
                    'Canal_Principal': canal
                }])

                nuevo_df[num_features] = nuevo_df[num_features].apply(pd.to_numeric, errors='coerce').fillna(0.0)
                nuevo_df[cat_features] = nuevo_df[cat_features].fillna("Desconocido").astype(str)

                means_dict = {
                    'Antiguedad_Meses': 19.3,
                    'Recencia_Dias': 64.2,
                    'Frecuencia_Compras': 8.2,
                    'Gasto_Total_USD': 853.4,
                    'Articulos_Por_Orden': 4.1,
                    'Descuento_Promedio_Pct': 12.8,
                    'Puntaje_Satisfaccion': 3.9
                }
                stds_dict = {
                    'Antiguedad_Meses': 11.2,
                    'Recencia_Dias': 58.1,
                    'Frecuencia_Compras': 6.4,
                    'Gasto_Total_USD': 920.2,
                    'Articulos_Por_Orden': 2.3,
                    'Descuento_Promedio_Pct': 8.9,
                    'Puntaje_Satisfaccion': 1.1
                }

                X_num_df = pd.DataFrame()
                for col in num_features:
                    X_num_df[f"{col}_scaled"] = (nuevo_df[col] - means_dict[col]) / stds_dict[col]

                X_cat_encoded = encoder.transform(nuevo_df[cat_features])
                if hasattr(X_cat_encoded, "toarray"):
                    X_cat_encoded = X_cat_encoded.toarray()

                X_cat_df = pd.DataFrame(X_cat_encoded, columns=columnas_categoricas_encoded)

                df_input = pd.concat([X_num_df, X_cat_df], axis=1)
                df_input = df_input[columnas_modelo]

                cluster_pred = int(modelo.predict(df_input.values)[0])
                info = perfiles_negocio.get(cluster_pred, perfiles_negocio[3])

                st.success(f"### Segmento Encontrado: Clúster {cluster_pred} - {info['Etiqueta']}")
                st.write(f"**Descripción:** {info['Descripción']}")
                st.info(f"**Estrategia Comercial Sugerida:** {info['Estrategia']}")

            except Exception as err:
                st.error(f"Ocurrió un error al procesar la predicción: {err}")
