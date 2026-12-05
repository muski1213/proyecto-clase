app_content = """import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

st.set_page_config(page_title="Andes Retail Classifier", layout="wide")

# Cargar los componentes del modelo de forma segura
@st.cache_resource
def load_assets():
    modelo = joblib.load('modelo.joblib')
    encoder = joblib.load('encoder.joblib')
    imputer = joblib.load('imputer.joblib')
    pipeline_num = joblib.load('preprocesador_numerico_clustering.joblib')
    columnas_modelo = joblib.load('orden_columnas_modelo.joblib')
    return modelo, encoder, imputer, pipeline_num, columnas_modelo

try:
    modelo, encoder, imputer, pipeline_num, columnas_modelo = load_assets()
except Exception as e:
    st.error(f"Error cargando los modelos serializados: {e}")

# Perfiles del negocio para la interpretación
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
        "Estrategia": "Incentivos de recompra recurrente a través de programas de puntos acumulables (cashback), venta cruzada inteligente y ofertas exclusivas de 'compras recurrentes' para incrementar progresivamente su ticket promedio."
    }
}

st.title("📊 Clasificador de Clientes - Andes Retail")
st.write("Ingrese los datos del cliente a continuación para calcular dinámicamente su segmento y estrategia recomendada.")

# Estructura del formulario de entrada
with st.form("nuevo_cliente_form"):
    col1, col2 = st.columns(2)

    with col1:
        antiguedad = st.slider("Antigüedad (Meses)", 1, 60, 12)
        recencia = st.slider("Recencia (Días inactivo)", 0, 365, 30)
        frecuencia = st.slider("Frecuencia de compras anual", 1, 50, 5)
        gasto = st.number_input("Gasto Total Acumulado (USD)", min_value=1.0, max_value=10000.0, value=500.0)

    with col2:
        articulos = st.slider("Artículos promedio por orden", 1.0, 15.0, 3.0, step=0.1)
        descuento = st.slider("Descuento Promedio recibido (%)", 0.0, 50.0, 10.0, step=0.5)
        satisfaccion = st.select_slider("Puntaje de Satisfacción (1-5)", options=[1, 2, 3, 4, 5], value=4)

    st.markdown("### Variables Demográficas y Canal")
    col3, col4, col5 = st.columns(3)
    with col3:
        pais = st.selectbox("País", ["Perú", "Chile", "Colombia", "México", "Argentina"])
    with col4:
        categoria = st.selectbox("Categoría Favorita", ["Salud y Belleza", "Hogar y Decoración", "Moda y Accesorios", "Deportes", "Tecnología"])
    with col5:
        canal = st.selectbox("Canal Principal", ["App Móvil", "Web Desktop", "Social Commerce"])

    submit_button = st.form_submit_button(label="Predecir Segmento")

if submit_button:
    try:
        # Formatear el nuevo registro
        nuevo_df = pd.DataFrame([{
            'Antiguedad_Meses': antiguedad,
            'Recencia_Dias': recencia,
            'Frecuencia_Compras': frecuencia,
            'Gasto_Total_USD': gasto,
            'Articulos_Por_Orden': articulos,
            'Descuento_Promedio_Pct': descuento,
            'Puntaje_Satisfaccion': satisfaccion,
            'Pais': pais,
            'Categoria_Favorita': categoria,
            'Canal_Principal': canal
        }])

        # Procesamiento numérico y categórico
        num_features = ['Antiguedad_Meses', 'Recencia_Dias', 'Frecuencia_Compras', 'Gasto_Total_USD', 'Articulos_Por_Orden', 'Descuento_Promedio_Pct', 'Puntaje_Satisfaccion']
        cat_features = ['Pais', 'Categoria_Favorita', 'Canal_Principal']

        X_num_scaled = pipeline_num.transform(nuevo_df[num_features])
        X_num_df = pd.DataFrame(X_num_scaled, columns=[f"{c}_scaled" for c in num_features])

        X_cat_encoded = encoder.transform(nuevo_df[cat_features])
        X_cat_df = pd.DataFrame(X_cat_encoded, columns=encoder.get_feature_names_out(cat_features))

        df_input = pd.concat([X_num_df, X_cat_df], axis=1)
        df_input = df_input[columnas_modelo]

        # Predecir
        cluster_pred = modelo.predict(df_input.values)[0]
        info = perfiles_negocio[cluster_pred]

        # Mostrar resultados en pantalla
        st.success(f"### Segmento Encontrado: Clúster {cluster_pred} - {info['Etiqueta']}")
        st.write(f"**Descripción:** {info['Descripción']}")

        # Evitar saltos de línea conflictivos dentro de la f-string usando strings separados
        estrategia_texto = info['Estrategia']
        st.info(f"#### │ Estrategia Comercial Sugerida:")
        st.write(estrategia_texto)

    except Exception as err:
        st.error(f"Ocurrió un error al procesar la solicitud: {err}")
"""

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(app_content)

print("Archivo 'app.py' de Streamlit regenerado con éxito de manera local con corrección de f-string.")
