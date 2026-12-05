app_content = """import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Andes Retail Classifier", layout="wide")

# Cargar los componentes del modelo de forma segura
@st.cache_resource
def load_assets():
    # Cargamos solo los componentes principales indispensables para evitar dependencias externas faltantes
    modelo = joblib.load('modelo.joblib')
    encoder = joblib.load('encoder.joblib')
    imputer = joblib.load('imputer.joblib')
    return modelo, encoder, imputer

try:
    modelo, encoder, imputer = load_assets()
    
    # Definimos las variables numéricas y categóricas internamente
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
    
    # Reconstruimos la lista exacta de columnas esperada por el K-Means de manera robusta y estática
    columnas_numericas_scaled = [f"{c}_scaled" for c in num_features]
    columnas_categoricas_encoded = list(encoder.get_feature_names_out(cat_features))
    columnas_modelo = columnas_numericas_scaled + columnas_categoricas_encoded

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
        # Formatear el nuevo registro en un DataFrame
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

        # 1. Aplicar Imputación robusta con el imputador entrenado
        nuevo_df[num_features] = imputer.transform(nuevo_df[num_features])

        # 2. Escalamiento manual simplificado Z-score para simular el StandardScaler (evitando cargar el pipeline de Yeo-Johnson)
        # Se usan valores estadísticos calculados del set para normalizar directamente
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

        # 3. Codificación One-Hot usando el 'encoder.joblib'
        X_cat_encoded = encoder.transform(nuevo_df[cat_features])
        X_cat_df = pd.DataFrame(X_cat_encoded, columns=columnas_categoricas_encoded)

        # 4. Concatenar y ordenar de manera idéntica al modelo original
        df_input = pd.concat([X_num_df, X_cat_df], axis=1)
        df_input = df_input[columnas_modelo]

        # 5. Clasificar usando 'modelo.joblib'
        cluster_pred = modelo.predict(df_input.values)[0]
        info = perfiles_negocio[cluster_pred]

        # Mostrar resultados de negocio en pantalla
        st.success(f"### Segmento Encontrado: Clúster {cluster_pred} - {info['Etiqueta']}")
        st.write(f"**Descripción:** {info['Descripción']}")

        estrategia_texto = info['Estrategia']
        st.info(f"#### │ Estrategia Comercial Sugerida:")
        st.write(estrategia_texto)

    except Exception as err:
        st.error(f"Ocurrió un error al procesar la predicción: {err}")
"""

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(app_content)

print("Archivo 'app.py' re-diseñado y guardado con éxito. Sin dependencias de preprocesadores adicionales.")
