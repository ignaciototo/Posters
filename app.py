import streamlit as st
import cv2
from PIL import Image
import numpy as np
import requests
import io
import joblib
import pandas as pd
import datetime
import altair as alt

MODEL_PATH = "model/poster_genre_model.pkl"
CLASSES_PATH = "model/poster_genre_classes.pkl"

model = joblib.load(MODEL_PATH)
classes = joblib.load(CLASSES_PATH)

def img_to_features(img_bgr, k=3):
    from sklearn.cluster import KMeans
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    feats = {
        f"{c}_{m}": f(v)
        for c, v in zip(["H", "S", "V"], [h, s, v])
        for m, f in zip(["mean", "std"], [np.mean, np.std])
    }
    feats["H_p25"], feats["H_p75"] = np.percentile(h, [25, 75])
    feats["S_p25"], feats["S_p75"] = np.percentile(s, [25, 75])
    feats["V_p25"], feats["V_p75"] = np.percentile(v, [25, 75])
    hsv = img.reshape(-1, 3).astype(np.float32)
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(hsv)
    counts = np.bincount(km.labels_)
    feats["dominance_ratio"] = counts.max() / counts.sum()
    warm = ((h <= 15) | (h >= 165)).mean() + ((h >= 15) & (h <= 35)).mean()
    feats["warm_ratio"] = warm / 2.0
    feats["cool_ratio"] = 1 - feats["warm_ratio"]
    return feats

def load_image_from_url(url):
    try:
        r = requests.get(url, timeout=10)
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        img = np.array(img)[:, :, ::-1]
        h, w = img.shape[:2]
        target_w = int(max(280, min(600, w * 0.5)))
        scale = target_w / w
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
        return img
    except:
        return None

def predict(img_bgr):
    feats = pd.DataFrame([img_to_features(img_bgr)])
    probs = model.predict_proba(feats)[0]
    idx = np.argsort(probs)[::-1]
    return [{"genre": classes[i], "probability": float(probs[i])} for i in idx]

def bar_chart_percent(df):
    df_plot = df.copy()
    df_plot["percent"] = (df_plot["probability"] * 100).round(1)
    chart_height = 30 * len(df_plot) + 40
    chart = alt.Chart(df_plot).mark_bar(size=22).encode(
        x=alt.X("percent:Q", title="Probabilidad (%)", scale=alt.Scale(domain=[0, 100])),
        y=alt.Y("genre:N", sort="-x"),
        color=alt.Color("genre:N", legend=None)
    ).properties(height=chart_height, width="container")
    labels = chart.mark_text(align="left", baseline="middle", dx=5).encode(
        text=alt.Text("percent:Q", format=".1f")
    )
    return chart + labels
st.title("🎬 Clasificador de Géneros de Películas (por color del póster)")

option = st.radio("Elegí cómo cargar la imagen:", ["📂 Subir archivo", "🌐 URL de la imagen"])
img_bgr = None
img_preview_rgb = None

# Imagen por archivo
if option == "📂 Subir archivo":
    file = st.file_uploader("Elegí un archivo de imagen", type=["png", "jpg", "jpeg"])
    if file:
        image = Image.open(file).convert("RGB")
        w, h = image.size
        target_w = int(max(140, min(600, w * 0.5)))  # 50% con límites
        st.image(image, caption="Imagen cargada", use_container_width=False, width=target_w)
        img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        img_preview_rgb = np.array(image)

# Imagen por URL
elif option == "🌐 URL de la imagen":
    url = st.text_input("Pegá la URL de la imagen")
    if url:
        img_bgr = load_image_from_url(url)
        if img_bgr is None:
            st.error("No se pudo descargar la imagen.")
        else:
            img_preview_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            h, w = img_preview_rgb.shape[:2]
            target_w = int(max(140, min(600, w * 0.5)))  # 50% con límites
            st.image(img_preview_rgb, caption="Imagen cargada", use_container_width=False, width=target_w)


if "history" not in st.session_state:
    st.session_state["history"] = []

if img_bgr is not None:
    if st.button("🔮 Predecir género"):
        result = predict(img_bgr)
        df = pd.DataFrame(result).sort_values("probability", ascending=False)

        # Calcular ancho de imagen
        h, w = img_preview_rgb.shape[:2]
        target_w = int(max(280, min(600, w * 0.5)))

        # Bloque alineado: imagen + tabla
        col1, col2 = st.columns([1, 1.5])
        with col1:
            st.markdown("<div style='display:flex; justify-content:center; align-items:center; height:100%;'>", unsafe_allow_html=True)
            st.image(img_preview_rgb, caption="Imagen analizada", use_container_width=False, width=target_w)
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            st.subheader("🎯 Resultado principal")
            st.write(f"**Género predicho:** {df.iloc[0]['genre']} ({df.iloc[0]['probability']:.2f})")
            st.subheader("📋 Distribución completa")
            st.dataframe(df)

        # Gráfico horizontal a ancho completo
        st.subheader("📊 Visualización de probabilidades")
        st.altair_chart(bar_chart_percent(df), use_container_width=True)

        # Guardar en historial
        st.session_state["history"].append({
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "predicted_genre": df.iloc[0]['genre'],
            "probability": float(df.iloc[0]['probability']),
            "distribution": df.reset_index(drop=True),
            "image": img_preview_rgb  # guardar imagen
        })

# ---- HISTORIAL ----
if st.session_state["history"]:
    st.subheader("📜 Historial de predicciones")
    for i, entry in enumerate(reversed(st.session_state["history"]), 1):
        hist_df = entry["distribution"].sort_values("probability", ascending=False)

        # Calcular ancho de imagen
        h, w = entry["image"].shape[:2]
        target_w = int(max(140, min(300, w * 0.5)))

        with st.expander(f"Análisis #{i} - {entry['timestamp']}"):
            col1, col2 = st.columns([1, 1.5])
            with col1:
                st.markdown("<div style='display:flex; justify-content:center; align-items:center; height:100%;'>", unsafe_allow_html=True)
                st.image(entry["image"], caption="Imagen analizada", use_container_width=False, width=target_w)
                st.markdown("</div>", unsafe_allow_html=True)
            with col2:
                st.write(f"**Género predicho:** {entry['predicted_genre']} ({entry['probability']:.2f})")
                st.dataframe(hist_df)

            st.altair_chart(bar_chart_percent(hist_df), use_container_width=True)
