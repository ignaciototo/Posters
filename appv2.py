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

# ---------------------------
# Configuración TMDB
# ---------------------------
API_KEY = "c2aba9c9934729d26b6aeef92dd98791"
BASE_URL = "https://api.themoviedb.org/3"
IMG_BASE = "https://image.tmdb.org/t/p"

# ---------------------------
# Modelo local
# ---------------------------
MODEL_PATH = "model/poster_genre_model.pkl"
CLASSES_PATH = "model/poster_genre_classes.pkl"

model = joblib.load(MODEL_PATH)
classes = joblib.load(CLASSES_PATH)

# ---------------------------
# Funciones auxiliares
# ---------------------------
def target_width_from_shape(w, min_w=280, max_w=600):
    return int(max(min_w, min(max_w, w * 0.5)))

def shorten_title(title, max_len=30):
    return title if len(title) <= max_len else title[:max_len].rstrip() + "..."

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

def load_image_from_url(url):
    try:
        r = requests.get(url, timeout=10)
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    except:
        return None

# [IMPORTS Y FUNCIONES AUXILIARES IGUALES QUE ANTES]
# Incluye: target_width_from_shape, shorten_title, img_to_features, predict, bar_chart_percent, load_image_from_url

# ---------------------------
# Estado
# ---------------------------
if "history" not in st.session_state:
    st.session_state["history"] = []
if "search_results" not in st.session_state:
    st.session_state["search_results"] = []
if "selected_poster" not in st.session_state:
    st.session_state["selected_poster"] = None

# ---------------------------
# Interfaz principal
# ---------------------------
st.title("🎬 Clasificador de Géneros de Películas (por color del póster)")

if "query" not in st.session_state:
    st.session_state["query"] = ""

query = st.text_input("🔎 Buscar película en TMDB", value=st.session_state["query"])
st.session_state["query"] = query


max_results = st.selectbox("📦 Cantidad de resultados a mostrar", [5, 10, 15, 20], index=0)

if query:
    try:
        url = f"{BASE_URL}/search/movie?api_key={API_KEY}&query={requests.utils.quote(query)}"
        resp = requests.get(url).json()
        st.session_state["search_results"] = resp.get("results", [])
    except:
        st.error("Error consultando TMDB.")

results = st.session_state["search_results"]

# Miniaturas con altura fija y botón
if results:
    st.subheader("🖼️ Resultados de búsqueda")
    cols = st.columns(5)
    for i, movie in enumerate(results[:max_results]):
        poster_path = movie.get("poster_path")
        title = movie.get("title") or f"Sin título {i+1}"
        if poster_path:
            thumb_url = f"{IMG_BASE}/w200{poster_path}"
            full_url = f"{IMG_BASE}/w500{poster_path}"
            with cols[i % 5]:
                st.markdown(f"""
                    <div style="height:260; display:flex; flex-direction:column; justify-content:center; align-items:center;">
                        <img src="{thumb_url}" style="max-height:200px; margin-bottom:10px;" />
                    </div>
                """, unsafe_allow_html=True)

                # Centrado visual del botón
                center = st.columns([1, 2, 1])
            with center[1]:
                if st.button("🔍", key=f"btn_{i}"):
                    st.session_state["selected_poster"] = {
                        "title": title,
                        "poster_url": full_url
                    }



# Resultado fuera del loop
if st.session_state["selected_poster"] is not None:
    poster = st.session_state["selected_poster"]
    img_bgr = load_image_from_url(poster["poster_url"])
    if img_bgr is not None:
        with st.spinner("🔍 Analizando póster..."):
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            h, w = img_rgb.shape[:2]
            t_w = target_width_from_shape(w)

            result = predict(img_bgr)
            df = pd.DataFrame(result).sort_values("probability", ascending=False)

        st.subheader(f"🎯 Resultado principal: {poster['title']}")
        col1, col2 = st.columns([1, 1.5])
        with col1:
            st.markdown("<div style='display:flex; justify-content:center; align-items:center; height:100%;'>", unsafe_allow_html=True)
            st.image(img_rgb, caption="Póster analizado", use_container_width=False, width=t_w)
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            st.write(f"**Género predicho:** {df.iloc[0]['genre']} ({df.iloc[0]['probability']:.2f})")
            st.subheader("📋 Distribución completa")
            st.dataframe(df, use_container_width=True)

        st.subheader("📊 Visualización de probabilidades")
        st.altair_chart(bar_chart_percent(df), use_container_width=True)

        st.session_state["history"].append({
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "title": poster["title"],
            "predicted_genre": df.iloc[0]['genre'],
            "probability": float(df.iloc[0]['probability']),
            "distribution": df.reset_index(drop=True),
            "image_rgb": img_rgb,
            "image_w": w
        })

# Historial
if st.session_state["history"]:
    st.subheader("📜 Historial de predicciones")
    for i, entry in enumerate(reversed(st.session_state["history"]), 1):
        hist_df = entry["distribution"].sort_values("probability", ascending=False)
        img_rgb = entry["image_rgb"]
        t_w = target_width_from_shape(entry["image_w"])

        with st.expander(f"Análisis #{i} - {entry['timestamp']} - {entry['title']}"):
            col1, col2 = st.columns([1, 1.5])
            with col1:
                st.markdown("<div style='display:flex; justify-content:center; align-items:center; height:100%;'>", unsafe_allow_html=True)
                st.image(img_rgb, caption="Póster analizado", use_container_width=False, width=t_w)
                st.markdown("</div>", unsafe_allow_html=True)
            with col2:
                st.write(f"**Género predicho:** {entry['predicted_genre']} ({entry['probability']:.2f})")
                st.dataframe(hist_df, use_container_width=True)

            st.altair_chart(bar_chart_percent(hist_df), use_container_width=True)

