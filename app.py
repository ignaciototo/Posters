import streamlit as st
import os
import cv2
from PIL import Image
import numpy as np
import requests
import io
import joblib
import pandas as pd

# Cargar modelo
MODEL_PATH = "model/poster_genre_model.pkl"
CLASSES_PATH = "model/poster_genre_classes.pkl"

model = joblib.load(MODEL_PATH)
classes = joblib.load(CLASSES_PATH)


# ---------------------------
# Funciones auxiliares
# ---------------------------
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


def load_image_from_path(path):
    img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]
    h, w = img.shape[:2]
    scale = 300 / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img


def load_image_from_url(url):
    try:
        r = requests.get(url, timeout=10)
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        img = np.array(img)[:, :, ::-1]
        h, w = img.shape[:2]
        scale = 300 / max(h, w)
        if scale < 1:
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
        return img
    except:
        return None


def predict(img_bgr):
    feats = pd.DataFrame([img_to_features(img_bgr)])
    probs = model.predict_proba(feats)[0]
    idx = np.argsort(probs)[::-1]

    result = [
        {"genre": classes[i], "probability": float(probs[i])}
        for i in idx
    ]
    return result


# ---------------------------
# INTERFAZ STREAMLIT
# ---------------------------
st.title("🎬 Clasificador de Géneros de Películas (por color del póster)")

option = st.radio(
    "Elegí cómo cargar la imagen:",
    ["📂 Subir archivo", "🌐 URL de la imagen"]
)

img_bgr = None

if option == "📂 Subir archivo":
    file = st.file_uploader("Elegí un archivo de imagen", type=["png", "jpg", "jpeg"])
    if file:
        image = Image.open(file)
        st.image(image, caption="Imagen cargada", use_container_width=True)
        img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

elif option == "🌐 URL de la imagen":
    url = st.text_input("Pegá la URL de la imagen")
    if url:
        img_bgr = load_image_from_url(url)
        if img_bgr is None:
            st.error("No se pudo descargar la imagen.")
        else:
            st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                     caption="Imagen cargada",
                     use_container_width=True)

# ---- BOTÓN DE PREDICCIÓN ----
if img_bgr is not None:
    if st.button("🔮 Predecir género"):
        result = predict(img_bgr)

        st.subheader("Resultados")
        st.write(f"**Género predicho:** {result[0]['genre']} ({result[0]['probability']:.2f})")

        st.subheader("Distribución completa")
        df = pd.DataFrame(result)
        st.dataframe(df)

        st.bar_chart(df.set_index("genre"))
