# -*- coding: utf-8 -*-
"""
TP_bis_local.py – versión mejorada
✔ Balanceo automático
✔ Gradient Boosting
✔ Guardado del modelo
✔ Pide imagen al final
"""

import os
import pandas as pd
import numpy as np
import requests, io, cv2
from PIL import Image
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import joblib

# --------------------------------------------------------------------
# 🔧 CONFIGURACIÓN KAGGLE LOCAL
# --------------------------------------------------------------------
KAGGLE_DIR = os.path.expanduser("~/.kaggle")
os.makedirs(KAGGLE_DIR, exist_ok=True)
kaggle_json = os.path.join(KAGGLE_DIR, "kaggle.json")

if not os.path.exists(kaggle_json):
    raise FileNotFoundError(
        f"No se encontró {kaggle_json}. Descargá tu kaggle.json y ponelo allí."
    )

os.chmod(kaggle_json, 0o600)

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
except ImportError:
    os.system("pip install kaggle opencv-python tqdm scikit-learn matplotlib pillow joblib")

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
print("✅ Kaggle API autenticada correctamente.")

# --------------------------------------------------------------------
# 📦 DESCARGA Y LECTURA DEL DATASET
# --------------------------------------------------------------------
print("Descargando dataset de Kaggle...")
api.dataset_download_files("neha1703/movie-genre-from-its-poster", path=".", unzip=True)

df = pd.read_csv("MovieGenre.csv", encoding="latin1", on_bad_lines="skip")
print("Tamaño original del dataset:", df.shape)

# --------------------------------------------------------------------
# 🧹 LIMPIEZA Y BALANCEO DE CLASES
# --------------------------------------------------------------------
poster_col = "Poster"

df = df.dropna(subset=[poster_col, "Genre"])
df["main_genre"] = df["Genre"].str.split("|").str[0].str.strip()

top_genres = df["main_genre"].value_counts().nlargest(8).index
df = df[df["main_genre"].isin(top_genres)]

# BALANCEO: mismo número por cada género
min_count = df["main_genre"].value_counts().min()
df_balanced = df.groupby("main_genre").sample(n=min_count, random_state=42)

print("🟦 Dataset balanceado:")
print(df_balanced["main_genre"].value_counts())

# --------------------------------------------------------------------
# 🧠 FUNCIONES AUXILIARES
# --------------------------------------------------------------------
def img_to_features(img_bgr, k=3):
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


def url_to_bgr(url, max_px=300):
    try:
        r = requests.get(url, timeout=10)
        img = np.array(Image.open(io.BytesIO(r.content)).convert("RGB"))[:, :, ::-1]
        h, w = img.shape[:2]
        scale = max_px / max(h, w)
        if scale < 1:
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
        return img
    except:
        return None

# --------------------------------------------------------------------
# 🧩 CREACIÓN DEL DATASET DE FEATURES
# --------------------------------------------------------------------
print("Extrayendo features (paciencia, puede tardar)...")

rows = []
for _, row in tqdm(df_balanced.sample(5000, replace=True, random_state=42).iterrows(), total=5000):
    img = url_to_bgr(row[poster_col])
    if img is not None:
        feats = img_to_features(img)
        feats["main_genre"] = row["main_genre"]
        rows.append(feats)

Xy = pd.DataFrame(rows)
print("Tamaño final del dataset:", Xy.shape)

# --------------------------------------------------------------------
# 🌳 ENTRENAMIENTO CON GRADIENT BOOSTING
# --------------------------------------------------------------------
X = Xy.drop(columns=["main_genre"])
y = Xy["main_genre"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

model = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

print("\n🧠 Entrenando modelo Gradient Boosting...")
model.fit(X_train, y_train)

print("\n== INFORME DE CLASIFICACIÓN ==")
print(classification_report(y_test, model.predict(X_test)))

# --------------------------------------------------------------------
# 💾 GUARDAR MODELO
# --------------------------------------------------------------------
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/poster_genre_model.pkl")
joblib.dump(model.classes_, "model/poster_genre_classes.pkl")

print("\n💾 Modelo guardado en carpeta 'model/'")

# --------------------------------------------------------------------
# 🎯 PEDIR IMAGEN LOCAL DESPUÉS DEL ENTRENAMIENTO
# --------------------------------------------------------------------
def predict_from_local_file(path):
    img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]
    h, w = img.shape[:2]
    scale = 300 / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    feats = pd.DataFrame([img_to_features(img)])
    pred = model.predict(feats)[0]

    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title(f"Predicción: {pred}")
    plt.show()

    return pred

print("\n🎬 Entrenamiento finalizado.")
ruta = input("📂 Ingresá ruta de una imagen local para evaluar:\n> ")

if os.path.exists(ruta):
    print(f"\n🔍 Analizando: {ruta}")
    predict_from_local_file(ruta)
else:
    print("❌ No se encontró el archivo.")
