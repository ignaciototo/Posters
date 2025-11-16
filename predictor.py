# predictor.py – usa el modelo ya entrenado (versión mejorada)
# -------------------------------------------------------------
import os
import pandas as pd
import numpy as np
import cv2
from PIL import Image
import joblib
import matplotlib.pyplot as plt


# -------------------------------------------------------
# 🔁 Cargar modelo y clases
# -------------------------------------------------------
MODEL_PATH = "model/poster_genre_model.pkl"
CLASSES_PATH = "model/poster_genre_classes.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ No se encontró el modelo entrenado. Ejecutá primero el entrenamiento.")

model = joblib.load(MODEL_PATH)
classes = joblib.load(CLASSES_PATH)

print("✅ Modelo cargado correctamente.")


# -------------------------------------------------------
# 🧠 Funciones auxiliares
# -------------------------------------------------------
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


def load_image(path):
    img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]  # RGB → BGR
    h, w = img.shape[:2]
    scale = 300 / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img


# -------------------------------------------------------
# 📊 Formato limpio para devolver al front-end
# -------------------------------------------------------
def make_prediction_dict(classes, probs):
    idx = np.argsort(probs)[::-1]

    sorted_classes = classes[idx]
    sorted_probs = probs[idx]

    return {
        "top_class": sorted_classes[0],
        "top_probability": float(sorted_probs[0]),
        "full_distribution": [
            {"genre": str(c), "probability": float(p)}
            for c, p in zip(sorted_classes, sorted_probs)
        ]
    }


# -------------------------------------------------------
# 🎯 Predicción con distribución completa
# -------------------------------------------------------
def predict_image(path, show_plot=True):
    if not os.path.exists(path):
        print("❌ Archivo no encontrado.")
        return None

    img = load_image(path)
    feats = pd.DataFrame([img_to_features(img)])

    # Obtener probabilidades
    probs = model.predict_proba(feats)[0]

    # Generar diccionario ordenado
    result = make_prediction_dict(classes, probs)

    # Mostrar imagen
    if show_plot:
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.title(f"Predicción top: {result['top_class']} ({result['top_probability']:.2f})")
        plt.show()

        # Gráfico de barras
        labels = [x["genre"] for x in result["full_distribution"]]
        values = [x["probability"] for x in result["full_distribution"]]

        plt.figure(figsize=(8, 4))
        plt.bar(labels, values)
        plt.xticks(rotation=45)
        plt.ylabel("Probabilidad")
        plt.title("Distribución completa de géneros")
        plt.tight_layout()
        plt.show()

    # Imprimir en consola
    print("\n🎬 Resultados completos:")
    for entry in result["full_distribution"]:
        print(f"{entry['genre']:12s} → {entry['probability']:.3f}")

    return result


# -------------------------------------------------------
# ▶ Ejecutar – pedir archivo al usuario
# -------------------------------------------------------
if __name__ == "__main__":
    path = input("📂 Ingresá la ruta de la imagen a clasificar:\n> ")
    result = predict_image(path, show_plot=True)

    print("\n📦 Resultado final en JSON-like:")
    print(result)
