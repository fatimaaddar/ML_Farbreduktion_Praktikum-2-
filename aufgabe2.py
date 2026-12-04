import sklearn
from sklearn.datasets import load_sample_image
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Verwendete scikit-learn-Version dokumentieren
print("scikit-learn Version:", sklearn.__version__)

# Teamnummer (1 bis 8, sonst 99)
team_nummer = 8

# --- Vorarbeit (Gerüst & Aufgabe 1) ---
bild = load_sample_image("flower.jpg")[::2, ::2]  # verkleinertes Bild
hoehe, breite, _ = bild.shape

bild_norm = bild / 255.0
pixel = bild_norm.reshape(-1, 3)

# --- Aufgabe 2: Farbreduktion mit K-Means ---
k_werte = [2, 8, 32]
reduzierte_bilder = []

for k in k_werte:
    kmeans = KMeans(n_clusters=k, random_state=team_nummer, n_init=10)
    labels = kmeans.fit_predict(pixel)
    centers = kmeans.cluster_centers_

    pixel_neu = centers[labels]
    bild_neu = pixel_neu.reshape(hoehe, breite, 3)
    reduzierte_bilder.append(bild_neu)

# --- Visualisierung nebeneinander ---
fig, achsen = plt.subplots(1, 4, figsize=(16, 4))

achsen[0].imshow(bild_norm)
achsen[0].set_title("Original")
achsen[0].axis("off")

for idx, (k, img_k) in enumerate(zip(k_werte, reduzierte_bilder), start=1):
    achsen[idx].imshow(img_k)
    achsen[idx].set_title(f"{k} Farben")
    achsen[idx].axis("off")

plt.tight_layout()
plt.show()
