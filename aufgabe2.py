import matplotlib.pyplot as plt
import sklearn
from sklearn.cluster import KMeans
from sklearn.datasets import load_sample_image

# Vorbereitung aus Aufgabe 1
bild = load_sample_image("flower.jpg")[::2, ::2]
hoehe, breite, _ = bild.shape
bild_norm = bild / 255.0
pixel = bild_norm.reshape(-1, 3)

# Aufgabe 2: Original und Farbreduktion vergleichen
teamnummer = 8
print("scikit-learn-Version:", sklearn.__version__)

fig, achsen = plt.subplots(1, 4, figsize=(14, 4))
achsen[0].imshow(bild)
achsen[0].set_title("Original")

for i, k in enumerate((2, 8, 32), start=1):
    modell = KMeans(n_clusters=k, random_state=teamnummer, n_init=10)
    labels = modell.fit_predict(pixel)
    centers = modell.cluster_centers_

    # Jeder Pixel bekommt die Farbe seines Clusterzentrums.
    pixel_neu = centers[labels]
    bild_neu = pixel_neu.reshape(hoehe, breite, 3)

    achsen[i].imshow(bild_neu)
    achsen[i].set_title(f"{k} Farben")

for achse in achsen:
    achse.axis("off")

fig.tight_layout()
plt.show()
