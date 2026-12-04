import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import load_sample_image

# Getestet mit scikit-learn 1.8.0.
# Für die Abgabe hier eure tatsächlich verwendete Version angeben.

# Vorbereitung aus Aufgabe 1
bild = load_sample_image("flower.jpg")[::2, ::2]
hoehe, breite, _ = bild.shape
bild_norm = bild / 255.0
pixel = bild_norm.reshape(-1, 3)

# Aufgabe 2
teamnummer = 99
k_werte = (2, 8, 32)

fig, achsen = plt.subplots(1, 4, figsize=(14, 4))

achsen[0].imshow(bild)
achsen[0].set_title("Original")

for ax, k in zip(achsen[1:], k_werte):
    kmeans = KMeans(
        n_clusters=k,
        random_state=teamnummer,
        n_init=10,
    )

    labels = kmeans.fit_predict(pixel)
    centers = kmeans.cluster_centers_

    pixel_neu = centers[labels]
    bild_neu = pixel_neu.reshape(hoehe, breite, 3)

    ax.imshow(bild_neu)
    ax.set_title(f"{k} Farben")

for ax in achsen:
    ax.axis("off")

fig.tight_layout()
plt.show()
