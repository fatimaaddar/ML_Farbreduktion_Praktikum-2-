# Aufgabe 1.3: Pixelmatrix erstellen

from sklearn.datasets import load_sample_image

# Bild laden
bild = load_sample_image("flower.jpg")[::2, ::2]

# Bild normalisieren
bild_norm = bild / 255.0

# Pixelmatrix erstellen
pixel = bild_norm.reshape(-1, 3)

# Form der Pixelmatrix ausgeben
print("Form der Pixelmatrix:", pixel.shape)