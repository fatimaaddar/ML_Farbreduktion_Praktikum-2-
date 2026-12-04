# Aufgabe 1.1: Bild laden

from sklearn.datasets import load_sample_image

# Bild laden und verkleinern
bild = load_sample_image("flower.jpg")[::2, ::2]

hoehe, breite, _ = bild.shape

# Bildinformationen ausgeben
print("Bildform:", bild.shape)
print("Kleinster Wert:", bild.min())
print("Groesster Wert:", bild.max())