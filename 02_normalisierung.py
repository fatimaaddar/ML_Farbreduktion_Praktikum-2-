# Aufgabe 1.2: Normalisierung

from sklearn.datasets import load_sample_image

# Bild laden
bild = load_sample_image("flower.jpg")[::2, ::2]

# RGB-Werte normalisieren
bild_norm = bild / 255.0

# Normalisierte Werte ausgeben
print("Kleinster Wert:", bild_norm.min())
print("Groesster Wert:", bild_norm.max())