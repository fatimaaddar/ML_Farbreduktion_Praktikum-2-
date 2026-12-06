import matplotlib.pyplot as plt
import sklearn
from sklearn.cluster import KMeans
from sklearn.datasets import load_sample_image
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("scikit-learn:", sklearn.__version__)

bild = load_sample_image("flower.jpg")[::2, ::2]
bild_norm = bild / 255.0
pixel = bild_norm.reshape(-1, 3)

k_werte = [2, 4, 8, 16, 32]
mae_liste = []
mse_liste = []

for k in k_werte:
    modell = KMeans(n_clusters=k, random_state=8, n_init=10)
    labels = modell.fit_predict(pixel)
    farben = modell.cluster_centers_
    pixel_neu = farben[labels]

    mae = mean_absolute_error(pixel, pixel_neu)
    mse = mean_squared_error(pixel, pixel_neu)

    mae_liste.append(mae)
    mse_liste.append(mse)
    print("k =", k, "MAE =", round(mae, 5), "MSE =", round(mse, 5))

plt.plot(k_werte, mae_liste, "o-", label="MAE")
plt.plot(k_werte, mse_liste, "o-", label="MSE")
plt.xscale("log", base=2)
plt.xticks(k_werte, k_werte)
plt.xlabel("Anzahl der Farben")
plt.ylabel("Fehler")
plt.legend()
plt.show()
