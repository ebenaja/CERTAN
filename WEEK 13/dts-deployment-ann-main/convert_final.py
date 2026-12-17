
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, Dropout,
    Flatten, Dense, Activation
)

# Bangun ulang arsitektur model
model = Sequential([
    Input(shape=(256, 256, 3)),
    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Dropout(0.2),
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Dropout(0.2),
    Flatten(),
    Dense(256),
    Activation("relu"),
    Dropout(0.5),
    Dense(1),
    Activation("sigmoid")
])

# Masukkan bobot hasil ekspor
data = np.load("model_weights.npz")
weights = [data[f"arr_{i}"] for i in range(12)]

model.set_weights(weights)

# Simpan model baru
model.save("model_final.keras")

print("Konversi berhasil!")
print("Jumlah parameter:", model.count_params())
print("File: model_final.keras")

