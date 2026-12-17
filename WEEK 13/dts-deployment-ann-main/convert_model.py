
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, Dropout,
    Flatten, Dense, Activation
)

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

model.load_weights("model_legacy.h5")
model.save("model_final.keras")

print("Model berhasil dikonversi!")
print("Jumlah parameter:", model.count_params())
