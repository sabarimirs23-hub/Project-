import sys
from pathlib import Path

import tensorflow as tf

# "python train_model.py" trains the ANN; "python train_model.py cnn" trains the CNN.
KIND = "cnn" if len(sys.argv) > 1 and sys.argv[1].lower() == "cnn" else "ann"
MODEL_PATH = Path("digit_model_cnn.keras" if KIND == "cnn" else "digit_model.keras")


def build_model():
    if KIND == "cnn":
        layers = [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
        ]
    else:
        layers = [
            tf.keras.layers.Input(shape=(28, 28)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(64, activation="relu"),
        ]
    model = tf.keras.Sequential(layers + [tf.keras.layers.Dense(10, activation="softmax")])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    print("Loading the MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Scale grayscale pixels from 0-255 to 0-1.
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    if KIND == "cnn":                       # a CNN needs a channel dimension
        x_train = x_train.reshape(-1, 28, 28, 1)
        x_test = x_test.reshape(-1, 28, 28, 1)

    model = build_model()
    print(f"Training the {KIND.upper()}...")
    model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1, verbose=1)

    print("Evaluating on the MNIST test set...")
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {accuracy * 100:.2f}%")

    # Save weights-only or full Keras 3 archive safely
    model.save(str(MODEL_PATH))
    print(f"Saved trained model to: {MODEL_PATH.resolve()}")


if __name__ == "__main__":
    main()
