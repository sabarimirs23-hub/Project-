import csv
import os
import random
from datetime import datetime

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.set_page_config(
    page_title="Handwritten Digit Recognizer",
    page_icon="✍️",
    layout="centered",
)

MODEL_FILES = {"ANN": "digit_model.keras", "CNN": "digit_model_cnn.keras"}
LOG_FILE = "prediction_log.csv"
IMAGE_TYPES = ["png", "jpg", "jpeg", "bmp"]

st.title("✍️ Handwritten Digit Recognizer")
st.write(
    "Draw a digit, upload pictures of digits, or try a random MNIST test image. "
    "This school project demonstrates supervised machine learning."
)


@st.cache_resource(show_spinner=False)
def load_saved_model(path):
    """Load an existing pre-trained Keras model from disk."""
    return tf.keras.models.load_model(path, compile=False)


@st.cache_resource(show_spinner=False)
def train_default_ann():
    """Download MNIST and train a starter ANN in memory without writing to disk."""
    (x_train, y_train), _ = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        x_train,
        y_train,
        epochs=3,
        batch_size=128,
        validation_split=0.1,
        verbose=0,
    )
    return model


def get_active_model(model_name, models_dict):
    """Return the active Keras model instance from memory or load it safely."""
    if model_name in models_dict and models_dict[model_name] is not None:
        return models_dict[model_name]
    path = MODEL_FILES.get(model_name)
    if path and os.path.isfile(path):
        models_dict[model_name] = load_saved_model(path)
        return models_dict[model_name]
    models_dict["ANN"] = train_default_ann()
    return models_dict["ANN"]


@st.cache_data(show_spinner="Loading the MNIST test images...")
def load_test_data():
    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    return x_test.astype("float32") / 255.0, y_test


def fit_shape(model, images):
    """Reshape images as the model expects: ANN (n,28,28), CNN (n,28,28,1)."""
    try:
        shape = model.input_shape
    except AttributeError:
        shape = model.inputs[0].shape
    return images.reshape((-1,) + tuple(shape[1:]))


def preprocess(image):
    """Convert a picture of one digit to an MNIST-like 1 x 28 x 28 array (None if blank)."""
    pixels = np.asarray(image.convert("L"), dtype="float32")
    if pixels.mean() > 127:                   # dark ink on a light background
        pixels = 255 - pixels                 # MNIST has bright digits on black
    low, high = pixels.min(), pixels.max()
    if high - low < 40:                       # almost one colour: nothing is drawn
        return None
    pixels = (pixels - low) / (high - low) * 255
    pixels[pixels < 80] = 0                   # remove faint shadows and noise
    ys, xs = np.where(pixels > 0)
    if len(ys) == 0 or len(xs) == 0:
        return None
    pixels = pixels[ys.min():ys.max() + 1, xs.min():xs.max() + 1]   # crop to the ink

    # Fit the digit inside a 20x20 box, then center it on a 28x28 MNIST canvas.
    height, width = pixels.shape
    scale = 20.0 / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = Image.fromarray(pixels.astype("uint8")).resize(size, Image.Resampling.LANCZOS)
    digit = Image.new("L", (28, 28), color=0)
    digit.paste(small, ((28 - size[0]) // 2, (28 - size[1]) // 2))
    return (np.asarray(digit, dtype="float32") / 255.0).reshape(1, 28, 28)


def predict(model, array):
    """Return the probabilities of the ten digits for one prepared image."""
    return model.predict(fit_shape(model, array), verbose=0)[0]


def log_prediction(source, digit, confidence):
    """Add one line to the CSV log file (the file is created if needed)."""
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["time", "source", "digit", "confidence"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), source, digit,
                         f"{confidence:.2f}"])


def read_log():
    if not os.path.exists(LOG_FILE):
        return []
    with open(LOG_FILE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def show_result(probabilities, source):
    """Show the prediction, its confidence and the probability of every digit."""
    digit = int(np.argmax(probabilities))
    confidence = float(probabilities[digit]) * 100
    top3 = ",  ".join(f"{int(d)} ({probabilities[d] * 100:.1f}%)"
                      for d in np.argsort(probabilities)[::-1][:3])
    st.success(f"Predicted digit: **{digit}**")
    st.metric("Model confidence", f"{confidence:.1f}%")
    st.write(f"Top 3 digits: {top3}")
    st.caption(
        "Confidence is the model's estimated probability for its top prediction; "
        "it is not a guarantee that the prediction is correct."
    )
    st.bar_chart(
        {"Digit": [str(i) for i in range(10)],
         "Probability (%)": [float(p * 100) for p in probabilities]},
        x="Digit", y="Probability (%)",
    )
    log_prediction(source, digit, confidence)
    return digit


@st.cache_data(show_spinner="Evaluating on the 10,000 test images...")
def evaluate_model(_model, model_key):
    """Return the 10 x 10 confusion matrix (rows = true digit, columns = predicted)."""
    x_test, y_test = load_test_data()
    predicted = np.argmax(_model.predict(fit_shape(_model, x_test), verbose=0), axis=1)
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (y_test, predicted), 1)
    return matrix


# --- Model Initialization & Selection Logic ---
loaded_models = {}
for name, path in MODEL_FILES.items():
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        try:
            loaded_models[name] = load_saved_model(path)
        except Exception as err:
            st.warning(f"Could not load `{path}` ({err}). Ignoring corrupted file.")

if not loaded_models:
    st.info(
        "No pre-trained model file found in the repository. Downloading MNIST and training "
        "a starter ANN in memory automatically (cached for all sessions)."
    )
    with st.spinner("Training the handwritten-digit ANN model..."):
        loaded_models["ANN"] = train_default_ann()

available = list(loaded_models.keys())
choice = st.sidebar.selectbox("Model", available)
model = get_active_model(choice, loaded_models)
st.sidebar.caption("ANN = simple neural network. CNN = convolutional network (usually more accurate).")

# --- Application Tabs ---
tab_draw, tab_upload, tab_random, tab_eval, tab_log, tab_about = st.tabs(
    ["Draw", "Upload", "Random test image", "Evaluation", "Prediction log", "About"]
)

with tab_draw:
    if "canvas_key" not in st.session_state:
        st.session_state.canvas_key = 0
    st.subheader("Draw your digit")
    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 1)",
        stroke_width=16,
        stroke_color="#000000",
        background_color="#FFFFFF",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key=f"digit_canvas_{st.session_state.canvas_key}",
        display_toolbar=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        predict_clicked = st.button("🔍 Predict Digit", type="primary", use_container_width=True)
    with col2:
        clear_clicked = st.button("🧹 Clear Canvas", use_container_width=True)

    if clear_clicked:
        st.session_state.canvas_key += 1
        st.rerun()

    if predict_clicked:
        if canvas_result.image_data is None:
            st.warning("Please draw a digit first.")
        else:
            processed = preprocess(Image.fromarray(canvas_result.image_data.astype("uint8")))
            if processed is None:
                st.warning("The canvas looks blank. Draw a digit and try again.")
            else:
                show_result(predict(model, processed), "drawing pad")

with tab_upload:
    st.subheader("Upload pictures")
    st.write("A dark digit on white paper works best. You can select several pictures at once.")
    files = st.file_uploader(
        "Pictures of single digits",
        type=IMAGE_TYPES,
        accept_multiple_files=True,
    )
    if files:
        if len(files) == 1:
            try:
                array = preprocess(Image.open(files[0]))
            except OSError:
                array = None
            st.image(files[0], width=140)
            if array is None:
                st.warning("The picture is blank or could not be read.")
            else:
                show_result(predict(model, array), files[0].name)
        elif len(files) > 1:
            rows = []
            for f in files:
                try:
                    array = preprocess(Image.open(f))
                except OSError:
                    array = None
                if array is None:
                    rows.append({"File": f.name, "Digit": "-", "Confidence (%)": "unreadable"})
                    continue
                probabilities = predict(model, array)
                digit = int(np.argmax(probabilities))
                confidence = float(probabilities[digit]) * 100
                log_prediction(f.name, digit, confidence)
                rows.append({"File": f.name, "Digit": digit, "Confidence (%)": f"{confidence:.1f}"})
            st.dataframe(rows, hide_index=True)

with tab_random:
    st.subheader("Random MNIST test image")
    if st.button("🎲 Try a random test image"):
        x_test, y_test = load_test_data()
        i = random.randrange(len(x_test))
        st.image(x_test[i], width=140, clamp=True)
        digit = show_result(predict(model, x_test[i].reshape(1, 28, 28)), f"test image {i}")
        true = int(y_test[i])
        if digit == true:
            st.info(f"True digit: {true} — the prediction is CORRECT.")
        else:
            st.error(f"True digit: {true} — the prediction is WRONG.")

with tab_eval:
    st.subheader("Evaluation on the 10,000 MNIST test images")
    if st.button("📊 Evaluate the model"):
        st.session_state.show_eval = True
    if st.session_state.get("show_eval"):
        matrix = evaluate_model(model, choice)
        true_positive = np.diag(matrix).astype(float)
        precision = np.divide(true_positive, matrix.sum(axis=0), out=np.zeros(10), where=matrix.sum(axis=0) > 0)
        recall = np.divide(true_positive, matrix.sum(axis=1), out=np.zeros(10), where=matrix.sum(axis=1) > 0)
        f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(10), where=(precision + recall) > 0)
        st.metric("Test accuracy", f"{true_positive.sum() / matrix.sum() * 100:.2f}%")
        st.write("**Confusion matrix** (rows = true digit, columns = predicted digit)")
        st.dataframe(matrix)
        st.write("**Precision, recall and F1 score of every digit**")
        st.dataframe(
            {
                "Digit": list(range(10)),
                "Precision": np.round(precision, 3),
                "Recall": np.round(recall, 3),
                "F1 score": np.round(f1, 3),
                "Support": matrix.sum(axis=1),
            },
            hide_index=True,
        )

with tab_log:
    st.subheader("Prediction log")
    rows = read_log()
    if not rows:
        st.info("The log is empty. Make a prediction first.")
    else:
        confidences = [float(r["confidence"]) for r in rows]
        st.write(f"Total predictions: **{len(rows)}** | Average confidence: **{sum(confidences) / len(rows):.1f}%**")
        st.dataframe(rows[-10:][::-1], hide_index=True)
        if st.button("Clear the log"):
            os.remove(LOG_FILE)
            st.rerun()

with tab_about:
    st.markdown(
        """
        - **AI method:** supervised learning with a neural network (ANN) and a convolutional network (CNN).
        - **Dataset:** MNIST handwritten digits (0–9), 70,000 images.
        - **SDG link:** SDG 4 — Quality Education, by demonstrating an accessible
          educational application of AI that can read handwritten numbers.
        - **Limitations:** predictions can be wrong, especially for unusual handwriting
          or pictures unlike the MNIST training examples.
        - **Responsible use:** use the app for learning and demonstration. Do not treat its output
          as proof of a person's identity, ability or academic performance.
        """
    )

st.divider()
st.caption(
    "Class 12 CBSE Artificial Intelligence Project • SDG 4: Quality Education • "
    "Team: Shreeman, Sabari V G, Vithun S S, Sarvesh Waran R, Eshwar Yathra S S"
)
