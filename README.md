# Handwritten Digit Recognizer (Class 12 CBSE AI Project)

A Streamlit web application that recognizes handwritten digits from 0 to 9 using a neural network trained on the MNIST dataset.

**Team:** Shreeman, Sabari V G, Vithun S S, Sarvesh Waran R, Eshwar Yathra S S — Maharishi International Residential School.

## SDG connection

**SDG 4 — Quality Education.** This project shows how AI can read handwritten numbers, which can save time for teachers and support numeracy tools for learners. It is a learning demonstration, not an official assessment system.

## Features

The app has six tabs:

- **Draw** — draw a digit on an on-screen canvas and predict it.
- **Upload** — upload one picture (detailed result) or several pictures (results table).
- **Random test image** — predict a random MNIST test image and see whether the prediction is correct.
- **Evaluation** — accuracy, confusion matrix, and precision / recall / F1 score of every digit on the 10,000 MNIST test images.
- **Prediction log** — the last ten predictions, simple statistics, and a button to clear the log.
- **About** — method, dataset, SDG link, limitations and responsible use.

Every prediction shows the predicted digit, the model's confidence, the three most likely digits and a probability chart. If no `.keras` model files are present in the repository, the app automatically downloads MNIST and trains a starter ANN in memory on startup.

## Files

- `app.py` — Streamlit application, in-memory auto-training fallback, and image preprocessing.
- `train_model.py` — optional standalone script to train and save the ANN (`python train_model.py`) or the CNN (`python train_model.py cnn`).
- `requirements.txt` — pinned Python dependencies compatible with Python 3.11 and TensorFlow 2.18.0.
- `runtime.txt` — pins Python 3.11 for cloud environments.
- `.gitignore` — prevents virtual environments, cache folders, logs, and local model artifacts from cluttering Git.

## Run locally

Use Python 3.11 for compatibility with the pinned TensorFlow version. Run all commands in your terminal inside the project folder.

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**
```bat
.venv\Scripts\activate.bat
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start the app (no manual model training required—it trains automatically in memory if no `.keras` file exists):

```bash
streamlit run app.py
```

*(Optional)* If you want to pre-train and include the CNN or ANN locally:

```bash
python train_model.py
python train_model.py cnn
```

## GitHub and Streamlit Community Cloud

1. Push `app.py`, `train_model.py`, `requirements.txt`, `runtime.txt`, `README.md`, and `.gitignore` to your GitHub repository. You do **not** need to upload any `.keras` files.
2. Open Streamlit Community Cloud at https://share.streamlit.io/ and sign in with GitHub.
3. Click **Create app** (or reboot your existing app), select your repository and branch, and set the main file path to `app.py`.
4. Open **Advanced settings** and ensure **Python version** is set to **3.11**.
5. Click **Deploy**. On first boot, the app downloads MNIST and trains the ANN in memory in ~15–30 seconds, caching it across sessions.

## Methodology

1. Load the MNIST training and test sets.
2. Normalize pixel values to the range 0–1.
3. Train a dense neural network (ANN) in memory (or load a pre-trained ANN/CNN if present) to classify ten digit classes.
4. Convert a drawing or picture to grayscale, invert it if the background is light so that it matches MNIST's dark background, remove faint noise, crop the ink, resize it to fit 20×20 and center it on a 28×28 image.
5. Ask the trained model for class probabilities and show the highest-probability digit with its confidence.
6. Evaluate the model with accuracy, a confusion matrix, precision, recall and F1 score.

## Limitations

The model can make incorrect predictions. It was trained on MNIST examples and may not handle every writing style, very thick strokes, shadows in photographs, or unusual drawing positions. It reads one digit at a time. Its confidence value is not a guarantee of correctness.

## Responsible use

Use the app for learning and demonstration. Do not treat its output as proof of a person's identity, ability, or academic performance.
