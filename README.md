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

Every prediction shows the predicted digit, the model's confidence, the three most likely digits and a probability chart. On startup, the app automatically downloads MNIST and trains the ANN in memory without requiring any pre-trained `.keras` files in the repository.

## Files

- `app.py` — Streamlit application, in-memory ANN training, and image preprocessing.
- `train_model.py` — optional standalone script to train and save the ANN (`python train_model.py`) or the CNN (`python train_model.py cnn`).
- `requirements.txt` — pinned Python dependencies compatible with Python 3.11 and TensorFlow 2.18.0.
- `runtime.txt` — pins Python 3.11 for cloud environments.
- `.gitignore` — prevents virtual environments, cache folders, logs, and local model artifacts from cluttering Git.

## Run locally

Use Python 3.11 for compatibility with the pinned TensorFlow version:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## GitHub and Streamlit Community Cloud

1. Push `app.py`, `train_model.py`, `requirements.txt`, `runtime.txt`, `README.md`, and `.gitignore` to your GitHub repository. Do **not** upload any `.keras` files.
2. Open Streamlit Community Cloud at https://share.streamlit.io/ and sign in with GitHub.
3. Click **Create app** (or reboot your existing app), select your repository and branch, and set the main file path to `app.py`.
4. Open **Advanced settings** and ensure **Python version** is set to **3.11**.
5. Click **Deploy**. On first boot, the app downloads MNIST and trains the ANN in memory in ~15–30 seconds, caching it across sessions.
