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

Every prediction shows the predicted digit, the model's confidence, the three most likely digits and a probability chart. The sidebar lets you choose between the ANN and the CNN model.

## Files

- `app.py` — Streamlit application and image preprocessing.
- `train_model.py` — trains and saves the neural network (`python train_model.py`) or the CNN (`python train_model.py cnn`).
- `requirements.txt` — Python dependencies.
- `digit_model.keras` — generated ANN model file (created by the training script).
- `digit_model_cnn.keras` — generated CNN model file (optional; created by `python train_model.py cnn`).
- `prediction_log.csv` — created by the app when predictions are made.

## Run locally

Use Python 3.11 for compatibility with TensorFlow 2.18.0. On Streamlit Community Cloud, open the app's Settings / Manage app menu, go to the Python version setting (usually under Advanced settings), select Python 3.11, save, and reboot or redeploy the app. Run all commands in Command Prompt, PowerShell or Terminal (or the terminal of Visual Studio Code) inside the project folder.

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

Install dependencies and train the models:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
python train_model.py cnn
```

The first command downloads MNIST (about 11 MB) and trains for 5 epochs, which takes a few minutes. The CNN is optional but gives a higher accuracy.

Start the app:

```bash
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`, and open it in the browser. Press `Ctrl + C` in the terminal to stop the app.

## GitHub and Streamlit Community Cloud

1. Create a GitHub repository named `handwritten-digit-recognizer`.
2. Add `app.py`, `train_model.py`, `requirements.txt`, `README.md`, and `.gitignore`.
3. Run `python train_model.py` (and optionally `python train_model.py cnn`) locally. This creates the `.keras` model files.
4. Upload the `.keras` model files to the repository too. They are required by the deployed app.
5. Open Streamlit Community Cloud at https://share.streamlit.io/ and sign in with GitHub.
6. Select **Create app**, choose the repository and branch, and set the main file path to `app.py`.
7. In the app's settings, select Python 3.11, save the setting, and deploy.
8. Wait for the build to finish and open the app URL.

Do not upload your virtual environment or private credentials. On Streamlit Community Cloud the prediction log is temporary and is cleared when the app restarts. If deployment fails, inspect the build logs and check that all required files are in the repository root.

## Methodology

1. Load the MNIST training and test sets.
2. Normalize pixel values to the range 0–1.
3. Train a dense neural network (ANN) or a convolutional network (CNN) to classify ten digit classes.
4. Convert a drawing or picture to grayscale, invert it if the background is light so that it matches MNIST's dark background, remove faint noise, crop the ink, resize it to fit 20×20 and center it on a 28×28 image.
5. Ask the trained model for class probabilities and show the highest-probability digit with its confidence.
6. Evaluate the model with accuracy, a confusion matrix, precision, recall and F1 score.

## Limitations

The model can make incorrect predictions. It was trained on MNIST examples and may not handle every writing style, very thick strokes, shadows in photographs, or unusual drawing positions. It reads one digit at a time. Its confidence value is not a guarantee of correctness.

## Responsible use

Use the app for learning and demonstration. Do not treat its output as proof of a person's identity, ability, or academic performance. MNIST was collected from writers in one country, so results may be less accurate for other handwriting styles.


## Deployment troubleshooting

If the build log says `No matching distribution found for tensorflow`, check that the app is configured to use Python 3.11. TensorFlow 2.18.0 does not provide wheels for every newer Python release. After changing the Python version, reboot/redeploy so Community Cloud rebuilds the environment.

The repository must also contain the trained model file `digit_model.keras`. To create it, run `python train_model.py` locally and upload the resulting file to the same repository folder as `app.py`. The CNN model is optional.
