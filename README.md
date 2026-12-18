# BirdSense

### Robust and Explainable Deep Learning for Bird Species Classification

BirdSense is an AI-powered application that identifies bird species from audio recordings using deep learning.

## Features
- Bird identification from audio.
- Eight trained deep learning models.
- ResNet-18 and ResNet-34 architectures.
- Transfer learning.
- Data augmentation and noise robustness.
- Explainable AI using Grad-CAM.
- Prediction history and performance comparison.
- Bird species explorer.

## Technologies
Python, Streamlit, PyTorch, TorchAudio, TorchVision, Librosa, NumPy, Pandas, Matplotlib and Hugging Face Hub.

## Dataset
A curated dataset containing 3,300 audio recordings across 22 bird species.

## Model Hosting
Trained model checkpoints are hosted separately on Hugging Face.

The application uses the HF_MODEL_REPO environment variable to locate the model repository.

## Run Locally
Install dependencies:

    pip install -r requirements.txt

Configure HF_MODEL_REPO with your Hugging Face model repository ID.

Start the application:

    streamlit run app.py

## Deployment
Designed for deployment using Streamlit Community Cloud.

## Project
BirdSense — Robust and Explainable Deep Learning for Bird Species Classification.
