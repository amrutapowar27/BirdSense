import gc
import hashlib
import json
from pathlib import Path
import sys

import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from birdsound_inference import BirdSoundInference
MODEL_NAMES = [
    "ResNet-18",
    "ResNet-34",
    "ResNet-34 with Data Augmentation",
    "Fine-Tuned ResNet-34",
    "Fine-Tuned ResNet-34 with Data Augmentation",
    "ImageNet-Pretrained ResNet-34",
    "ImageNet-Pretrained ResNet-34 with SpecAugment",
    "ImageNet-Pretrained ResNet-34 with SpecAugment and Environmental Noise Augmentation",
]

SPECIES = [
    "Asian Brown Flycatcher", "Banded Bay Cuckoo", "Black Bulbul",
    "Black-crested Bulbul", "Common Cuckoo", "Common Nightingale",
    "Common Tailorbird", "Eurasian Collared Dove", "European Robin",
    "Greater Coucal", "Grey-breasted Prinia", "Grey-headed Canary-Flycatcher",
    "Indian Cuckoo", "Large Hawk-Cuckoo", "Laughing Dove", "Plain Prinia",
    "Red-vented Bulbul", "Red-whiskered Bulbul", "Spotted Dove",
    "White-tipped Dove", "Yellow-bellied Prinia", "Zitting Cisticola",
]

@st.cache_resource
def get_engine():
    return BirdSoundInference()


def apply_theme():
    st.markdown("""
    <style>
    .block-container {padding-top: 1.8rem; padding-bottom: 3rem;}
    .main-title {font-size: 40px; font-weight: 800; color: #0e7490;}
    .subtitle {color: #64748b; font-size: 17px;}
    div[data-testid="stMetric"] {background: rgba(14,116,144,.07); padding: 13px; border-radius: 12px;}
    </style>
    """, unsafe_allow_html=True)


def render_sidebar():
    st.sidebar.title("🐦 BirdSense")
    st.sidebar.caption("Bird bioacoustic classification")
    st.sidebar.divider()
    st.sidebar.markdown("**Model architectures**")
    st.sidebar.caption("8 trained model checkpoints")
    st.sidebar.divider()
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    st.sidebar.caption("Processing device")
    st.sidebar.write(device)
    st.sidebar.caption("Audio preprocessing")
    st.sidebar.write("32 kHz · Mono · 5-second segments")


def current_result():
    return st.session_state.get("bird_result")


def current_result_matches():
    result = current_result()
    return result is not None and st.session_state.get("bird_file_hash") is not None


def plot_waveform(waveform, sample_rate):
    waveform = np.asarray(waveform).reshape(-1)
    times = np.arange(len(waveform)) / float(sample_rate)
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(times, waveform, linewidth=0.45)
    ax.set(title="Audio Waveform", xlabel="Time (seconds)", ylabel="Amplitude")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_feature(feature, title):
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(feature, origin="lower", aspect="auto", cmap="magma")
    ax.set(title=title, xlabel="Time Frames", ylabel="Mel Frequency Bins")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def plot_gradcam(heatmap):
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(heatmap, origin="lower", aspect="auto", cmap="jet", vmin=0, vmax=1)
    ax.set(title="Grad-CAM Importance Heatmap", xlabel="Time Frames", ylabel="Mel Frequency Bins")
    fig.colorbar(im, ax=ax, label="Relative importance")
    fig.tight_layout()
    return fig


def segment_dataframe(result):
    return pd.DataFrame([
        {
            "Segment": s["segment"],
            "Start Time (s)": round(float(s["start_sec"]), 2),
            "Duration (s)": round(float(s["valid_duration"]), 2),
            "Predicted Species": s["predicted_species"],
            "Confidence (%)": round(float(s["confidence"]) * 100, 2),
        }
        for s in result["segments"]
    ])


def render_prediction_summary(result):
    st.subheader("Recording-level classification")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted species", result["predicted_species"])
    c2.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
    c3.metric("Model", result["model_name"])
    c4, c5, c6 = st.columns(3)
    c4.metric("Duration", f"{result['duration']:.2f} s")
    c5.metric("Segments", int(result["num_segments"]))
    c6.metric("Checkpoint epoch", result.get("checkpoint_epoch", "N/A"))
    st.caption("Confidence is the model's predicted probability, not a guarantee of correctness.")


def add_history_entry(result, filename, model_name, file_hash):
    history = st.session_state.setdefault("bird_history", [])
    # Avoid adding duplicate history entries when Streamlit reruns the page.
    if history and history[-1].get("file_hash") == file_hash and history[-1].get("model") == model_name:
        return
    history.append({
        "filename": filename,
        "model": model_name,
        "predicted_species": result["predicted_species"],
        "confidence_percent": round(float(result["confidence"]) * 100, 2),
        "duration_seconds": round(float(result["duration"]), 2),
        "segments": int(result["num_segments"]),
        "file_hash": file_hash,
    })


def report_dict(result, filename):
    return {
        "filename": filename,
        "model": result["model_name"],
        "predicted_species": result["predicted_species"],
        "confidence_percent": round(float(result["confidence"]) * 100, 2),
        "duration_seconds": float(result["duration"]),
        "number_of_segments": int(result["num_segments"]),
        "checkpoint_epoch": result.get("checkpoint_epoch"),
        "top5": [
            {"species": x["species"], "probability_percent": round(float(x["probability"]) * 100, 2)}
            for x in result["top5"]
        ],
        "segments": segment_dataframe(result).to_dict(orient="records"),
    }


def run_prediction(audio_bytes, filename, model_name):
    engine = get_engine()
    engine.loaded_models.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    result = engine.predict(audio_bytes, model_name)
    file_hash = hashlib.sha256(audio_bytes).hexdigest()
    st.session_state["bird_result"] = result
    st.session_state["bird_model"] = model_name
    st.session_state["bird_file_hash"] = file_hash
    st.session_state["bird_filename"] = filename
    st.session_state.pop("bird_gradcam", None)
    st.session_state.pop("bird_gradcam_segment", None)
    add_history_entry(result, filename, model_name, file_hash)
    return result


def require_result():
    result = current_result()
    if result is None:
        st.info("No prediction is available yet. Open **Bird Identification** and analyze an audio recording first.")
        st.stop()
    return result
