
import io
import json
import os
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from huggingface_hub import hf_hub_download

from resnet18_model import create_resnet18
from resnet34_model import create_resnet34
from resnet34_transfer_model import create_transfer_resnet34


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

CONFIG_FILE = ROOT / "metadata_new" / "preprocessing_config.json"

# Hugging Face model repository.
HF_MODEL_REPO = os.environ.get(
    "HF_MODEL_REPO",
    "amrutapowar27/BirdSense-Models"
).strip()


# ============================================================
# MODEL CONFIGURATIONS
# ============================================================

# All eight checkpoint files are stored directly in the
# root of the Hugging Face repository.

MODEL_CONFIGS = {

    "ResNet-18": {
        "folder": "models_resnet18",
        "checkpoint": "best_resnet18.pth",
        "architecture": "resnet18",
        "hf_filename": "best_resnet18.pth",
    },

    "ResNet-34": {
        "folder": "models_resnet34",
        "checkpoint": "best_resnet34.pth",
        "architecture": "resnet34",
        "hf_filename": "best_resnet34.pth",
    },

    "ResNet-34 with Data Augmentation": {
        "folder": "models_resnet34_aug",
        "checkpoint": "best_resnet34.pth",
        "architecture": "resnet34",
        "hf_filename": "best_resnet34_aug.pth",
    },

    "Fine-Tuned ResNet-34": {
        "folder": "models_resnet34_finetune",
        "checkpoint": "best_resnet34.pth",
        "architecture": "resnet34",
        "hf_filename": "best_resnet34_finetune.pth",
    },

    "Fine-Tuned ResNet-34 with Data Augmentation": {
        "folder": "models_resnet34_finetune_aug",
        "checkpoint": "best_resnet34.pth",
        "architecture": "resnet34",
        "hf_filename": "best_resnet34_finetune_aug.pth",
    },

    "ImageNet-Pretrained ResNet-34": {
        "folder": "models_resnet34_transfer",
        "checkpoint": "best_resnet34_transfer.pth",
        "architecture": "transfer",
        "hf_filename": "best_resnet34_transfer.pth",
    },

    "ImageNet-Pretrained ResNet-34 with SpecAugment": {
        "folder": "models_resnet34_transfer_finetune",
        "checkpoint": "best_resnet34_transfer_finetune.pth",
        "architecture": "transfer",
        "hf_filename": "best_resnet34_transfer_finetune.pth",
    },

    "ImageNet-Pretrained ResNet-34 with SpecAugment and Environmental Noise Augmentation": {
        "folder": "models_resnet34_transfer_finetune_noise",
        "checkpoint": "best_resnet34_transfer_finetune_noise.pth",
        "architecture": "transfer",
        "hf_filename": "best_resnet34_transfer_finetune_noise.pth",
    },
}


# ============================================================
# INFERENCE ENGINE
# ============================================================

class BirdSoundInference:

    def __init__(self):

        if not CONFIG_FILE.exists():
            raise FileNotFoundError(
                f"Preprocessing configuration not found: {CONFIG_FILE}"
            )

        with open(CONFIG_FILE, "r", encoding="utf-8-sig") as file:
            self.config = json.load(file)

        self.sample_rate = self.config["sample_rate"]
        self.segment_samples = self.config["segment_samples"]
        self.segment_duration = self.config["segment_duration_sec"]

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.loaded_models = {}

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.config["n_fft"],
            win_length=self.config["win_length"],
            hop_length=self.config["hop_length"],
            f_min=self.config["f_min"],
            f_max=self.config["f_max"],
            n_mels=self.config["n_mels"],
            power=self.config["mel_power"],
            center=self.config["center"],
        )

        print("Inference engine initialized:", self.device)

    # --------------------------------------------------------
    # MODEL LOADING
    # --------------------------------------------------------

    def load_model(self, model_name):

        if model_name not in MODEL_CONFIGS:
            raise ValueError(f"Unknown model: {model_name}")

        if model_name in self.loaded_models:
            return self.loaded_models[model_name]

        settings = MODEL_CONFIGS[model_name]

        # ----------------------------------------------------
        # CHECKPOINT LOADING
        # ----------------------------------------------------

        local_checkpoint = (
            ROOT / settings["folder"] / settings["checkpoint"]
        )

        # First: use the local checkpoint if available.
        if local_checkpoint.exists():

            checkpoint_path = local_checkpoint

            print(
                f"Loading local checkpoint: {checkpoint_path}"
            )

        # Otherwise: download the checkpoint from Hugging Face.
        else:

            if not HF_MODEL_REPO:
                raise RuntimeError(
                    "Hugging Face model repository is not configured."
                )

            checkpoint_filename = settings["hf_filename"]

            print(
                "Downloading checkpoint from Hugging Face: "
                f"{HF_MODEL_REPO}/{checkpoint_filename}"
            )

            checkpoint_path = hf_hub_download(
                repo_id=HF_MODEL_REPO,
                filename=checkpoint_filename,
                repo_type="model",
            )

        # ----------------------------------------------------
        # LOAD CHECKPOINT
        # ----------------------------------------------------

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        # ----------------------------------------------------
        # MODEL ARCHITECTURE
        # ----------------------------------------------------

        if settings["architecture"] == "resnet18":

            model = create_resnet18(
                num_classes=22,
                dropout=0.3,
            )

        elif settings["architecture"] == "resnet34":

            model = create_resnet34(
                num_classes=22,
                dropout=0.3,
            )

        else:

            model = create_transfer_resnet34(
                num_classes=22,
                dropout=0.3,
                freeze_backbone=False,
            )

        # Load trained weights.
        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        model = model.to(self.device)
        model.eval()

        # ----------------------------------------------------
        # CLASS MAPPING
        # ----------------------------------------------------

        class_mapping = checkpoint["class_mapping"]

        if isinstance(class_mapping, dict):

            class_names = [
                name
                for name, index in sorted(
                    class_mapping.items(),
                    key=lambda item: int(item[1]),
                )
            ]

        else:

            class_names = list(class_mapping)

        if len(class_names) != 22:
            raise ValueError(
                "Checkpoint must contain exactly 22 classes."
            )

        # ----------------------------------------------------
        # NORMALIZATION STATISTICS
        # ----------------------------------------------------

        stats = checkpoint["normalization_stats"]["channels"]

        mean = np.array(
            [
                stats["log_mel"]["mean"],
                stats["pcen"]["mean"],
            ],
            dtype=np.float32,
        )

        std = np.array(
            [
                stats["log_mel"]["std"],
                stats["pcen"]["std"],
            ],
            dtype=np.float32,
        )

        if np.any(std <= 0):
            raise ValueError(
                "Invalid checkpoint normalization statistics."
            )

        # ----------------------------------------------------
        # STORE LOADED MODEL
        # ----------------------------------------------------

        model_data = {
            "model": model,
            "class_names": class_names,
            "mean": mean,
            "std": std,
            "checkpoint_epoch": checkpoint["epoch"],
            "validation_macro_f1": checkpoint.get(
                "validation_recording_macro_f1"
            ),
            "architecture": settings["architecture"],
            "checkpoint_path": str(checkpoint_path),
        }

        self.loaded_models[model_name] = model_data

        print(f"Model loaded successfully: {model_name}")

        return model_data

    # --------------------------------------------------------
    # AUDIO LOADING
    # --------------------------------------------------------

    def load_audio(self, audio_source):

        if isinstance(audio_source, bytes):
            audio_source = io.BytesIO(audio_source)

        if hasattr(audio_source, "seek"):
            audio_source.seek(0)

        try:

            audio, original_rate = sf.read(
                audio_source,
                dtype="float32",
                always_2d=True,
            )

        except Exception:

            if hasattr(audio_source, "seek"):
                audio_source.seek(0)

            audio, original_rate = librosa.load(
                audio_source,
                sr=None,
                mono=False,
            )

            if audio.ndim == 1:
                audio = audio[:, None]

            else:
                audio = audio.T

        if audio.size == 0:
            raise ValueError(
                "The uploaded audio file is empty."
            )

        audio = np.asarray(audio, dtype=np.float32)

        if not np.isfinite(audio).all():
            raise ValueError(
                "Audio contains invalid numerical values."
            )

        # Convert to mono.
        waveform = audio.mean(axis=1)

        waveform = torch.from_numpy(
            waveform
        ).unsqueeze(0)

        # Resample to project sample rate.
        if original_rate != self.sample_rate:

            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=original_rate,
                new_freq=self.sample_rate,
            )

        return waveform.squeeze(0).numpy()

    # --------------------------------------------------------
    # FEATURE EXTRACTION
    # --------------------------------------------------------

    def extract_features(self, segment):

        waveform = torch.from_numpy(
            np.asarray(segment, dtype=np.float32)
        ).unsqueeze(0)

        mel = self.mel_transform(waveform)

        log_mel = torch.log(
            mel.clamp_min(
                self.config["log_mel"]["epsilon"]
            )
        ).squeeze(0).numpy()

        pcen_config = self.config["pcen"].copy()

        pcen = librosa.pcen(
            mel.squeeze(0).numpy(),
            sr=self.sample_rate,
            hop_length=self.config["hop_length"],
            **pcen_config,
        )

        features = np.stack(
            [log_mel, pcen],
            axis=0,
        ).astype(np.float32)

        if features.shape != tuple(
            self.config["feature_shape"]
        ):

            raise ValueError(
                f"Unexpected feature shape: {features.shape}"
            )

        if not np.isfinite(features).all():
            raise ValueError(
                "Extracted features contain invalid values."
            )

        return features

    # --------------------------------------------------------
    # RECORDING SEGMENTATION
    # --------------------------------------------------------

    def process_audio(self, audio_source):

        waveform = self.load_audio(audio_source)

        original_duration = (
            len(waveform) / self.sample_rate
        )

        if len(waveform) == 0:
            raise ValueError(
                "No audio samples found."
            )

        segments = []

        for start in range(
            0,
            len(waveform),
            self.segment_samples,
        ):

            segment = waveform[
                start:start + self.segment_samples
            ]

            if len(segment) < self.segment_samples:

                segment = np.pad(
                    segment,
                    (
                        0,
                        self.segment_samples - len(segment),
                    ),
                    mode="constant",
                )

            features = self.extract_features(segment)

            segments.append({
                "features": features,
                "start_sec": start / self.sample_rate,
                "valid_duration": min(
                    self.segment_duration,
                    max(
                        0,
                        original_duration -
                        start / self.sample_rate,
                    ),
                ),
            })

        return waveform, segments

    # --------------------------------------------------------
    # NORMALIZATION
    # --------------------------------------------------------

    def normalize_features(self, features, model_data):

        mean = model_data["mean"][:, None, None]
        std = model_data["std"][:, None, None]

        normalized = (
            features - mean
        ) / std

        return torch.from_numpy(
            normalized.astype(np.float32)
        )

    # --------------------------------------------------------
    # RECORDING-LEVEL PREDICTION
    # --------------------------------------------------------

    def predict(self, audio_source, model_name):

        model_data = self.load_model(model_name)

        model = model_data["model"]

        waveform, segments = self.process_audio(
            audio_source
        )

        model_inputs = []

        for segment in segments:

            x = self.normalize_features(
                segment["features"],
                model_data,
            )

            model_inputs.append(x)

        batch = torch.stack(
            model_inputs
        ).to(self.device)

        with torch.inference_mode():

            if self.device.type == "cuda":

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):

                    logits = model(batch)

            else:

                logits = model(batch)

            segment_probabilities = torch.softmax(
                logits.float(),
                dim=1,
            ).cpu().numpy()

        probabilities = segment_probabilities

        # Average segment probabilities to obtain
        # recording-level probabilities.
        recording_probabilities = probabilities.mean(
            axis=0
        )

        predicted_index = int(
            np.argmax(recording_probabilities)
        )

        class_names = model_data["class_names"]

        top_indices = np.argsort(
            recording_probabilities
        )[::-1][:5]

        top5 = [
            {
                "species": class_names[int(index)],
                "probability": float(
                    recording_probabilities[index]
                ),
            }
            for index in top_indices
        ]

        # ----------------------------------------------------
        # SEGMENT-LEVEL RESULTS
        # ----------------------------------------------------

        segment_results = []

        for index, probability in enumerate(probabilities):

            predicted_class = int(
                np.argmax(probability)
            )

            segment_results.append({

                "segment": index + 1,

                "start_sec": float(
                    segments[index]["start_sec"]
                ),

                "valid_duration": float(
                    segments[index]["valid_duration"]
                ),

                "predicted_species": class_names[
                    predicted_class
                ],

                "confidence": float(
                    probability[predicted_class]
                ),

                "probabilities": probability.tolist(),
            })

        return {

            "model_name": model_name,

            "predicted_species": class_names[
                predicted_index
            ],

            "confidence": float(
                recording_probabilities[predicted_index]
            ),

            "top5": top5,

            "recording_probabilities": (
                recording_probabilities.tolist()
            ),

            "segments": segment_results,

            "segment_probabilities": probabilities,

            "features": [
                segment["features"]
                for segment in segments
            ],

            "waveform": waveform,

            "sample_rate": self.sample_rate,

            "duration": (
                len(waveform) / self.sample_rate
            ),

            "num_segments": len(segments),

            "checkpoint_epoch": (
                model_data["checkpoint_epoch"]
            ),
        }

    # --------------------------------------------------------
    # GRAD-CAM
    # --------------------------------------------------------

    def generate_gradcam(
        self,
        features,
        model_name,
        target_class=None,
    ):

        model_data = self.load_model(model_name)

        model = model_data["model"]

        target_layer = model.layer4[-1].conv2

        x = self.normalize_features(
            features,
            model_data,
        ).unsqueeze(0).to(self.device)

        activation = {}

        def forward_hook(module, inputs, output):
            activation["features"] = output

        handle = target_layer.register_forward_hook(
            forward_hook
        )

        model.eval()

        try:

            with torch.enable_grad():

                logits = model(x)

                if target_class is None:

                    target_class = int(
                        logits.argmax(dim=1).item()
                    )

                score = logits[0, target_class]

                gradients = torch.autograd.grad(
                    score,
                    activation["features"],
                    retain_graph=False,
                    create_graph=False,
                )[0]

                feature_maps = activation["features"]

                weights = gradients.mean(
                    dim=(2, 3),
                    keepdim=True,
                )

                cam = torch.sum(
                    weights * feature_maps,
                    dim=1,
                )

                cam = F.relu(cam)

                cam = F.interpolate(
                    cam.unsqueeze(1),
                    size=features.shape[1:],
                    mode="bilinear",
                    align_corners=False,
                )

                cam = cam.squeeze().detach().cpu().numpy()

        finally:

            handle.remove()

        cam -= cam.min()

        if cam.max() > 0:
            cam /= cam.max()

        return cam
