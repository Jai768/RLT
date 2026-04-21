import os
import torch
import torch.nn as nn
import numpy as np
import joblib

# ==========================================
# Model Definition (must match training code)
# ==========================================
class HealthStatusClassifier(nn.Module):
    def __init__(self, input_features=7, num_classes=4):
        super(HealthStatusClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# ==========================================
# Class labels and metadata
# ==========================================
CLASS_LABELS = {
    0: "At Rest",
    1: "Running",
    2: "At Risk",
    3: "Critical",
}

CLASS_COLORS = {
    0: "normal",    # green
    1: "active",    # blue
    2: "warning",   # orange
    3: "critical",  # red
}

CLASS_ICONS = {
    0: "😴",
    1: "🏃",
    2: "⚠️",
    3: "🚨",
}

# ==========================================
# Singleton model loader
# ==========================================
_model = None
_scaler = None

def _get_model_dir() -> str:
    """
    Resolves the directory where the .pth and .pkl files are stored.
    It looks first in the backend root directory (next to the 'app' package),
    then falls back to the current working directory.
    """
    # backend/app/services/classifier.py  →  go up 3 levels to backend/
    backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return backend_dir


def load_model():
    """Load model weights and scaler from disk (once, then cached)."""
    global _model, _scaler

    if _model is not None and _scaler is not None:
        return _model, _scaler

    model_dir = _get_model_dir()
    weights_path = os.path.join(model_dir, "health_classifier_weights.pth")
    scaler_path  = os.path.join(model_dir, "data_scaler.pkl")

    # Fallback: check CWD
    if not os.path.exists(weights_path):
        weights_path = "health_classifier_weights.pth"
    if not os.path.exists(scaler_path):
        scaler_path = "data_scaler.pkl"

    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Model weights not found. Expected at: {weights_path}\n"
            "Please place 'health_classifier_weights.pth' in the backend directory."
        )
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"Scaler not found. Expected at: {scaler_path}\n"
            "Please place 'data_scaler.pkl' in the backend directory."
        )

    model = HealthStatusClassifier(input_features=7, num_classes=4)
    model.load_state_dict(torch.load(weights_path, map_location=torch.device("cpu")))
    model.eval()

    scaler = joblib.load(scaler_path)

    _model = model
    _scaler = scaler
    return _model, _scaler


def classify_patient(age: int, heart_rate: int, systolic: int, diastolic: int,
                     temperature: float, oxygen_saturation: int, respiratory_rate: int) -> dict:
    """
    Runs inference on a single patient's vitals.

    Parameters match the model's feature order:
        [Age, HR, Sys_BP, Dia_BP, Temp(°F), SpO2, RR]

    Returns a dict with:
        - class_id      (int 0-3)
        - label         (str e.g. "At Risk")
        - status        (str CSS class: normal | active | warning | critical)
        - icon          (str emoji)
        - confidence    (float 0-1)
        - probabilities (dict label -> probability)
    """
    model, scaler = load_model()

    features = np.array([[age, heart_rate, systolic, diastolic,
                          temperature, oxygen_saturation, respiratory_rate]], dtype=np.float32)

    features_scaled = scaler.transform(features)
    tensor = torch.tensor(features_scaled, dtype=torch.float32)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().numpy()

    class_id   = int(np.argmax(probs))
    confidence = float(probs[class_id])

    return {
        "class_id":      class_id,
        "label":         CLASS_LABELS[class_id],
        "status":        CLASS_COLORS[class_id],
        "icon":          CLASS_ICONS[class_id],
        "confidence":    round(confidence * 100, 1),
        "probabilities": {CLASS_LABELS[i]: round(float(probs[i]) * 100, 1) for i in range(4)},
    }
