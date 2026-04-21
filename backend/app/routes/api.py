from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from ..services.data import generate_patient_data
from ..services.classifier import classify_patient, load_model

router = APIRouter()


# ── existing endpoint ──────────────────────────────────────────────────────────

class PatientRequest(BaseModel):
    patient_id: int

@router.post("/data")
def data(request: PatientRequest):
    return generate_patient_data(request.patient_id)


# ── new AI classification endpoint ────────────────────────────────────────────

class ClassifyRequest(BaseModel):
    age: int
    heart_rate: int
    systolic: int
    diastolic: int
    temperature: float          # °F (matches model training data)
    oxygen_saturation: int
    respiratory_rate: int

@router.post("/classify")
def classify(request: ClassifyRequest):
    """
    Accepts patient vitals and returns the AI-predicted health state.

    Classes:
        0 → At Rest   (normal activity)
        1 → Running   (elevated but healthy activity)
        2 → At Risk   (mild anomalies)
        3 → Critical  (severe anomalies)
    """
    try:
        result = classify_patient(
            age=request.age,
            heart_rate=request.heart_rate,
            systolic=request.systolic,
            diastolic=request.diastolic,
            temperature=request.temperature,
            oxygen_saturation=request.oxygen_saturation,
            respiratory_rate=request.respiratory_rate,
        )
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification error: {str(e)}")


@router.get("/model/status")
def model_status():
    """Health check — confirms the model files are loaded and ready."""
    try:
        load_model()
        return {"status": "ready", "message": "Model loaded successfully."}
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
