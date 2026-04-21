from fastapi import APIRouter
from pydantic import BaseModel
from ..services.data import generate_patient_data

router = APIRouter()

class PatientRequest(BaseModel):
    patient_id: int

@router.post("/data")
def data(request: PatientRequest):
    return generate_patient_data(request.patient_id)
