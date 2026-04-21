import random
from fastapi import HTTPException

patients = {
    1: {
        "name": "Bharath",
        "age": 42,
        "heart_rate": [95],
        "blood_pressure": [[120, 80]],
        "temperature": [98.6],
        "oxygen_saturation": [98],
        "respiratory_rate": [16],
    },
    2: {
        "name": "Sarah Johnson",
        "age": 35,
        "heart_rate": [88],
        "blood_pressure": [[110, 70]],
        "temperature": [99.1],
        "oxygen_saturation": [97],
        "respiratory_rate": [14],
    },
    3: {
        "name": "Michael Chen",
        "age": 58,
        "heart_rate": [102],
        "blood_pressure": [[130, 85]],
        "temperature": [100.4],
        "oxygen_saturation": [95],
        "respiratory_rate": [18],
    },
}

def generate_patient_data(patient_id: int):
    if patient_id not in patients:
        raise HTTPException(status_code=404, detail="Patient not found")

    patient = patients[patient_id]

    prev_hr = patient["heart_rate"][-1]
    prev_bp = patient["blood_pressure"][-1]
    prev_temp = patient["temperature"][-1]
    prev_o2 = patient["oxygen_saturation"][-1]
    prev_rr = patient["respiratory_rate"][-1]

    heart = max(60,int(prev_hr + random.randint(-5, 5)))
    bp = [int(prev_bp[0] + random.randint(-10, 10)), int(prev_bp[1] + random.randint(-5, 5))]
    temp = float(round(prev_temp + random.uniform(-0.5, 0.5), 1))
    o2 = int(prev_o2 + random.randint(-2, 2))
    rr = int(prev_rr + random.randint(-2, 2))

    patient["heart_rate"].append(heart)
    patient["blood_pressure"].append(bp)
    patient["temperature"].append(temp)
    patient["oxygen_saturation"].append(o2)
    patient["respiratory_rate"].append(rr)

    return {
        "patient_id": patient_id,
        "name": patient["name"],
        "age": patient["age"],
        "heart_rate": heart,
        "blood_pressure": bp,
        "temperature": temp,
        "oxygen_saturation": o2,
        "respiratory_rate": rr,
    }
