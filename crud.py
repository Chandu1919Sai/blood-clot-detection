from sqlalchemy.orm import Session
from models import Diagnosis
from schemas import DiagnosisCreate
from datetime import datetime
import json

def create_diagnosis(
    db: Session, diagnosis_data: DiagnosisCreate, input_image_path: str, output_image_paths: list, otherinfo: dict = None
):
    """Creates a new diagnosis entry in the database."""
    otherinfo = otherinfo or {}

    new_diagnosis = Diagnosis(
        patient_name=diagnosis_data.patient_name,
        usecase=diagnosis_data.usecase,
        type_of_scan=diagnosis_data.type_of_scan,
        input_image=input_image_path,
        output_image=json.dumps(output_image_paths) if output_image_paths else json.dumps([]),
        status="completed",
        timestamp=datetime.utcnow(),
        otherinfo=otherinfo  # Store the provided otherinfo dictionary as is
    )
    
    db.add(new_diagnosis)
    db.commit()
    db.refresh(new_diagnosis)
    return new_diagnosis