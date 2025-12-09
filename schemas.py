# schemas.py
from pydantic import BaseModel
from datetime import datetime
from typing import List, Dict, Any, Optional

class DiagnosisCreate(BaseModel):
    patient_name: str
    usecase: str
    type_of_scan: str
    clot_volume_percentage: Optional[float] = None
    edema_volume_percentage: Optional[float] = None
    midline_shift_percentage: Optional[float] = None
    clot_position: Optional[str] = None
    edema_position: Optional[str] = None
    midline_shift_position: Optional[str] = None
    symptoms: Optional[str] = None

class DiagnosisResponse(BaseModel):
    prediction_id: str
    patient_name: str
    usecase: str
    type_of_scan: str
    clot_prediction: Optional[str] = None
    input_image: Optional[str] = None
    output_images: List[Dict[str, Any]] = []
    status: str
    timestamp: datetime
    otherinfo: Optional[Dict[str, Any]] = None

    class Config:
        orm_mode = True

class DiagnosisHistoryResponse(BaseModel):
    history: List[DiagnosisResponse]