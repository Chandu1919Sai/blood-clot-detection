# routes/diagnosis.py
from fastapi import APIRouter, UploadFile, File, Depends, Form, HTTPException, Query, FastAPI
from sqlalchemy.orm import Session
import shutil
import os
import logging
import json
import base64
import cv2
import numpy as np
import tensorflow as tf
from typing import List, Optional, Dict
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
from fastapi.responses import FileResponse
from pydantic import BaseModel
from enum import Enum

from database import get_db
from models import Diagnosis
from crud import create_diagnosis
from schemas import DiagnosisCreate, DiagnosisResponse, DiagnosisHistoryResponse
from config import INPUT_FOLDER, OUTPUT_FOLDER, PIXEL_SPACING_MM, SLICE_THICKNESS_MM

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app and router
app = FastAPI()
router = APIRouter(prefix="/diagnosis", tags=["Diagnosis"])

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure required directories exist
os.makedirs(INPUT_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# Base directories for models
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(APP_DIR, "models")

def resolve_model_path(env_var: str, candidate_names: List[str]) -> str:
    """Resolve a model path from environment variable override or known filenames."""
    env_override = os.environ.get(env_var)
    candidates: List[str] = []
    if env_override:
        candidates.append(env_override)
    candidates.extend([os.path.join(MODELS_DIR, name) for name in candidate_names])

    for path in candidates:
        if path and os.path.exists(path):
            return os.path.normpath(path)

    raise FileNotFoundError(
        f"Could not find model file for {env_var}. Looked for: {candidates}. "
        "Set the environment variable to the correct path or add the file under app/models."
    )

# Constants
PIXEL_AREA_MM2 = PIXEL_SPACING_MM ** 2
PIXEL_VOLUME_MM3 = PIXEL_AREA_MM2 * SLICE_THICKNESS_MM

# Load models globally
try:
    clot_model_path = resolve_model_path(
        "CLOT_MODEL_PATH",
        [
            "unet_clot_segmentation_single_class_1000.h5",
            "unet_brain_clot_segmentation_stroke_250.h5",
        ],
    )
    edema_model_path = resolve_model_path(
        "EDEMA_MODEL_PATH",
        [
            "unet_clot_segmentation_single_class_edema_1000.h5",
            "unet_multiclass_clot_edema_segmentation_1000_Main.h5",
        ],
    )
    midline_model_path = resolve_model_path(
        "MIDLINE_MODEL_PATH",
        [
            "unet_clot_segmentation_single_class_midline_1000.h5",
            "unet_multiclass_clot_edema_segmentation_1000_Main.h5",
        ],
    )

    clot_model = tf.keras.models.load_model(
        clot_model_path,
        custom_objects={"dice_coefficient": lambda y_true, y_pred: 1}
    )
    edema_model = tf.keras.models.load_model(
        edema_model_path,
        custom_objects={"dice_coefficient": lambda y_true, y_pred: 1}
    )
    midline_model = tf.keras.models.load_model(
        midline_model_path,
        custom_objects={"dice_coefficient": lambda y_true, y_pred: 1}
    )
except Exception as e:
    logger.error(f"Error loading models: {e}")
    raise Exception(f"Failed to load models: {e}")

class ScanType(str, Enum):
    MRI = "MRI"
    CT_Scan = "CT Scan"
    PET_Scan = "PET Scan"
    X_Ray = "X-Ray"
    Ultrasound = "Ultrasound"
    Mammogram = "Mammogram"

class BloodClot(str, Enum):
    Ischemic_Stroke = "Ischemic Stroke"
    Hemorrhagic_Stroke = "Hemorrhagic Stroke"
    Cerebral_Venous_Sinus_Thrombosis = "Cerebral Venous Sinus Thrombosis"

@router.get("/scan-types", response_model=List[str])
def get_scan_types(scan_type: Optional[ScanType] = Query(None)):
    scan_types = [scan.value for scan in ScanType]
    return [scan_type.value] if scan_type and scan_type.value in scan_types else scan_types

@router.get("/blood-clot-types", response_model=dict)
def get_blood_clot_types(clot_type: Optional[BloodClot] = Query(None)):
    dropdown_options = [clot.value for clot in BloodClot]
    return {"selected_clot": clot_type.value if clot_type else None, "dropdown": dropdown_options}

@router.get("/image/{filename}")
async def get_image(filename: str):
    image_path = os.path.join(INPUT_FOLDER, filename)
    if os.path.exists(image_path):
        return FileResponse(image_path)
    raise HTTPException(status_code=404, detail="Image not found")

def encode_image(image_path):
    """Encodes an image file into a Base64 string if it exists."""
    if not isinstance(image_path, str):
        logger.warning(f"Invalid path type: {type(image_path)} - {image_path}")
        return None
    image_path = image_path.strip()
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode("utf-8")
    logger.error(f"Image not found: {image_path}")
    return None

def preprocess_image(image_path, img_size=(256, 256)):
    """Preprocess image for U-Net model."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    original_img = cv2.imread(image_path)
    if img is None or original_img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
    original_shape = (original_img.shape[1], original_img.shape[0])
    img_resized = cv2.resize(img, img_size) / 255.0
    img_resized = np.expand_dims(img_resized, axis=-1)
    return img_resized, original_img, original_shape

@router.post("/register", response_model=DiagnosisResponse)
async def register_patient(
    patient_name: str = Form(...),
    usecase: str = Form(...),
    type_of_scan: ScanType = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    try:
        logger.info(f"Received Data: Patient Name={patient_name}, Use Case={usecase}, Scan Type={type_of_scan}")

        timestamp = datetime.utcnow().strftime('%Y%m%d%H%M%S')
        unique_filename = f"{timestamp}_{file.filename}"
        input_image_path = os.path.join(INPUT_FOLDER, unique_filename)
        input_image_path = os.path.normpath(input_image_path).replace("\\", "/")  # Normalize to forward slashes

        with open(input_image_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Preprocess image
        img, original_img, original_shape = preprocess_image(input_image_path)
        input_img = np.expand_dims(img, axis=0)

        # Predict masks
        clot_mask = clot_model.predict(input_img)[0]
        edema_mask = edema_model.predict(input_img)[0]
        midline_mask = midline_model.predict(input_img)[0]

        # Resize masks
        clot_mask_resized = cv2.resize(clot_mask, original_shape, interpolation=cv2.INTER_NEAREST)
        edema_mask_resized = cv2.resize(edema_mask, original_shape, interpolation=cv2.INTER_NEAREST)
        midline_mask_resized = cv2.resize(midline_mask, original_shape, interpolation=cv2.INTER_NEAREST)

        # Binarize masks
        clot_binary = (clot_mask_resized > 0.5).astype(np.uint8)
        edema_binary = (edema_mask_resized > 0.5).astype(np.uint8)
        midline_binary = (midline_mask_resized > 0.5).astype(np.uint8)

        # Brain area and volume
        brain_mask = (cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY) > 0).astype(np.uint8)
        total_brain_area_pixels = np.sum(brain_mask)
        total_brain_area_mm2 = total_brain_area_pixels * PIXEL_AREA_MM2
        brain_volume_mm3 = total_brain_area_mm2 * SLICE_THICKNESS_MM

        # Area calculations
        clot_area_pixels = np.sum(clot_binary)
        edema_area_pixels = np.sum(edema_binary)
        midline_area_pixels = np.sum(midline_binary)

        clot_area_mm2 = clot_area_pixels * PIXEL_AREA_MM2
        edema_area_mm2 = edema_area_pixels * PIXEL_AREA_MM2
        midline_shift_area_mm2 = midline_area_pixels * PIXEL_AREA_MM2
        normal_brain_area_mm2 = total_brain_area_mm2 - (clot_area_mm2 + edema_area_mm2 + midline_shift_area_mm2)

        # Volume calculations
        clot_volume_mm3 = clot_area_pixels * PIXEL_VOLUME_MM3
        edema_volume_mm3 = edema_area_pixels * PIXEL_VOLUME_MM3
        midline_shift_volume_mm3 = midline_area_pixels * PIXEL_VOLUME_MM3
        normal_brain_volume_mm3 = normal_brain_area_mm2 * SLICE_THICKNESS_MM

        # Volume percentages
        clot_volume_percentage = (clot_volume_mm3 / brain_volume_mm3) * 100 if brain_volume_mm3 > 0 else 0
        edema_volume_percentage = (edema_volume_mm3 / brain_volume_mm3) * 100 if brain_volume_mm3 > 0 else 0
        midline_shift_volume_percentage = (midline_shift_volume_mm3 / brain_volume_mm3) * 100 if brain_volume_mm3 > 0 else 0
        normal_brain_percentage = 100 - (clot_volume_percentage + edema_volume_percentage + midline_shift_volume_percentage)

        # Severity grading
        if midline_shift_volume_percentage >= 5.0:
            severity_grade = "Severe (Significant Midline Shift > 5%)"
            clinical_condition = "Likely mass effect, hemorrhage, or tumor"
            symptoms = [
                "Loss of consciousness",
                "Severe headache",
                "Focal neurological deficits",
                "Seizures"
            ]
        elif 3.0 < midline_shift_volume_percentage < 5.0:
            severity_grade = "Moderate (Midline Shift between 3% - 5%)"
            clinical_condition = "Possible compression or moderate edema"
            symptoms = [
                "Confusion",
                "Mild hemiparesis",
                "Headache",
                "Nausea"
            ]
        elif 0.5 < midline_shift_volume_percentage <= 3.0:
            severity_grade = "Mild (Midline Shift between 0.5% - 3%)"
            clinical_condition = "Possible localized compression or edema"
            symptoms = [
                "Mild headache",
                "Dizziness",
                "Fatigue"
            ]
        else:
            severity_grade = "Minimal or No Significant Findings (< 0.5%)"
            clinical_condition = "Normal brain structure or small lesion"
            symptoms = [
                "Often asymptomatic",
                "May experience mild fatigue"
            ]

        # Clot location
        h, w = clot_binary.shape
        center_x = w // 2
        ys_clot, xs_clot = np.where(clot_binary == 1)
        left_clot = np.sum(xs_clot < center_x)
        right_clot = np.sum(xs_clot >= center_x)
        top_clot = np.sum(ys_clot < h // 3)
        middle_clot = np.sum((ys_clot >= h // 3) & (ys_clot < 2 * h // 3))
        bottom_clot = np.sum(ys_clot >= 2 * h // 3)
        clot_horizontal_position = "Left Hemisphere" if left_clot > right_clot else "Right Hemisphere" if right_clot > left_clot else "Center / Cannot Determine"
        clot_vertical_position = "Upper Region" if top_clot > middle_clot and top_clot > bottom_clot else "Lower Region" if bottom_clot > middle_clot else "Middle Region"
        clot_position = f"{clot_vertical_position}, {clot_horizontal_position}"

        # Edema location
        ys_edema, xs_edema = np.where(edema_binary == 1)
        left_edema = np.sum(xs_edema < center_x)
        right_edema = np.sum(xs_edema >= center_x)
        top_edema = np.sum(ys_edema < h // 3)
        middle_edema = np.sum((ys_edema >= h // 3) & (ys_edema < 2 * h // 3))
        bottom_edema = np.sum(ys_edema >= 2 * h // 3)
        edema_horizontal_position = "Left Hemisphere" if left_edema > right_edema else "Right Hemisphere" if right_edema > left_edema else "Center / Cannot Determine"
        edema_vertical_position = "Upper Region" if top_edema > middle_edema and top_edema > bottom_edema else "Lower Region" if bottom_edema > middle_edema else "Middle Region"
        edema_position = f"{edema_vertical_position}, {edema_horizontal_position}"

        # Midline shift location
        ys_midline, xs_midline = np.where(midline_binary == 1)
        left_midline = np.sum(xs_midline < center_x)
        right_midline = np.sum(xs_midline >= center_x)
        top_midline = np.sum(ys_midline < h // 3)
        middle_midline = np.sum((ys_midline >= h // 3) & (ys_midline < 2 * h // 3))
        bottom_midline = np.sum(ys_midline >= 2 * h // 3)
        midline_horizontal_position = "Left Hemisphere" if left_midline > right_midline else "Right Hemisphere" if right_midline > left_midline else "Center / Cannot Determine"
        midline_vertical_position = "Upper Region" if top_midline > middle_midline and top_midline > bottom_midline else "Lower Region" if bottom_midline > middle_midline else "Middle Region"
        midline_position = f"{midline_vertical_position}, {midline_horizontal_position}"

        # Generate overlays
        red_mask = np.zeros_like(original_img)
        red_mask[:, :, 2] = 255  # Red for Clot
        yellow_mask = np.zeros_like(original_img)
        yellow_mask[:, :, 1] = 255
        yellow_mask[:, :, 2] = 255  # Yellow for Edema
        green_mask = np.zeros_like(original_img)
        green_mask[:, :, 1] = 255  # Green for Midline Shift

        clot_overlay = original_img.copy()
        clot_overlay[clot_binary == 1] = cv2.addWeighted(clot_overlay, 0.7, red_mask, 0.3, 0)[clot_binary == 1]

        edema_overlay = original_img.copy()
        edema_overlay[edema_binary == 1] = cv2.addWeighted(edema_overlay, 0.7, yellow_mask, 0.3, 0)[edema_binary == 1]

        midline_shift_overlay = original_img.copy()
        midline_shift_overlay[midline_binary == 1] = cv2.addWeighted(midline_shift_overlay, 0.7, green_mask, 0.3, 0)[midline_binary == 1]

        clot_edema_overlay = original_img.copy()
        clot_edema_overlay[clot_binary == 1] = cv2.addWeighted(clot_edema_overlay, 0.7, red_mask, 0.3, 0)[clot_binary == 1]
        clot_edema_overlay[edema_binary == 1] = cv2.addWeighted(clot_edema_overlay, 0.7, yellow_mask, 0.3, 0)[edema_binary == 1]

        combined_overlay = original_img.copy()
        combined_overlay[clot_binary == 1] = cv2.addWeighted(combined_overlay, 0.7, red_mask, 0.3, 0)[clot_binary == 1]
        combined_overlay[edema_binary == 1] = cv2.addWeighted(combined_overlay, 0.7, yellow_mask, 0.3, 0)[edema_binary == 1]
        combined_overlay[midline_binary == 1] = cv2.addWeighted(combined_overlay, 0.7, green_mask, 0.3, 0)[midline_binary == 1]

        # Save output images
        detected_percentage = clot_volume_percentage + edema_volume_percentage + midline_shift_volume_percentage
        output_filenames = []
        output_images_data = []
        for idx, (img, name, desc) in enumerate([
            (original_img, f"original_{unique_filename}", "Original Image"),
            (clot_overlay, f"clot_{unique_filename}", f"Clot: {clot_volume_percentage:.2f}% ({clot_position})"),
            (edema_overlay, f"edema_{unique_filename}", f"Edema: {edema_volume_percentage:.2f}% ({edema_position})"),
            (midline_shift_overlay, f"midline_shift_{unique_filename}", f"Midline Shift: {midline_shift_volume_percentage:.2f}% ({severity_grade}) [Symptoms: {', '.join(symptoms)}]"),
            (clot_edema_overlay, f"clot_edema_{unique_filename}", f"Clot+Edema: {clot_volume_percentage + edema_volume_percentage:.2f}%, Normal: {normal_brain_percentage:.2f}%"),
            (combined_overlay, f"combined_{unique_filename}", f"Detected: {detected_percentage:.2f}%, Normal: {normal_brain_percentage:.2f}%")
        ]):
            output_path = os.path.join(OUTPUT_FOLDER, name)
            output_path = os.path.normpath(output_path).replace("\\", "/")  # Normalize to forward slashes
            cv2.imwrite(output_path, img)
            output_filenames.append(output_path)
            output_images_data.append({
                "image": encode_image(output_path),
                "filename": name,
                "description": desc
            })

        # Save to Database
        diagnosis_data = DiagnosisCreate(
            patient_name=patient_name,
            usecase=usecase,
            type_of_scan=type_of_scan.value,
        )
        diagnosis = create_diagnosis(db, diagnosis_data, input_image_path, output_filenames, otherinfo={
            "total_brain_area_mm2": round(total_brain_area_mm2, 2),
            "clot_area_mm2": round(clot_area_mm2, 2),
            "edema_area_mm2": round(edema_area_mm2, 2),
            "midline_shift_area_mm2": round(midline_shift_area_mm2, 2),
            "normal_brain_area_mm2": round(normal_brain_area_mm2, 2),
            "brain_volume_mm3": round(brain_volume_mm3, 2),
            "clot_volume_mm3": round(clot_volume_mm3, 2),
            "edema_volume_mm3": round(edema_volume_mm3, 2),
            "midline_shift_volume_mm3": round(midline_shift_volume_mm3, 2),
            "normal_brain_volume_mm3": round(normal_brain_volume_mm3, 2),
            "clot_volume_percentage": round(clot_volume_percentage, 2),
            "edema_volume_percentage": round(edema_volume_percentage, 2),
            "midline_shift_volume_percentage": round(midline_shift_volume_percentage, 2),
            "normal_brain_percentage": round(normal_brain_percentage, 2),
            "clot_position": clot_position,
            "edema_position": edema_position,
            "midline_shift_position": midline_position,
            "severity_grade": severity_grade,
            "clinical_condition": clinical_condition,
            "symptoms": symptoms  # Store as list for flexibility
        })

        logger.info(f"Stored in DB: ID={diagnosis.id}, Registered On={diagnosis.timestamp}")

        return DiagnosisResponse(
            prediction_id=str(diagnosis.id),
            clot_prediction="Yes" if clot_area_pixels > 0 else "No",
            input_image=encode_image(input_image_path),
            output_images=output_images_data,
            status="Processed",
            patient_name=diagnosis.patient_name,
            type_of_scan=diagnosis.type_of_scan,
            usecase=diagnosis.usecase,
            timestamp=diagnosis.timestamp,
            otherinfo=diagnosis.otherinfo
        )
    except Exception as e:
        logger.error(f"Error: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

@router.get("/history", response_model=DiagnosisHistoryResponse)
def get_diagnosis_history(db: Session = Depends(get_db)):
    try:
        diagnoses = db.query(Diagnosis).order_by(Diagnosis.timestamp.desc()).all()
        if not diagnoses:
            raise HTTPException(status_code=404, detail="No diagnosis history found")

        history = []
        for diagnosis in diagnoses:
            input_image_path = diagnosis.input_image
            base64_input_image = encode_image(input_image_path)

            output_image_paths = json.loads(diagnosis.output_image) if diagnosis.output_image else []

            base64_output_images = []
            otherinfo = diagnosis.otherinfo if diagnosis.otherinfo else {}
            logger.info(f"Diagnosis {diagnosis.id} otherinfo: {otherinfo}")

            clot_percentage = otherinfo.get('clot_volume_percentage', 0.0)
            edema_percentage = otherinfo.get('edema_volume_percentage', 0.0)
            midline_shift_percentage = otherinfo.get('midline_shift_volume_percentage', 0.0)
            normal_percentage = otherinfo.get('normal_brain_percentage', 100.0 - clot_percentage - edema_percentage - midline_shift_percentage)
            detected_percentage = clot_percentage + edema_percentage + midline_shift_percentage
            clot_position = otherinfo.get('clot_position', 'Unknown')
            edema_position = otherinfo.get('edema_position', 'Unknown')
            midline_position = otherinfo.get('midline_shift_position', 'Unknown')
            severity_grade = otherinfo.get('severity_grade', 'Unknown')
            clinical_condition = otherinfo.get('clinical_condition', 'Unknown')
            symptoms = otherinfo.get('symptoms', [])  # Expect list
            symptoms_str = ', '.join(symptoms) if isinstance(symptoms, list) else symptoms

            logger.info(f"Calculated: Clot: {clot_percentage:.2f}%, Edema: {edema_percentage:.2f}%, Midline Shift: {midline_shift_percentage:.2f}%, Normal: {normal_percentage:.2f}%")

            descriptions = [
                "Original Image",
                f"Clot: {clot_percentage:.2f}% ({clot_position})",
                f"Edema: {edema_percentage:.2f}% ({edema_position})",
                f"Midline Shift: {midline_shift_percentage:.2f}% ({severity_grade}) [Symptoms: {symptoms_str}]",
                f"Clot+Edema: {clot_percentage + edema_percentage:.2f}%, Normal: {normal_percentage:.2f}%",
                f"Detected: {detected_percentage:.2f}%, Normal: {normal_percentage:.2f}%"
            ]

            for idx, output_image_path in enumerate(output_image_paths):
                encoded_image = encode_image(output_image_path)
                if encoded_image:
                    base64_output_images.append({
                        "image": encoded_image,
                        "filename": os.path.basename(output_image_path),
                        "description": descriptions[idx]
                    })

            history.append(DiagnosisResponse(
                prediction_id=str(diagnosis.id),
                clot_prediction='Yes' if clot_percentage > 0.0 else 'No',
                input_image=base64_input_image if base64_input_image else None,
                output_images=base64_output_images,
                status=diagnosis.status if diagnosis.status else "Processed",
                patient_name=diagnosis.patient_name,
                type_of_scan=diagnosis.type_of_scan,
                usecase=diagnosis.usecase,
                timestamp=diagnosis.timestamp,
                otherinfo={
                    "clot_volume_percentage": round(clot_percentage, 2),
                    "edema_volume_percentage": round(edema_percentage, 2),
                    "midline_shift_volume_percentage": round(midline_shift_percentage, 2),
                    "normal_brain_percentage": round(normal_percentage, 2),
                    "clot_position": clot_position,
                    "edema_position": edema_position,
                    "midline_shift_position": midline_position,
                    "severity_grade": severity_grade,
                    "clinical_condition": clinical_condition,
                    "symptoms": symptoms
                }
            ))

        return DiagnosisHistoryResponse(history=history)
    except Exception as e:
        logger.error(f"Error retrieving diagnosis history: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")

# Include router in app
app.include_router(router)