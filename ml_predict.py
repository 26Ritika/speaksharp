from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from ml.train_confidence_model import predict_confidence
from ml.train_emotion_model import predict_emotion
from ml.train_filler_word_model import predict_filler

router = APIRouter()

# ─── REQUEST SCHEMAS ──────────────────────────────────────────────────────

class ConfidenceRequest(BaseModel):
    shoulder_symmetry:  Optional[float] = 0.5
    spine_alignment:    Optional[float] = 0.5
    head_angle:         Optional[float] = 0.5
    eye_contact:        Optional[float] = 0.5
    smile_intensity:    Optional[float] = 0.5
    emotion_happy:      Optional[float] = 0.5
    emotion_neutral:    Optional[float] = 0.5
    emotion_fear:       Optional[float] = 0.5
    emotion_angry:      Optional[float] = 0.5
    emotion_surprise:   Optional[float] = 0.5
    emotion_disgust:    Optional[float] = 0.5
    emotion_contempt:   Optional[float] = 0.5
    filler_word_rate:   Optional[float] = 0.5
    speech_pace:        Optional[float] = 0.5
    speech_volume:      Optional[float] = 0.5
    gesture_openness:   Optional[float] = 0.5
    nod_frequency:      Optional[float] = 0.5
    jaw_tension:        Optional[float] = 0.5
    arm_crossed:        Optional[float] = 0.5
    micro_smile_rate:   Optional[float] = 0.5
    blink_rate:         Optional[float] = 0.5
    gaze_stability:     Optional[float] = 0.5
    voice_pitch_var:    Optional[float] = 0.5
    pause_frequency:    Optional[float] = 0.5


class EmotionRequest(BaseModel):
    mouth_curve:        Optional[float] = 0.5
    mouth_open:         Optional[float] = 0.5
    eye_openness:       Optional[float] = 0.5
    eyebrow_raise:      Optional[float] = 0.5
    cheek_raise:        Optional[float] = 0.5
    nose_wrinkle:       Optional[float] = 0.5
    lip_corner_pull:    Optional[float] = 0.5
    jaw_drop:           Optional[float] = 0.5
    eye_squint:         Optional[float] = 0.5
    forehead_tension:   Optional[float] = 0.5
    brow_furrow:        Optional[float] = 0.5
    lip_press:          Optional[float] = 0.5
    chin_raise:         Optional[float] = 0.5
    dimpler:            Optional[float] = 0.5
    smile_symmetry:     Optional[float] = 0.5


class FillerRequest(BaseModel):
    text: str


class FullAnalysisRequest(BaseModel):
    # Pose features
    shoulder_symmetry:  Optional[float] = 0.5
    spine_alignment:    Optional[float] = 0.5
    head_angle:         Optional[float] = 0.5
    eye_contact:        Optional[float] = 0.5
    smile_intensity:    Optional[float] = 0.5
    gesture_openness:   Optional[float] = 0.5
    nod_frequency:      Optional[float] = 0.5
    jaw_tension:        Optional[float] = 0.5
    arm_crossed:        Optional[float] = 0.5
    micro_smile_rate:   Optional[float] = 0.5
    blink_rate:         Optional[float] = 0.5
    gaze_stability:     Optional[float] = 0.5
    voice_pitch_var:    Optional[float] = 0.5
    pause_frequency:    Optional[float] = 0.5
    speech_pace:        Optional[float] = 0.5
    speech_volume:      Optional[float] = 0.5
    # Facial features
    mouth_curve:        Optional[float] = 0.5
    mouth_open:         Optional[float] = 0.5
    eye_openness:       Optional[float] = 0.5
    eyebrow_raise:      Optional[float] = 0.5
    cheek_raise:        Optional[float] = 0.5
    nose_wrinkle:       Optional[float] = 0.5
    lip_corner_pull:    Optional[float] = 0.5
    jaw_drop:           Optional[float] = 0.5
    eye_squint:         Optional[float] = 0.5
    forehead_tension:   Optional[float] = 0.5
    brow_furrow:        Optional[float] = 0.5
    lip_press:          Optional[float] = 0.5
    chin_raise:         Optional[float] = 0.5
    dimpler:            Optional[float] = 0.5
    smile_symmetry:     Optional[float] = 0.5
    # Speech
    speech_text:        Optional[str]   = ""


# ─── ENDPOINTS ────────────────────────────────────────────────────────────

@router.post("/predict/confidence")
def predict_confidence_endpoint(req: ConfidenceRequest):
    try:
        result = predict_confidence(req.dict())
        return {"status": "success", "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/emotion")
def predict_emotion_endpoint(req: EmotionRequest):
    try:
        result = predict_emotion(req.dict())
        return {"status": "success", "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/filler")
def predict_filler_endpoint(req: FillerRequest):
    try:
        result = predict_filler(req.text)
        return {"status": "success", "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/full")
def full_analysis(req: FullAnalysisRequest):
    try:
        data = req.dict()

        # ── Confidence model ──────────────────────────────────────────────
        confidence_result = predict_confidence(data)

        # ── Emotion model ─────────────────────────────────────────────────
        emotion_result = predict_emotion(data)

        # ── Filler word model ─────────────────────────────────────────────
        filler_result = predict_filler(data.get("speech_text", ""))

        # ── Combine into final score ──────────────────────────────────────
        conf_score   = confidence_result["confidence_score"]
        emot_score   = emotion_result["confidence"]
        filler_score = filler_result["confidence_score"]

        final_score = round(
            conf_score * 0.50 +
            emot_score * 0.25 +
            filler_score * 0.25, 1
        )

        level_map = {
            range(0,  40): "Low",
            range(40, 70): "Medium",
            range(70, 101): "High",
        }
        final_level = next(
            (v for k, v in level_map.items() if int(final_score) in k), "Medium"
        )

        return {
            "status": "success",
            "data": {
                "final_score":        final_score,
                "final_level":        final_level,
                "confidence_model":   confidence_result,
                "emotion_model":      emotion_result,
                "filler_model":       filler_result,
                "breakdown": {
                    "pose_weight":    "50%",
                    "emotion_weight": "25%",
                    "speech_weight":  "25%",
                }
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/status")
def models_status():
    models = {
        "confidence_model": "ml/models/confidence_model.pkl",
        "emotion_model":    "ml/models/emotion_model.pkl",
        "filler_model":     "ml/models/filler_model.pkl",
    }
    status = {}
    for name, path in models.items():
        status[name] = "loaded" if os.path.exists(path) else "not trained"
    return {"status": "success", "models": status}

