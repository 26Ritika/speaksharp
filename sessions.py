from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import desc
from typing import List
from database import get_db
import models
import schemas
from auth_utils import get_current_user

router = APIRouter()

def compute_grade(score: float) -> str:
    if score >= 90: return "S"
    if score >= 80: return "A"
    if score >= 70: return "B"
    if score >= 60: return "C"
    if score >= 50: return "D"
    return "F"

@router.post("/", response_model=schemas.SessionOut)
def create_session(
    data: schemas.SessionCreate,
    db: Session = Depends(get_db),
    user: models.User = Depends(get_current_user),
):
    session = models.Session(
        user_id         = user.id,
        confidence      = round(data.confidence, 2),
        posture         = round(data.posture, 2),
        speech_clarity  = round(data.speech_clarity, 2),
        eye_contact     = round(data.eye_contact, 2),
        vocal_energy    = round(data.vocal_energy, 2),
        emotion_score   = round(data.emotion_score, 2),
        body_lang_score = round(data.body_lang_score, 2),
        nod_score       = round(data.nod_score, 2),
        hand_score      = round(data.hand_score, 2),
        openness_score  = round(data.openness_score, 2),
        micro_expr_score = round(data.micro_expr_score, 2),
        active_gestures = data.active_gestures,
        wpm             = data.wpm,
        filler_count    = data.filler_count,
        sentence_count  = data.sentence_count,
        transcript      = data.transcript[:10000],
        dominant_emotion = data.dominant_emotion,
        duration_secs   = data.duration_secs,
        alert_log       = data.alert_log,
        ai_feedback     = data.ai_feedback[:2000],
        grade           = compute_grade(data.confidence),
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session

@router.get("/", response_model=List[schemas.SessionOut])
def list_sessions(
    skip:  int = 0,
    limit: int = 50,
    db:    Session = Depends(get_db),
    user:  models.User = Depends(get_current_user),
):
    return (
        db.query(models.Session)
        .filter(models.Session.user_id == user.id)
        .order_by(desc(models.Session.created_at))
        .offset(skip)
        .limit(limit)
        .all()
    )

@router.get("/{session_id}", response_model=schemas.SessionOut)
def get_session(
    session_id: int,
    db:   Session = Depends(get_db),
    user: models.User = Depends(get_current_user),
):
    session = (
        db.query(models.Session)
        .filter(
            models.Session.id == session_id,
            models.Session.user_id == user.id,
        )
        .first()
    )
    if not session:
        raise HTTPException(404, "Session not found")
    return session

@router.delete("/{session_id}")
def delete_session(
    session_id: int,
    db:   Session = Depends(get_db),
    user: models.User = Depends(get_current_user),
):
    session = (
        db.query(models.Session)
        .filter(
            models.Session.id == session_id,
            models.Session.user_id == user.id,
        )
        .first()
    )
    if not session:
        raise HTTPException(404, "Session not found")
    db.delete(session)
    db.commit()
    return {"deleted": True, "id": session_id}

@router.delete("/")
def delete_all_sessions(
    db:   Session = Depends(get_db),
    user: models.User = Depends(get_current_user),
):
    deleted = (
        db.query(models.Session)
        .filter(models.Session.user_id == user.id)
        .delete()
    )
    db.commit()
    return {"deleted": deleted}