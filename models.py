from sqlalchemy import (
    Column, Integer, String, Float,
    DateTime, ForeignKey, JSON, Boolean, Text
)
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from database import Base

class User(Base):
    __tablename__ = "users"

    id            = Column(Integer, primary_key=True, index=True)
    email         = Column(String(255), unique=True, index=True, nullable=False)
    name          = Column(String(255), nullable=False)
    hashed_pw     = Column(String(255), nullable=False)
    goal          = Column(String(100), default="Personal Growth")
    target_wpm    = Column(Integer, default=130)
    is_active     = Column(Boolean, default=True)
    avatar_url    = Column(String(500), nullable=True)
    created_at    = Column(DateTime(timezone=True), server_default=func.now())
    updated_at    = Column(DateTime(timezone=True), onupdate=func.now())

    sessions      = relationship("Session", back_populates="user", cascade="all, delete")

class Session(Base):
    __tablename__ = "sessions"

    id              = Column(Integer, primary_key=True, index=True)
    user_id         = Column(Integer, ForeignKey("users.id"), nullable=False)

    # Core scores
    confidence      = Column(Float, default=0)
    posture         = Column(Float, default=0)
    speech_clarity  = Column(Float, default=0)
    eye_contact     = Column(Float, default=0)
    vocal_energy    = Column(Float, default=0)
    emotion_score   = Column(Float, default=0)
    body_lang_score = Column(Float, default=0)

    # Body language details
    nod_score       = Column(Float, default=0)
    hand_score      = Column(Float, default=0)
    openness_score  = Column(Float, default=0)
    micro_expr_score = Column(Float, default=0)
    active_gestures = Column(JSON, default=[])

    # Speech details
    wpm             = Column(Integer, default=0)
    filler_count    = Column(Integer, default=0)
    sentence_count  = Column(Integer, default=0)
    transcript      = Column(Text, default="")

    # Emotion
    dominant_emotion = Column(String(50), default="neutral")

    # Meta
    duration_secs   = Column(Integer, default=0)
    grade           = Column(String(5), default="—")
    alert_log       = Column(JSON, default=[])
    ai_feedback     = Column(Text, default="")

    created_at      = Column(DateTime(timezone=True), server_default=func.now())

    user            = relationship("User", back_populates="sessions")