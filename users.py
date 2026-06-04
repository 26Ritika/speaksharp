from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from database import get_db
import models
import schemas
from auth_utils import get_current_user

router = APIRouter()

@router.get("/me", response_model=schemas.UserOut)
def get_profile(user: models.User = Depends(get_current_user)):
    return user

@router.put("/me", response_model=schemas.UserOut)
def update_profile(
    data: schemas.UserUpdate,
    db: Session = Depends(get_db),
    user: models.User = Depends(get_current_user),
):
    if data.name is not None:
        user.name = data.name.strip()
    if data.goal is not None:
        user.goal = data.goal
    if data.target_wpm is not None:
        if not 50 <= data.target_wpm <= 250:
            raise HTTPException(400, "target_wpm must be between 50 and 250")
        user.target_wpm = data.target_wpm
    if data.avatar_url is not None:
        user.avatar_url = data.avatar_url

    db.commit()
    db.refresh(user)
    return user

@router.delete("/me")
def delete_account(
    db: Session = Depends(get_db),
    user: models.User = Depends(get_current_user),
):
    user.is_active = False
    db.commit()
    return {"message": "Account deactivated"}