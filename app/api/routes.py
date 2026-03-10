# app/api/routes.py
from fastapi import APIRouter, HTTPException, Response
from app.models.schemas import MessageRequest
from app.services.tts_service import generate_speech

router = APIRouter()

@router.post("/message")
def text_to_speech(body: MessageRequest):
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    audio_bytes = generate_speech(text)

    return Response(content=audio_bytes, media_type="audio/wav")
