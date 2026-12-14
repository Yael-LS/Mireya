"""Audios en el chat (uno por mensaje, hasta 5 minutos).

El celular sube el audio DIRECTO al bucket privado del Refugio (carpeta
`chat/audio/`) con un permiso firmado: así no pasa por Vercel, que solo acepta
~4.5 MB por petición. Al mandar el mensaje solo viaja su ruta.

El biógrafo no gasta peticiones de más: la llamada barata que ya busca canciones
y series en cada mensaje también lo escucha y lo transcribe (~25 tokens por
segundo). La transcripción se guarda en `audio_transcript` y es lo que el modelo
ve después, en el historial; el audio solo se vuelve a oír desde el chat.
"""

import logging
import mimetypes
import re
import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.database import get_supabase
from app.refugio import BUCKET, SIGNED_URL_SECONDS, _ensure_bucket, remove_photo
from app.security import require_api_key

logger = logging.getLogger("chat_audio")

router = APIRouter()

FOLDER = "chat/audio"
MAX_SECONDS = 5 * 60
# A calidad de voz (32 kbps) 5 minutos pesan ~1.2 MB; el margen es por si el
# celular no respeta esa calidad.
MAX_BYTES = 12 * 1024 * 1024
# Chrome en Android graba WebM/Opus (probado con Gemini el 2026-12-14); el
# iPhone, MP4/AAC.
AUDIO_TYPES = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "m4a", "audio/aac": "aac", "audio/mpeg": "mp3"}
PATH_RE = re.compile(rf"^{FOLDER}/[0-9a-f]{{32}}\.({'|'.join(AUDIO_TYPES.values())})$")


class UploadRequest(BaseModel):
    audio_type: str = Field(max_length=80)


class AudioIn(BaseModel):
    path: str = Field(max_length=120)
    seconds: float = Field(gt=0)


def base_type(audio_type: str) -> str:
    """«audio/webm;codecs=opus» → «audio/webm»."""
    return audio_type.split(";", 1)[0].strip().lower()


def mime_of(path: str) -> str:
    extension = path.rsplit(".", 1)[-1]
    return next((mime for mime, ext in AUDIO_TYPES.items() if ext == extension), mimetypes.guess_type(path)[0] or "audio/webm")


@router.post("/api/chat/audio/upload", dependencies=[Depends(require_api_key)])
def upload_url(body: UploadRequest):
    """Permiso para que el celular suba un audio directo al bucket."""
    kind = base_type(body.audio_type)
    if kind not in AUDIO_TYPES:
        raise HTTPException(status_code=415, detail="Tu celular grabó el audio en un formato que no conozco.")
    _ensure_bucket()
    path = f"{FOLDER}/{uuid.uuid4().hex}.{AUDIO_TYPES[kind]}"
    try:
        signed = get_supabase().storage.from_(BUCKET).create_signed_upload_url(path)
    except Exception:
        logger.exception("No se pudo crear el permiso de subida del audio")
        raise HTTPException(status_code=502, detail="No se pudo preparar el envío del audio. Intenta otra vez.")
    return {"path": path, "upload_url": signed["signed_url"]}


def load(path: str) -> tuple[bytes, str]:
    """Los bytes de un audio del chat, para que el modelo lo escuche."""
    if not PATH_RE.match(path):
        raise HTTPException(status_code=422, detail="Ese audio no es del chat.")
    try:
        data = get_supabase().storage.from_(BUCKET).download(path)
    except Exception:
        logger.exception(f"No se pudo leer el audio {path}")
        raise HTTPException(status_code=422, detail="El audio no terminó de subir. Intenta mandarlo otra vez.")
    if len(data) > MAX_BYTES:
        remove_photo(path)
        raise HTTPException(status_code=413, detail="El audio pesa demasiado.")
    return data, mime_of(path)


def check(audio: AudioIn) -> tuple[bytes, str, int]:
    """Valida el audio recién subido: (bytes, tipo, segundos redondeados)."""
    seconds = round(audio.seconds)
    # Un segundo de margen: el celular a veces cuenta un poquito de más.
    if seconds > MAX_SECONDS + 1:
        remove_photo(audio.path)
        raise HTTPException(status_code=422, detail="El audio puede durar hasta 5 minutos.")
    data, mime = load(audio.path)
    return data, mime, max(1, seconds)


def forget(path: str | None) -> None:
    remove_photo(path)


def forget_session(session_id: uuid.UUID) -> None:
    """Antes de borrar una conversación: sus audios se van del bucket."""
    try:
        rows = get_supabase().table("messages").select("audio_path").eq("session_id", str(session_id)).not_.is_("audio_path", "null").execute().data or []
    except Exception:
        logger.exception("No se pudieron leer los audios de la conversación")
        return
    for row in rows:
        forget(row["audio_path"])


def duration_label(seconds: int | None) -> str:
    total = int(seconds or 0)
    return f"{total // 60}:{total % 60:02d}"


def history_text(message: dict) -> str:
    """Cómo ve el modelo un audio en el historial: lo que se dijo, no el sonido."""
    if not message.get("audio_path"):
        return ""
    transcript = (message.get("audio_transcript") or "").strip()
    if not transcript:
        return "[audio que no se alcanzó a escuchar]"
    return f"[audio de {duration_label(message.get('audio_seconds'))}, transcrito: «{transcript}»]"


def with_urls(messages: list[dict]) -> list[dict]:
    """Cada mensaje con audio lleva `audio_url` (firmada) para escucharlo."""
    paths = [m["audio_path"] for m in messages if m.get("audio_path")]
    if not paths:
        return messages
    urls: dict[str, str] = {}
    try:
        signed = get_supabase().storage.from_(BUCKET).create_signed_urls(paths, SIGNED_URL_SECONDS)
        urls = {entry.get("path"): entry.get("signedURL") or entry.get("signedUrl") for entry in signed}
    except Exception:
        logger.exception("No se pudieron firmar los audios del chat")
    return [{**m, "audio_url": urls.get(m["audio_path"])} if m.get("audio_path") else m for m in messages]
