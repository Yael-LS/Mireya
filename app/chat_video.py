"""Videos en el chat (uno por mensaje, hasta 30 segundos).

El celular lo comprime (~6 MB) y lo sube DIRECTO al bucket privado del Refugio
(carpeta `chat/video/`) con un permiso firmado, igual que los audios. Al mandar
el mensaje solo viajan su ruta y una portada chiquita.

El modelo barato lo ve UNA vez, en la misma llamada que busca canciones y series
(~100 tokens por segundo), y lo que se ve y se dice queda en `video_notes`. Eso
es lo que recibe el biógrafo, en ese turno y en el historial; el video solo se
vuelve a ver desde el chat.
"""

import logging
import re
import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field

from app.chat_audio import base_type, duration_label
from app.database import get_supabase
from app.refugio import BUCKET, SIGNED_URL_SECONDS, _ensure_bucket, remove_photo, upload_photo_to
from app.security import require_api_key

logger = logging.getLogger("chat_video")

router = APIRouter()

FOLDER = "chat/video"
POSTER_FOLDER = "chat/video/portadas"
MAX_SECONDS = 30
# Gemini acepta 20 MB por petición y el base64 pesa un tercio más.
MAX_BYTES = 14 * 1024 * 1024
VIDEO_TYPES = {"video/mp4": "mp4", "video/webm": "webm"}
PATH_RE = re.compile(rf"^{FOLDER}/[0-9a-f]{{32}}\.({'|'.join(VIDEO_TYPES.values())})$")
# Un video que se subió y en un día no se mandó, ya no se va a mandar.
ORPHAN_AGE = timedelta(days=1)


class UploadRequest(BaseModel):
    video_type: str = Field(max_length=80)


class DiscardRequest(BaseModel):
    path: str = Field(max_length=120)


class VideoIn(BaseModel):
    path: str = Field(max_length=120)
    seconds: float = Field(gt=0)
    # Portada en JPG, sacada en el celular.
    poster_base64: str | None = Field(default=None, max_length=1_000_000)


def mime_of(path: str) -> str:
    extension = path.rsplit(".", 1)[-1]
    return next((mime for mime, ext in VIDEO_TYPES.items() if ext == extension), "video/mp4")


def _is_used(path: str) -> bool:
    return bool(get_supabase().table("messages").select("id").eq("video_path", path).limit(1).execute().data)


def sweep_orphans() -> None:
    """Borra los videos que se subieron pero nunca se mandaron (cerró la pestaña)."""
    try:
        files = get_supabase().storage.from_(BUCKET).list(FOLDER, {"limit": 100, "sortBy": {"column": "created_at", "order": "desc"}})
        limit = datetime.now(timezone.utc) - ORPHAN_AGE
        for entry in files:
            path = f"{FOLDER}/{entry.get('name')}"
            if not PATH_RE.match(path) or not entry.get("created_at"):
                continue
            if datetime.fromisoformat(entry["created_at"].replace("Z", "+00:00")) < limit and not _is_used(path):
                remove_photo(path)
    except Exception:
        logger.exception("No se pudieron limpiar los videos sin mandar")


@router.post("/api/chat/video/upload", dependencies=[Depends(require_api_key)])
def upload_url(body: UploadRequest, background: BackgroundTasks):
    """Permiso para que el celular suba un video directo al bucket."""
    kind = base_type(body.video_type)
    if kind not in VIDEO_TYPES:
        raise HTTPException(status_code=415, detail="Ese formato de video no lo conozco.")
    _ensure_bucket()
    path = f"{FOLDER}/{uuid.uuid4().hex}.{VIDEO_TYPES[kind]}"
    try:
        signed = get_supabase().storage.from_(BUCKET).create_signed_upload_url(path)
    except Exception:
        logger.exception("No se pudo crear el permiso de subida del video")
        raise HTTPException(status_code=502, detail="No se pudo preparar el envío del video. Intenta otra vez.")
    background.add_task(sweep_orphans)
    return {"path": path, "upload_url": signed["signed_url"]}


@router.post("/api/chat/video/discard", status_code=204, dependencies=[Depends(require_api_key)])
def discard(body: DiscardRequest):
    """Quitó el video antes de mandarlo: no se queda ocupando espacio."""
    if not PATH_RE.match(body.path):
        raise HTTPException(status_code=422, detail="Ese video no es del chat.")
    if not _is_used(body.path):
        remove_photo(body.path)


def load(path: str) -> tuple[bytes, str]:
    """Los bytes de un video del chat, para que el modelo lo vea. El peso se
    revisa ANTES de descargarlo, para no llenar la memoria del servidor."""
    if not PATH_RE.match(path):
        raise HTTPException(status_code=422, detail="Ese video no es del chat.")
    bucket = get_supabase().storage.from_(BUCKET)
    try:
        size = int(bucket.info(path)["size"])
    except Exception:
        logger.exception(f"No se pudo leer el video {path}")
        raise HTTPException(status_code=422, detail="El video no terminó de subir. Intenta mandarlo otra vez.")
    if size > MAX_BYTES:
        remove_photo(path)
        raise HTTPException(status_code=413, detail="El video pesa demasiado.")
    try:
        return bucket.download(path), mime_of(path)
    except Exception:
        logger.exception(f"No se pudo descargar el video {path}")
        raise HTTPException(status_code=422, detail="El video no terminó de subir. Intenta mandarlo otra vez.")


def check(video: VideoIn) -> tuple[bytes, str, int]:
    """Valida el video recién subido: (bytes, tipo, segundos redondeados)."""
    if not PATH_RE.match(video.path):
        raise HTTPException(status_code=422, detail="Ese video no es del chat.")
    # Un mensaje que ya existe es dueño de su video: no se comparte con otro.
    if _is_used(video.path):
        raise HTTPException(status_code=409, detail="Ese video ya se mandó.")
    if video.seconds > MAX_SECONDS + 1:
        remove_photo(video.path)
        raise HTTPException(status_code=422, detail=f"El video puede durar hasta {MAX_SECONDS} segundos.")
    data, mime = load(video.path)
    return data, mime, max(1, round(video.seconds))


def store_poster(video: VideoIn) -> str | None:
    """La portada es un adorno: si falla, el video se manda igual."""
    if not video.poster_base64:
        return None
    try:
        return upload_photo_to(POSTER_FOLDER, video.poster_base64, "image/jpeg")
    except Exception:
        logger.exception("No se pudo guardar la portada del video")
        return None


def forget(message: dict) -> None:
    remove_photo(message.get("video_path"))
    remove_photo(message.get("video_poster"))


def forget_session(session_id: uuid.UUID) -> None:
    """Antes de borrar una conversación: sus videos se van del bucket."""
    try:
        rows = get_supabase().table("messages").select("video_path,video_poster").eq("session_id", str(session_id)).not_.is_("video_path", "null").execute().data or []
    except Exception:
        logger.exception("No se pudieron leer los videos de la conversación")
        return
    for row in rows:
        forget(row)


def history_text(message: dict) -> str:
    """Cómo ve el modelo un video en el historial: lo que se vio, en texto."""
    if not message.get("video_path"):
        return ""
    notes = (message.get("video_notes") or "").strip()
    if not notes:
        return "[video que no se alcanzó a ver]"
    return f"[video de {duration_label(message.get('video_seconds'))}. {notes}]"


def with_urls(messages: list[dict]) -> list[dict]:
    """Cada mensaje con video lleva `video_url` y `video_poster_url` (firmadas)."""
    paths = [p for m in messages for p in (m.get("video_path"), m.get("video_poster")) if p]
    if not paths:
        return messages
    urls: dict[str, str] = {}
    try:
        signed = get_supabase().storage.from_(BUCKET).create_signed_urls(paths, SIGNED_URL_SECONDS)
        urls = {entry.get("path"): entry.get("signedURL") or entry.get("signedUrl") for entry in signed}
    except Exception:
        logger.exception("No se pudieron firmar los videos del chat")
    return [
        {**m, "video_url": urls.get(m["video_path"]), "video_poster_url": urls.get(m.get("video_poster"))} if m.get("video_path") else m
        for m in messages
    ]
