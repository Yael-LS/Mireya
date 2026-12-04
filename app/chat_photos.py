"""Fotos en el chat.

La foto se guarda en el bucket privado del Refugio (carpeta `chat/`) y el
mensaje solo guarda su ruta. El biógrafo la ve una sola vez, en el turno en que
llega (con resolución baja: ~250 tokens, la misma petición del mensaje); en los
turnos siguientes el historial solo dice «[foto]» y lo que él respondió.
"""

import logging
import mimetypes
import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException

from app.agent import CDMX
from app.database import get_supabase
from app.refugio import BUCKET, PHOTO_TYPES, SIGNED_URL_SECONDS, _decode_photo, _ensure_bucket, create_moment, remove_photo
from app.security import require_api_key

logger = logging.getLogger("chat_photos")

router = APIRouter()

FOLDER = "chat"
MOMENT_TITLE_MAX = 120


def store(photo_base64: str, photo_type: str) -> tuple[str, bytes, str]:
    """Sube la foto y devuelve su ruta, sus bytes y su tipo (para mandarla al modelo)."""
    data, final_type = _decode_photo(photo_base64, photo_type)
    _ensure_bucket()
    path = f"{FOLDER}/{uuid.uuid4().hex}.{PHOTO_TYPES[final_type]}"
    get_supabase().storage.from_(BUCKET).upload(path, data, {"content-type": final_type})
    return path, data, final_type


def load(path: str) -> tuple[bytes, str] | None:
    """La foto de un mensaje pendiente, para reintentar su respuesta. Si ya no está, sin foto."""
    try:
        data = get_supabase().storage.from_(BUCKET).download(path)
    except Exception:
        logger.exception(f"No se pudo leer la foto {path}")
        return None
    return data, mimetypes.guess_type(path)[0] or "image/jpeg"


def with_urls(messages: list[dict]) -> list[dict]:
    paths = list(dict.fromkeys(m["photo_path"] for m in messages if m.get("photo_path")))
    urls: dict[str, str] = {}
    if paths:
        try:
            signed = get_supabase().storage.from_(BUCKET).create_signed_urls(paths, SIGNED_URL_SECONDS)
            urls = {entry.get("path"): entry.get("signedURL") or entry.get("signedUrl") for entry in signed}
        except Exception:
            logger.exception("No se pudieron firmar las fotos del chat")
    return [{**m, "photo_url": urls.get(m.get("photo_path"))} if m.get("photo_path") else m for m in messages]


def forget_session(session_id: uuid.UUID) -> None:
    """Antes de borrar una conversación: sus fotos se van del bucket. Las que ella
    guardó como momento del Refugio no, porque el momento tiene su propia copia."""
    try:
        rows = get_supabase().table("messages").select("photo_path").eq("session_id", str(session_id)).execute().data or []
    except Exception:
        logger.exception("No se pudieron leer las fotos de la conversación")
        return
    for row in rows:
        remove_photo(row.get("photo_path"))


@router.post("/api/sessions/{session_id}/messages/{message_id}/moment", status_code=201, dependencies=[Depends(require_api_key)])
def save_as_moment(session_id: uuid.UUID, message_id: uuid.UUID):
    """«Guardarla como momento del Refugio»: el momento lleva su propia copia de la
    foto (si después se borra la conversación, el momento sigue)."""
    db = get_supabase()
    rows = db.table("messages").select("*").eq("id", str(message_id)).eq("session_id", str(session_id)).execute().data
    if not rows or not rows[0].get("photo_path"):
        raise HTTPException(status_code=404, detail="No encontré esa foto.")
    message = rows[0]
    if message.get("refugio_item_id"):
        return {"refugio_item_id": message["refugio_item_id"]}

    source = message["photo_path"]
    copy = f"momentos/{uuid.uuid4().hex}.{source.rsplit('.', 1)[-1]}"
    try:
        db.storage.from_(BUCKET).copy(source, copy)
    except Exception:
        logger.exception("No se pudo copiar la foto al Refugio")
        raise HTTPException(status_code=502, detail="No se pudo guardar la foto en tu Refugio. Intenta otra vez.")

    text = " ".join((message.get("content") or "").split())
    title = text if len(text) <= MOMENT_TITLE_MAX else text[: MOMENT_TITLE_MAX - 1] + "…"
    day = datetime.fromisoformat(message["created_at"].replace("Z", "+00:00")).astimezone(CDMX).date().isoformat()
    try:
        item = create_moment(title or "una foto del chat", None, day, copy)
    except Exception:
        remove_photo(copy)
        raise
    db.table("messages").update({"refugio_item_id": item["id"]}).eq("id", str(message_id)).execute()
    return {"refugio_item_id": item["id"]}
