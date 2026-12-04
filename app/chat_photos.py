"""Fotos en el chat (hasta 4 por mensaje).

Cada foto se guarda en el bucket privado del Refugio (carpeta `chat/`) y el
mensaje guarda sus rutas en `photo_paths`. El biógrafo las ve una sola vez, en
el turno en que llegan (resolución baja: ~250 tokens cada una, en la misma
petición del mensaje); en los turnos siguientes el historial solo dice «[foto]»
o «[3 fotos]» y lo que él respondió.

Los mensajes de antes de las varias fotos tienen solo `photo_path`: se leen igual.
"""

import logging
import mimetypes
import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.agent import CDMX
from app.database import get_supabase
from app.refugio import BUCKET, PHOTO_TYPES, SIGNED_URL_SECONDS, TABLE, _decode_photo, _ensure_bucket, create_moment, remove_photo
from app.security import require_api_key

logger = logging.getLogger("chat_photos")

router = APIRouter()

FOLDER = "chat"
MAX_PHOTOS = 4
MOMENT_TITLE_MAX = 120


class PhotoIn(BaseModel):
    photo_base64: str = Field(max_length=8_000_000)
    photo_type: str = Field(max_length=40)


def paths_of(message: dict) -> list[str]:
    """Las fotos de un mensaje, en orden (también las de antes, con una sola)."""
    paths = message.get("photo_paths") or []
    if not paths and message.get("photo_path"):
        paths = [message["photo_path"]]
    return list(paths)


def history_label(message: dict) -> str:
    n = len(paths_of(message))
    return "" if not n else "[foto]" if n == 1 else f"[{n} fotos]"


def store_all(photos: list[PhotoIn]) -> tuple[list[str], list[tuple[bytes, str]]]:
    """Sube las fotos y devuelve sus rutas y sus bytes (para mandarlas al modelo).
    Si una falla, las que ya subieron se borran: el mensaje no queda a medias."""
    if len(photos) > MAX_PHOTOS:
        raise HTTPException(status_code=422, detail=f"Caben hasta {MAX_PHOTOS} fotos por mensaje.")
    paths: list[str] = []
    data: list[tuple[bytes, str]] = []
    try:
        for photo in photos:
            content, final_type = _decode_photo(photo.photo_base64, photo.photo_type)
            _ensure_bucket()
            path = f"{FOLDER}/{uuid.uuid4().hex}.{PHOTO_TYPES[final_type]}"
            get_supabase().storage.from_(BUCKET).upload(path, content, {"content-type": final_type})
            paths.append(path)
            data.append((content, final_type))
    except Exception:
        forget(paths)
        raise
    return paths, data


def forget(paths: list[str]) -> None:
    for path in paths:
        remove_photo(path)


def load_all(message: dict) -> list[tuple[bytes, str]]:
    """Las fotos de un mensaje pendiente, para reintentar su respuesta. Las que ya no estén, se omiten."""
    photos = []
    for path in paths_of(message):
        try:
            photos.append((get_supabase().storage.from_(BUCKET).download(path), mimetypes.guess_type(path)[0] or "image/jpeg"))
        except Exception:
            logger.exception(f"No se pudo leer la foto {path}")
    return photos


def with_urls(messages: list[dict]) -> list[dict]:
    """Cada mensaje con fotos lleva `photo_urls` (firmadas, en orden) y `photo_saved`
    (si esa foto ya es un momento del Refugio que sigue existiendo)."""
    all_paths = list(dict.fromkeys(p for m in messages for p in paths_of(m)))
    if not all_paths:
        return messages
    urls: dict[str, str] = {}
    try:
        signed = get_supabase().storage.from_(BUCKET).create_signed_urls(all_paths, SIGNED_URL_SECONDS)
        urls = {entry.get("path"): entry.get("signedURL") or entry.get("signedUrl") for entry in signed}
    except Exception:
        logger.exception("No se pudieron firmar las fotos del chat")
    saved_ids = {v for m in messages for v in (_moments(m).values())}
    alive: set[str] = set()
    if saved_ids:
        try:
            alive = {r["id"] for r in get_supabase().table(TABLE).select("id").in_("id", list(saved_ids)).execute().data or []}
        except Exception:
            logger.exception("No se pudieron revisar los momentos guardados desde el chat")
    out = []
    for m in messages:
        paths = paths_of(m)
        if not paths:
            out.append(m)
            continue
        moments = _moments(m)
        out.append({
            **m,
            "photo_urls": [urls.get(p) for p in paths],
            "photo_saved": [moments.get(p) in alive for p in paths],
        })
    return out


def _moments(message: dict) -> dict[str, str]:
    moments = dict(message.get("photo_moments") or {})
    # Antes de las varias fotos, el momento guardado estaba en refugio_item_id.
    if message.get("refugio_item_id") and message.get("photo_path") and message["photo_path"] not in moments:
        moments[message["photo_path"]] = message["refugio_item_id"]
    return moments


def forget_session(session_id: uuid.UUID) -> None:
    """Antes de borrar una conversación: sus fotos se van del bucket. Las que ella
    guardó como momento del Refugio no, porque el momento tiene su propia copia."""
    try:
        rows = get_supabase().table("messages").select("photo_path,photo_paths").eq("session_id", str(session_id)).execute().data or []
    except Exception:
        logger.exception("No se pudieron leer las fotos de la conversación")
        return
    for row in rows:
        forget(paths_of(row))


@router.post("/api/sessions/{session_id}/messages/{message_id}/moment", status_code=201, dependencies=[Depends(require_api_key)])
def save_as_moment(session_id: uuid.UUID, message_id: uuid.UUID, index: int = Query(default=0, ge=0, lt=MAX_PHOTOS)):
    """«Guardar esta foto como momento del Refugio»: la foto `index` del mensaje.
    El momento lleva su propia copia (si se borra la conversación, el momento sigue)."""
    db = get_supabase()
    rows = db.table("messages").select("*").eq("id", str(message_id)).eq("session_id", str(session_id)).execute().data
    paths = paths_of(rows[0]) if rows else []
    if index >= len(paths):
        raise HTTPException(status_code=404, detail="No encontré esa foto.")
    message = rows[0]
    source = paths[index]
    moments = _moments(message)
    if moments.get(source):
        exists = db.table(TABLE).select("id").eq("id", moments[source]).execute().data
        if exists:
            return {"refugio_item_id": moments[source]}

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
    moments[source] = item["id"]
    db.table("messages").update({"photo_moments": moments}).eq("id", str(message_id)).execute()
    return {"refugio_item_id": item["id"]}
