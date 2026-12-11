"""«Nadie me preguntó»: el muro donde Mireya sube lo que anda haciendo, mientras sucede.

A diferencia del diario no es un resumen: cada cosita queda con la hora en que la
subió, lo más nuevo primero. Nada de esto se indexa en Qdrant ni llega a la IA.
"""

import logging
import re
import uuid
from datetime import date, datetime, time
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, HttpUrl

from app.database import get_supabase
from app.diario import CDMX, PhotoIn, _signed_urls
from app.refugio import remove_photo, upload_photo_to
from app.security import require_api_key

logger = logging.getLogger("muro")

router = APIRouter(prefix="/api/muro", dependencies=[Depends(require_api_key)])

TABLE = "wall_posts"
FOLDER = "muro"
MAX_TEXT = 2000
MAX_PHOTOS = 4
# Supabase entrega a lo más 1000 filas por consulta.
BATCH = 1000
# Solo rutas que generó upload_photo_to en la carpeta del muro.
PHOTO_PATH = re.compile(r"muro/[0-9a-f]{32}\.(jpg|png|webp)")


def _day(created_at: str) -> str:
    """El día de Ciudad de México en que se subió."""
    return datetime.fromisoformat(created_at.replace("Z", "+00:00")).astimezone(CDMX).date().isoformat()


def _with_urls(rows: list[dict]) -> list[dict]:
    try:
        urls = _signed_urls([path for row in rows for path in row.get("photos") or []])
    except Exception:
        # Sin fotos el muro se puede leer igual.
        logger.exception("No se pudieron firmar las fotos del muro")
        urls = {}
    return [{**row, "day": _day(row["created_at"]), "photo_urls": [urls.get(path) for path in row.get("photos") or []]} for row in rows]


def _find(post_id: uuid.UUID) -> dict:
    rows = get_supabase().table(TABLE).select("*").eq("id", str(post_id)).execute().data
    if not rows:
        raise HTTPException(status_code=404, detail="Eso ya no está en tu muro.")
    return rows[0]


@router.get("")
def list_posts(
    before: datetime | None = Query(default=None, description="Solo lo anterior a este momento"),
    since: date | None = Query(default=None, description="Todo hasta el inicio de este día, sin importar `limit`"),
    favorites: bool = Query(default=False, description="Solo lo que guardó con la estrella"),
    limit: int = Query(default=40, ge=1, le=100),
):
    """El muro, de lo más nuevo a lo más viejo. `more` avisa si todavía hay más abajo."""
    size = BATCH if since else limit
    query = get_supabase().table(TABLE).select("*")
    if before:
        query = query.lt("created_at", before.isoformat())
    if since:
        query = query.gte("created_at", datetime.combine(since, time.min, CDMX).isoformat())
    if favorites:
        query = query.eq("favorite", True)
    rows = query.order("created_at", desc=True).limit(size if since else size + 1).execute().data or []
    # Con `since` no se sabe si hay más abajo: se averigua al seguir bajando.
    more = True if since else len(rows) > size
    return {"posts": _with_urls(rows[:size]), "more": more}


@router.get("/dias")
def count_by_day():
    """Cuántas cositas hay por día, para el jardín de tulipanes: {"2026-12-09": 5}."""
    days: dict[str, int] = {}
    start = 0
    while True:
        rows = get_supabase().table(TABLE).select("created_at").order("created_at").range(start, start + BATCH - 1).execute().data or []
        for row in rows:
            day = _day(row["created_at"])
            days[day] = days.get(day, 0) + 1
        if len(rows) < BATCH:
            return days
        start += BATCH


@router.post("/fotos", status_code=201)
def upload(body: PhotoIn):
    return {"path": upload_photo_to(FOLDER, body.photo_base64, body.photo_type)}


class SongIn(BaseModel):
    type: Literal["song"]
    spotify_id: str = Field(pattern=r"^[A-Za-z0-9]{22}$")
    title: str = Field(min_length=1, max_length=300)
    artist: str = Field(default="", max_length=500)
    cover_url: str | None = Field(default=None, pattern=r"^https://", max_length=500)


class SeriesIn(BaseModel):
    type: Literal["series"]
    tmdb_id: int = Field(gt=0)
    title: str = Field(min_length=1, max_length=300)
    detail: str = Field(default="", max_length=60)
    poster_url: str | None = Field(default=None, pattern=r"^https://", max_length=500)


class LinkIn(BaseModel):
    type: Literal["link"]
    url: HttpUrl


# Lo que puede acompañar a una cosita: una canción, una serie o un enlace.
Extra = Annotated[SongIn | SeriesIn | LinkIn, Field(discriminator="type")]
# El dibujito de la tarjeta; sin elegir, la página le pone uno.
Doodle = Literal["gato", "mono", "corazon", "brillos", "tulipan", "ninguno"]


class PostIn(BaseModel):
    text: str = Field(default="", max_length=MAX_TEXT)
    photos: list[str] = Field(default_factory=list, max_length=MAX_PHOTOS)
    extra: Extra | None = None


class PostPatch(BaseModel):
    """Solo se cambia lo que venga."""
    text: str | None = Field(default=None, max_length=MAX_TEXT)
    favorite: bool | None = None
    doodle: Doodle | None = None


@router.post("", status_code=201)
def add_post(body: PostIn):
    text = body.text.strip()
    if not text and not body.photos and not body.extra:
        raise HTTPException(status_code=422, detail="Escribe algo o pon una foto.")
    if not all(PHOTO_PATH.fullmatch(path) for path in body.photos):
        raise HTTPException(status_code=422, detail="Esa foto no es de tu muro.")
    values: dict = {"text": text, "photos": body.photos}
    if body.extra:
        values["extra"] = body.extra.model_dump(mode="json")
    row = get_supabase().table(TABLE).insert(values).execute().data[0]
    return _with_urls([row])[0]


@router.patch("/{post_id}")
def edit_post(post_id: uuid.UUID, body: PostPatch):
    """El texto, la estrella o el dibujito: la hora y lo demás son los del momento en que lo subió."""
    post = _find(post_id)
    values = {key: value for key, value in body.model_dump().items() if value is not None}
    if not values:
        return _with_urls([post])[0]
    if "text" in values:
        values["text"] = values["text"].strip()
        if not values["text"] and not post.get("photos") and not post.get("extra"):
            raise HTTPException(status_code=422, detail="Escribe algo, o mejor quítalo del muro.")
    rows = get_supabase().table(TABLE).update(values).eq("id", str(post_id)).execute().data
    if not rows:
        raise HTTPException(status_code=404, detail="Eso ya no está en tu muro.")
    return _with_urls(rows)[0]


@router.delete("/{post_id}", status_code=204)
def delete_post(post_id: uuid.UUID):
    post = _find(post_id)
    get_supabase().table(TABLE).delete().eq("id", str(post_id)).execute()
    for path in post.get("photos") or []:
        remove_photo(path)
