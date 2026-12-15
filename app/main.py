import os
import re
import time
import uuid
import logging
import json
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal, Union, List

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app import chat_audio, chat_photos, chat_video
from app.acompana import router as acompana_router
from app.agent import CVAgent, Heard, STREAM_RESET, Seen, escuchar_audio, ver_video
from app.database import get_supabase
from app.diario import router as diario_router
from app.diario_lock import router as diario_lock_router
from app.ideas import router as ideas_router
from app.muro import router as muro_router
from app.recuerdos import check_happened_on, clean_caption, read_memory, remove_photo, router as recuerdos_router, upload_photo
from app.profile_photo import router as profile_photo_router
from app.refugio_lock import router as refugio_lock_router
from app.refugio import classify_memory, router as refugio_router
from app.retrieval import index_cv, ingest_memory
from app.vectorstore import point_id
from app.security import limiter, require_api_key, verify_api_key
from google.genai import types

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("main")


class _SkipHealthChecks(logging.Filter):
    """Render consulta /health cada pocos segundos; esas líneas tapan los logs útiles."""

    def filter(self, record: logging.LogRecord) -> bool:
        path = record.args[2] if isinstance(record.args, tuple) and len(record.args) > 2 else ""
        return path != "/health"


logging.getLogger("uvicorn.access").addFilter(_SkipHealthChecks())

MAX_HISTORY_MESSAGES = 10
MAX_MESSAGE_LENGTH = 2000
DEFAULT_USER_ID = os.getenv("DEFAULT_USER_ID", "default")

# Deteccion de patrones comunes de prompt injection para trazabilidad
SUSPICIOUS_PATTERNS = re.compile(
    r"(ignore (previous|all) instructions|olvida (tus |las )?instrucciones"
    r"|system prompt|actúa como|act as|you are now|eres ahora)",
    re.IGNORECASE,
)


# Inicializacion de la aplicacion e indexacion de documentos al arrancar
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Indexando CV en Qdrant...")
    try:
        n = index_cv("data/mireya_profile.md")
        logger.info(f"CV indexado correctamente: {n} chunks.")
    except Exception:
        # Ej. cuota de embeddings agotada por reinicios seguidos: los chunks del
        # arranque anterior siguen en Qdrant, así que el servicio puede responder.
        logger.exception("No se pudo reindexar el perfil; se usa lo que ya está en Qdrant")
    if not os.getenv("SERVICE_API_KEY"):
        logger.warning("SERVICE_API_KEY no está definida: la API queda abierta para cualquiera con la URL.")
    yield


app = FastAPI(title="CV Agent - Open Responses API", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.include_router(refugio_lock_router)
app.include_router(refugio_router)
app.include_router(ideas_router)
app.include_router(diario_router)
app.include_router(diario_lock_router)
app.include_router(muro_router)
app.include_router(profile_photo_router)
app.include_router(recuerdos_router)
app.include_router(acompana_router)
app.include_router(chat_photos.router)
app.include_router(chat_audio.router)
app.include_router(chat_video.router)

# Por defecto acepta clientes web; en producción se puede restringir con CORS_ORIGINS.
cors_origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Schemas para la especificacion Open Responses adaptada
class ContentPart(BaseModel):
    type: str = "input_text"
    text: str = ""


class InputMessage(BaseModel):
    role: Literal["user", "assistant"]
    type: str = "message"
    content: Union[str, List[ContentPart]]


class ResponsesRequest(BaseModel):
    model: str = "cv-agent"
    instructions: str | None = None
    input: Union[str, List[InputMessage]]
    stream: bool = False
    store: bool = False


class OutputTextContent(BaseModel):
    type: Literal["output_text"] = "output_text"
    text: str


class OutputItem(BaseModel):
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    status: Literal["completed"] = "completed"
    content: list[OutputTextContent]


class ResponsesResponse(BaseModel):
    id: str
    object: Literal["response"] = "response"
    model: str
    created_at: int
    status: Literal["completed"] = "completed"
    output: list[OutputItem]


class CreateSessionRequest(BaseModel):
    title: str | None = None
    # Quién escribe: "mireya" o "invitado" ("normal" = las de antes, como invitado).
    # "nostalgia": Mireya, desde un momento del Refugio.
    mode: Literal["normal", "invitado", "mireya", "nostalgia"] = "normal"


class RenameSessionRequest(BaseModel):
    title: str


class ChatRequest(BaseModel):
    session_id: uuid.UUID
    message: str = ""
    stream: bool = True
    # Responder el último mensaje ya guardado que se quedó sin respuesta, sin
    # que ella tenga que volver a escribirlo.
    retry: bool = False
    # Hasta 4 fotos (ya reducidas en el celular); el mensaje puede ser solo fotos.
    photos: list[chat_photos.PhotoIn] = Field(default_factory=list, max_length=chat_photos.MAX_PHOTOS)
    # Una sola foto, como la mandaba el chat antes de las varias fotos.
    photo_base64: str | None = Field(default=None, max_length=8_000_000)
    photo_type: str | None = Field(default=None, max_length=40)
    # Un audio (hasta 5 min) que el celular ya subió directo al bucket.
    audio: chat_audio.AudioIn | None = None
    # Un video (hasta 30 s), ya comprimido y subido por el celular. Va sin fotos ni audio.
    video: chat_video.VideoIn | None = None


class IngestRequest(BaseModel):
    text: str
    # Foto opcional del recuerdo; no se vectoriza.
    photo_base64: str | None = None
    photo_type: str | None = None
    photo_caption: str | None = None
    # Cuándo pasó, si no fue hoy; no se vectoriza.
    happened_on: date | None = None


def _extract_text_from_content(content: Union[str, List[ContentPart]]) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part.text for part in content if hasattr(part, "text"))
    return ""


def _session_or_404(session_id: uuid.UUID) -> dict:
    result = (
        get_supabase().table("chat_sessions")
        .select("*")
        .eq("id", str(session_id))
        .eq("user_id", DEFAULT_USER_ID)
        .maybe_single()
        .execute()
    )
    if not result.data:
        raise HTTPException(status_code=404, detail="La conversación no existe.")
    return result.data


def _history_for_session(session_id: uuid.UUID) -> list[types.Content]:
    """Devuelve solo la ventana reciente, en orden cronológico, para Gemini."""
    result = (
        get_supabase().table("messages")
        .select("role,content,created_at,photo_path,photo_paths,audio_path,audio_seconds,audio_transcript,video_path,video_seconds,video_notes")
        .eq("session_id", str(session_id))
        .order("created_at", desc=True)
        .limit(MAX_HISTORY_MESSAGES)
        .execute()
    )
    rows = list(reversed(result.data or []))
    # Las fotos solo las ve el modelo en su turno; después quedan como «[foto]» o «[3 fotos]».
    # Los audios, como lo que se dijo en ellos; los videos, como lo que se vio.
    return [
        types.Content(
            role="model" if row["role"] == "assistant" else "user",
            parts=[types.Part(text=" ".join(t for t in [chat_photos.history_label(row), chat_audio.history_text(row), chat_video.history_text(row), row["content"]] if t))],
        )
        for row in rows
    ]


@app.post("/api/sessions", status_code=201, dependencies=[Depends(require_api_key)])
def create_session(body: CreateSessionRequest):
    title = (body.title or "Nueva conversación").strip()[:100] or "Nueva conversación"
    row = {"title": title, "user_id": DEFAULT_USER_ID}
    # Solo se escribe chat_mode cuando no es el valor por defecto, así las
    # conversaciones normales funcionan aunque la migración no haya corrido.
    if body.mode != "normal":
        row["chat_mode"] = body.mode
    result = get_supabase().table("chat_sessions").insert(row).execute()
    return result.data[0]


@app.get("/api/sessions", dependencies=[Depends(require_api_key)])
def list_sessions():
    result = (
        get_supabase().table("chat_sessions")
        .select("id,title,created_at,updated_at,chat_mode")
        .eq("user_id", DEFAULT_USER_ID)
        .order("updated_at", desc=True)
        .execute()
    )
    return result.data or []


@app.get("/api/sessions/{session_id}/messages", dependencies=[Depends(require_api_key)])
def get_session_messages(session_id: uuid.UUID):
    _session_or_404(session_id)
    result = (
        get_supabase().table("messages")
        .select("*")
        .eq("session_id", str(session_id))
        .order("created_at")
        .execute()
    )
    return chat_video.with_urls(chat_audio.with_urls(chat_photos.with_urls(result.data or [])))


class ReactionRequest(BaseModel):
    hearted: bool


@app.patch("/api/sessions/{session_id}/messages/{message_id}", dependencies=[Depends(require_api_key)])
def react_to_message(session_id: uuid.UUID, message_id: uuid.UUID, body: ReactionRequest):
    """Reacción con corazón a un mensaje (como en WhatsApp)."""
    _session_or_404(session_id)
    result = (
        get_supabase().table("messages")
        .update({"hearted": body.hearted})
        .eq("id", str(message_id))
        .eq("session_id", str(session_id))
        .execute()
    )
    if not result.data:
        raise HTTPException(status_code=404, detail="No encontré ese mensaje.")
    return result.data[0]


@app.delete("/api/sessions/{session_id}/messages/{message_id}", status_code=204, dependencies=[Depends(require_api_key)])
def withdraw_message(session_id: uuid.UUID, message_id: uuid.UUID):
    """«Detener»: quita su último mensaje mientras todavía no tiene respuesta, para
    que lo corrija y lo vuelva a mandar. Si la respuesta ya llegó, no se toca."""
    _session_or_404(session_id)
    db = get_supabase()
    last = (
        db.table("messages").select("*").eq("session_id", str(session_id))
        .order("created_at", desc=True).limit(1).execute().data
    )
    if not last or last[0]["id"] != str(message_id) or last[0]["role"] != "user":
        raise HTTPException(status_code=409, detail="Ese mensaje ya tiene respuesta.")
    message = last[0]
    db.table("messages").delete().eq("id", str(message_id)).execute()
    # Sus fotos y su audio se van del bucket (lo que guardó como momento tiene su copia).
    chat_photos.forget(chat_photos.paths_of(message))
    chat_audio.forget(message.get("audio_path"))
    chat_video.forget(message)
    left = db.table("messages").select("id").eq("session_id", str(session_id)).limit(1).execute().data
    if not left:
        db.table("chat_sessions").update({"title": "Nueva conversación"}).eq("id", str(session_id)).execute()


def _still_waiting(message_id: str) -> bool:
    """¿Su mensaje sigue ahí? Si lo detuvo, ya no se gasta cuota en responderlo."""
    try:
        return bool(get_supabase().table("messages").select("id").eq("id", message_id).execute().data)
    except Exception:
        logger.exception("No se pudo revisar si el mensaje sigue pendiente")
        return True


@app.patch("/api/sessions/{session_id}", dependencies=[Depends(require_api_key)])
def rename_session(session_id: uuid.UUID, body: RenameSessionRequest):
    _session_or_404(session_id)
    title = body.title.strip()[:100]
    if not title:
        raise HTTPException(status_code=422, detail="El título no puede estar vacío.")
    result = get_supabase().table("chat_sessions").update({"title": title}).eq("id", str(session_id)).execute()
    return result.data[0]


@app.delete("/api/sessions/{session_id}", status_code=204, dependencies=[Depends(require_api_key)])
def delete_session(session_id: uuid.UUID):
    _session_or_404(session_id)
    chat_photos.forget_session(session_id)
    chat_audio.forget_session(session_id)
    chat_video.forget_session(session_id)
    get_supabase().table("chat_sessions").delete().eq("id", str(session_id)).execute()


@app.post("/api/ingest", status_code=201)
@limiter.limit("10/minute")
def ingest(request: Request, body: IngestRequest, authorization: str | None = Header(default=None)):
    verify_api_key(authorization)
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="El recuerdo no puede estar vacío.")
    if len(text) > 10_000:
        raise HTTPException(status_code=400, detail="El recuerdo excede 10,000 caracteres.")
    happened_on = check_happened_on(body.happened_on)
    # La foto se sube antes: si no es válida, el recuerdo no se guarda a medias.
    extra: dict = {"happened_on": happened_on.isoformat()} if happened_on else {}
    if body.photo_base64:
        extra["photo_path"] = upload_photo(body.photo_base64, body.photo_type or "")
        if clean_caption(body.photo_caption):
            extra["photo_caption"] = clean_caption(body.photo_caption)
    try:
        chunk_ids = ingest_memory(text, extra)
    except Exception:
        logger.exception("Error al ingestar recuerdo")
        remove_photo(extra.get("photo_path"))
        raise HTTPException(status_code=500, detail="No se pudo guardar el recuerdo en el RAG.")

    # El recuerdo ya quedó guardado; si además le hace bien, también llega al Refugio.
    added, suggestions = classify_memory(text, chunk_ids[0] if chunk_ids else None)
    memory = None
    try:
        # Mismo formato que GET /api/recuerdos, para mostrarlo sin recargar la lista.
        memory = read_memory(point_id(chunk_ids[0]))
    except Exception:
        logger.exception("Recuerdo guardado, pero no se pudo leer de vuelta")
    return {"ok": True, "chunks": len(chunk_ids), "memory": memory, "refugio": added, "refugio_suggestions": suggestions}


@app.post("/api/chat")
@limiter.limit("20/minute")
def chat_with_persistence(
    request: Request,
    body: ChatRequest,
    authorization: str | None = Header(default=None),
):
    verify_api_key(authorization)
    session = _session_or_404(body.session_id)
    db = get_supabase()

    if body.retry:
        last = (
            db.table("messages").select("*").eq("session_id", str(body.session_id))
            .order("created_at", desc=True).limit(1).execute().data
        )
        if not last or last[0]["role"] != "user":
            raise HTTPException(status_code=409, detail="Esta conversación no tiene mensajes pendientes de respuesta.")
        user_row = last[0]
        user_message = user_row["content"]
        photos = chat_photos.load_all(user_row)
        audio = None
        if user_row.get("audio_path"):
            if user_row.get("audio_transcript") is not None:
                # Ya se había escuchado: no se gasta otra vez en transcribirlo.
                audio = Heard(user_row["audio_transcript"], None, user_row.get("audio_seconds") or 0)
            else:
                data, mime = chat_audio.load(user_row["audio_path"])
                audio = (data, mime, user_row.get("audio_seconds") or 0)
        video = None
        if user_row.get("video_path"):
            if user_row.get("video_notes"):
                # Ya se había visto: no se gasta otra vez.
                video = Seen(user_row["video_notes"], None, user_row.get("video_seconds") or 0)
            else:
                data, mime = chat_video.load(user_row["video_path"])
                video = (data, mime, user_row.get("video_seconds") or 0)
        logger.info(f"[reintento] respondiendo mensaje pendiente {user_row['id']}")
    else:
        user_message = body.message.strip()
        incoming = list(body.photos)
        if body.photo_base64 and not incoming:
            incoming = [chat_photos.PhotoIn(photo_base64=body.photo_base64, photo_type=body.photo_type or "")]
        if body.video and (incoming or body.audio):
            raise HTTPException(status_code=422, detail="El video va en su propio mensaje, sin fotos ni audio.")
        if not user_message and not incoming and not body.audio and not body.video:
            raise HTTPException(status_code=422, detail="El mensaje no puede estar vacío.")
        if len(user_message) > MAX_MESSAGE_LENGTH:
            raise HTTPException(status_code=400, detail=f"Mensaje demasiado largo (máx {MAX_MESSAGE_LENGTH} caracteres)")
        if SUSPICIOUS_PATTERNS.search(user_message):
            logger.warning(f"[posible_injection] mensaje sospechoso recibido: {user_message[:200]!r}")
        row = {"session_id": str(body.session_id), "role": "user", "content": user_message}
        photos = []
        audio = None
        if body.audio:
            data, mime, seconds = chat_audio.check(body.audio)
            audio = (data, mime, seconds)
            row["audio_path"], row["audio_seconds"] = body.audio.path, seconds
        video = None
        if body.video:
            video = chat_video.check(body.video)
            row["video_path"], row["video_seconds"] = body.video.path, video[2]
            row["video_poster"] = chat_video.store_poster(body.video)
        try:
            if incoming:
                row["photo_paths"], photos = chat_photos.store_all(incoming)
            user_row = db.table("messages").insert(row).execute().data[0]
        except Exception:
            chat_photos.forget(row.get("photo_paths") or [])
            chat_audio.forget(row.get("audio_path"))
            chat_video.forget(row)
            raise
        if session["title"] == "Nueva conversación":
            fallback = "Un video" if video else "Un audio" if audio and not photos else "Una foto" if len(photos) == 1 else f"{len(photos)} fotos"
            db.table("chat_sessions").update({"title": user_message[:80] or fallback}).eq("id", str(body.session_id)).execute()

    # La consulta se realiza DESPUÉS de persistir el mensaje actual: Gemini ve
    # únicamente los últimos N mensajes de esta sesión, nunca todo Supabase.
    agent = CVAgent(history=_history_for_session(body.session_id)[:-1], mode=session.get("chat_mode") or "normal")

    def listen() -> Heard | None:
        """Escucha el audio o ve el video del mensaje (si no se había hecho) y guarda lo que dice."""
        if isinstance(video, tuple):
            seen = ver_video(agent.client, *video, user_message)
            db.table("messages").update({"video_notes": seen.transcript}).eq("id", user_row["id"]).execute()
            return seen
        if video:
            return video
        if not isinstance(audio, tuple):
            return audio
        data, mime, seconds = audio
        heard = escuchar_audio(agent.client, data, mime, seconds, user_message)
        db.table("messages").update({"audio_transcript": heard.transcript}).eq("id", user_row["id"]).execute()
        return heard

    response_id = f"resp_{uuid.uuid4().hex}"
    created_at = int(time.time())

    if not body.stream:
        try:
            answer = agent.chat(user_message, photos, listen())
            db.table("messages").insert({"session_id": str(body.session_id), "role": "assistant", "content": answer}).execute()
            return ResponsesResponse(id=response_id, model="mireya-ai", created_at=created_at, status="completed", output=[OutputItem(content=[OutputTextContent(text=answer)])])
        except Exception:
            logger.exception("Error generando respuesta del agente")
            raise HTTPException(status_code=500, detail="Error interno generando la respuesta")

    def sse_event(event: str, payload: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def stream_events():
        # Los ids de los mensajes viajan en el stream para poder reaccionar a ellos sin recargar.
        yield sse_event("response.created", {"type": "response.created", "user_message_id": user_row["id"], "photo_urls": chat_photos.with_urls([user_row])[0].get("photo_urls"), "response": {"id": response_id, "object": "response", "model": "mireya-ai", "created_at": created_at, "status": "in_progress"}})
        parts: list[str] = []
        still_waiting = lambda: _still_waiting(user_row["id"])
        try:
            heard = listen()
        except Exception:
            logger.exception("No se pudo escuchar el audio o ver el video")
            what = "ver tu video" if video else "escuchar tu audio"
            yield sse_event("error", {"type": "error", "message": f"No alcancé a {what}. Ya está guardado: pide la respuesta otra vez en un ratito."})
            return
        try:
            for text in agent.stream_chat(user_message, photos, heard, still_waiting):
                if text is STREAM_RESET:
                    # La respuesta se cortó y vuelve a empezar: el frontend borra lo parcial.
                    parts.clear()
                    yield sse_event("response.output_text.reset", {"type": "response.output_text.reset", "response_id": response_id})
                    continue
                parts.append(text)
                yield sse_event("response.output_text.delta", {"type": "response.output_text.delta", "response_id": response_id, "delta": text})
            answer = "".join(parts)
            message_id = None
            if answer and still_waiting():
                message_id = db.table("messages").insert({"session_id": str(body.session_id), "role": "assistant", "content": answer}).execute().data[0]["id"]
            yield sse_event("response.completed", {"type": "response.completed", "message_id": message_id, "response": {"id": response_id, "object": "response", "model": "mireya-ai", "created_at": created_at, "status": "completed"}})
        except Exception:
            logger.exception("Error durante el streaming del agente")
            yield sse_event("error", {"type": "error", "message": "Error interno generando la respuesta"})

    return StreamingResponse(stream_events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"})


# Endpoint de respuestas de la API
@app.post("/v1/responses")
@limiter.limit("20/minute")
async def create_response(
    request: Request,
    authorization: str | None = Header(default=None),
):
    verify_api_key(authorization)

    raw_body = await request.body()
    logger.info(f"=== PAYLOAD RECIBIDO ===\n{raw_body.decode('utf-8', errors='ignore')}\n========================")

    try:
        body = ResponsesRequest.model_validate_json(raw_body)
    except Exception as e:
        logger.error(f"Error de validacion Pydantic: {e}")
        raise HTTPException(status_code=422, detail=str(e))

    agent = CVAgent()

    if isinstance(body.input, str):
        user_message = body.input
    else:
        if not body.input:
            raise HTTPException(status_code=400, detail="input no puede ser una lista vacia")

        trimmed_input = body.input[-MAX_HISTORY_MESSAGES:]

        for msg in trimmed_input[:-1]:
            role = "model" if msg.role == "assistant" else "user"
            msg_text = _extract_text_from_content(msg.content)
            agent.history.append(types.Content(role=role, parts=[types.Part(text=msg_text)]))

        if trimmed_input[-1].role != "user":
            raise HTTPException(status_code=400, detail="El ultimo mensaje de 'input' debe ser del usuario")
        user_message = _extract_text_from_content(trimmed_input[-1].content)

    if len(user_message) > MAX_MESSAGE_LENGTH:
        raise HTTPException(status_code=400, detail=f"Mensaje demasiado largo (máx {MAX_MESSAGE_LENGTH} caracteres)")

    if SUSPICIOUS_PATTERNS.search(user_message):
        logger.warning(f"[posible_injection] mensaje sospechoso recibido: {user_message[:200]!r}")

    response_id = f"resp_{uuid.uuid4().hex}"
    created_at = int(time.time())

    if body.stream:
        def sse_event(event: str, payload: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        def stream_events():
            yield sse_event("response.created", {
                "type": "response.created", "response": {"id": response_id, "object": "response", "model": body.model, "created_at": created_at, "status": "in_progress"},
            })
            try:
                for text in agent.stream_chat(user_message):
                    if text is STREAM_RESET:
                        yield sse_event("response.output_text.reset", {"type": "response.output_text.reset", "response_id": response_id})
                        continue
                    yield sse_event("response.output_text.delta", {
                        "type": "response.output_text.delta", "response_id": response_id, "delta": text,
                    })
                yield sse_event("response.completed", {
                    "type": "response.completed", "response": {"id": response_id, "object": "response", "model": body.model, "created_at": created_at, "status": "completed"},
                })
            except Exception:
                logger.exception("Error durante el streaming del agente")
                yield sse_event("error", {"type": "error", "message": "Error interno generando la respuesta"})

        return StreamingResponse(
            stream_events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    try:
        answer_text = agent.chat(user_message)
    except Exception:
        logger.exception("Error generando respuesta del agente")
        raise HTTPException(status_code=500, detail="Error interno generando la respuesta")

    return ResponsesResponse(
        id=response_id,
        model=body.model,
        created_at=created_at,
        status="completed",
        output=[
            OutputItem(
                type="message",
                role="assistant",
                status="completed",
                content=[OutputTextContent(text=answer_text)],
            ),
        ],
    )


# Health check del servicio
@app.get("/health")
@app.head("/health")
def health():
    return {"status": "ok"}
