"""Videos en el chat: se ven una sola vez, y después solo queda el texto."""

import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import agent, chat_photos, chat_video, main
from app.agent import Seen

SESSION = str(uuid.uuid4())
PATH = f"chat/video/{'a' * 32}.mp4"


class Query:
    """Lo mínimo de una consulta de Supabase sobre una lista en memoria."""

    def __init__(self, rows):
        self.rows, self.filters, self.change, self.new, self.gone, self.desc, self.top, self.single = rows, [], None, None, False, False, None, False

    def select(self, *_): return self
    def insert(self, row): self.new = row; return self
    def update(self, change): self.change = change; return self
    def delete(self): self.gone = True; return self
    def eq(self, key, value): self.filters.append((key, value)); return self
    def order(self, _key, desc=False): self.desc = desc; return self
    def limit(self, top): self.top = top; return self
    def maybe_single(self): self.single = True; return self

    def execute(self):
        if self.new is not None:
            row = {"id": str(uuid.uuid4()), **self.new}
            self.rows.append(row)
            return SimpleNamespace(data=[row])
        found = [r for r in self.rows if all(r.get(k) == v for k, v in self.filters)]
        if self.change:
            for row in found:
                row.update(self.change)
        if self.gone:
            self.rows[:] = [r for r in self.rows if r not in found]
        found = (found[::-1] if self.desc else found)[: self.top]
        return SimpleNamespace(data=(found[0] if found else None) if self.single else found)


class Bucket:
    def __init__(self):
        self.files, self.size, self.downloads = {PATH: b"video"}, 5, 0

    def info(self, path): return {"size": self.size if path in self.files else None}
    def download(self, path): self.downloads += 1; return self.files[path]
    def remove(self, paths): [self.files.pop(p, None) for p in paths]
    def create_signed_urls(self, paths, _): return [{"path": p, "signedURL": f"https://x/{p}"} for p in paths]


@pytest.fixture
def world(monkeypatch):
    tables = {"messages": [], "chat_sessions": [{"id": SESSION, "user_id": main.DEFAULT_USER_ID, "title": "Nueva conversación", "chat_mode": "mireya"}]}
    bucket = Bucket()
    db = SimpleNamespace(table=lambda name: Query(tables[name]), storage=SimpleNamespace(from_=lambda _: bucket))
    import app.chat_audio, app.refugio
    for module in (main, chat_video, chat_photos, app.chat_audio, app.refugio):
        monkeypatch.setattr(module, "get_supabase", lambda: db)
    monkeypatch.setattr(main, "verify_api_key", lambda _: None)
    main.limiter.enabled = False
    seen, told = [], []

    def watch(_client, data, mime, seconds, text):
        seen.append((data, mime, seconds, text))
        return Seen("Lo que se ve: un perrito corre. Nadie habla.", ([], []), seconds)

    def stream(self, message, photos=None, heard=None, still_wanted=None):
        told.append((message, heard, [p.text for c in self.history for p in c.parts]))
        yield "¡Qué lindo!"

    monkeypatch.setattr(main, "ver_video", watch)
    monkeypatch.setattr(main.CVAgent, "__init__", lambda self, history=None, mode="normal": (setattr(self, "history", history or []), setattr(self, "client", None))[0])
    monkeypatch.setattr(main.CVAgent, "stream_chat", stream)
    from app.security import require_api_key
    main.app.dependency_overrides[require_api_key] = lambda: None
    yield SimpleNamespace(tables=tables, bucket=bucket, seen=seen, told=told, client=TestClient(main.app))
    main.app.dependency_overrides.clear()
    main.limiter.enabled = True


def send(world, **body):
    return world.client.post("/api/chat", json={"session_id": SESSION, **body})


def test_el_video_se_ve_una_vez_y_luego_queda_en_texto(world):
    response = send(world, message="mira", video={"path": PATH, "seconds": 26.4})
    assert "¡Qué lindo!" in response.text
    row = world.tables["messages"][0]
    assert row["video_path"] == PATH and row["video_seconds"] == 26 and "perrito" in row["video_notes"]
    assert world.told[0][1].as_text().startswith("[Te mandó un video de 0:26.")
    send(world, message="¿y qué más?")
    assert len(world.seen) == 1 and world.bucket.downloads == 1
    assert any("video de 0:26" in text and "perrito" in text for text in world.told[1][2])
    shown = world.client.get(f"/api/sessions/{SESSION}/messages").json()[0]
    assert shown["video_url"].endswith(PATH)


def test_pedir_respuesta_no_vuelve_a_gastar_en_verlo(world, monkeypatch):
    def broken(*_): raise RuntimeError("sin cuota")
    good = main.ver_video
    monkeypatch.setattr(main, "ver_video", broken)
    assert "ver tu video" in send(world, video={"path": PATH, "seconds": 10}).text
    assert world.tables["messages"][0]["video_path"] == PATH and PATH in world.bucket.files
    monkeypatch.setattr(main, "ver_video", good)
    send(world, retry=True)
    world.tables["messages"].pop()  # como si la respuesta no se hubiera guardado
    send(world, retry=True)
    assert len(world.seen) == 1


def test_limites(world):
    assert send(world, video={"path": PATH, "seconds": 45}).status_code == 422
    assert PATH not in world.bucket.files
    world.bucket.files[PATH] = b"video"
    assert send(world, video={"path": "momentos/otra.mp4", "seconds": 5}).status_code == 422
    assert send(world, video={"path": PATH, "seconds": 5}, audio={"path": "x", "seconds": 5}).status_code == 422
    world.bucket.size = chat_video.MAX_BYTES + 1
    assert send(world, video={"path": PATH, "seconds": 5}).status_code == 413
    assert world.bucket.downloads == 0 and not world.tables["messages"]


def test_quitar_un_video_no_borra_el_de_un_mensaje(world):
    world.tables["messages"].append({"id": "m", "video_path": PATH})
    world.client.post("/api/chat/video/discard", json={"path": PATH})
    assert PATH in world.bucket.files
    world.tables["messages"].clear()
    world.client.post("/api/chat/video/discard", json={"path": PATH})
    assert PATH not in world.bucket.files


def test_detener_borra_el_mensaje_y_su_video(world):
    world.tables["messages"].append({"id": (mid := str(uuid.uuid4())), "session_id": SESSION, "role": "user", "content": "", "video_path": PATH})
    assert world.client.delete(f"/api/sessions/{SESSION}/messages/{mid}").status_code == 204
    assert PATH not in world.bucket.files


def test_si_el_modelo_barato_no_describe_lo_intenta_el_principal():
    answers = iter(['{"escena": ""}', '{"escena": "Un gato duerme.", "transcripcion": "hola", "canciones": []}'])
    models = []
    def generate_content(model, **_):
        models.append(model)
        return SimpleNamespace(text=next(answers), usage_metadata=None)
    seen = agent.ver_video(SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)), b"v", "video/mp4", 5)
    assert models == [agent.EXTRACTION_MODEL, agent.GENERATION_MODEL]
    assert "Un gato duerme." in seen.transcript and "«hola»" in seen.transcript
