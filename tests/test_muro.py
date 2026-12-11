import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import muro, security


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(security, "SERVICE_API_KEY", None)
    app = FastAPI()
    app.include_router(muro.router)
    return TestClient(app)


def test_no_se_sube_vacio(client):
    assert client.post("/api/muro", json={"text": "   "}).status_code == 422


@pytest.mark.parametrize("path", ["diario/" + "a" * 32 + ".jpg", "muro/../diario/x.jpg", "muro/" + "a" * 32 + ".jpg\n"])
def test_solo_fotos_del_muro(client, path):
    assert client.post("/api/muro", json={"photos": [path]}).status_code == 422


def test_maximo_cuatro_fotos(client):
    assert client.post("/api/muro", json={"photos": ["muro/" + "a" * 32 + ".jpg"] * 5}).status_code == 422


def test_el_dia_es_el_de_mexico():
    # Las 2 a. m. UTC todavía son las 8 p. m. del día anterior en Ciudad de México.
    assert muro._day("2026-12-10T02:00:00+00:00") == "2026-12-09"


def test_pide_la_api_key(client, monkeypatch):
    monkeypatch.setattr(security, "SERVICE_API_KEY", "secreta")
    assert client.get("/api/muro").status_code == 401
