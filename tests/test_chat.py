"""The mobile chat shell is public; the existing API still handles authorization."""

from fastapi.testclient import TestClient

from src.api.app import app


client = TestClient(app)


def test_chat_serves_a_self_hosted_page():
    response = client.get("/chat")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "connect-src 'self'" in response.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    assert 'lang="nb"' in response.text
    assert 'type="password"' in response.text
    assert '/chat/assets/chat.js' in response.text


def test_chat_assets_and_manifest_are_served():
    manifest = client.get("/chat/assets/manifest.webmanifest")
    assert manifest.status_code == 200
    assert manifest.headers["content-type"].startswith("application/manifest+json")
    assert manifest.json()["start_url"] == "/chat"
    assert manifest.json()["display"] == "standalone"
    for icon in manifest.json()["icons"]:
        assert client.get(icon["src"]).status_code == 200
    assert client.get("/chat/assets/chat.js").status_code == 200
    assert client.get("/chat/assets/chat.css").status_code == 200
    assert client.get("/chat/assets/not-an-asset").status_code == 404
