import json

import httpx
import pytest
from fastapi.testclient import TestClient

from service.config import Settings
from service.main import create_app

ARTICLE = "أعلنت وزارة الصحة اليوم عن افتتاح مستشفى جديد في العاصمة يخدم آلاف المرضى سنويا. " * 3


def ok_reply(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/health":
        return httpx.Response(200)
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": " افتتاح مستشفى جديد \n"}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 7},
        },
    )


def make_client(handler, **settings) -> TestClient:
    return TestClient(create_app(Settings(**settings), httpx.MockTransport(handler)))


def test_summarize_returns_clean_summary():
    with make_client(ok_reply) as c:
        r = c.post("/summarize", json={"text": ARTICLE})
    assert r.status_code == 200
    body = r.json()
    assert body["summary"] == "افتتاح مستشفى جديد"
    assert body["completion_tokens"] == 7
    assert body["truncated"] is False
    assert r.headers["X-Request-ID"] == body["request_id"]


def test_model_gets_greedy_request_with_the_article():
    seen = {}

    def handler(request):
        seen["body"] = request.read().decode()
        return ok_reply(request)

    with make_client(handler, model_name="m1") as c:
        c.post("/summarize", json={"text": ARTICLE})
    payload = json.loads(seen["body"])
    assert payload["model"] == "m1"
    assert payload["temperature"] == 0
    assert ARTICLE.strip() in payload["messages"][-1]["content"]


@pytest.mark.parametrize(
    "body",
    [{}, {"text": ""}, {"text": "قصير"}, {"text": "This is an English article. " * 10}, {"text": "1234567890 " * 20}],
)
def test_bad_input_is_rejected(body):
    with make_client(ok_reply) as c:
        assert c.post("/summarize", json=body).status_code == 422


def test_long_article_is_cut():
    with make_client(ok_reply, max_article_chars=60) as c:
        assert c.post("/summarize", json={"text": ARTICLE}).json()["truncated"] is True


def raise_timeout(request):
    raise httpx.ReadTimeout("slow")


def raise_connect(request):
    raise httpx.ConnectError("down")


@pytest.mark.parametrize(
    ("handler", "status"),
    [
        (raise_timeout, 504),
        (raise_connect, 503),
        (lambda r: httpx.Response(500), 502),
        (lambda r: httpx.Response(200, json={"choices": []}), 502),
        (lambda r: httpx.Response(200, text="not json"), 502),
    ],
)
def test_model_failures_become_clear_errors(handler, status):
    with make_client(handler) as c:
        assert c.post("/summarize", json={"text": ARTICLE}).status_code == status


def test_health_follows_the_model_server():
    with make_client(ok_reply) as c:
        assert c.get("/health").status_code == 200
    with make_client(raise_connect) as c:
        assert c.get("/health").status_code == 503


def test_metrics_count_requests_and_tokens():
    with make_client(ok_reply) as c:
        c.post("/summarize", json={"text": ARTICLE})
        text = c.get("/metrics").text
    assert 'summarizer_requests_total{path="/summarize",status="200"}' in text
    assert 'summarizer_tokens_total{kind="completion"}' in text
    assert "summarizer_request_seconds_bucket" in text


def test_article_text_is_never_logged(caplog):
    with caplog.at_level("INFO"), make_client(ok_reply) as c:
        c.post("/summarize", json={"text": ARTICLE})
    assert '"status": 200' in caplog.text
    assert "وزارة" not in caplog.text


def test_long_article_is_cut_by_tokens(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = sorted(set(ARTICLE.split()))
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(["?", *words])}, unk_token="?"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    seen = []

    def handler(request):
        seen.append(json.loads(request.read())["messages"][-1]["content"])
        return ok_reply(request)

    with make_client(handler, tokenizer_path=str(path), max_article_tokens=10) as c:
        assert c.post("/summarize", json={"text": ARTICLE}).json()["truncated"] is True
    with make_client(handler, tokenizer_path=str(path), max_article_tokens=1000) as c:
        assert c.post("/summarize", json={"text": ARTICLE}).json()["truncated"] is False
    assert " ".join(ARTICLE.split()[:10]) in seen[0]
    assert " ".join(ARTICLE.split()[:11]) not in seen[0]
    assert ARTICLE.strip() in seen[1]


def test_missing_tokenizer_file_stops_startup():
    with pytest.raises(FileNotFoundError):
        make_client(ok_reply, tokenizer_path="/no/such/tokenizer.json")
