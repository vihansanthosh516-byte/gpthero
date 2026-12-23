"""The publik backend of llm_provider, offline, against the mock publik API (tests/mock_publik.py).

No Ollama, no detector model and no network: the mock runs on 127.0.0.1 in this process.
"""
import json
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mock_publik  # noqa: E402

KEY = "pk_test_" + "a1" * 16  # never a real key


@pytest.fixture(scope="module")
def mock():
    server, base = mock_publik.start(port=0)
    yield base
    server.shutdown()


@pytest.fixture()
def publik(mock, monkeypatch):
    """llm_provider in publik mode, with KEY as the key of the current request and a signed-in install."""
    import llm_provider as lp

    mock_publik.reset()
    with mock_publik.LOCK:
        mock_publik.STATE["installs"]["0" * 36] = {"key": KEY, "claimed": True, "created": 0}
        mock_publik.STATE["keys"][KEY] = "0" * 36
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("LITMUS_LLM_BACKEND", "publik")
    monkeypatch.setenv("LITMUS_PUBLIK_API", mock + "/api/v1")
    monkeypatch.delenv("LITMUS_PUBLIK_MODEL", raising=False)
    token = lp.set_request_key(KEY)
    yield lp
    lp.reset_request_key(token)


def mode(**kw):
    with mock_publik.LOCK:
        mock_publik.STATE["mode"].update(kw)


def last_chat():
    with mock_publik.LOCK:
        return dict(mock_publik.STATE["last_chat"] or {}), mock_publik.STATE["last_auth"]


SCHEMA = {"type": "object", "properties": {"score": {"type": "integer"}, "why": {"type": "string"}},
          "required": ["score", "why"]}


def test_backend_default_and_model_mapping(publik, monkeypatch):
    assert publik.backend() == "publik"
    assert publik.default_model() == "publik-fast"
    assert publik.publik_model("qwen2.5:7b") == "publik-fast"
    assert publik.publik_model("qwen2.5:3b") == "publik-fast"
    assert publik.publik_model("publik-balanced") == "publik-balanced"
    monkeypatch.setenv("LITMUS_PUBLIK_MODEL", "publik-balanced")
    assert publik.publik_model("qwen2.5:7b") == "publik-balanced"
    monkeypatch.setenv("LITMUS_LLM_BACKEND", "ollama")
    assert publik.backend() == "ollama" and publik.default_model() == "qwen2.5:7b"


def test_plain(publik):
    r = publik.chat([{"role": "user", "content": "hi"}], model="qwen2.5:7b", options={"num_predict": 40, "num_ctx": 8192})
    assert r.content == mock_publik.CHAT_TEXT
    assert r.prompt_tokens == 20 and r.output_tokens == 9
    req, auth = last_chat()
    assert req["model"] == "publik-fast" and req["stream"] is False and req["max_tokens"] == 40 + 4096
    assert auth == "pk_test_"


def test_json_schema(publik):
    r = publik.chat([{"role": "user", "content": "rate"}], json_schema=SCHEMA)
    assert r.data == {"score": 7, "why": "mock"}
    req, _ = last_chat()
    assert req["response_format"] == "json_schema" and req["temperature"] == 0


def test_json_schema_refused_falls_back_to_json_object(publik):
    mode(json_schema="refuse")
    r = publik.chat([{"role": "system", "content": "You rate texts."}, {"role": "user", "content": "rate"}],
                    json_schema=SCHEMA)
    assert r.data == {"score": 7, "why": "mock"}
    req, _ = last_chat()
    assert req["response_format"] == "json_object"
    assert req["system"].startswith("You rate texts.") and "JSON schema" in req["system"]


def test_json_mode_without_schema_and_the_schema_check(publik):
    r = publik.chat([{"role": "user", "content": "rate"}], json_schema="json")
    assert r.data == {"ok": True}
    req, _ = last_chat()
    assert req["response_format"] == "json_object"
    assert publik._schema_errors({"ok": True}, SCHEMA) == ["$.score: missing", "$.why: missing"]
    assert publik._schema_errors({"score": "7", "why": "x"}, SCHEMA) == ["$.score: expected integer"]
    assert publik._schema_errors({"score": 7, "why": "x"}, SCHEMA) == []
    nested = {"type": "object", "properties": {"items": {"type": "array", "items": {
        "type": "object", "properties": {"kind": {"enum": ["a", "b"]}}, "required": ["kind"]}}}, "required": ["items"]}
    assert publik._schema_errors({"items": [{"kind": "a"}, {"kind": "c"}, {}]}, nested) == [
        "$.items[1].kind: not one of the allowed values", "$.items[2].kind: missing"]


def test_stream(publik):
    it = publik.chat([{"role": "user", "content": "hi"}], stream=True)
    assert "".join(it) == mock_publik.CHAT_TEXT
    req, _ = last_chat()
    assert req["stream"] is True


def test_402_maps_to_insufficient_credit(publik):
    mode(chat="402")
    with pytest.raises(publik.LLMError) as e:
        publik.chat([{"role": "user", "content": "hi"}])
    err = e.value
    assert err.code == "insufficient_credit" and err.status == 402
    assert err.message == "Your publik balance is too low. Get a plan to go on."
    assert err.details["top_up_url"].endswith("/wallet")
    assert "/embed/plan/" in err.details["plan_embed_url"]
    # the same in a stream: the error comes with the first piece
    with pytest.raises(publik.LLMError) as e2:
        next(publik.chat([{"role": "user", "content": "hi"}], stream=True))
    assert e2.value.code == "insufficient_credit"


def test_401_and_missing_key_need_sign_in(publik):
    mode(chat="401")
    with pytest.raises(publik.LLMError) as e:
        publik.chat([{"role": "user", "content": "hi"}])
    assert e.value.code == "sign_in_required" and e.value.status == 401
    mode(chat="ok")
    token = publik.set_request_key(None)
    try:
        with pytest.raises(publik.LLMError) as e:
            publik.chat([{"role": "user", "content": "hi"}])
        assert e.value.code == "sign_in_required" and e.value.status == 401
        with pytest.raises(publik.LLMError) as e:
            next(publik.chat([{"role": "user", "content": "hi"}], stream=True))
        assert e.value.code == "sign_in_required"
        st = publik.status()
        assert st["ok"] is False and st["backend"] == "publik" and st["signed_in"] is False
    finally:
        publik.reset_request_key(token)
    st = publik.status()
    assert st["ok"] is True and st["default_model"] == "publik-fast"


def test_unreachable_and_busy(publik, monkeypatch):
    monkeypatch.setenv("LITMUS_PUBLIK_API", "http://127.0.0.1:9/api/v1")  # nothing listens on port 9
    with pytest.raises(publik.LLMError) as e:
        publik.chat([{"role": "user", "content": "hi"}], timeout=3)
    assert e.value.code == "llm_unavailable" and e.value.status == 503


def test_key_never_in_errors_or_logs(publik, caplog, monkeypatch):
    caplog.set_level(logging.DEBUG)
    errors = []
    for m in ("402", "401"):
        mode(chat=m)
        try:
            publik.chat([{"role": "user", "content": "hi"}])
        except publik.LLMError as e:
            errors.append(e)
    monkeypatch.setenv("LITMUS_PUBLIK_API", "http://127.0.0.1:9/api/v1")
    try:
        publik.chat([{"role": "user", "content": "hi"}], timeout=3)
    except publik.LLMError as e:
        errors.append(e)
    assert len(errors) == 3
    for e in errors:
        blob = json.dumps(e.payload()) + str(e) + repr(e) + str(e.__cause__) + str(e.__context__)
        assert KEY not in blob and "pk_test_" not in blob
    assert KEY not in caplog.text
    # a message that repeats the key is scrubbed
    assert publik._scrub(f"bad key {KEY}", KEY) == "bad key [key]"


# ---------------------------------------------------------------------------- through the engine app

@pytest.fixture()
def app_client(publik):
    from fastapi.testclient import TestClient

    import main

    # the fixture set a key in this thread's context; the app must not see it: reset it for the app calls
    token = publik.set_request_key(None)
    with TestClient(main.app) as c:
        yield c
    publik.reset_request_key(token)


def test_key_header_reaches_a_streamed_route(app_client, caplog):
    caplog.set_level(logging.DEBUG)
    body = {"text": "A short document about rivers.", "question": "Is it clear?"}
    r = app_client.post("/v1/writing-studio/chat", json=body, headers={"x-publik-key": KEY})
    assert r.status_code == 200, r.text
    assert r.text == mock_publik.CHAT_TEXT
    _, auth = last_chat()
    assert auth == "pk_test_"
    # the next request has no key: the variable was reset, nothing leaks from the last request
    r = app_client.post("/v1/writing-studio/chat", json=body)
    assert r.status_code == 401 and r.json()["error"]["code"] == "sign_in_required"
    assert KEY not in caplog.text


def test_key_header_reaches_a_thread_pool_ndjson_stream(app_client):
    text = ("The river runs through the old town and the bridge is the oldest one in the region. " * 5).strip()
    r = app_client.post("/v1/writing-studio/proofread", json={"text": text, "stream": True},
                        headers={"x-publik-key": KEY})
    assert r.status_code == 200, r.text
    lines = [json.loads(x) for x in r.text.splitlines() if x.strip()]
    assert lines[-1].get("done") is True
    assert not any("error" in x for x in lines), lines
    with mock_publik.LOCK:
        assert mock_publik.STATE["calls"].get("chat", 0) >= 1


def test_engine_402_has_the_plan_urls(app_client):
    mode(chat="402")
    r = app_client.post("/v1/writing-studio/chat", json={"text": "x", "question": "Is it clear?"},
                        headers={"x-publik-key": KEY})
    assert r.status_code == 402
    err = r.json()["error"]
    assert err["code"] == "insufficient_credit"
    assert "/embed/plan/" in err["details"]["plan_embed_url"] and err["details"]["top_up_url"]
    assert KEY not in r.text


def test_info_reports_the_publik_backend(app_client):
    r = app_client.get("/v1/writing-studio/info", headers={"x-publik-key": KEY})
    llm = r.json()["llm"]
    assert llm["backend"] == "publik" and llm["ok"] is True and llm["default_model"] == "publik-fast"
    r = app_client.get("/v1/writing-studio/info")
    assert r.json()["llm"]["ok"] is False


def test_reasoning_headroom_goes_on_every_cap(publik, monkeypatch):
    publik.chat([{"role": "user", "content": "hi"}], options={"num_predict": 1400})
    assert last_chat()[0]["max_tokens"] == 1400 + 4096
    monkeypatch.setenv("LITMUS_PUBLIK_REASONING_HEADROOM", "0")
    publik.chat([{"role": "user", "content": "hi"}], options={"num_predict": 1400})
    assert last_chat()[0]["max_tokens"] == 1400


def test_json_cut_off_at_the_cap_is_asked_again_with_more_room(publik):
    mode(truncate=1)
    r = publik.chat([{"role": "user", "content": "rate"}], json_schema=SCHEMA, options={"num_predict": 1400})
    assert set(r.data) == {"score", "why"}
    assert last_chat()[0]["max_tokens"] == 2800 + 4096


def test_json_cut_off_twice_is_llm_bad_json(publik):
    mode(truncate=2)
    with pytest.raises(publik.LLMError) as e:
        publik.chat([{"role": "user", "content": "rate"}], json_schema=SCHEMA, options={"num_predict": 1400})
    assert e.value.code == "llm_bad_json"
