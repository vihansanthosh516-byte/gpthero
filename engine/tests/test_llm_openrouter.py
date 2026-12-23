"""The OpenRouter backend of llm_provider, offline: urlopen is replaced, nothing goes to the network."""
import io
import json
import urllib.error

import pytest

import llm_provider as lp

KEY = "sk-or-test-not-a-real-key"
HELLO = [{"role": "user", "content": "hi"}]


@pytest.fixture()
def calls(monkeypatch):
    """OpenRouter mode. Set calls.reply (bytes or an HTTP status) before a call; sent requests are in calls.sent."""
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)

    class Calls:
        sent: list = []
        reply: object = json.dumps({"choices": [{"message": {"content": "Hi!"}}]}).encode()

    c = Calls()
    c.sent = []

    def fake(req, timeout):
        c.sent.append((req.full_url, req.headers, json.loads(req.data)))
        if isinstance(c.reply, int):
            body = io.BytesIO(json.dumps({"error": {"message": "bad " + KEY}}).encode())
            raise urllib.error.HTTPError(req.full_url, c.reply, "x", {}, body)
        return io.BytesIO(c.reply)

    monkeypatch.setattr(lp.urllib.request, "urlopen", fake)
    return c


def test_every_call_goes_to_openrouter(calls, monkeypatch):
    monkeypatch.setenv("LITMUS_LLM_BACKEND", "ollama")
    assert lp.chat(HELLO, model="anthropic/claude-sonnet-4-6").content == "Hi!"
    url, headers, body = calls.sent[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert headers["Authorization"] == "Bearer " + KEY
    assert body["model"] == "openrouter/free"
    assert lp.status()["backend"] == "openrouter"


@pytest.mark.parametrize("asked,used", [("qwen/qwen-2.5-7b-instruct", "openrouter/free"),
                                        ("some/model:free", "some/model:free")])
def test_only_free_models(calls, monkeypatch, asked, used):
    monkeypatch.setenv("OPENROUTER_MODEL", asked)
    lp.chat(HELLO)
    assert calls.sent[0][2]["model"] == used


def test_fenced_json(calls):
    calls.reply = json.dumps({"choices": [{"message": {"content": '```json\n{"score": 7}\n```'}}]}).encode()
    schema = {"type": "object", "properties": {"score": {"type": "integer"}}, "required": ["score"]}
    assert lp.chat(HELLO, json_schema=schema).data == {"score": 7}


def test_stream(calls):
    calls.reply = (b': OPENROUTER PROCESSING\n\ndata: {"choices":[{"delta":{"content":"a"}}]}\n\n'
                   b'data: {"choices":[{"delta":{"content":"b"}}]}\n\ndata: [DONE]\n\n')
    assert "".join(lp.chat(HELLO, stream=True)) == "ab"


@pytest.mark.parametrize("status,code", [(401, "llm_error"), (429, "llm_unavailable"), (402, "insufficient_credit")])
def test_errors_hide_the_key(calls, status, code):
    calls.reply = status
    with pytest.raises(lp.LLMError) as e:
        lp.chat(HELLO)
    assert e.value.code == code
    assert KEY not in e.value.message


def test_error_inside_http_200(calls):
    calls.reply = json.dumps({"error": {"code": 429, "message": "slow down"}}).encode()
    with pytest.raises(lp.LLMError) as e:
        lp.chat(HELLO)
    assert e.value.code == "llm_unavailable"


def test_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setenv("OPENROUTER_MODEL", "kept/model:free")
    f = tmp_path / ".env"
    f.write_text('# c\nexport OPENROUTER_API_KEY="abc"\nOPENROUTER_MODEL=other\nPATH=x\n', encoding="utf-8")
    path_before = lp.os.environ.get("PATH")
    lp._load_env_file(f)
    assert lp.os.environ["OPENROUTER_API_KEY"] == "abc"
    assert lp.os.environ["OPENROUTER_MODEL"] == "kept/model:free"
    assert lp.os.environ.get("PATH") == path_before
