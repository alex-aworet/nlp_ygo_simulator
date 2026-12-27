"""The Mistral client against a fake HTTP session: no network, no key."""
import json

import pytest

from src.agent import mistral
from src.agent.agent import AgentConfig, LLMAgent
from src.agent.llm import assistant_start, chat_block, load_llm
from src.agent.positions import build, load_positions

CARDS = {"data": [{"id": "mistral-medium-2604", "aliases": ["mistral-medium-latest", "mistral-medium-3-5"]},
                  {"id": "ministral-3b-2512", "aliases": []}]}


class Reply:
    def __init__(self, body, status=200):
        self.body, self.status_code, self.ok, self.text = body, status, status < 400, str(body)

    def json(self):
        return self.body


class FakeHTTP:
    """Chooses the last option of a constrained question; writes `text` otherwise."""
    def __init__(self, text="a trap that destroys monsters", errors=()):
        self.headers, self.sent, self.text, self.errors = {}, [], text, list(errors)

    def request(self, method, url, json=None, timeout=None):
        if self.errors:
            return Reply("refused", self.errors.pop(0))
        if method == "GET":
            return Reply(CARDS)
        self.sent.append(json)
        return Reply({"choices": [{"message": {"content": self.answer(json)}}],
                      "usage": {"prompt_tokens": 100, "completion_tokens": 7}})

    def answer(self, body):
        if "response_format" not in body:
            return self.text
        schema = body["response_format"]["json_schema"]["schema"]
        return json.dumps({"answer": schema["properties"]["answer"]["enum"][-1]})


@pytest.fixture
def http(monkeypatch):
    fake = FakeHTTP()
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    monkeypatch.setattr(mistral.requests, "Session", lambda: fake)
    monkeypatch.setattr(mistral.time, "sleep", lambda s: None)
    return fake


def test_the_key_comes_from_the_environment_or_the_env_file(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(mistral.MistralError, match="no Mistral key"):
        mistral.read_key(env)
    env.write_text('# note\nMISTRAL_API_KEY="abc"\n')
    assert mistral.read_key(env) == "abc"
    monkeypatch.setenv("MISTRAL_API_KEY", "xyz")
    assert mistral.read_key(env) == "xyz"


def test_the_conversation_becomes_api_messages():
    text = (chat_block("system", "rules") + chat_block("user", "a\n\nb") + chat_block("assistant", "")
            + chat_block("user", "c") + assistant_start())
    assert mistral.to_messages(text) == [
        {"role": "system", "content": "rules"}, {"role": "user", "content": "a\n\nb"},
        {"role": "assistant", "content": "(empty)"}, {"role": "user", "content": "c"}]
    with pytest.raises(ValueError):
        mistral.to_messages(chat_block("user", "a"))


def test_load_llm_gives_the_api_model_and_its_dated_version(http):
    llm = load_llm()                    # the default model
    assert isinstance(llm, mistral.MistralLLM)
    assert llm.revision == "mistral-medium-2604"
    assert http.headers["Authorization"] == "Bearer test-key"


@pytest.mark.parametrize("status, hint", [(401, "wrong key"), (402, "no credits")])
def test_a_refused_key_stops_at_once_with_the_reason(http, status, hint):
    http.errors = [status, status]
    with pytest.raises(mistral.MistralError, match=hint) as e:
        mistral.MistralLLM()
    assert len(http.errors) == 1 and "test-key" not in str(e.value)


def test_a_busy_api_is_tried_again(http):
    http.errors = [429, 503]
    assert mistral.MistralLLM().revision


def test_an_answer_outside_of_the_options_is_an_error(http):
    s = mistral.MistralLLM().session(chat_block("user", "a") + assistant_start())
    http.answer = lambda body: '{"answer": "9"}'
    with pytest.raises(mistral.MistralError, match="outside"):
        s.score(["0", "1"])


def test_the_agent_plays_and_writes_its_queries_through_the_api(http):
    spec = load_positions("dev")[0]
    eng = build(spec)
    view, moves = eng.view(spec["seat"]), eng.moves_for(spec["seat"])
    agent = LLMAgent(mistral.MistralLLM(), AgentConfig(tools=True, max_card_options=0))
    assert agent.choose(view, moves) == moves[-1]["index"]
    rec = agent.records[-1]
    call = rec["tool_calls"][0]
    assert call["tool"] == "check_rules" and call["question"] == http.text
    assert call["generated_tokens"] == 7
    assert "probs" not in rec and "all_probs" not in rec       # a choice is not a probability
    assert rec["prompt_tokens"] == 100 * len(http.sent)
    assert all(b["reasoning_effort"] == "none" and b["temperature"] == 0 for b in http.sent)
    json.dumps(agent.describe())


def test_calibration_needs_probabilities(http):
    with pytest.raises(ValueError, match="probabilities"):
        LLMAgent(mistral.MistralLLM(), AgentConfig(calibrate=True))
