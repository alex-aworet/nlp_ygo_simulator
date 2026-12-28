"""Mistral Medium through the Mistral API, with the same interface as llm.LocalLLM.

    python -m src.agent.mistral          # one tiny request, to check the key

The default model of the commands, for machines without enough memory for the local one: the
agent, its prompts and its tools do not change. --model Qwen/Qwen2.5-1.5B-Instruct runs locally.
The key is read from MISTRAL_API_KEY, in the environment or in a .env file at the root of the
project (never committed). API requests are billed by Mistral.

Differences with the local model, to keep in mind when reading results:
- no probabilities. The local model scores every legal label. Here the answer is constrained to
  the legal labels by a JSON schema: always one of them, but without a measure of how sure the
  model is (`gives_probabilities = False`: p(good) is empty, calibration is impossible);
- the prompt is sent again at each request, so the token counts include the system prompt and the
  examples, and the latencies include the network;
- "latest" is an alias that Mistral can move. The dated version behind it is saved with the
  results (`revision`), and temperature 0 does not guarantee identical answers.
"""
import json
import os
import re
import time
from pathlib import Path

import requests

from .llm import DEFAULT_MODEL, assistant_start, chat_block

URL = "https://api.mistral.ai/v1"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
RETRIES = 6                       # waits 1, 2, 4, 8, 16 s between two tries
MESSAGE = re.compile(r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>\n", re.DOTALL)


class MistralError(RuntimeError):
    pass


def read_key(env_file: Path = ENV_FILE) -> str:
    key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == "MISTRAL_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise MistralError(f"no Mistral key: write MISTRAL_API_KEY=... in {env_file}")
    return key


def to_messages(text: str) -> list[dict]:
    """The agent's ChatML conversation (llm.chat_block) as API messages. It must end where the
    assistant is about to speak."""
    end = assistant_start()
    if not text.endswith(end):
        raise ValueError("the conversation does not end with the assistant's turn")
    body = text[:-len(end)]
    if MESSAGE.sub("", body):
        raise ValueError("text outside of the messages of the conversation")
    # The API refuses an empty assistant message (the model can write an empty query).
    return [{"role": role, "content": content or "(empty)"}
            for role, content in MESSAGE.findall(body)]


def text_of(content) -> str:
    """The text of an answer: a string, or a list of chunks of which only the text is kept."""
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if c.get("type") == "text")
    return content or ""


def dated_version(cards: list[dict], model_id: str) -> str | None:
    """The version behind an alias, from the list of models: a name ending with a date (2604) if
    there is one, else any other name that is not "latest". None: the model is not in the list."""
    names = {n for c in cards for n in [c["id"], *(c.get("aliases") or [])]
             if model_id in [c["id"], *(c.get("aliases") or [])]}
    if not names:
        return None
    return min(names, key=lambda n: (not re.search(r"-\d{4}$", n), n.endswith("latest"), n))


class MistralLLM:
    gives_probabilities = False

    def __init__(self, model_id: str = DEFAULT_MODEL, key: str | None = None):
        self.model_id = model_id
        self.http = requests.Session()
        self.http.headers["Authorization"] = f"Bearer {key or read_key()}"
        self.usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self._written: dict[str, int] = {}       # generated text -> its tokens, counted by the API
        t0 = time.perf_counter()
        self.revision = dated_version(self._call("GET", "/models")["data"], model_id)
        if self.revision is None:
            raise MistralError(f"{model_id} is not among the models of this key")
        self.load_s = time.perf_counter() - t0

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        for k in range(RETRIES):
            last = k == RETRIES - 1
            try:
                r = self.http.request(method, URL + path, json=body, timeout=60)
            except (requests.ConnectionError, requests.Timeout) as e:
                if last:
                    raise MistralError(f"Mistral API unreachable: {type(e).__name__}") from e
            else:
                if r.ok:
                    return r.json()
                if last or not (r.status_code == 429 or r.status_code >= 500):
                    hint = {401: " (wrong key)",
                            402: " (no credits: the free plan does not include the API)",
                            429: " (rate limit)"}.get(r.status_code, "")
                    raise MistralError(f"Mistral API error {r.status_code}{hint}: {r.text[:300]}")
            time.sleep(2 ** k)

    def chat(self, messages: list[dict], **options) -> tuple[str, dict]:
        res = self._call("POST", "/chat/completions", {
            "model": self.model_id, "messages": messages, "temperature": 0, "random_seed": 0,
            "reasoning_effort": "none", **options})
        usage = res["usage"]
        self.usage["requests"] += 1
        for k in ("prompt_tokens", "completion_tokens"):
            self.usage[k] += usage[k]
        return text_of(res["choices"][0]["message"]["content"]), usage

    def count_tokens(self, text: str) -> int:
        """Tokens of a text the model wrote (there is no local tokenizer for other texts)."""
        return self._written[text] if text else 0

    def session(self, prefix: str) -> "MistralSession":
        return MistralSession(self, prefix)


class MistralSession:
    def __init__(self, llm: MistralLLM, text: str):
        self.llm, self.text = llm, text
        self.prefill_tokens = 0         # tokens read by the model, over all requests

    def append(self, text: str) -> None:
        self.text += text

    def _chat(self, **options) -> tuple[str, int]:
        answer, usage = self.llm.chat(to_messages(self.text), **options)
        self.prefill_tokens += usage["prompt_tokens"]
        return answer, usage["completion_tokens"]

    def score(self, options: list[str], end: bool = False) -> list[float]:
        """0 for the option the model chooses, -inf for the others: a choice, not probabilities."""
        schema = {"type": "object", "properties": {"answer": {"type": "string", "enum": options}},
                  "required": ["answer"], "additionalProperties": False}
        raw, _ = self._chat(max_tokens=50, response_format={
            "type": "json_schema",
            "json_schema": {"name": "choice", "schema": schema, "strict": True}})
        try:
            answer = json.loads(raw)["answer"]
        except (ValueError, KeyError, TypeError):
            answer = None
        if answer not in options:
            raise MistralError(f"answer outside of the options {options}: {raw!r}")
        return [0.0 if o == answer else float("-inf") for o in options]

    def generate(self, max_new_tokens: int = 16, stop: tuple[str, ...] = ("\n",)) -> str:
        """The generated text is NOT appended to the session (as in llm.Session)."""
        text, n = self._chat(max_tokens=max_new_tokens, stop=list(stop))
        for s in stop:
            text = text.split(s)[0]
        text = text.strip()
        self.llm._written[text] = n
        return text


def main():
    try:
        llm = MistralLLM()
        s = llm.session(chat_block("user", "Which number is larger, 3 or 7?") + assistant_start())
        options = ["3", "7"]
        scores = s.score(options)
    except MistralError as e:
        raise SystemExit(str(e))
    print(f"OK: {llm.model_id} is {llm.revision}, answered {options[scores.index(0.0)]}, {llm.usage}")


if __name__ == "__main__":
    main()
