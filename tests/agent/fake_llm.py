"""A fake LLM with the same interface as src.agent.llm.LocalLLM, for fast tests."""
import re


class FakeSession:
    def __init__(self, llm):
        self.llm, self.prefill_tokens, self.texts = llm, 0, []
        self.length = 0

    def append(self, text):
        self.texts.append(text)
        self.prefill_tokens += len(text.split())
        self.length += len(text.split())

    def rewind(self, length):
        self.length = length

    def score(self, options, end=False):
        self.llm.score_calls.append(list(options))
        return self.llm.policy(self.texts, options)

    def score_each(self, texts, options):
        out = []
        for t in texts:
            self.append(t)
            out.append(self.score(options))
        return out

    def generate(self, max_new_tokens=16, stop=("\n",)):
        return self.llm.reply


class FakeLLM:
    """policy(texts, options) -> list of scores; by default prefers the last option."""
    model_id = "fake"

    def __init__(self, policy=None, reply="1"):
        self.policy = policy or (lambda texts, opts: [float(i) for i in range(len(opts))])
        self.reply = reply
        self.sessions, self.score_calls = [], []

    def session(self, prefix):
        s = FakeSession(self)
        self.sessions.append(s)
        return s

    def count_tokens(self, text):
        return len(text.split())

    def pieces(self, text):
        return re.findall(r"\s?\S+|\s", text)
