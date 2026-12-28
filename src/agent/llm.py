"""Local causal LLM used by the agent: no API, the weights run on this machine (CPU).

`load_llm` also gives the API model of mistral.py, the default of the commands.

Two ways to get a move out of the model:

1. **Scoring (constrained choice).** For each legal index label i, compute
       log P(label_i | conversation)
   with the model's own next-token probabilities, then softmax over the legal labels only. The
   answer is always a legal move, and the probabilities say how sure the model is. This is the
   same computation as perplexity (a sum of token log-probabilities), restricted to a closed list.
   Labels have equal length ("00".."15"), so none is the start of another and "1" cannot collect
   the probability of "12". Labels are scored with a prefix tree: one forward pass per shared
   first digit, not one full prompt per label.

2. **Generation (free answer).** Greedy decoding (always the most probable token, so the run is
   reproducible), then the first integer in the text is parsed. Kept as the baseline: it can
   produce invalid answers, which the engine counts.

Speed. On a laptop CPU, reading the prompt (prefill) dominates. The system prompt and few-shot
examples are identical at every decision, so their key/value cache is computed once and reused
("prefix caching"); a decision then only pays for its own board and moves. A `Session` is one
conversation: text appended to it extends the cache, so a tool result added after the board does
not make the model re-read the board. With `prefix_dir`, what the model has read of a prefix
is also kept in a file: the next run loads it in a second instead of reading it again.

Memory. The weights are stored in bfloat16 (2 bytes per number) and used in float32 (4 bytes), which
is much faster on this CPU: about 6 GB for the 1.5B. With `low_memory=True` they stay in bfloat16
and each layer is converted to float32 only while it computes: 3.6 GB for the whole process. Every
bfloat16 number is also a float32 number, so nothing is rounded and the answers are the same.
"""
import hashlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL = "mistral-medium-latest"            # every command without --model (mistral.py)
LOCAL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"         # the smallest local model
END = "<|im_end|>"
# Hugging Face commits of the weights used for every number in docs/agent.md: a model repository can
# change after a run, a commit hash cannot.
REVISIONS = {
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}


def crop_to(cache, n: int) -> None:
    """Keep the first `n` tokens of a key/value cache (go back in the conversation)."""
    extra = cache.get_seq_length() - n
    if extra > 0:
        cache.crop(-extra)


def chat_block(role: str, content: str) -> str:
    """One ChatML message, the format Qwen2.5 was instruction-tuned on."""
    return f"<|im_start|>{role}\n{content}{END}\n"


def assistant_start() -> str:
    return "<|im_start|>assistant\n"


ROWS = 16384            # rows of a weight matrix converted at a time (the output layer has 151,936)


def compute_in_float32(model) -> None:
    """Make a model whose weights are in bfloat16 compute in float32, one layer at a time.

    Only the layers that multiply by a matrix need it: the normalisation layers multiply a
    float32 input by their weights, and torch gives a float32 result.
    """
    import torch
    from torch import nn
    from torch.nn import functional as F

    def linear(layer):
        def forward(x):
            out = [F.linear(x, rows.float()) for rows in layer.weight.split(ROWS)]
            out = out[0] if len(out) == 1 else torch.cat(out, dim=-1)
            return out if layer.bias is None else out + layer.bias.float()
        return forward

    def embedding(layer):
        return lambda ids: F.embedding(ids, layer.weight).float()

    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            layer.forward = linear(layer)
        elif isinstance(layer, nn.Embedding):
            layer.forward = embedding(layer)


class LocalLLM:
    def __init__(self, model_id: str = LOCAL_MODEL, threads: int = 6, dtype: str = "float32",
                 low_memory: bool = False, prefix_dir: Path | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.model_id = model_id
        self.revision = REVISIONS.get(model_id)
        offline = os.environ.get("HF_HUB_OFFLINE") == "1"
        t0 = time.perf_counter()
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=self.revision,
                                                 local_files_only=offline)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=self.revision, local_files_only=offline,
            dtype=torch.bfloat16 if low_memory else getattr(torch, dtype))
        if low_memory:
            compute_in_float32(self.model)
        self.model.eval()
        self.load_s = time.perf_counter() - t0
        self.end_id = self.tok.convert_tokens_to_ids(END)
        # Generation stops on any end token of the model (<|im_end|> and <|endoftext|> for Qwen2.5).
        eos = self.model.generation_config.eos_token_id
        self.stop_ids = {self.end_id, *(eos if isinstance(eos, list) else [eos])} - {None}
        self._prefixes: dict[str, tuple] = {}
        self.prefix_dir, self.precision = prefix_dir, "low memory" if low_memory else dtype

    # ---------------------------------------------------------------- tokens
    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))

    def pieces(self, text: str) -> list[str]:
        """The text cut into the model's tokens, to show what it reads (app/demo.py)."""
        spans = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        return [text[a:b] for a, b in spans]

    # ---------------------------------------------------------------- forward
    def new_cache(self):
        from transformers import DynamicCache
        return DynamicCache(config=self.model.config)

    def _forward(self, ids: list[int], cache):
        """Read `ids` after what is already in `cache` (updated in place); return next-token logits."""
        torch = self.torch
        # logits_to_keep=1: only the last position goes through the output layer. Without it, a
        # 700-token prompt makes a 700 x 151,936 logits matrix (425 MB) that is thrown away.
        with torch.inference_mode():
            out = self.model(input_ids=torch.tensor([ids]), cache=cache, use_cache=True,
                             logits_to_keep=1)
        return out.logits[0, -1].float(), cache

    def session(self, prefix: str) -> "Session":
        """A conversation that starts with `prefix` (computed once, then reused)."""
        if prefix not in self._prefixes:
            t0 = time.perf_counter()
            cache, logits = self._load_prefix(prefix) or self._read_prefix(prefix)
            self._prefixes[prefix] = (cache, cache.get_seq_length(), logits, time.perf_counter() - t0)
        cache, n, logits, _ = self._prefixes[prefix]
        crop_to(cache, n)                   # drop whatever the previous session appended
        return Session(self, cache, n, logits)

    def _prefix_file(self, prefix: str) -> Path | None:
        """The file of a prefix. Its name changes with all that the numbers depend on."""
        if self.prefix_dir is None:
            return None
        import transformers
        key = (self.model_id, self.revision, self.precision, self.torch.__version__, transformers.__version__, prefix)
        return Path(self.prefix_dir) / f"{hashlib.sha256(repr(key).encode()).hexdigest()[:20]}.pt"

    def _read_prefix(self, prefix: str) -> tuple:
        logits, cache = self._forward(self.encode(prefix), self.new_cache())
        path = self._prefix_file(prefix)
        if path:
            part = path.with_suffix(".part")        # a run that is stopped here leaves no half file
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                self.torch.save({"logits": logits, "layers": [(x.keys, x.values) for x in cache.layers]}, part)
                os.replace(part, path)
            except (OSError, RuntimeError) as e:    # a full disk, for example: the model works without the file
                print(f"What the model has read is not kept: {e}")
        return cache, logits

    def _load_prefix(self, prefix: str) -> tuple | None:
        path = self._prefix_file(prefix)
        if path is None or not path.exists():
            return None
        cache = self.new_cache()
        try:
            saved = self.torch.load(path, weights_only=True)
            for i, (keys, values) in enumerate(saved["layers"]):
                cache.update(keys, values, i)
            return cache, saved["logits"]
        except Exception:                           # a damaged file: the prefix is read again
            return None


def load_llm(model_id: str = DEFAULT_MODEL, threads: int = 6):
    """The model named `model_id`: Mistral Medium through the API, any other name on this machine."""
    if model_id.startswith("mistral-medium-"):
        from .mistral import MistralLLM
        return MistralLLM(model_id)
    return LocalLLM(model_id, threads=threads)


@dataclass
class Session:
    llm: LocalLLM
    cache: object
    length: int                 # tokens in the cache
    logits: object              # next-token logits after the last token
    prefill_tokens: int = 0     # tokens this session had to read (prefix excluded)
    prefill_s: float = 0.0
    log: list = field(default_factory=list)

    def append(self, text: str) -> None:
        ids = self.llm.encode(text)
        t0 = time.perf_counter()
        crop_to(self.cache, self.length)
        self.logits, self.cache = self.llm._forward(ids, self.cache)
        self.length += len(ids)
        self.prefill_tokens += len(ids)
        self.prefill_s += time.perf_counter() - t0

    def rewind(self, length: int) -> None:
        """Forget what was read after the first `length` tokens (a value of self.length seen before):
        another text can then follow the same beginning without reading it again."""
        self.length = length

    def score(self, options: list[str], end: bool = False) -> list[float]:
        """log P(option | session) for each option, without changing the session.

        The options must be prefix-free (no option is the start of another; see
        render.move_labels), so a label is complete after its last token. With end=True the
        end-of-message token is added to each option, which makes any option list valid at the
        cost of one forward pass per option.
        """
        llm = self.llm
        seqs = [llm.encode(o) + ([llm.end_id] if end else []) for o in options]
        if not end:
            for a in seqs:
                for b in seqs:
                    if a is not b and len(a) < len(b) and b[:len(a)] == a:
                        raise ValueError("options are not prefix-free: use end=True")
        tree: dict = {}                     # prefix tree of token ids
        for s in seqs:
            node = tree
            for t in s:
                node = node.setdefault(t, {})
        total: dict[tuple, float] = {}

        def walk(node, path, logits):
            logp = llm.torch.log_softmax(logits, dim=-1)
            for t, child in node.items():
                p = path + (t,)
                total[p] = total.get(path, 0.0) + float(logp[t])
                if child:                   # the label continues: read this token, recurse
                    crop_to(self.cache, self.length + len(path))
                    nxt, self.cache = llm._forward([t], self.cache)
                    walk(child, p, nxt)

        walk(tree, (), self.logits)
        crop_to(self.cache, self.length)
        return [total[tuple(s)] for s in seqs]

    def score_each(self, texts: list[str], options: list[str]) -> list[list[float]]:
        """log P(option | session, text) for each text, as if each one alone followed the session, which
        does not change. The options are one token long.

        The texts are read in a single pass, which is much faster than one pass per text: with the
        attention mask below, a token sees what the session has read and the beginning of its own text,
        not the other texts; and every text has the positions that follow the session."""
        llm, torch = self.llm, self.llm.torch
        seqs, opts = [llm.encode(t) for t in texts], [llm.encode(o) for o in options]
        if any(len(o) != 1 for o in opts):
            raise ValueError("score_each takes options of one token")
        t0, n = time.perf_counter(), sum(map(len, seqs))
        mask = torch.zeros(1, 1, n, self.length + n, dtype=torch.bool)
        mask[..., :self.length] = True
        ends, at = [], 0
        for s in seqs:
            own = slice(self.length + at, self.length + at + len(s))
            mask[0, 0, at:at + len(s), own] = torch.ones(len(s), len(s), dtype=torch.bool).tril()
            at += len(s)
            ends.append(at - 1)
        crop_to(self.cache, self.length)
        with torch.inference_mode():
            out = llm.model(input_ids=torch.tensor([[t for s in seqs for t in s]]), cache=self.cache,
                            position_ids=torch.cat([torch.arange(len(s)) + self.length for s in seqs])[None],
                            attention_mask={"full_attention": mask}, use_cache=True,
                            logits_to_keep=torch.tensor(ends))
        logp = torch.log_softmax(out.logits[0].float(), dim=-1)
        crop_to(self.cache, self.length)
        self.prefill_tokens += n
        self.prefill_s += time.perf_counter() - t0
        return [[float(row[o[0]]) for o in opts] for row in logp]

    def generate(self, max_new_tokens: int = 16, stop: tuple[str, ...] = ("\n",)) -> str:
        """Greedy decoding; the generated text is NOT appended to the session."""
        llm, torch = self.llm, self.llm.torch
        logits, ids = self.logits, []
        for _ in range(max_new_tokens):
            t = int(torch.argmax(logits))
            if t in llm.stop_ids:
                break
            ids.append(t)
            text = llm.tok.decode(ids, skip_special_tokens=True)
            if any(s in text for s in stop):
                break
            crop_to(self.cache, self.length + len(ids) - 1)
            logits, self.cache = llm._forward([t], self.cache)
        crop_to(self.cache, self.length)
        text = llm.tok.decode(ids, skip_special_tokens=True)
        for s in stop:
            text = text.split(s)[0]
        return text.strip()
