"""llm.py on a very small random model of the same architecture: the low-memory mode, and texts read
after the same beginning."""
import copy

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.agent import llm  # noqa: E402


@pytest.fixture(scope="module")
def stored():
    """A random Qwen2 model whose weights are stored in bfloat16, like the published ones."""
    torch.manual_seed(0)
    config = transformers.Qwen2Config(vocab_size=211, hidden_size=32, intermediate_size=64,
                                      num_hidden_layers=2, num_attention_heads=4,
                                      num_key_value_heads=2, tie_word_embeddings=True)
    return transformers.Qwen2ForCausalLM(config).to(torch.bfloat16).eval()


def test_low_memory_computes_what_float32_computes(stored, monkeypatch):
    monkeypatch.setattr(llm, "ROWS", 50)                # the output layer is converted in 5 blocks
    in_float32, low_memory = copy.deepcopy(stored).float(), copy.deepcopy(stored)
    llm.compute_in_float32(low_memory)
    ids = torch.randint(0, 211, (1, 40))
    with torch.inference_mode():
        expected, got = in_float32(ids).logits, low_memory(ids).logits
        rounded = stored(ids).logits.float()
    assert got.dtype == torch.float32
    assert torch.allclose(got, expected, atol=1e-5)
    assert not torch.allclose(rounded, expected, atol=1e-5)     # computing in bfloat16 is not the same
    assert {p.dtype for p in low_memory.parameters()} == {torch.bfloat16}       # still 2 bytes each


@pytest.fixture
def small(stored):
    """LocalLLM around the random model. Its texts are token numbers: "12 5 7"."""
    m = object.__new__(llm.LocalLLM)
    m.torch, m.model, m._prefixes = torch, copy.deepcopy(stored).float(), {}
    m.encode = lambda text: [int(x) for x in text.split()]
    return m


def test_score_each_reads_every_text_as_if_it_were_alone(small):
    sess = small.session("1 2 3 4 5")
    sess.append("6 7 8")
    texts, options, start = ["10 11 12", "20 21", "30 31 32 33", "10 11 12"], ["40", "41"], sess.length
    together = torch.tensor(sess.score_each(texts, options))
    alone = []
    for text in texts:
        sess.rewind(start)
        sess.append(text)
        alone.append(sess.score(options))
    assert torch.allclose(together, torch.tensor(alone), atol=1e-5)
    assert not torch.allclose(together[0], together[1], atol=1e-3)              # the text matters
    sess.rewind(start)
    assert torch.allclose(torch.tensor(sess.score_each(texts[::-1], options)), together.flip(0), atol=1e-5)
    with pytest.raises(ValueError):
        sess.score_each(texts, ["40 41", "42"])


def test_rewind_forgets_what_came_after(small):
    sess = small.session("1 2 3")
    sess.append("4 5")
    start = sess.length
    sess.append("60 61 62")
    sess.rewind(start)
    sess.append("70 71")
    fresh = small.session("1 2 3 4 5")
    fresh.append("70 71")
    assert torch.allclose(sess.logits, fresh.logits, atol=1e-5) and sess.length == fresh.length
