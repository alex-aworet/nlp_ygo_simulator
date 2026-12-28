"""llm.py on a very small random model of the same architecture: the low-memory mode, texts read after
the same beginning, and beginnings kept in a file."""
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
    return around(stored)


def around(stored, prefix_dir=None, precision="float32"):
    m = object.__new__(llm.LocalLLM)
    m.torch, m.model, m._prefixes = torch, copy.deepcopy(stored).float(), {}
    m.model_id, m.revision, m.prefix_dir, m.precision = "random", None, prefix_dir, precision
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


def test_a_prefix_kept_in_a_file_is_not_read_again(stored, tmp_path):
    def scores(m, prefix):
        sess = m.session(prefix)
        first = sess.score(["40", "41"])
        sess.append("6 7 8")
        return first + sess.score(["40", "41"])

    def never(*args):
        raise AssertionError("the prefix was read again")

    first, again = around(stored, tmp_path), around(stored, tmp_path)
    expected = scores(first, "1 2 3 4 5")
    again._read_prefix = never
    assert scores(again, "1 2 3 4 5") == expected == scores(around(stored), "1 2 3 4 5")    # the same numbers
    assert again.session("1 2 3 4 5").length == 5 and len(list(tmp_path.iterdir())) == 1
    for m, prefix in ((again, "1 2 3 4 6"), (around(stored, tmp_path, "low memory"), "1 2 3 4 5")):
        assert m._load_prefix(prefix) is None                       # another text or another precision: another file


def test_a_prefix_is_read_when_its_file_cannot_be_used(stored, tmp_path):
    expected = around(stored).session("1 2 3 4 5").score(["40", "41"])
    around(stored, tmp_path).session("1 2 3 4 5")
    file, = tmp_path.iterdir()
    file.write_bytes(file.read_bytes()[:500])                       # damaged: read again, and replaced
    assert around(stored, tmp_path).session("1 2 3 4 5").score(["40", "41"]) == expected
    assert around(stored, tmp_path)._load_prefix("1 2 3 4 5")
    assert around(stored, file).session("1 2 3 4 5").score(["40", "41"]) == expected       # a folder that cannot exist
