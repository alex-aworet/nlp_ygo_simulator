"""The low-memory mode of llm.py, on a very small random model of the same architecture."""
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
