"""Checks for the model, tokenizer, data and training helpers.

Run:  python tests/test_model.py      (no extra packages needed; pytest works too)
Takes well under a minute on a CPU. The first six tests are the required checks."""
import atexit
import math
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import yaml

from src import utils
from src.config import Config, load_config, to_dict
from src.data import (Tokenizer, build_chat, clean_text, collate, dedupe, read_folder, sft_example,
                      split_train_val, train_tokenizer)
from src.model import GPT, ModelConfig

TINY = dict(vocab_size=256, block_size=32, n_layer=2, n_head=2, d_model=64, dropout=0.0)
_tokenizer = None


def tiny_tokenizer() -> Tokenizer:
    """A real SentencePiece model trained on the bundled sample text (shared by several tests)."""
    global _tokenizer
    if _tokenizer is None:
        folder = Path(tempfile.mkdtemp())
        atexit.register(shutil.rmtree, folder, ignore_errors=True)
        docs = read_folder(ROOT / "data" / "sample", {".md"})
        lines = [line for _, text in docs for line in text.split("\n") if line.strip()]
        train_tokenizer(lines, folder / "tok", vocab_size=8000)  # too big on purpose: exercises the retry
        _tokenizer = Tokenizer(folder / "tok.model")
    return _tokenizer


def base_model_config() -> ModelConfig:
    cfg = load_config(ROOT / "configs" / "base.yaml")
    cfg.model.vocab_size = cfg.tokenizer.vocab_size  # what a large enough corpus gives
    return cfg.model


# --------------------------------------------------------------------------- required checks

def test_1_shapes_and_param_count():
    mcfg = base_model_config()
    model = GPT(mcfg)
    n = model.num_params()
    V, T, L, d = mcfg.vocab_size, mcfg.block_size, mcfg.n_layer, mcfg.d_model
    expected = V * d + T * d + L * (12 * d * d + 13 * d) + 2 * d  # tied output layer adds nothing
    print(f"    base.yaml: {n:,} parameters ({model.num_params(non_embedding=True):,} without embeddings)")
    assert n == expected, f"{n} != {expected}"
    assert 10e6 <= n <= 30e6
    x = torch.randint(0, V, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, V) and loss.dim() == 0
    logits, loss = model(x)
    assert logits.shape == (2, 16, V) and loss is None


def test_2_causality():
    torch.manual_seed(0)
    model = GPT(ModelConfig(**TINY)).eval()
    x = torch.randint(0, 256, (1, 20))
    changed = x.clone()
    changed[0, 12:] = (changed[0, 12:] + 1) % 256  # change every token from position 12 on
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(changed)
    assert torch.allclose(a[0, :12], b[0, :12], atol=1e-6), "earlier logits changed: the model sees the future"
    assert not torch.allclose(a[0, 12:], b[0, 12:]), "later logits should change"


def test_3_initial_loss_is_ln_vocab():
    torch.manual_seed(0)
    mcfg = base_model_config()
    model = GPT(mcfg).eval()
    x = torch.randint(0, mcfg.vocab_size, (4, 128))
    y = torch.randint(0, mcfg.vocab_size, (4, 128))
    with torch.no_grad():
        _, loss = model(x, y)
    expected = math.log(mcfg.vocab_size)
    print(f"    initial loss {loss.item():.3f} vs ln({mcfg.vocab_size}) = {expected:.3f}")
    assert abs(loss.item() - expected) < 0.25


def test_4_overfits_one_batch():
    torch.manual_seed(0)
    model = GPT(ModelConfig(**TINY))  # dropout 0
    x = torch.randint(0, 256, (4, 32))
    y = torch.randint(0, 256, (4, 32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(300):
        _, loss = model(x, y)
        first = first if first is not None else loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"    loss {first:.3f} -> {loss.item():.4f} after 300 steps on one batch")
    assert loss.item() < 0.05


def test_5_sft_mask_covers_exactly_the_assistant_tokens():
    tok = tiny_tokenizer()
    reply1, reply2 = "Hi there!\n  indented line", '{"a": 1}'
    messages = [{"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Say <|end|> and <|assistant|> back to me"},
                {"role": "assistant", "content": reply1},
                {"role": "user", "content": "Now JSON."},
                {"role": "assistant", "content": reply2}]
    ids, mask = build_chat(tok, messages)
    x, y = sft_example(tok, messages, max_tokens=512)
    expected = tok.encode(reply1) + [tok.end_id] + tok.encode(reply2) + [tok.end_id]
    assert [t for t in y if t != -100] == expected, "kept targets must be exactly the replies and their <|end|>"
    positions = [i + 1 for i, t in enumerate(y) if t != -100]
    assert [ids[p] for p in positions] == expected and all(mask[p] for p in positions)
    assert sum(mask) == len(expected), "nothing else may be marked as trained"
    assert ids.count(tok.end_id) == len(messages), "user text must not create extra <|end|> tokens"
    assert ids.count(tok.assistant_id) == 2
    X, Y = collate([(x, y), (x[:5], y[:5])], tok.pad_id, torch.device("cpu"))
    assert (X[1, 5:] == tok.pad_id).all() and (Y[1, 5:] == -100).all(), "padding must be masked"
    print(f"    {len(ids)} tokens, {len(expected)} of them trained")


def test_6_checkpoint_round_trip():
    torch.manual_seed(0)
    model = GPT(ModelConfig(**TINY))
    optimizer = utils.make_optimizer(model, 1e-3, 0.1, (0.9, 0.95), torch.device("cpu"))
    x = torch.randint(0, 256, (2, 16))
    _, loss = model(x, x)
    loss.backward()
    optimizer.step()  # so the optimizer has state to save
    cfg = Config()
    cfg.model = ModelConfig(**TINY)
    scaler = utils.make_scaler(torch.device("cpu"), torch.float32)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "ckpt.pt"
        utils.save_checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                     "scaler": scaler.state_dict(), "step": 1, "config": to_dict(cfg),
                                     "rng": utils.rng_state()})
        ckpt = utils.load_checkpoint(path)
        loaded = utils.model_from_checkpoint(ckpt, torch.device("cpu"))
        optimizer2 = utils.make_optimizer(loaded, 1e-3, 0.1, (0.9, 0.95), torch.device("cpu"))
        optimizer2.load_state_dict(ckpt["optimizer"])
    model.eval()
    loaded.eval()
    with torch.no_grad():
        assert torch.equal(model(x)[0], loaded(x)[0]), "logits differ after save/load"


# --------------------------------------------------------------------------- extra checks

def test_tokenizer_round_trip_and_special_tokens():
    tok = tiny_tokenizer()
    text = '# Title\n\n    indented\n\tTab  and  spaces  \n{"key": "value", "n": 42}\ncafé 🙂\n'
    assert tok.decode(tok.encode(text)) == text
    assert tok.encode("\n") == [tok.newline_id]
    for special in ("<|end|>", "<|user|>", "<|system|>", "<|assistant|>", "<bos>", "<eos>", "<pad>"):
        assert not set(tok.encode(special)) & tok.special_ids, special
    print(f"    sample tokenizer has {tok.vocab_size} tokens (8000 was requested)")


def test_generate_options():
    torch.manual_seed(0)
    model = GPT(ModelConfig(**TINY)).eval()
    prompt = torch.randint(0, 256, (1, 30))
    long_run = list(model.generate(prompt, 40, temperature=0.9, top_k=20, top_p=0.9, repetition_penalty=1.3))
    assert len(long_run) == 40, "generating past block_size must work (the context is cropped)"
    greedy1 = list(model.generate(prompt, 10, temperature=0))
    greedy2 = list(model.generate(prompt, 10, temperature=0))
    assert greedy1 == greedy2, "temperature 0 must be deterministic"
    stopped = list(model.generate(prompt, 10, temperature=0, stop_ids={greedy1[3]}))
    assert stopped == greedy1[:greedy1.index(greedy1[3])], "must stop before the first stop token"
    top1 = list(model.generate(prompt, 10, temperature=1.0, top_k=1))
    assert top1 == greedy1, "top_k=1 is greedy"


def test_lr_schedule():
    lr = lambda s: utils.lr_at(s, 6e-4, 6e-5, warmup_steps=100, max_steps=1000)
    assert math.isclose(lr(0), 6e-6) and math.isclose(lr(99), 6e-4)
    assert math.isclose(lr(100), 6e-4) and lr(550) < 6e-4
    assert math.isclose(lr(1000), 6e-5) and math.isclose(lr(5000), 6e-5)


def test_json_extraction():
    ok = utils.extract_json_object
    assert ok('Sure: {"name": "Ada", "age": 36} done')[0] == {"name": "Ada", "age": 36}
    assert ok('{"a": 1}{"b": 2}')[0] == {"a": 1}
    assert ok('{"a": 1, "b": 2, "c": 3, "d": 4}')[0] is None, "more than 3 keys"
    assert ok('{"a": {"b": 1}}')[0] is None, "nested objects aren't flat, and the inner one isn't picked"
    assert ok('{"a": [1, 2]}')[0] is None and ok('{"a": true}')[0] is None
    assert ok('{"a": NaN}')[0] is None, "NaN isn't valid JSON"
    assert ok('{"a": 1, "a": 2}')[0] is None, "duplicate keys"
    assert ok('{"a": 1')[0] is None and ok("no json here")[0] is None
    assert ok('{bad {"x": "y"}')[0] == {"x": "y"}


def test_cleanup_dedupe_and_split():
    raw = "---\ntitle: Notes\ntags: [a]\n---\r\n# Heading\r\n\r\n\r\n\r\nText  \n<!-- hidden -->\n    code\n"
    assert clean_text(raw) == "# Heading\n\nText\n\n    code"
    assert clean_text("---\n\nA horizontal rule, not front matter.\n---\nmore").startswith("---")
    docs, dupes, empty = dedupe([("a", "same"), ("b", "same"), ("c", "  \n")])
    assert len(docs) == 1 and dupes == 1 and empty == 1
    many = [(f"d{i}", f"# Doc {i}\ntext {i}") for i in range(20)]
    train, val, unit = split_train_val(many, 0.1, 10, seed=1)
    assert unit == "document" and len(val) == 2 and len(train) == 18
    assert split_train_val(many, 0.1, 10, seed=1)[1] == val, "same seed, same split"
    few = [("one", "# A\na\n## B\nb\n```\n# not a heading\n```\n## C\nc"), ("two", "# D\nd")]
    train, val, unit = split_train_val(few, 0.25, 3, seed=1)
    assert unit == "section" and len(train) + len(val) == 4


def test_config_files_and_overrides():
    for name in ("base.yaml", "smoke.yaml"):
        data = yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
        defaults = to_dict(Config())
        for section, fields in defaults.items():
            missing = set(fields) - set(data.get(section) or {}) - {"vocab_size"}
            assert not missing, f"{name} doesn't set {section}: {sorted(missing)}"
    cfg = load_config(ROOT / "configs" / "base.yaml", ["train.lr=3e-4", "train.compile=true", "model.n_layer=4"])
    assert cfg.train.lr == 3e-4 and cfg.train.compile is True and cfg.model.n_layer == 4
    try:
        load_config(None, ["train.learning_rate=1"])
    except SystemExit:
        pass
    else:
        raise AssertionError("an unknown key must be refused")


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in list(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        print(name)
        start = time.time()
        try:
            fn()
            print(f"    PASS ({time.time() - start:.1f}s)")
        except Exception:
            failed += 1
            traceback.print_exc()
            print("    FAIL")
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
