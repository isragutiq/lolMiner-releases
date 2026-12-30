"""Step 2: train the SentencePiece BPE tokenizer on the training split only (validation text is
never seen), then check that encoding and decoding gives back exactly the same text, including
newlines, indentation and JSON. Writes tokenizer.model to data.out_dir."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import cli, resolve
from src.data import Tokenizer, read_jsonl, train_tokenizer
from src.utils import fix_console

CHECK_TEXT = (
    "# Shopping list\n"
    "\n"
    "- apples\n"
    "    - green, not red\n"
    "\tA tab-indented line  with  double spaces.\n"
    "```python\n"
    "def total(prices):\n"
    "    return sum(prices)  # two spaces before the comment\n"
    "```\n"
    '{"name": "Ada", "age": 36, "tags": ["x", "y"], "ok": true}\n'
    "Unicode: café, naïve, 東京, 🙂\n"
    "\n\n"
    "   three leading spaces, and a newline at the end\n"
)


def check(condition, message):
    if not condition:
        raise SystemExit(f"tokenizer check failed: {message}")


def main():
    cfg, _ = cli(__doc__)
    fix_console()
    out_dir = resolve(cfg.data.out_dir)
    rows = read_jsonl(out_dir / "train.jsonl")
    # SentencePiece learns from lines. "\n" is a reserved token, so it doesn't need to appear in them.
    lines = [line for row in rows for line in row["text"].split("\n") if line.strip()]
    print(f"training BPE (vocab {cfg.tokenizer.vocab_size}) on {len(lines):,} lines of the training split")
    prefix = out_dir / "tokenizer"
    size = train_tokenizer(lines, prefix, cfg.tokenizer.vocab_size, cfg.tokenizer.character_coverage)

    tok = Tokenizer(prefix.with_suffix(".model"))
    note = f" (asked for {cfg.tokenizer.vocab_size})" if size != cfg.tokenizer.vocab_size else ""
    print(f"saved {prefix}.model: {tok.vocab_size} tokens{note}")
    print("training reads vocab_size from this file, so the model config needs no change")

    ids = tok.encode(CHECK_TEXT)
    check(tok.decode(ids) == CHECK_TEXT, "decode(encode(text)) is not identical to the text")
    check(ids.count(tok.newline_id) == CHECK_TEXT.count("\n"), "each newline should be exactly one token")
    for special in ("<|end|>", "<|user|>", "<|assistant|>", "<bos>"):
        check(not set(tok.encode(f"a {special} b")) & tok.special_ids,
              f"{special} typed as text must not become a special token")
    print(f"round trip OK: {len(CHECK_TEXT)} characters -> {len(ids)} tokens -> identical text")
    print("special tokens typed as plain text stay plain text: OK")
    print("ids: <pad>=0 <unk>=1 <bos>=2 <eos>=3 "
          f"<|system|>={tok.system_id} <|user|>={tok.user_id} <|assistant|>={tok.assistant_id} "
          f"<|end|>={tok.end_id} newline={tok.newline_id}")
    sample = '    if ok:\n        return {"a": 12}'
    print(f"\nhow {sample!r} is split into tokens:\n  {tok.sp.encode(sample, out_type=str)}")


if __name__ == "__main__":
    main()
