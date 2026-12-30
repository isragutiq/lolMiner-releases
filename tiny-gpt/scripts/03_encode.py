"""Step 3: encode train.jsonl and val.jsonl into uint16 token files (train.bin, val.bin), one
<bos> ... <eos> run per document, and report document, character and token counts."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.config import cli, resolve
from src.data import Tokenizer, read_jsonl


def encode_split(tok, rows, path) -> int:
    """Write the tokens straight to disk in chunks, so a large corpus never sits in memory at once."""
    n_tokens = 0
    with open(path, "wb") as f:
        for i in range(0, len(rows), 256):
            for ids in tok.sp.encode([row["text"] for row in rows[i:i + 256]]):
                arr = np.array([tok.bos_id] + ids + [tok.eos_id], dtype=np.uint16)
                f.write(arr.tobytes())
                n_tokens += len(arr)
    return n_tokens


def main():
    cfg, _ = cli(__doc__)
    out_dir = resolve(cfg.data.out_dir)
    tok = Tokenizer(out_dir / "tokenizer.model")
    if tok.vocab_size > 2**16:
        raise SystemExit("vocab_size must stay below 65,536 to fit in uint16")

    stats = {}
    for split in ("train", "val"):
        rows = read_jsonl(out_dir / f"{split}.jsonl")
        tokens = encode_split(tok, rows, out_dir / f"{split}.bin")
        stats[split] = {"documents": len(rows), "characters": sum(len(r["text"]) for r in rows), "tokens": tokens}
    meta = {"vocab_size": tok.vocab_size, "tokenizer_sha": tok.sha, **stats}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"{'split':<7}{'documents':>11}{'characters':>14}{'tokens':>12}{'chars/token':>13}")
    for split, s in stats.items():
        print(f"{split:<7}{s['documents']:>11,}{s['characters']:>14,}{s['tokens']:>12,}"
              f"{s['characters'] / max(1, s['tokens']):>13.2f}")
    print(f"\nwrote {out_dir / 'train.bin'}, {out_dir / 'val.bin'} and meta.json (vocab {tok.vocab_size})")

    train_tokens = stats["train"]["tokens"]
    if train_tokens < cfg.data.warn_tokens:
        print(f"\nWARNING: only {train_tokens:,} training tokens (under {cfg.data.warn_tokens:,}). A model this "
              "size will mostly memorize text this small: validation loss will bottom out early and early "
              "stopping will end the run. More text (put it in data/extra/) helps more than any setting.")
    if stats["val"]["tokens"] <= cfg.model.block_size + 1:
        print(f"\nWARNING: the validation split has {stats['val']['tokens']:,} tokens, but training needs more "
              f"than model.block_size + 1 = {cfg.model.block_size + 1}. Add text or lower model.block_size.")


if __name__ == "__main__":
    main()
