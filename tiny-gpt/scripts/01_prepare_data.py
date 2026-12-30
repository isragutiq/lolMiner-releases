"""Step 1: read the Markdown files, clean them lightly, drop exact duplicates and split them
90/10 into train and validation by document (fixed seed), before any tokenizer is trained.
Writes train.jsonl and val.jsonl to data.out_dir."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import cli, resolve
from src.data import dedupe, read_folder, split_train_val, write_jsonl
from src.utils import fix_console


def main():
    cfg, _ = cli(__doc__)
    fix_console()
    d = cfg.data
    raw_dir, out_dir = resolve(d.raw_dir), resolve(d.out_dir)

    docs = read_folder(raw_dir, {".md", ".markdown"}) if raw_dir.exists() else []
    if not docs:
        raise SystemExit(f"No .md files found in {raw_dir}. Copy your Markdown files there, "
                         "or try the bundled sample first: --config configs/smoke.yaml")
    seen = set()
    docs, n_dupes, n_empty = dedupe(docs, seen)
    print(f"{raw_dir}: {len(docs) + n_dupes + n_empty} files -> {len(docs)} documents "
          f"(dropped: {n_dupes} exact duplicate(s), {n_empty} empty file(s))")
    if not docs:
        raise SystemExit("Every file was empty after cleanup.")

    train, val, unit = split_train_val(docs, d.val_fraction, d.min_docs, d.seed)
    if unit != "document":
        print(f"NOTE: only {len(docs)} documents (fewer than data.min_docs={d.min_docs}), so the split is "
              f"by {unit} instead of by document. Parts of one document can land on both sides, which "
              "makes the validation loss look a little better than it really is.")

    extra = []
    extra_dir = resolve(d.extra_dir) if d.extra_dir else None
    if extra_dir is not None and extra_dir.exists():
        extra, x_dupes, _ = dedupe(read_folder(extra_dir, {".txt", ".md"}), seen)
        if extra or x_dupes:
            print(f"{extra_dir}: {len(extra)} extra files added to the training split only "
                  f"({x_dupes} duplicates dropped)")

    train_rows = [{"source": name, "text": text} for name, text in train]
    train_rows += [{"source": "extra/" + name, "text": text} for name, text in extra]
    val_rows = [{"source": name, "text": text} for name, text in val]
    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "val.jsonl", val_rows)

    chars = {name: sum(len(r["text"]) for r in rows) for name, rows in (("train", train_rows), ("val", val_rows))}
    print(f"\n{'split':<7}{unit + 's':>12}{'characters':>14}")
    print(f"{'train':<7}{len(train_rows):>12,}{chars['train']:>14,}")
    print(f"{'val':<7}{len(val_rows):>12,}{chars['val']:>14,}")
    share = 100 * chars["val"] / (chars["train"] + chars["val"])
    print(f"\nsplit by {unit} with seed {d.seed}; validation holds {share:.1f}% of the characters")
    print(f"wrote {out_dir / 'train.jsonl'} and {out_dir / 'val.jsonl'} (token counts come in step 3)")


if __name__ == "__main__":
    main()
