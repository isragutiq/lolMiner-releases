"""Data helpers: Markdown cleanup and splitting, the SentencePiece tokenizer, token files for
pretraining, and the chat template and batches for fine-tuning."""
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

# ---------------------------------------------------------------------------------------------
# 1. Reading and cleaning Markdown
# ---------------------------------------------------------------------------------------------

FRONT_MATTER = re.compile(r"\A---[ \t]*\n(?=[\w-]+[ \t]*:).*?\n(?:---|\.\.\.)[ \t]*(?:\n|\Z)", re.DOTALL)
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")  # everything but tab and newline
HEADING = re.compile(r"#{1,6}\s")


def clean_text(text: str) -> str:
    """Light cleanup that keeps the Markdown: line endings, YAML front matter, HTML comments,
    stray control characters, trailing spaces and runs of blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text.replace("\ufeff", ""))
    text = FRONT_MATTER.sub("", text, count=1)
    text = HTML_COMMENT.sub("", text)
    text = CONTROL_CHARS.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)  # at most one blank line in a row
    return text.strip("\n")


def read_folder(folder, suffixes) -> list:
    """Read every file under folder (recursively) whose suffix is in suffixes, as cleaned UTF-8 text.
    Returns [(relative_name, text)], sorted by name so the result is the same on every OS."""
    folder = Path(folder)
    files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in suffixes]
    docs = []
    for path in sorted(files, key=lambda p: p.relative_to(folder).as_posix()):
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")  # -sig drops a byte-order mark if there is one
        except UnicodeDecodeError:
            print(f"  warning: {path.name} is not valid UTF-8; bad bytes were replaced with U+FFFD")
            text = raw.decode("utf-8", errors="replace")
        docs.append((path.relative_to(folder).as_posix(), clean_text(text)))
    return docs


def dedupe(docs, seen=None):
    """Drop empty documents and exact duplicates (compared after cleanup).
    Returns (kept, n_duplicates, n_empty). Pass the same `seen` set to dedupe across folders."""
    seen = set() if seen is None else seen
    kept, n_dupes, n_empty = [], 0, 0
    for name, text in docs:
        if not text.strip():
            n_empty += 1
            continue
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
        if digest in seen:
            n_dupes += 1
            continue
        seen.add(digest)
        kept.append((name, text))
    return kept, n_dupes, n_empty


def split_sections(text: str) -> list:
    """Split a Markdown document before each heading. '#' lines inside code blocks don't count."""
    sections, current, in_code = [], [], False
    for line in text.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
        elif not in_code and HEADING.match(line) and any(s.strip() for s in current):
            sections.append("\n".join(current).strip("\n"))
            current = []
        current.append(line)
    sections.append("\n".join(current).strip("\n"))
    return [s for s in sections if s.strip()]


def split_train_val(docs, val_fraction, min_units, seed):
    """Hold out val_fraction of the documents, chosen with a fixed seed. With fewer than min_units
    documents, split by Markdown section instead, and failing that by paragraph.
    Returns (train, val, unit) where unit says which of the three was used."""
    units, unit = docs, "document"
    if len(units) < min_units:
        units = [(f"{name}#section{i}", s) for name, text in docs for i, s in enumerate(split_sections(text), 1)]
        unit = "section"
    if len(units) < min_units:
        units = [(f"{name}#paragraph{i}", p) for name, text in docs
                 for i, p in enumerate(text.split("\n\n"), 1) if p.strip()]
        unit = "paragraph"
    if len(units) < 2:
        raise SystemExit("Not enough text to hold out a validation set. Add more files.")
    order = list(range(len(units)))
    random.Random(seed).shuffle(order)
    n_val = min(len(units) - 1, max(1, round(val_fraction * len(units))))
    val_ids = set(order[:n_val])
    train = [u for i, u in enumerate(units) if i not in val_ids]
    val = [u for i, u in enumerate(units) if i in val_ids]
    return train, val, unit


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path) -> list:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} not found (did you run the previous step?)")
    rows = []
    with open(path, encoding="utf-8-sig") as f:  # -sig: files saved by Windows Notepad may start with a BOM
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise SystemExit(f"{path}, line {n}: not valid JSON ({e.msg})") from None
    return rows


# ---------------------------------------------------------------------------------------------
# 2. The tokenizer
# ---------------------------------------------------------------------------------------------

ROLE_PIECES = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]


def train_tokenizer(lines, model_prefix, vocab_size, character_coverage=0.9995) -> int:
    """Train a SentencePiece BPE model on a list of text lines and write <model_prefix>.model.
    If the text is too small for vocab_size, retry with the largest size SentencePiece says the
    text supports. Returns the vocab size actually used."""
    while True:
        try:
            spm.SentencePieceTrainer.train(
                sentence_iterator=iter(lines),
                model_prefix=str(model_prefix),
                model_type="bpe",
                vocab_size=vocab_size,
                character_coverage=character_coverage,  # rarer characters are spelled as bytes
                byte_fallback=True,                    # any text can be encoded, nothing becomes <unk>
                normalization_rule_name="identity",    # keep the text exactly as it is
                remove_extra_whitespaces=False,        # keep indentation and double spaces
                add_dummy_prefix=False,                # don't add a space at the start of the text
                allow_whitespace_only_pieces=True,     # learn pieces like "▁▁▁▁" for indentation
                split_digits=True,                     # numbers are written digit by digit
                user_defined_symbols=["\n"],           # a newline is always its own token
                control_symbols=ROLE_PIECES,           # only ever inserted by ID, never read from text
                pad_id=0, unk_id=1, bos_id=2, eos_id=3,
                pad_piece="<pad>", unk_piece="<unk>", bos_piece="<bos>", eos_piece="<eos>",
                max_sentence_length=16384,             # in bytes; longer lines are skipped
                input_sentence_size=2_000_000,         # sample at most this many lines (memory, time)
                shuffle_input_sentence=True,
                minloglevel=2,                         # print errors only
            )
            return vocab_size
        except RuntimeError as e:
            match = re.search(r"value <= (\d+)", str(e))
            if not match or int(match.group(1)) >= vocab_size:
                raise
            smaller = int(match.group(1))
            print(f"  the text only supports {smaller} tokens (asked for {vocab_size}); retrying with {smaller}")
            vocab_size = smaller


class Tokenizer:
    """SentencePiece plus the IDs of the special tokens."""

    def __init__(self, model_file):
        model_file = Path(model_file)
        if not model_file.exists():
            raise SystemExit(f"tokenizer not found: {model_file} (run scripts/02_train_tokenizer.py)")
        self.sp = spm.SentencePieceProcessor(model_file=str(model_file))
        self.sha = hashlib.sha1(model_file.read_bytes()).hexdigest()[:16]  # detects a retrained tokenizer
        self.vocab_size = self.sp.get_piece_size()
        self.pad_id, self.unk_id, self.bos_id, self.eos_id = 0, 1, 2, 3
        role_ids = [self.sp.piece_to_id(p) for p in ROLE_PIECES]
        if self.sp.id_to_piece(self.bos_id) != "<bos>" or self.unk_id in role_ids:
            raise SystemExit(f"{model_file} lacks the special tokens; retrain it with scripts/02_train_tokenizer.py")
        self.system_id, self.user_id, self.assistant_id, self.end_id = role_ids
        self.special_ids = {self.pad_id, self.bos_id, self.eos_id, *role_ids}
        self.newline_id = self.sp.piece_to_id("\n")

    def encode(self, text: str) -> list:
        """Plain text to IDs. Special tokens are never parsed out of text: '<|end|>' stays 7 characters."""
        return self.sp.encode(text)

    def decode(self, ids) -> str:
        return self.sp.decode([int(i) for i in ids])


# ---------------------------------------------------------------------------------------------
# 3. Token files for pretraining
# ---------------------------------------------------------------------------------------------

def load_tokens(path) -> np.ndarray:
    """Open a uint16 token file without reading it into memory."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        raise SystemExit(f"{path} is missing or empty (run scripts/03_encode.py)")
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_windows(data, starts, block_size, device):
    """Inputs x = data[s : s+T] and targets y = data[s+1 : s+T+1]: the same window shifted by one."""
    x = torch.stack([torch.from_numpy(data[s:s + block_size].astype(np.int64)) for s in starts])
    y = torch.stack([torch.from_numpy(data[s + 1:s + 1 + block_size].astype(np.int64)) for s in starts])
    if device.type == "cuda":  # pinned memory lets the copy to the GPU overlap with compute
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def random_batch(data, batch_size, block_size, device):
    """batch_size windows starting at random positions."""
    starts = torch.randint(len(data) - block_size, (batch_size,)).tolist()
    return get_windows(data, starts, block_size, device)


def eval_starts(n_tokens, block_size, n_windows) -> list:
    """Evenly spaced, fixed window positions, so every evaluation scores exactly the same text."""
    return np.linspace(0, n_tokens - block_size - 1, n_windows).astype(np.int64).tolist()


# ---------------------------------------------------------------------------------------------
# 4. Chat template and fine-tuning data
# ---------------------------------------------------------------------------------------------

DEFAULT_SYSTEM = "You are a helpful assistant."
JSON_SYSTEM = "You reply with one JSON object and nothing else."
ROLES = ("system", "user", "assistant")


def build_chat(tok: Tokenizer, messages, add_generation_prompt=False):
    """The one definition of the chat template, used for fine-tuning and by chat.py:

        <bos><|system|>...<|end|><|user|>...<|end|><|assistant|>...<|end|> (more turns ...)

    Role tokens are added by ID. Message text goes through tok.encode, which never produces them.
    Returns (ids, mask): mask[i] is 1 where ids[i] is assistant text or the <|end|> closing it.
    add_generation_prompt=True ends the sequence with <|assistant|>, ready for the model's reply."""
    role_ids = {"system": tok.system_id, "user": tok.user_id, "assistant": tok.assistant_id}
    ids, mask = [tok.bos_id], [0]
    for message in messages:
        body = tok.encode(message["content"])
        trained = 1 if message["role"] == "assistant" else 0
        ids += [role_ids[message["role"]]] + body + [tok.end_id]
        mask += [0] + [trained] * (len(body) + 1)
    if add_generation_prompt:
        ids.append(tok.assistant_id)
        mask.append(0)
    return ids, mask


def sft_example(tok: Tokenizer, messages, max_tokens):
    """Shift by one for next-token prediction and hide (-100) every target that isn't assistant text
    or its <|end|>. Returns (x, y), or None if the conversation is longer than max_tokens + 1."""
    ids, mask = build_chat(tok, messages)
    if len(ids) > max_tokens + 1:
        return None
    x = ids[:-1]
    y = [t if m else -100 for t, m in zip(ids[1:], mask[1:])]
    return x, y


def collate(examples, pad_id, device):
    """Pad (x, y) pairs to one length. The padding goes at the end, where causal attention keeps
    real tokens from seeing it, and its targets are -100 so it adds nothing to the loss."""
    T = max(len(x) for x, _ in examples)
    X = torch.full((len(examples), T), pad_id, dtype=torch.long)
    Y = torch.full((len(examples), T), -100, dtype=torch.long)
    for i, (x, y) in enumerate(examples):
        X[i, :len(x)] = torch.tensor(x)
        Y[i, :len(y)] = torch.tensor(y)
    return X.to(device), Y.to(device)


def load_chats(folder):
    """Read every *.jsonl file in folder. One conversation per line:
        {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}, ...], "group": "optional"}
    or the short form {"system": "...", "user": "...", "assistant": "..."}. A conversation without a
    system message gets DEFAULT_SYSTEM, because chat.py always sends one. Exact duplicates are dropped.
    Returns (rows, files)."""
    files = sorted(Path(folder).glob("*.jsonl"))
    rows, seen = [], set()
    for path in files:
        for n, row in enumerate(read_jsonl(path), 1):
            where = f"{path.name}, conversation {n}"
            if "messages" not in row:
                row = {"group": row.get("group"),
                       "messages": [{"role": r, "content": row[r]} for r in ROLES if r in row]}
            messages = row["messages"]
            if not isinstance(messages, list) or not messages or not all(
                    isinstance(m, dict) and m.get("role") in ROLES and isinstance(m.get("content"), str)
                    for m in messages):
                raise SystemExit(f"{where}: each message needs a role (system, user or assistant) and text content")
            if not any(m["role"] == "assistant" for m in messages):
                raise SystemExit(f"{where}: has no assistant message, so there is nothing to learn from it")
            messages = [{"role": m["role"], "content": m["content"]} for m in messages]
            if messages[0]["role"] != "system":
                messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM})
            key = json.dumps(messages, sort_keys=True)
            if key not in seen:
                seen.add(key)
                rows.append({"group": row.get("group"), "messages": messages})
    return rows, files


def group_key(row) -> str:
    """Conversations made from the same template share a group. Without a "group" field, the first
    8 words of the first user message (digits and punctuation ignored) stand in for the template."""
    if row.get("group"):
        return str(row["group"])
    user = next((m["content"] for m in row["messages"] if m["role"] == "user"), "")
    words = re.sub(r"[^a-z]+", " ", user.lower()).split()
    return "auto:" + " ".join(words[:8])


def split_by_group(rows, val_fraction, seed):
    """Put whole groups on one side, so near-identical examples never appear in both splits."""
    groups = {}
    for row in rows:
        groups.setdefault(group_key(row), []).append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    if len(keys) < 2:
        print("  warning: all examples look alike (one group), so the split is random")
        shuffled = rows[:]
        random.Random(seed).shuffle(shuffled)
        n_val = max(1, round(val_fraction * len(rows)))
        return shuffled[n_val:], shuffled[:n_val]
    target = max(1, round(val_fraction * len(rows)))
    train, val = [], []
    for key in keys:
        group = groups[key]
        if len(val) < target and len(val) + len(group) <= 2 * target:
            val += group
        else:
            train += group
    if not val:  # every group is large: hold out the smallest one
        smallest = min(keys, key=lambda k: len(groups[k]))
        val = groups[smallest]
        train = [row for k in keys if k != smallest for row in groups[k]]
    return train, val
