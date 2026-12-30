"""Chat with a fine-tuned model in the terminal (GPU or CPU).

    python scripts/chat.py --ckpt checkpoints/sft_best.pt

Commands: /reset (forget the conversation), /json (toggle JSON mode), /temp <value>, /quit.
Settings come from the config saved in the checkpoint; override them like chat.top_k=20."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src import utils
from src.config import config_from_dict, resolve, set_value
from src.data import DEFAULT_SYSTEM, JSON_SYSTEM, Tokenizer, build_chat

HELP = "commands: /reset  /json  /temp <value>  /quit"


def stream_reply(model, tok, prompt_ids, c, temperature, device) -> str:
    """Generate a reply and print it as it is produced. Returns the reply text."""
    idx = torch.tensor([prompt_ids], device=device)
    out, shown = [], ""
    for token in model.generate(idx, c.max_new_tokens, temperature=temperature, top_k=c.top_k, top_p=c.top_p,
                                repetition_penalty=c.repetition_penalty, stop_ids=tok.special_ids):
        out.append(token)
        text = tok.decode(out)
        if text.endswith("\ufffd"):  # half of a multi-byte character such as an emoji: wait for the rest
            continue
        print(text[len(shown):], end="", flush=True)
        shown = text
    text = tok.decode(out)
    print(text[len(shown):])
    return text


def answer_json(model, tok, request, c, device) -> None:
    """JSON mode: low temperature, stop at <|end|>, extract the object, validate it with json.loads,
    and retry up to c.json_retries times. Invalid output is shown as raw text, never as JSON."""
    ids, _ = build_chat(tok, [{"role": "system", "content": JSON_SYSTEM}, {"role": "user", "content": request}],
                        add_generation_prompt=True)
    idx = torch.tensor([ids], device=device)
    failures = []
    for attempt in range(1 + c.json_retries):
        temperature = c.json_temperature + 0.2 * attempt  # a little more variety on each retry
        out = list(model.generate(idx, min(c.max_new_tokens, 96), temperature=temperature, top_k=c.top_k,
                                  stop_ids=tok.special_ids))
        raw = tok.decode(out)
        obj, problem = utils.extract_json_object(raw)
        if obj is not None:
            print(json.dumps(obj, ensure_ascii=False))
            print(f"(valid JSON object, attempt {attempt + 1})")
            return
        failures.append((raw, problem))
        print(f"  attempt {attempt + 1}: {problem}")
    print(f"ERROR: no valid JSON object after {len(failures)} attempts. Raw model output (NOT valid JSON):")
    for n, (raw, problem) in enumerate(failures, 1):
        print(f"  {n}. {raw!r}  <- {problem}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", default="checkpoints/sft_best.pt", help="checkpoint to load")
    parser.add_argument("--device", default="auto", help="auto, cuda or cpu")
    parser.add_argument("--json", action="store_true", help="start in JSON mode")
    parser.add_argument("overrides", nargs="*", metavar="chat.key=value",
                        help="e.g. chat.top_k=20 chat.max_new_tokens=100")
    args = parser.parse_intermixed_args()
    utils.fix_console()

    ckpt = utils.load_checkpoint(resolve(args.ckpt))
    cfg = config_from_dict(ckpt["config"])
    for item in args.overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"override '{item}' should look like chat.key=value")
        set_value(cfg, key, value)
    device = utils.pick_device(args.device)
    tok = Tokenizer(resolve(cfg.data.out_dir) / "tokenizer.model")
    utils.check_tokenizer(ckpt, tok)
    model = utils.model_from_checkpoint(ckpt, device)
    model.eval()
    c = cfg.chat
    if ckpt.get("kind") != "sft":
        print("note: this checkpoint was not fine-tuned for chat, so expect rambling instead of answers")
    block_size = model.cfg.block_size
    reserve = min(c.max_new_tokens, block_size // 2)  # context room kept free for the reply

    temperature, json_mode, history = c.temperature, args.json, []
    print(f"loaded {args.ckpt}: {model.num_params():,} parameters on {device}, context {block_size} tokens")
    print(HELP + ("  (JSON mode is on)" if json_mode else ""))
    while True:
        try:
            line = input("\njson> " if json_mode else "\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            command, _, argument = line.partition(" ")
            if command in ("/quit", "/exit"):
                break
            if command == "/reset":
                history = []
                print("(conversation cleared)")
            elif command == "/json":
                json_mode = not json_mode
                print("(JSON mode on: each request is answered on its own with one validated JSON object)"
                      if json_mode else "(JSON mode off)")
            elif command == "/temp":
                try:
                    value = float(argument)
                except ValueError:
                    value = -1.0
                if value < 0:
                    print("usage: /temp 0.7   (0 = always the most likely token; JSON mode keeps its own low value)")
                else:
                    temperature = value
                    print(f"(temperature {temperature})")
            else:
                print(HELP)
            continue

        if json_mode:
            try:
                answer_json(model, tok, line, c, device)
            except KeyboardInterrupt:
                print("\n(stopped)")
            continue

        history.append({"role": "user", "content": line})
        dropped = False
        while True:
            ids, _ = build_chat(tok, [{"role": "system", "content": DEFAULT_SYSTEM}] + history,
                                add_generation_prompt=True)
            if len(ids) <= block_size - reserve or len(history) == 1:
                break
            history = history[2:]  # the context is full: forget the oldest user/assistant exchange
            dropped = True
        if dropped:
            print("(dropped the oldest turns to fit the context window)")
        if len(ids) > block_size - reserve:
            print("(this message is longer than the context window, so the model only sees its end)")
        print("bot> ", end="", flush=True)
        try:
            reply = stream_reply(model, tok, ids, c, temperature, device)
        except KeyboardInterrupt:
            print("\n(stopped)")
            history.pop()
            continue
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
