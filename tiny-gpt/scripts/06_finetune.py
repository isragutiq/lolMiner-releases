"""Step 6: supervised fine-tuning (SFT) on the chat examples, starting from the pretrained best.pt.

The loss covers only the assistant's tokens and the <|end|> closing each reply; system and user
text, role tokens and padding are masked with -100. Whole template groups are held out for
validation. Keeps sft_best.pt (lowest validation loss) and sft_last.pt, with early stopping."""
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src import utils
from src.config import cli, resolve, to_dict
from src.data import (DEFAULT_SYSTEM, JSON_SYSTEM, Tokenizer, build_chat, collate, group_key, load_chats,
                      sft_example, split_by_group)
from src.model import GPT, ModelConfig

PREVIEW = [(DEFAULT_SYSTEM, "Hello!"), (DEFAULT_SYSTEM, "What is 3 plus 4?"),
           (JSON_SYSTEM, "Extract the name and age as JSON: Lena is 29 years old.")]


def main():
    cfg, _ = cli(__doc__)
    utils.fix_console()
    s, t = cfg.sft, cfg.train
    out_dir = resolve(t.out_dir)
    torch.manual_seed(s.seed)
    device = utils.pick_device(t.device)
    dtype = utils.pick_dtype(device, t.dtype)

    init = utils.load_checkpoint(resolve(s.init_from))
    cfg.data.out_dir = init["config"]["data"]["out_dir"]  # the tokenizer the model was trained with
    tok = Tokenizer(resolve(cfg.data.out_dir) / "tokenizer.model")
    utils.check_tokenizer(init, tok)
    mcfg = ModelConfig(**init["config"]["model"])
    mcfg.dropout = s.dropout
    cfg.model = mcfg
    model = GPT(mcfg)
    model.load_state_dict(init["model"])
    model.to(device)
    print(f"loaded {resolve(s.init_from)}: {model.num_params():,} parameters, trained {init['step']} steps, "
          f"val loss {init['best_val']:.4f} | device {device} | precision {str(dtype).replace('torch.', '')}")

    rows, files = load_chats(resolve(s.data_dir))
    if not rows:
        raise SystemExit(f"no conversations in {resolve(s.data_dir)}/*.jsonl (run scripts/05_make_sft_data.py)")
    train_rows, val_rows = split_by_group(rows, s.val_fraction, s.seed)
    n_groups = len({group_key(r) for r in rows})
    train_ex = [e for e in (sft_example(tok, r["messages"], mcfg.block_size) for r in train_rows) if e]
    val_ex = [e for e in (sft_example(tok, r["messages"], mcfg.block_size) for r in val_rows) if e]
    dropped = len(train_rows) + len(val_rows) - len(train_ex) - len(val_ex)
    if not train_ex or not val_ex:
        raise SystemExit("no usable train or validation examples (are they all longer than the context window?)")
    n_tokens = sum(len(y) for _, y in train_ex)
    n_trained = sum(1 for _, y in train_ex for v in y if v != -100)
    print(f"{len(rows)} conversations from {len(files)} file(s) in {n_groups} template groups -> "
          f"{len(train_ex)} train / {len(val_ex)} val (whole groups per side)"
          + (f"; {dropped} dropped for being longer than block_size={mcfg.block_size}" if dropped else ""))
    print(f"train tokens: {n_tokens:,}, of which {n_trained:,} ({100 * n_trained / n_tokens:.0f}%) are assistant "
          "tokens that carry the loss")

    optimizer = utils.make_optimizer(model, s.lr, s.weight_decay, (t.beta1, t.beta2), device)
    scaler = utils.make_scaler(device, dtype)
    steps_per_epoch = math.ceil(len(train_ex) / s.batch_size)
    total_steps = s.epochs * steps_per_epoch
    print(f"{s.epochs} epoch(s) x {steps_per_epoch} steps = {total_steps} steps | lr {s.lr:g} | "
          f"batch {s.batch_size} | dropout {s.dropout}\n")

    def amp():
        return utils.autocast(device, dtype)

    @torch.no_grad()
    def val_loss() -> float:
        """Mean loss per assistant token over the whole validation set."""
        model.eval()
        total, count = 0.0, 0
        for i in range(0, len(val_ex), s.batch_size):
            x, y = collate(val_ex[i:i + s.batch_size], tok.pad_id, device)
            with amp():
                _, loss = model(x, y)
            n = int((y != -100).sum())
            total, count = total + loss.item() * n, count + n
        model.train()
        return total / count

    def preview() -> None:
        model.eval()
        for system, user in PREVIEW:
            ids, _ = build_chat(tok, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                                add_generation_prompt=True)
            with amp():
                out = list(model.generate(torch.tensor([ids], device=device), 48, temperature=0.0,
                                          stop_ids=tok.special_ids))
            print(f"    user> {user}\n    assistant> {tok.decode(out)!r}")
        model.train()

    step, best, bad_evals = 0, float("inf"), 0

    def state() -> dict:
        return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "step": step, "best_val": best, "bad_evals": bad_evals, "config": to_dict(cfg),
                "rng": utils.rng_state(), "tokenizer_sha": tok.sha, "kind": "sft"}

    def evaluate(epoch) -> bool:
        """Returns True when early stopping says to stop."""
        nonlocal best, bad_evals
        loss = val_loss()
        if not math.isfinite(loss):
            raise FloatingPointError
        if loss < best - t.min_delta:
            best, bad_evals = loss, 0
            utils.save_checkpoint(out_dir / f"{s.out_name}_best.pt", state())
            verdict = f"new best: saved {s.out_name}_best.pt"
        else:
            bad_evals += 1
            verdict = f"no improvement for {bad_evals} evaluation(s) (patience {s.patience})"
        utils.save_checkpoint(out_dir / f"{s.out_name}_last.pt", state())
        print(f"eval @ step {step} (epoch {epoch}): val loss {loss:.4f} (ppl {utils.ppl(loss):.1f}) | {verdict}")
        preview()
        return bool(s.patience) and bad_evals >= s.patience

    baseline = val_loss()
    print(f"before fine-tuning: val loss {baseline:.4f} on assistant tokens (ppl {utils.ppl(baseline):.1f})")
    preview()
    print()

    rng = random.Random(s.seed)
    t0 = time.time()
    try:
        stop = False
        for epoch in range(1, s.epochs + 1):
            order = list(range(len(train_ex)))
            rng.shuffle(order)
            for i in range(0, len(order), s.batch_size):
                x, y = collate([train_ex[j] for j in order[i:i + s.batch_size]], tok.pad_id, device)
                lr = utils.lr_at(step, s.lr, s.min_lr, s.warmup_steps, total_steps)
                utils.set_lr(optimizer, lr)
                with amp():
                    _, loss = model(x, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip if t.grad_clip > 0 else math.inf)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % t.log_interval == 0:
                    value = loss.item()
                    if not math.isfinite(value):
                        raise FloatingPointError
                    print(f"epoch {epoch} step {step:>4}/{total_steps} | loss {value:.4f} | lr {lr:.2e}")
                end_of_epoch = i + s.batch_size >= len(order)
                if step % s.eval_interval == 0 or end_of_epoch:
                    if evaluate(epoch):
                        print(f"early stopping: no new best validation loss for {bad_evals} evaluations")
                        stop = True
                        break
            if stop:
                break
    except KeyboardInterrupt:
        utils.save_checkpoint(out_dir / f"{s.out_name}_last.pt", state())
        print(f"\ninterrupted: saved {s.out_name}_last.pt")
        return
    except FloatingPointError:
        print("The loss became NaN or infinite. Try a lower sft.lr, e.g. sft.lr=2e-5.")
        sys.exit(1)
    except RuntimeError as e:
        if not utils.is_oom(e):
            raise
        print(utils.oom_advice(cfg, sft=True))
        sys.exit(1)

    print(f"\ndone in {(time.time() - t0) / 60:.1f} min. Validation loss went from {baseline:.4f} to {best:.4f}.")
    print(f"chat with it:  python scripts/chat.py --ckpt {Path(t.out_dir).as_posix()}/{s.out_name}_best.pt")


if __name__ == "__main__":
    main()
