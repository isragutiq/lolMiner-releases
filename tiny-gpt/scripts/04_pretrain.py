"""Step 4: pretrain the GPT on train.bin with next-token prediction on random windows.

Prints loss, learning rate, tokens/sec and peak VRAM, evaluates on fixed train and validation
windows, prints a sample at every evaluation and writes log.csv. Keeps best.pt (lowest validation
loss) and last.pt, stops early when validation stops improving, and continues with --resume."""
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src import utils
from src.config import cli, resolve, to_dict
from src.data import Tokenizer, eval_starts, get_windows, load_tokens, random_batch
from src.model import GPT, ModelConfig

LOG_FIELDS = ["step", "train_loss", "val_loss", "train_ppl", "val_ppl", "gap", "lr",
              "tokens_per_sec", "peak_vram", "minutes"]


def main():
    cfg, args = cli(__doc__, lambda p: p.add_argument(
        "--resume", action="store_true", help="continue from last.pt in train.out_dir"))
    utils.fix_console()
    t = cfg.train
    data_dir, out_dir = resolve(cfg.data.out_dir), resolve(t.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(t.seed)
    device = utils.pick_device(t.device)
    dtype = utils.pick_dtype(device, t.dtype)
    torch.set_float32_matmul_precision("high")  # allow TF32 for the few fp32 matmuls left on RTX GPUs

    tok = Tokenizer(data_dir / "tokenizer.model")
    train_data, val_data = load_tokens(data_dir / "train.bin"), load_tokens(data_dir / "val.bin")
    cfg.model.vocab_size = tok.vocab_size  # the tokenizer decides the vocabulary size

    ckpt = None
    if args.resume:
        ckpt = utils.load_checkpoint(out_dir / "last.pt")
        utils.check_tokenizer(ckpt, tok)
        saved = ModelConfig(**ckpt["config"]["model"])
        if saved != cfg.model:
            print(f"note: resuming keeps the model settings saved in last.pt ({saved}); model.* changes are ignored")
        cfg.model = saved

    T, B = cfg.model.block_size, t.micro_batch_size
    for name, data in (("train", train_data), ("val", val_data)):
        if len(data) <= T + 1:
            raise SystemExit(f"the {name} split has {len(data):,} tokens, but needs more than "
                             f"model.block_size + 1 = {T + 1}. Add text or lower model.block_size.")

    model = GPT(cfg.model).to(device)
    optimizer = utils.make_optimizer(model, t.lr, t.weight_decay, (t.beta1, t.beta2), device)
    scaler = utils.make_scaler(device, dtype)
    step, best_val, bad_evals, last_eval = 0, float("inf"), 0, None
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])  # also restores the saved betas and weight decay;
        scaler.load_state_dict(ckpt["scaler"])        # lr is set from the config at every step
        step, best_val, bad_evals, last_eval = ckpt["step"], ckpt["best_val"], ckpt["bad_evals"], ckpt["last_eval"]
        utils.set_rng_state(ckpt["rng"])
        print(f"resumed from {out_dir / 'last.pt'} at step {step} (best val loss so far {best_val:.4f})")
        if t.patience and bad_evals >= t.patience:
            print(f"note: this run had stopped early; raise train.patience above {bad_evals} to train longer")
    train_model = torch.compile(model) if t.compile else model  # the compiled version shares the weights

    def amp():
        return utils.autocast(device, dtype)

    tokens_per_step = B * t.grad_accum_steps * T
    epoch_steps = len(train_data) / tokens_per_step
    print(f"device {device} | precision {str(dtype).replace('torch.', '')} | torch.compile {'on' if t.compile else 'off'}")
    print(f"model: {model.num_params():,} parameters ({model.num_params(non_embedding=True):,} without "
          f"embeddings) | vocab {cfg.model.vocab_size} | context {T}")
    print(f"data: {len(train_data):,} train / {len(val_data):,} val tokens")
    print(f"one optimizer step = {B} x {t.grad_accum_steps} x {T} = {tokens_per_step:,} tokens; one epoch is "
          f"{epoch_steps:.1f} steps, so max_steps={t.max_steps} is {t.max_steps / epoch_steps:.1f} epochs")

    @torch.no_grad()
    def evaluate():
        """Mean loss over the same fixed windows every time, so evaluations compare fairly."""
        train_model.eval()
        result = {}
        for name, data in (("train", train_data), ("val", val_data)):
            starts = eval_starts(len(data), T, t.eval_iters * B)
            total = 0.0
            for i in range(0, len(starts), B):
                x, y = get_windows(data, starts[i:i + B], T, device)
                with amp():
                    _, loss = train_model(x, y)
                total += loss.item()
            result[name] = total / t.eval_iters
        train_model.train()
        return result

    def sample() -> str:
        model.eval()
        prompt = torch.tensor([[tok.bos_id]], device=device)
        with amp():
            ids = list(model.generate(prompt, t.sample_tokens, temperature=0.8, top_k=50, stop_ids={tok.eos_id}))
        model.train()
        return tok.decode(ids)

    def state() -> dict:
        return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "step": step, "best_val": best_val, "bad_evals": bad_evals, "last_eval": last_eval,
                "config": to_dict(cfg), "rng": utils.rng_state(), "tokenizer_sha": tok.sha, "kind": "pretrain"}

    log = utils.CSVLogger(out_dir / "log.csv", LOG_FIELDS, resume=args.resume)
    if step >= t.max_steps:
        print(f"already at step {step} = train.max_steps; raise train.max_steps to train longer")
        return
    print(f"training steps {step + 1}-{t.max_steps}; evaluating every {t.eval_interval} steps "
          f"(early-stopping patience {t.patience})\n")

    model.train()
    x, y = random_batch(train_data, B, T, device)
    t_start = t_last = time.time()
    tokens_since, loss_since, steps_since, tokens_per_sec = 0, 0.0, 0, 0.0
    try:
        while step < t.max_steps:
            lr = utils.lr_at(step, t.lr, t.min_lr, t.warmup_steps, t.max_steps)
            utils.set_lr(optimizer, lr)  # the schedule moves once per optimizer step, not per micro-batch
            step_loss = torch.zeros((), device=device)
            for _ in range(t.grad_accum_steps):
                with amp():
                    _, loss = train_model(x, y)
                    loss = loss / t.grad_accum_steps  # so the summed gradients are an average
                x, y = random_batch(train_data, B, T, device)  # load the next batch while the GPU works
                scaler.scale(loss).backward()
                step_loss += loss.detach()
            scaler.unscale_(optimizer)  # clip the true gradients, not the fp16-scaled ones
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip if t.grad_clip > 0 else math.inf)
            scaler.step(optimizer)  # with fp16, skips the update if the gradients overflowed
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            tokens_since += tokens_per_step
            loss_since += step_loss
            steps_since += 1

            if step % t.log_interval == 0 or step == 1:
                train_loss = float(loss_since) / steps_since  # float() waits for the GPU
                if not math.isfinite(train_loss):
                    raise FloatingPointError
                now = time.time()
                tokens_per_sec = tokens_since / max(now - t_last, 1e-9)
                print(f"step {step:>6} | loss {train_loss:.4f} | lr {lr:.2e} | grad norm {float(grad_norm):6.2f} "
                      f"| {tokens_per_sec:>9,.0f} tok/s | peak VRAM {utils.peak_vram(device)}")
                t_last, tokens_since, loss_since, steps_since = now, 0, 0.0, 0

            if step % t.eval_interval == 0 or step == t.max_steps:
                losses = evaluate()
                tr, va = losses["train"], losses["val"]
                if not (math.isfinite(tr) and math.isfinite(va)):
                    raise FloatingPointError
                print(f"\neval @ step {step}: train {tr:.4f} (ppl {utils.ppl(tr):.1f}) | "
                      f"val {va:.4f} (ppl {utils.ppl(va):.1f}) | gap {va - tr:+.4f}")
                if last_eval and va > last_eval["val"] and tr < last_eval["train"]:
                    print("  WARNING: validation loss rose while training loss fell, so the model is starting "
                          "to memorize. best.pt keeps the best point (see README: Overfitting).")
                last_eval = losses
                text = sample()  # sample before saving, so --resume continues the same random stream
                if va < best_val - t.min_delta:
                    best_val, bad_evals = va, 0
                    utils.save_checkpoint(out_dir / "best.pt", state())
                    print("  new best validation loss: saved best.pt")
                else:
                    bad_evals += 1
                    print(f"  no improvement for {bad_evals} evaluation(s) (patience {t.patience})")
                utils.save_checkpoint(out_dir / "last.pt", state())
                log.log(step=step, train_loss=round(tr, 4), val_loss=round(va, 4), train_ppl=round(utils.ppl(tr), 2),
                        val_ppl=round(utils.ppl(va), 2), gap=round(va - tr, 4), lr=f"{lr:.3e}",
                        tokens_per_sec=round(tokens_per_sec), peak_vram=utils.peak_vram(device),
                        minutes=round((time.time() - t_start) / 60, 2))
                print("  sample:\n    " + text.replace("\n", "\n    ") + "\n")
                t_last, tokens_since = time.time(), 0  # don't count evaluation time in tokens/sec
                if t.patience and bad_evals >= t.patience:
                    print(f"early stopping: no new best validation loss for {bad_evals} evaluations")
                    break
    except KeyboardInterrupt:
        utils.save_checkpoint(out_dir / "last.pt", state())
        print(f"\ninterrupted: saved last.pt at step {step}. Continue with --resume.")
        return
    except FloatingPointError:
        print(utils.NAN_ADVICE)
        sys.exit(1)
    except RuntimeError as e:  # torch.cuda.OutOfMemoryError is a RuntimeError too
        if not utils.is_oom(e):
            raise
        print(utils.oom_advice(cfg))
        sys.exit(1)

    minutes = (time.time() - t_start) / 60
    print(f"done after {step} steps in {minutes:.1f} min. Best validation loss {best_val:.4f} "
          f"(perplexity {utils.ppl(best_val):.1f}) is in {out_dir / 'best.pt'}; the log is {out_dir / 'log.csv'}")


if __name__ == "__main__":
    main()
