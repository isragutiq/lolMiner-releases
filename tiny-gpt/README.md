# tiny-gpt

Train a small GPT-style language model from scratch on your own Markdown notes, then fine-tune it
into a simple chat assistant with a JSON mode. Everything is plain PyTorch, written to be read:
no Hugging Face, Lightning or wandb.

- **Model:** 8 layers, 6 heads, 384 wide, 512-token context: 17,465,088 parameters with an
  8000-token vocabulary.
- **Hardware:** written for one RTX 4070 (12 GB). The smoke test runs on any CPU in about a minute.
- **Software:** Python 3.10+ (3.12 recommended), with torch, sentencepiece, numpy and pyyaml.

Run every command from this `tiny-gpt/` folder.

## Contents

1. [What was tested, and what wasn't](#1-what-was-tested-and-what-wasnt)
2. [Install](#2-install)
3. [Smoke test](#3-smoke-test-the-whole-pipeline-in-about-a-minute)
4. [The real run, step by step](#4-the-real-run-step-by-step)
5. [A weekend plan](#5-a-weekend-plan)
6. [How each part works](#6-how-each-part-works)
7. [Overfitting: what to change, in order](#7-overfitting-what-to-change-in-order)
8. [Troubleshooting](#8-troubleshooting)
9. [What to expect](#9-what-to-expect)
10. [Files](#10-files)

## 1. What was tested, and what wasn't

The code was run on a Linux machine with a 4-core CPU and **no GPU**, under two setups:
Python 3.13 with torch 2.16.0, and Python 3.10 with torch 2.14.1. Both gave identical losses.

**Tested and passing:**

- All 12 checks in `tests/test_model.py` pass, under both setups (output below). They also pass under pytest.
- The full smoke pipeline (steps 1 to 6 and the chat CLI) works end to end.
- `--resume` works after Ctrl-C and after raising `train.max_steps`.
- These training modes each ran briefly on the CPU:
  - bf16 autocast
  - fp16 autocast with the GradScaler
  - `train.compile=true`
- The full base.yaml model took 3 optimizer steps on the CPU.

**Not tested:**

- A CUDA GPU (there was none), so the speed and VRAM figures below are estimates.
- Windows and WSL2.
- A full 5000-step run on a real multi-megabyte dataset.

Test output (Python 3.13, CPU):

```
test_1_shapes_and_param_count
    base.yaml: 17,465,088 parameters (14,196,480 without embeddings)
test_2_causality
test_3_initial_loss_is_ln_vocab
    initial loss 9.072 vs ln(8000) = 8.987
test_4_overfits_one_batch
    loss 5.539 -> 0.0035 after 300 steps on one batch
test_5_sft_mask_covers_exactly_the_assistant_tokens
    55 tokens, 17 of them trained
test_6_checkpoint_round_trip
test_tokenizer_round_trip_and_special_tokens
test_generate_options
test_lr_schedule
test_json_extraction
test_cleanup_dedupe_and_split
test_config_files_and_overrides

12 passed, 0 failed
```

(The real output prints `PASS (time)` under each test name; those lines are left out above.)

## 2. Install

### NVIDIA driver

- **Windows:** install the current GeForce driver, from the NVIDIA App or nvidia.com/drivers.
- **WSL2:** install the driver **on Windows only**. Never install a Linux NVIDIA driver inside WSL;
  WSL uses the Windows one.
- **Linux:** install your distribution's NVIDIA driver package.

Then check: `nvidia-smi` should list the RTX 4070. The "CUDA Version" in its top-right corner is the
newest CUDA your driver supports. PyTorch's CUDA 13 builds need driver 580 or newer.

### Python and a virtual environment

Python 3.12 is the safest choice. Python 3.10 works, but newer torch releases need 3.11 or later:
torch 2.14 was the last with 3.10 wheels, and it was tested here.

Windows (PowerShell, Python from python.org):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
once. Or use cmd.exe and run `.venv\Scripts\activate.bat`.

Linux / WSL2 (Ubuntu 24.04 ships Python 3.12; first `sudo apt install python3-venv` if needed):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### PyTorch with CUDA, then the rest

Install PyTorch **before** `requirements.txt`. Open the selector at
https://pytorch.org/get-started/locally/, choose *Stable*, your OS, *Pip*, *Python* and the newest
CUDA version, and run the command it shows. For torch 2.16 it should be:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu132
```

- **Windows:** this step matters. A plain `pip install torch` on Windows installs a CPU-only build.
- **Linux and WSL2:** the plain `pip install torch` from PyPI already includes CUDA (2.16.0 is a
  CUDA 13.2 build), so either command works.
- pytorch.org could not be reached from the machine this was written on. Check the `cu132` part
  against the selector. Any CUDA 12.x or 13.x build runs on an RTX 4070.

Then install the other three packages:

```bash
pip install -r requirements.txt
```

### Check the GPU

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

Expected (version numbers vary):

```
2.16.0+cu132 True
NVIDIA GeForce RTX 4070 True
```

If you see `False`, or a version ending in `+cpu`, you have the CPU build. Run `pip uninstall torch`,
then install again with the `--index-url` command. If `nvidia-smi` also fails, the driver is the
problem, not PyTorch.

## 3. Smoke test: the whole pipeline in about a minute

`configs/smoke.yaml` runs every step on the 14 sample files in `data/sample/`, using a
172k-parameter model. It writes only to `data/smoke/`, `checkpoints/smoke/` and `data/sft/`, so it
never touches a real run. On your PC it uses the GPU automatically. Add `train.device=cpu` to steps
4 and 6 to try the CPU path, and `--device cpu` to chat.py.

```bash
python tests/test_model.py
python scripts/01_prepare_data.py --config configs/smoke.yaml
python scripts/02_train_tokenizer.py --config configs/smoke.yaml
python scripts/03_encode.py --config configs/smoke.yaml
python scripts/04_pretrain.py --config configs/smoke.yaml
python scripts/05_make_sft_data.py --config configs/smoke.yaml
python scripts/06_finetune.py --config configs/smoke.yaml
python scripts/chat.py --ckpt checkpoints/smoke/sft_best.pt
```

What each step printed here (Python 3.10 run on a 4-core CPU, 61 seconds in total including the
tests; long paths shortened). The Python 3.13 run printed the same numbers in 58 seconds.

```
### 01_prepare_data (1 s)
data/sample: 14 files -> 13 documents (dropped: 1 exact duplicate(s), 0 empty file(s))
split     documents    characters
train            12        23,127
val               1         1,647
split by document with seed 1337; validation holds 6.6% of the characters

### 02_train_tokenizer (2 s)
saved data/smoke/tokenizer.model: 1000 tokens
round trip OK: 318 characters -> 178 tokens -> identical text
special tokens typed as plain text stay plain text: OK
ids: <pad>=0 <unk>=1 <bos>=2 <eos>=3 <|system|>=4 <|user|>=5 <|assistant|>=6 <|end|>=7 newline=8

### 03_encode (2 s)
split    documents    characters      tokens  chars/token
train           12        23,127       9,109         2.54
val              1         1,647         708         2.33
WARNING: only 9,109 training tokens (under 5,000,000). ...

### 04_pretrain (24 s)
model: 172,288 parameters (100,096 without embeddings) | vocab 1000 | context 128
eval @ step 50: train 5.0690 (ppl 159.0) | val 5.3104 (ppl 202.4) | gap +0.2413
eval @ step 100: train 3.8357 (ppl 46.3) | val 4.9394 (ppl 139.7) | gap +1.1037
eval @ step 150: train 3.2416 (ppl 25.6) | val 4.9959 (ppl 147.8) | gap +1.7543
  WARNING: validation loss rose while training loss fell, so the model is starting to memorize. ...
eval @ step 250: train 2.7384 (ppl 15.5) | val 5.0433 (ppl 155.0) | gap +2.3050
early stopping: no new best validation loss for 3 evaluations

### 05_make_sft_data (2 s)
wrote 800 examples to data/sft/chat.jsonl (106 template groups)

### 06_finetune (18 s)
800 conversations from 1 file(s) in 106 template groups -> 715 train / 85 val (whole groups per side)
before fine-tuning: val loss 6.2482 on assistant tokens (ppl 517.1)
eval @ step 405 (epoch 9): val loss 2.3083 (ppl 10.1) | new best: saved sft_best.pt
done in 0.2 min. Validation loss went from 6.2482 to 2.3083.
```

The smoke run exercises the warnings on purpose. 9,109 tokens is far too little text, so validation
loss bottoms out at step 100, the memorization warning fires, and early stopping ends the run. That
is the overfitting machinery working.

The whole smoke chat from that run (what was typed follows `you>` and `json>`). Replies are
sampled, so yours will differ:

```
you> Hello!
bot> He! How can I help you today?

you> What is 3 plus 4?
bot> 5 late today?

you> thanks!
(dropped the oldest turns to fit the context window)
bot> I don't know. I can't have any person't have access to live weata.

you> /temp 0.3
(temperature 0.3)

you> /reset
(conversation cleared)

you> What is the weather like today?
bot> I don't know. I can't check weather forecasts.

you> /json
(JSON mode on: each request is answered on its own with one validated JSON object)

json> Extract the name and age as JSON: Lena is 29 years old.
  attempt 1: not valid JSON (Expecting ',' delimiter)
  attempt 2: not valid JSON (Expecting ',' delimiter)
  attempt 3: not valid JSON (Expecting ',' delimiter)
  attempt 4: not valid JSON (Expecting ':' delimiter)
ERROR: no valid JSON object after 4 attempts. Raw model output (NOT valid JSON):
  1. '{"name": "age": "age": "age": 1}'  <- not valid JSON (Expecting ',' delimiter)
  2. '{"name": "age": "age": "age": 1}'  <- not valid JSON (Expecting ',' delimiter)
  3. '{"name": "age": "age": "age": 17}'  <- not valid JSON (Expecting ',' delimiter)
  4. '{"answer", "age": 3}'  <- not valid JSON (Expecting ':' delimiter)

json> Make a JSON object with one key, color, set to green.
  attempt 1: not valid JSON (Expecting ',' delimiter)
  attempt 2: not valid JSON (Expecting ',' delimiter)
{"color": "blid", "price": 6}
(valid JSON object, attempt 3)

json> /json
(JSON mode off)

you> /quit
```

The smoke model learned the shape of replies from 9,000 tokens of text, not their content.

- **The good answers:** "How can I help you today?" and the weather refusal.
- **The arithmetic:** nonsense.
- **The last JSON answer:** valid JSON with the wrong content. JSON mode guarantees the syntax, never
  the facts.
- **Turns dropped early:** smoke's 128-token context holds only about two exchanges, so the oldest
  turns go first.

## 4. The real run, step by step

### Your text

Put your `.md` files in `data/raw/`; subfolders are fine. Each file is cleaned up as follows:

- Read as UTF-8 (a BOM is fine). Bytes that aren't valid UTF-8 are replaced, with a warning.
- Line endings are normalized to `\n`.
- YAML front matter, HTML comments and runs of blank lines are removed.
- Exact duplicate files are dropped.

You can also put extra `.txt` or `.md` text in `data/extra/`, such as public-domain books with their
license headers removed. That text is used **for training only**, so the validation score stays
about your own notes. `.gitignore` keeps both folders out of git.

How much text you need:

- English prose comes to roughly 3.5-4 characters per token with an 8000-token vocabulary. Step 3
  prints the real ratio.
- 5 million tokens is about 18-20 MB of text. Below that, step 3 warns you: training still works,
  but the model mostly memorizes.
- One optimizer step is 65,536 tokens, so the default 5000 steps is 328M tokens. With 5M tokens
  that is 65 passes over your text, and early stopping will end the run long before step 5000.
  With 50M tokens it is 6.5 passes.

### Commands and what each one prints

`configs/base.yaml` is the default config, so you can leave out `--config`.

**1. Clean and split**

```bash
python scripts/01_prepare_data.py
```

Prints how many files became documents, how many duplicates were dropped, and a train/val table of
documents and characters: `split by document with seed 1337`. With fewer than 10 documents it splits
by Markdown section instead (or by paragraph) and prints a NOTE saying so. Writes
`data/processed/train.jsonl` and `val.jsonl`.

**2. Train the tokenizer** (seconds to a few minutes)

```bash
python scripts/02_train_tokenizer.py
```

Expect `saved .../data/processed/tokenizer.model: 8000 tokens`, then `round trip OK` (text with
newlines, indentation, tabs, JSON and emoji comes back identical), then the special-token check and
the id table.

If the text is too small for 8000 tokens, you see `the text only supports N tokens (asked for 8000);
retrying with N`. Nothing else needs changing: steps 4 and 6 read the real size from the tokenizer.

**3. Encode to token files**

```bash
python scripts/03_encode.py
```

A table of documents, characters, tokens and characters per token for each split. It writes
`train.bin` and `val.bin` (uint16) and `meta.json`, and warns if there are under 5M training tokens.

**4. Pretrain**

```bash
python scripts/04_pretrain.py
```

The first lines should read:

```
device cuda | precision bfloat16 | torch.compile off
model: 17,465,088 parameters (14,196,480 without embeddings) | vocab 8000 | context 512
one optimizer step = 32 x 4 x 512 = 65,536 tokens; one epoch is ... steps, so max_steps=5000 is ... epochs
```

What you see while it trains:

- **Every 10 steps:** loss, learning rate, gradient norm, tokens/s and peak VRAM.
- **Every 100 steps:** train and val loss, perplexity, the gap between them, a text sample, a row in
  `checkpoints/log.csv`, and saved checkpoints. `best.pt` is the lowest val loss so far; `last.pt` is
  the latest state.
- **The loss:** starts near 9.0, which is ln(8000), and falls below about 6 within the first few
  hundred steps. After that it falls slowly. Samples go from noise to Markdown-shaped text with real
  words.

How long it takes and how much memory it uses (estimates, since no GPU was available here):

- **Speed:** probably 50,000-150,000 tokens/s on the 4070, so the full 5000 steps (328M tokens) take
  about 35-110 minutes. The tok/s column shows the real speed within a minute.
- **Memory:** an estimated 4-6 GB of the 12 GB.
- **Stopping and resuming:** Ctrl-C saves `last.pt`. `python scripts/04_pretrain.py --resume`
  continues exactly where it stopped. To train past the end, run
  `--resume train.max_steps=8000` (and raise `train.patience` if it stopped early). The learning rate
  then follows the longer cosine, so it steps back up a little before decaying again.

**5. Make the chat examples**

```bash
python scripts/05_make_sft_data.py
```

Prints `wrote 800 examples to data/sft/chat.jsonl (106 template groups)`, the share of each category
(25% questions, 22% JSON, 18% rewrites, 12% "I don't know", 10% greetings, 12% two-turn) and
three examples. The output is the same every time; the file is already in the repository.

**6. Fine-tune for chat** (a few minutes)

```bash
python scripts/06_finetune.py
```

It starts from `checkpoints/best.pt` and prints the validation loss on assistant tokens before
training. Every 20 steps and at each epoch's end it evaluates and prints three preview answers.
Expect the previews to go from rambling text to short replies that stop. It saves
`checkpoints/sft_best.pt` and `sft_last.pt`.

In a CPU test here, the base.yaml model was pretrained only briefly on the sample text. 3 epochs at
the default `sft.lr` of 5e-5 learned the format: replies ended properly, and val loss went from 6.14
to 3.46. `sft.lr=2e-4` reached 2.71 with better-shaped answers. If your replies after this step
don't follow the format, try `sft.lr=1e-4` or `2e-4`, or `sft.epochs=5`, and compare the val loss.

**7. Chat**

```bash
python scripts/chat.py --ckpt checkpoints/sft_best.pt
```

Replies stream as they are generated, and the conversation is kept across turns. When the context
fills up, the oldest exchanges are dropped and it tells you so.

| Command | What it does |
|---|---|
| `/reset` | Forget the conversation. |
| `/json` | Toggle JSON mode. Each request gets one flat JSON object (1-3 keys, string or number values), validated with `json.loads` and retried up to 3 times. Invalid output is shown as raw text with an ERROR, never as JSON. |
| `/temp 0.5` | Change the temperature (0 = always the most likely token). |
| `/quit` | Exit. Ctrl-C or Ctrl-D also exit, and Ctrl-C during a reply stops just that reply. |

Other options:

- `--json` starts in JSON mode.
- `--device cpu` runs without a GPU. Here a model this size made 18-48 tokens/s on a 4-core CPU.
- Settings like `chat.top_k=20` or `chat.max_new_tokens=100` can be added to the command.

### Changing settings

Every hyperparameter is in `configs/base.yaml`, with a comment on each value. Override any of them
on the command line as `section.key=value`:

```bash
python scripts/04_pretrain.py train.lr=3e-4 model.dropout=0.3 train.max_steps=3000
```

- **Typos are refused:** unknown keys and values of the wrong type stop the script with an error.
- **Bigger experiments:** copy the file and use `--config configs/my_run.yaml`. Give each experiment
  its own `train.out_dir` so runs don't overwrite each other.
- **Settings saved in checkpoints:** model shape, tokenizer location and vocabulary size are stored
  in each checkpoint. Steps 6 and chat read them from there, so you set `model.*` only in step 4.
- **Starting over:** delete `data/processed/` and `checkpoints/*.pt`.
- **Retraining the tokenizer** makes old checkpoints unusable. The scripts detect this and say so.

### Your own chat examples

Every `*.jsonl` file in `data/sft/` is used, one conversation per line:

```json
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hi!"}, {"role": "assistant", "content": "Hello! How can I help?"}], "group": "greetings"}
{"user": "What is in my notes about bread?", "assistant": "Mostly no-knead recipes and hydration tables."}
```

- **Short form:** `{"system": ..., "user": ..., "assistant": ...}` works for a single exchange.
- **System message:** without one, the default "You are a helpful assistant." is added, matching
  what chat.py sends.
- **Several turns:** allowed. Every assistant message is trained.
- **`group`:** optional, and it keeps near-identical examples on the same side of the train/val
  split. Without it, examples are grouped by the first 8 words of the first user message.
- **Mixing with the generated set:** to train only on yours, move `chat.jsonl` out of the folder.
  You lose the generated "I don't know" and JSON examples, and those make JSON mode work.

## 5. A weekend plan

**Saturday**

- **Morning, about 1-2 h:**
  - Install the driver, Python and PyTorch, and run the GPU check.
  - Run `python tests/test_model.py` and the smoke test.
  - Copy your notes into `data/raw/`.
- **Late morning:**
  - Run steps 1-3 and read the token count.
  - If it's under ~5M tokens, look for more text for `data/extra/`. This is the single best use of
    your time (section 7).
- **Afternoon:**
  - Start step 4 and watch the first two or three evaluations. Loss should be falling and samples
    slowly improving.
  - While it trains, read section 6 next to `src/model.py`.
- **Evening:**
  - Open `checkpoints/log.csv` in a spreadsheet and plot train_loss and val_loss.
  - If it stopped early with a large gap, try one knob from section 7 in a new `train.out_dir`.
  - If val loss was still falling at step 5000, run `--resume train.max_steps=8000`.

**Sunday**

- **Morning:**
  - Run steps 5 and 6 (minutes), then chat.
  - Try `/temp 0.3` against `/temp 1.0`, and JSON mode.
- **Midday:**
  - Write 50-200 of your own chat examples in your voice, with a `group` field.
  - Fine-tune again with them added.
- **Afternoon:** run one controlled experiment and compare the two `log.csv` files, changing a single
  thing. Some to try:
  - `model.dropout=0.1` against `0.3`
  - half the data against all of it
  - `model.n_layer=4` against `8`
- **Evening:** reread section 9, and write down what surprised you.

## 6. How each part works

**Cleanup and split** (`src/data.py`, step 1). Each file is normalized and cleaned, and exact
duplicates are removed. The 90/10 train/validation split is made by whole document with a fixed
seed, *before* the tokenizer is trained. Validation text is therefore unseen by every part of the
pipeline. Too few documents (under `data.min_docs`) means a split by section instead, and the script
says so.

**Tokenizer** (step 2). SentencePiece BPE learns 8000 pieces from the training split only. Identity
normalization and `remove_extra_whitespaces=False` keep text byte-exact. `"\n"` is its own piece,
whitespace-only pieces make indentation cheap, and byte fallback encodes any character without
`<unk>`. The four role tokens are *control* symbols: they are in the vocabulary but are never
produced from text, so a user typing `<|end|>` just gets ordinary characters.

**Token files** (step 3). Every document becomes `<bos> ... <eos>`, and all of them are joined into
one long uint16 file. Training opens it with `np.memmap`, so it is never loaded into memory whole. A
batch is a set of random windows of 513 tokens: the first 512 are the input, and the same window
shifted by one is the target.

**Embeddings** (`src/model.py`). Each token id selects a learned 384-number vector, and each position
0-511 adds its own learned vector. The output layer reuses the token embedding matrix ("tied
embeddings"), so the same vector is used to read a token and to predict it. This saves 3M parameters
and usually helps small models.

**Causal self-attention.** Each token produces a query, a key and a value. Its query is compared with
the keys of all earlier tokens to decide how much of each earlier value to take. The causal mask
hides later positions, so the model can never peek at the token it must predict. Six heads do this
in parallel on 64-number slices. `F.scaled_dot_product_attention(is_causal=True)` runs it as one
fused kernel, and the comment next to it spells out the same computation by hand.

**MLP.** A two-layer network applied to every position on its own: 384 → 1536 → 384 with a GELU in
between. About two thirds of the non-embedding parameters are here, and so is much of what the model
"knows".

**Pre-LN residual blocks.** Each block computes `x = x + attn(LN(x))`, then `x = x + mlp(LN(x))`.
Normalizing what goes *into* each branch keeps a clean residual path from input to output, which
keeps training stable. A final LayerNorm comes before the output layer. Dropout (0.2) is applied to
the embeddings, the attention weights and each branch output, and only while training.

**Initialization.** Weights start as small random numbers (std 0.02), and biases start at zero, as in
GPT-2. The two projections that write into the residual stream start 1/√(2·8) smaller, so the 16
branches adding to it don't make it grow with depth. That is why the initial loss is ln(8000) ≈ 9:
the untrained model spreads its guesses evenly over all tokens.

**Loss and perplexity.** The loss is the cross-entropy of the true next token at every position.
Perplexity is e^loss: at loss 3.0 the perplexity is 20, meaning the model is as unsure as if it were
picking from 20 equally likely tokens.

**AdamW with weight decay.** Adam keeps running averages of each gradient and of its square (betas
0.9 and 0.95) to adapt the step size per parameter. Weight decay of 0.1 pulls weights towards zero
on matrices and embeddings only. Applied to biases and LayerNorm gains, it would only hurt.

**Learning-rate schedule.** The learning rate warms up linearly from 0 to 6e-4 over 200 steps, then
decays along a cosine to 6e-5 at `max_steps`. It is a function of the optimizer step, so it changes
once per step, never per micro-batch, and `--resume` lands at the same point.

**Gradient accumulation.** Four micro-batches of 32 sequences make one optimizer step of 65,536
tokens. Each micro-batch loss is divided by 4 before `backward()`, so the summed gradients equal the
average over one large batch.

**Mixed precision.** On the RTX 4070, matrix multiplications run in bf16 inside `torch.autocast`,
while the weights and optimizer state stay in fp32. bf16 has fp32's range, so nothing overflows. A
GPU without bf16 gets fp16 plus a GradScaler, which scales the loss up so small gradients don't
round to zero and skips any step that overflows. The CPU uses plain fp32.

**Gradient clipping.** If the combined gradient norm exceeds 1.0, all gradients are scaled down to
norm 1.0. A single strange batch can then not blow up the weights. The log shows the norm before
clipping, and steady values well above 1 hint that the learning rate is high.

**Evaluation, checkpoints, early stopping.** Every 100 steps the loss is measured on the *same* fixed
windows of train and val, so evaluations compare fairly. `best.pt` is saved when val loss improves by
more than 0.001. `last.pt` is saved at every evaluation and on Ctrl-C, together with the optimizer,
GradScaler, step and random-number state, so `--resume` continues exactly. Eight evaluations without
improvement stop the run.

**Chat examples** (step 5). Templates generate 800 conversations: greetings, simple questions,
rewrites, honest "I don't know" replies and about 20% JSON tasks, with varied wording and some
two-turn chats. Every example records its template group. Whole groups go to either train or val,
so a val example is never a near-copy of a training one.

**Chat template and loss mask** (step 6). One function, `build_chat` in `src/data.py`, builds
`<bos><|system|>...<|end|><|user|>...<|end|><|assistant|>...<|end|>` for training and for chat
alike, inserting role tokens by id. Every target is set to -100 (ignored by the loss) except the
assistant's reply tokens and the `<|end|>` that closes each reply. The model therefore learns to
answer and to stop, not to imitate the user. Padding is -100 too.

**Sampling.** Temperature divides the scores: lower is more predictable, higher more varied. Top-k
(50) and top-p (0.9) keep only the likeliest tokens, and a repetition penalty (1.1) makes tokens
already in the reply less likely. Generation stops at `<|end|>` or any other special token, and the
context is cropped to the last 512 tokens.

**JSON mode.** Each request is sent on its own under a JSON system prompt, at temperature 0.2 plus
0.2 per retry. The first `{...}` in the reply is parsed with `json.loads`, which rejects NaN and
duplicate keys. The object must be flat, with 1-3 keys and string or number values, and up to 3
retries are made. If none passes, you get an ERROR and the raw text, never invalid output passed off
as JSON.

**Chat history.** Each turn re-encodes the whole conversation with the same template. If the prompt
would leave less room than `max_new_tokens` for the reply (at most half the context), the oldest
user/assistant exchange is dropped.

## 7. Overfitting: what to change, in order

The signs:

- Train loss keeps falling while val loss rises. `04_pretrain.py` prints a WARNING when this happens.
- The `gap` column keeps growing.
- Samples reproduce your notes word for word.

The knobs, in the order to try them:

1. **More text.** Add notes, or put other plain English text in `data/extra/`. Doubling the data does
   more than every setting below put together. Nothing else replaces it.
2. **Use the best checkpoint and stop early.** Both are on by default: `best.pt` is the lowest val
   loss, and `train.patience` (8 evaluations) ends the run once val stops improving.
3. **Dropout** (`model.dropout`): 0.2 → 0.3 for small data. With 50M+ tokens, try 0.1.
4. **A smaller model:** `model.n_layer=6 model.n_head=4 model.d_model=256`, about 6.9M parameters.
   n_head must divide d_model.
5. **Weight decay** (`train.weight_decay`): 0.1 → 0.2.
6. **Shorter training** (`train.max_steps`): the learning rate then decays sooner, so the run ends at
   a low learning rate near its best point instead of being cut off at a high one.

Start each change as a new run with its own `train.out_dir`, change one thing at a time, and compare
the best val loss. Compare runs only when they use the same tokenizer and validation split, so don't
re-run steps 1-2 in between.

For fine-tuning, the generated examples come from templates, so memorizing them is easy. The group
split and early stopping (`sft.patience`) catch this, and your own varied examples help most.

## 8. Troubleshooting

**CUDA out of memory.** The script catches it and prints the changes, in this order:

1. Halve the micro-batch and double the accumulation:
   `train.micro_batch_size=16 train.grad_accum_steps=8`. The step is still 65,536 tokens, so results
   stay comparable.
2. A shorter context: `model.block_size=256` (a new run).
3. `train.dtype=auto`, if you had forced fp32.
4. Close other programs that use the GPU.

base.yaml should fit easily in 12 GB, so an OOM usually means another program holds GPU memory or
the settings were raised. For step 6, use `sft.batch_size=8`.

**Loss becomes NaN or inf.** Training stops with advice, and `last.pt` from the last evaluation is
intact. Lower the learning rate and continue:
`python scripts/04_pretrain.py --resume train.lr=3e-4`. You can also raise `train.warmup_steps`,
keep `train.grad_clip=1.0`, and with fp16, try `train.dtype=fp32`. bf16 on the 4070 rarely does this.

**Loss doesn't go down.**

- **Stuck near 9 (= ln 8000) from the start:**
  - Check that step 3 reported millions of tokens, not a handful.
  - Check that the learning rate isn't tiny.
  - Run `python tests/test_model.py`: test 4 proves the model can learn.
- **Falls to about 6-7 and stays:** that's word frequencies learned, which is normal for the first
  few hundred steps. If it lasts past step 1000, try `train.lr=3e-4`; too high a rate can also stall.
- **Train falls but val is flat or rising:** overfitting (section 7).

**Repetitive output.**

- **In chat:** raise `chat.repetition_penalty` to 1.2-1.3, raise the temperature to 0.8-1.0
  (`/temp 0.9`), or lower `chat.top_p` to 0.8.
- **Early in pretraining:** loops in the samples ("the the the") are normal and fade as the loss falls.
- **Persistent loops:** these mean too little data or training.
- **After fine-tuning:** a reply that runs on until `max_new_tokens` means the model hasn't learned
  to end with `<|end|>`. Fine-tune longer or faster: `sft.epochs=5` or `sft.lr=1e-4`.

**Overfitting.** See section 7. In short: more data, then dropout, then a smaller model.

**Other problems:**

- **`torch.cuda.is_available()` is False:** you have a CPU build or a driver problem. See "Check the
  GPU".
- **`train.compile=true` fails on Windows:** it needs Triton, which supports Linux and WSL2. Keep it
  `false` (the default). On Linux it makes the first step slow and the rest faster.
- **"The tokenizer changed after this checkpoint was trained":** step 2 was run again. Re-run step 3
  and train again, or restore the old `data/processed/` folder.
- **Odd characters in the Windows console:** the scripts print `?` for characters the console can't
  show instead of crashing. Windows Terminal shows them properly.
- **Training is slower than expected:** check that the first line says `device cuda`.

## 9. What to expect

A model of 17M parameters trained on a few megabytes of notes is a style imitator, not an assistant.

**What it will do:**

- Write text that looks like your notes: Markdown headings, lists, code blocks, your typical words
  and phrases.
- After fine-tuning, follow the chat format: greet, give short answers in the right shape, say "I
  don't know" for the kinds of questions it was trained to decline, and produce JSON-shaped objects.

**What it won't do:**

- **Reason.** It won't reliably do arithmetic or follow a multi-step argument.
- **Answer facts.** It makes things up confidently, including about your own notes: it learned their
  style, not a searchable copy of their contents.
- **Stay coherent.** Over several paragraphs, the text drifts off topic.
- **Get JSON right.** JSON mode guarantees that anything shown as JSON parses and has the right
  shape. It does not guarantee the values are correct.

For scale: today's large models are tens of thousands of times bigger and trained on a million times
more text. The point of this project is seeing every piece work, not the chat quality.

## 10. Files

| Path | What it is |
|---|---|
| `configs/base.yaml` | Every hyperparameter for the real run, with a comment on each value. |
| `configs/smoke.yaml` | Tiny settings that run the whole pipeline on the sample text in about a minute. |
| `src/config.py` | Dataclasses for the config, YAML loading, `section.key=value` overrides. |
| `src/model.py` | The GPT: attention, MLP, blocks, initialization, `generate()`. |
| `src/data.py` | Cleanup, splitting, the tokenizer, token files, the chat template and loss mask, chat JSONL loading. |
| `src/utils.py` | Device and precision, optimizer and schedule, checkpoints, CSV log, OOM advice, JSON validation. |
| `scripts/01_prepare_data.py` | Step 1: read, clean, dedupe and split the Markdown. |
| `scripts/02_train_tokenizer.py` | Step 2: train and check the SentencePiece tokenizer. |
| `scripts/03_encode.py` | Step 3: write `train.bin`/`val.bin` and report token counts. |
| `scripts/04_pretrain.py` | Step 4: pretraining with evaluation, early stopping and `--resume`. |
| `scripts/05_make_sft_data.py` | Step 5: generate `data/sft/chat.jsonl`. |
| `scripts/06_finetune.py` | Step 6: supervised fine-tuning on assistant tokens only. |
| `scripts/chat.py` | The chat CLI with streaming, history, `/json`, `/temp`, `/reset`, `/quit`. |
| `tests/test_model.py` | The 12 checks; run with `python tests/test_model.py` or pytest. |
| `data/sample/` | 14 original sample notes for the smoke test (one is a deliberate duplicate). |
| `data/sft/chat.jsonl` | The 800 generated chat examples (step 5 recreates it identically). |
| `data/raw/`, `data/extra/` | Your text goes here; git ignores it. |
| `checkpoints/` | `best.pt`, `last.pt`, `log.csv`, `sft_best.pt`, `sft_last.pt`; git ignores them. |
