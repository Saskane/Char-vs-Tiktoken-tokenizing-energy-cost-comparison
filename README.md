# MicroGPT Energy & Tokenizer Benchmark (TinyStories)

A pure-Python GPT benchmark comparing a **character-level tokenizer** ([microgpt.py](microgpt.py)) against **OpenAI's GPT-2 `tiktoken` BPE tokenizer** ([microgpt_tiktoken.py](microgpt_tiktoken.py)) on the Hugging Face [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) dataset, with energy & CO₂ telemetry measured via **CodeCarbon** and visualized in an interactive HTML dashboard ([metrics.html](metrics.html)).

Built on top of Andrej Karpathy's [`microgpt`](https://karpathy.github.io/2026/02/12/microgpt/).

---

## Dashboard Preview

![MicroGPT Training & Energy Metrics Dashboard](dashboard.png)

---

## Resulting Metrics (10-Step Comparison)

Measured sequentially on **Apple M5 (10 cores, 16 GB RAM, macOS, Python 3.13)** using CodeCarbon offline mode (France grid, `FRA`).

| Metric | `microgpt.py` (Char) | `microgpt_tiktoken.py` (`gpt2` BPE) | Ratio / Delta |
| --- | ---: | ---: | ---: |
| **Vocabulary Size** | 76 | 50,257 | 661.3× |
| **Parameters** | 6,528 | 1,611,360 | 246.8× |
| **Block Size (tokens)** | 64 | 4 | 0.063× |
| **Training Steps** | 10 | 10 | 1:1 |
| **Initial → Final Train Loss** | 4.3721 → 3.4873 | 10.7618 → 8.9540 | −0.88 vs −1.81 |
| **Test Avg Loss** | 3.5605 (50 stories) | 10.2449 (3 stories) | +6.6844 |
| **Test Perplexity** | 35.18 | 28,137.74 | 800× |
| **Training Duration** | 16.84 s (1.68 s/step) | 110.01 s (11.00 s/step) | 6.53× |
| **Total Energy** | 201.4 J (`5.59e-5` kWh) | 1,384.5 J (`3.85e-4` kWh) | **6.87×** |
| **Energy per Step** | **20.14 J/step** | **138.45 J/step** | **6.87×** |
| **CPU / RAM Energy** | 150.9 J / 50.5 J | 1,054.5 J / 330.0 J | 6.99× / 6.54× |
| **CO₂ Emissions (FRA)** | 2.32 µg CO₂eq | 15.94 µg CO₂eq | 6.87× |

> **Key takeaway:** Even with a **16× shorter context window** (`block_size = 4` vs `64`), swapping to the 50,257-token `tiktoken` vocabulary inflates `wte` and `lm_head` by **247×** (to 1.61M scalar `Value` parameters), costing **6.87× more energy per training step** in pure-Python scalar autograd.

Saved raw outputs:
- [`emissions.csv`](emissions.csv) — CodeCarbon energy, power, and emissions telemetry for both runs
- [`metrics_char.json`](metrics_char.json) — per-step train loss and test metrics for `microgpt.py`
- [`metrics_tiktoken.json`](metrics_tiktoken.json) — per-step train loss and test metrics for `microgpt_tiktoken.py`

---

## How to Run

### 1. Install dependencies
Using [`uv`](https://docs.astral.sh/uv/):
```bash
uv sync
```

### 2. Train, test & record metrics
Run each model sequentially (so CodeCarbon power readings don't overlap):
```bash
# Character-level model (saves weights.json, metrics_char.json, appends to emissions.csv)
.venv/bin/python microgpt.py

# Tiktoken GPT-2 BPE model (saves weights_tiktoken.json, metrics_tiktoken.json, appends to emissions.csv)
.venv/bin/python microgpt_tiktoken.py
```

### 3. Run test / prompted inference using saved weights
Skip training and load the saved checkpoint with an optional starting prompt:
```bash
.venv/bin/python microgpt.py test "Once upon a time"
.venv/bin/python microgpt_tiktoken.py test "Once upon a time"
```

### 4. View the HTML metrics dashboard
Open [`metrics.html`](metrics.html) directly in a browser (uses the embedded latest snapshot), or serve the directory so it live-loads updated JSON/CSV files:
```bash
python3 -m http.server 8000
# Open http://localhost:8000/metrics.html
```

---

## Step-by-Step Changes from Karpathy's Original `microgpt`

Starting from the original 200-line [`microgpt.py`](https://karpathy.github.io/2026/02/12/microgpt/) (which trains a character-level name generator on `names.txt` and prints 20 unconditional samples):

1. **Swapped the dataset to Hugging Face `roneneldan/TinyStories`**
   - Replaced the `names.txt` download with `load_stories(...)`, which fetches bounded HTTP byte-range slices of `TinyStoriesV2-GPT4-train.txt` (2 MB, cached to `tinystories_train.txt`) and `TinyStoriesV2-GPT4-valid.txt` (0.5 MB, cached to `tinystories_test.txt`), splits stories on `<|endoftext|>`, and drops any trailing partial story.
   - Increased `block_size` from `16` to `64` in `microgpt.py` to fit longer story prefixes.
   - Added a `stoi` dictionary lookup and out-of-vocabulary character filter (`if ch in stoi`) plus a `+ 1e-12` epsilon inside `.log()` to prevent domain errors on unseen validation characters.

2. **Reconstructed separate Train, Test, and Prompted Inference flows**
   - Wrapped the training loop in `def train():` and added `weights.json` checkpoint saving/loading (`python3 microgpt.py test [prompt]` skips training and reloads saved weights).
   - Added a held-out evaluation loop over `test_docs` reporting average cross-entropy loss and perplexity (`math.exp(avg_test_loss)`).
   - Updated the inference loop to accept an optional prefix prompt (`sys.argv[2]`), prefilling the KV cache with `[BOS] + prompt_tokens` before sampling continuations.

3. **Added energy & training metric tracking (CodeCarbon)**
   - Initially decorated `train()` with `pyJoules`'s `@measure_energy`, which failed on macOS Apple Silicon (`TypeError: reduce() of empty iterable` because `pyJoules` only supports Linux Intel RAPL and NVIDIA NVML).
   - Replaced `pyJoules` with **CodeCarbon** (`@track_emissions(offline=True, country_iso_code="FRA", output_file="emissions.csv")`) so energy, power, and CO₂eq are tracked reliably on macOS.
   - Added JSON export of model config, per-step `train_losses`, `test_avg_loss`, and `test_perplexity` to `metrics_char.json` and `metrics_tiktoken.json`.

4. **Created the `tiktoken` duplicate (`microgpt_tiktoken.py`)**
   - Duplicated `microgpt.py` and replaced **only the tokenizer** with `tiktoken.get_encoding("gpt2")` (`BOS = enc.eot_token`, `vocab_size = 50257`, `enc.encode` / `enc.decode`, separate `weights_tiktoken.json` checkpoint).
   - Converted `Value.backward()` from recursive DFS to an **iterative stack-based topological sort**, fixing a `RecursionError` caused by `sum(exps)` creating a 50,257-deep computation chain in `softmax`.
   - Reduced `block_size` to `4` (and `num_test` to `3`) so the 50k-vocab pure-Python model finishes in ~2 minutes.

5. **Standardized both runs to 10 steps & built the HTML UI**
   - Set `num_steps = 10` in both scripts, ran them sequentially to collect clean CodeCarbon readings, and created [`metrics.html`](metrics.html) — a zero-dependency light/dark dashboard with interactive SVG loss curves, energy breakdown bars, and a responsive telemetry table.
