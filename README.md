# MicroGPT Energy & Tokenizer Benchmark (TinyStories)

A pure-Python GPT benchmark comparing three tokenizer configurations on the Hugging Face [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) dataset:
1. **Character-level tokenizer** ([microgpt.py](microgpt.py)) — 76 tokens
2. **Full GPT-2 `tiktoken` BPE** ([microgpt_tiktoken.py](microgpt_tiktoken.py)) — 50,257 tokens
3. **Dataset-pruned GPT-2 `tiktoken` BPE** ([microgpt_tiktoken_pruned.py](microgpt_tiktoken_pruned.py)) — 5,950 tokens (only tokens present in `train_docs`)

Energy & CO₂ telemetry is measured via **CodeCarbon** and visualized in an interactive HTML dashboard ([metrics.html](metrics.html)).

Built on top of Andrej Karpathy's [`microgpt`](https://karpathy.github.io/2026/02/12/microgpt/).

---

## Dashboard Preview

![MicroGPT Training & Energy Metrics Dashboard](dashboard.png)

---

## Resulting Metrics (Fair 10-Step Comparison, ~16 Chars/Step Each)

Measured sequentially on **Apple M5 (10 cores, 16 GB RAM, macOS, Python 3.13)** using CodeCarbon offline mode (France grid, `FRA`). `microgpt_char` uses `block_size = 16` characters while both BPE models use `block_size = 4` tokens (~16–18 characters), so all three process an equal text budget per step.

| Metric | `microgpt.py` (Char) | `microgpt_tiktoken.py` (Full GPT-2) | `microgpt_tiktoken_pruned.py` (Pruned GPT-2) | Pruned vs Full |
| --- | ---: | ---: | ---: | ---: |
| **Vocabulary Size** | 76 | 50,257 | **5,950** | 8.4× smaller |
| **Parameters** | 5,760 | 1,611,360 | **193,536** | 8.3× smaller |
| **Block Size (tokens)** | 16 (~16 chars) | 4 (~16–18 chars) | 4 (~16–18 chars) | equal text budget |
| **Training Steps** | 10 | 10 | 10 | same (10) |
| **Train Loss (1 → 10)** | 4.50 → 3.17 | 10.76 → 8.95 | **8.75 → 6.54** | −2.41 better |
| **Test Avg Loss** | 3.4385 (50 stories) | 10.2449 (3 stories) | **8.1026** (3 stories) | −2.1423 |
| **Test Perplexity** | 31.14 | 28,137.74 | **3,303.18** | **8.5× lower** |
| **Training Duration** | **1.68 s** (0.17 s/step) | 110.01 s (11.00 s/step) | 9.82 s (0.98 s/step) | **11.2× faster** |
| **Total Energy** | **19.5 J** | 1,384.5 J | 116.4 J | **11.9× less (−91.6%)** |
| **Energy per Step** | **1.95 J/step** | 138.45 J/step | 11.64 J/step | **11.9× less** |
| **CPU / RAM Energy** | **14.5 / 5.0 J** | 1,054.5 / 330.0 J | 87.0 / 29.4 J | 12.1× less CPU |
| **CO₂ Emissions (FRA)** | **0.22 µg CO₂eq** | 15.94 µg CO₂eq | 1.34 µg CO₂eq | **11.9× less** |

> **Key takeaway:** At an equal ~16-character-per-step text budget, the full 50,257-token `gpt2` vocabulary consumes **70.9× more energy** than character-level (`1,384.5 J` vs `19.5 J`) because 99.8% of its parameters sit in `wte` + `lm_head`. Pruning `tiktoken` to only the **5,950 tokens** present in `TinyStories` cuts BPE energy by **91.6%** (11.9× less, down to `116.4 J` — 6.0× char) while reducing test perplexity **8.5×**.

Saved raw outputs:
- [`emissions.csv`](emissions.csv) — CodeCarbon energy, power, and emissions telemetry for all three runs
- [`metrics_char.json`](metrics_char.json) — per-step train loss and test metrics for `microgpt.py`
- [`metrics_tiktoken.json`](metrics_tiktoken.json) — per-step train loss and test metrics for `microgpt_tiktoken.py`
- [`metrics_tiktoken_pruned.json`](metrics_tiktoken_pruned.json) — per-step train loss and test metrics for `microgpt_tiktoken_pruned.py`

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
# Character-level model
.venv/bin/python microgpt.py

# Full GPT-2 tiktoken BPE model
.venv/bin/python microgpt_tiktoken.py

# Dataset-pruned GPT-2 tiktoken BPE model
.venv/bin/python microgpt_tiktoken_pruned.py
```

### 3. Run test / prompted inference using saved weights
Skip training and load the saved checkpoint with an optional starting prompt:
```bash
.venv/bin/python microgpt.py test "Once upon a time"
.venv/bin/python microgpt_tiktoken.py test "Once upon a time"
.venv/bin/python microgpt_tiktoken_pruned.py test "Once upon a time"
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
   - Kept `block_size = 16` in `microgpt.py` so each step processes ~16 characters, matching the ~16–18 characters covered by `block_size = 4` BPE tokens in the `tiktoken` variants.
   - Added a `stoi` dictionary lookup and out-of-vocabulary character filter (`if ch in stoi`) plus a `+ 1e-12` epsilon inside `.log()` to prevent domain errors on unseen validation characters.

2. **Reconstructed separate Train, Test, and Prompted Inference flows**
   - Wrapped the training loop in `def train():` and added `weights.json` checkpoint saving/loading (`python3 microgpt.py test [prompt]` skips training and reloads saved weights).
   - Added a held-out evaluation loop over `test_docs` reporting average cross-entropy loss and perplexity (`math.exp(avg_test_loss)`).
   - Updated the inference loop to accept an optional prefix prompt (`sys.argv[2]`), prefilling the KV cache with `[BOS] + prompt_tokens` before sampling continuations.

3. **Added energy & training metric tracking (CodeCarbon)**
   - Initially decorated `train()` with `pyJoules`'s `@measure_energy`, which failed on macOS Apple Silicon (`TypeError: reduce() of empty iterable` because `pyJoules` only supports Linux Intel RAPL and NVIDIA NVML).
   - Replaced `pyJoules` with **CodeCarbon** (`@track_emissions(offline=True, country_iso_code="FRA", output_file="emissions.csv")`) so energy, power, and CO₂eq are tracked reliably on macOS.
   - Added JSON export of model config, per-step `train_losses`, `test_avg_loss`, and `test_perplexity`.

4. **Created the full `tiktoken` duplicate (`microgpt_tiktoken.py`)**
   - Duplicated `microgpt.py` and replaced **only the tokenizer** with `tiktoken.get_encoding("gpt2")` (`BOS = enc.eot_token`, `vocab_size = 50257`, `enc.encode` / `enc.decode`, separate `weights_tiktoken.json` checkpoint).
   - Converted `Value.backward()` from recursive DFS to an **iterative stack-based topological sort**, fixing a `RecursionError` caused by `sum(exps)` creating a 50,257-deep computation chain in `softmax`.
   - Reduced `block_size` to `4` (and `num_test` to `3`) so the 50k-vocab pure-Python model finishes in ~2 minutes.

5. **Created the dataset-pruned `tiktoken` variant (`microgpt_tiktoken_pruned.py`)**
   - Duplicated `microgpt_tiktoken.py` and remapped the GPT-2 BPE token IDs to only the **5,950 unique tokens** actually appearing in `tinystories_train.txt` (`used_ids` + `t2i` lookup), keeping `block_size = 4` and `num_steps = 10` identical for a direct comparison.

6. **Standardized all runs to 10 steps & built the HTML UI**
   - Set `num_steps = 10` across all three scripts, ran them sequentially to collect clean CodeCarbon readings, and created [`metrics.html`](metrics.html) — a zero-dependency light/dark dashboard with interactive SVG loss curves, stacked CPU/RAM energy bars, and a responsive 3-way telemetry table.
