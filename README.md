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

## Resulting Metrics (Fair 19-Step Comparison, ~16 Chars/Step Each)

Measured sequentially on **Apple M5 (10 cores, 16 GB RAM, macOS, Python 3.13)** using CodeCarbon offline mode (France grid, `FRA`, `wue = 1.8` L/kWh). `microgpt_char` uses `block_size = 16` characters while both BPE models use `block_size = 4` tokens (~16–18 characters), so all three process an equal text budget per step.

| Metric | `microgpt.py` (Char) | `microgpt_tiktoken.py` (Full GPT-2) | `microgpt_tiktoken_pruned.py` (Pruned GPT-2) | Pruned vs Full |
| --- | ---: | ---: | ---: | ---: |
| **Vocabulary Size** | 76 | 50,257 | **5,950** | 8.4× smaller |
| **Parameters** | 5,760 | 1,611,360 | **193,536** | 8.3× smaller |
| **Block Size (tokens)** | 16 (~16 chars) | 4 (~16–18 chars) | 4 (~16–18 chars) | equal text budget |
| **Training Steps** | 19 | 19 | 19 | same (19) |
| **Train Loss (1 → 19)** | 4.50 → 1.54 | 10.76 → 3.12 | **8.75 → 1.89** | −1.23 better |
| **Test Avg Loss** | 2.1757 (50 stories) | 8.5604 (3 stories) | **7.5859** (3 stories) | −0.9745 |
| **Test Perplexity** | 8.81 | 5,220.85 | **1,970.30** | **2.6× lower** |
| **Training Duration** | **3.48 s** (0.18 s/step) | 218.29 s (11.49 s/step) | 19.67 s (1.04 s/step) | **11.1× faster** |
| **Total Energy** | **41.3 J** | 2,892.3 J | 237.6 J | **12.2× less (−91.8%)** |
| **Energy per Step** | **2.17 J/step** | 152.23 J/step | 12.51 J/step | **12.2× less** |
| **CPU / RAM Energy** | **30.9 / 10.4 J** | 2,237.5 / 654.9 J | 178.6 / 59.0 J | 12.5× less CPU |
| **CO₂ Emissions (FRA)** | **0.48 µg CO₂eq** | 33.29 µg CO₂eq | 2.74 µg CO₂eq | **12.2× less** |
| **Water Consumed (WUE 1.8 L/kWh)** | **0.021 mL** | 1.446 mL | 0.119 mL | **12.2× less** |

> **Key takeaway:** At an equal ~16-character-per-step text budget over 19 steps, the full 50,257-token `gpt2` vocabulary consumes **70.0× more energy** than character-level (`2,892.3 J` vs `41.3 J`) because 99.8% of its parameters sit in `wte` + `lm_head`. Pruning `tiktoken` to only the **5,950 tokens** present in `TinyStories` cuts BPE energy & water by **91.8%** (12.2× less, down to `237.6 J` / `0.119 mL`) while reducing test perplexity **2.6×**.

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

6. **Standardized all runs to 19 steps & built the HTML UI**
   - Set `num_steps = 19` across all three scripts, ran them sequentially to collect clean CodeCarbon energy, CO₂, and water (`wue = 1.8` L/kWh) readings, and created [`metrics.html`](metrics.html) — a zero-dependency light/dark dashboard with interactive SVG loss curves, stacked CPU/RAM energy bars, and a responsive 3-way telemetry table.
