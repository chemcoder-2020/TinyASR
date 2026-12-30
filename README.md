# TinyASR — GitHub mirror

Mirror of [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) on Hugging Face.
GitHub cannot clone an HF repo directly, so the files were downloaded from HF and committed here with Git LFS for the large binaries.

- **What it is:** tinyasr is a lightweight speech-recognition library + quantized INT4 Zipformer/Zapformer models (~30–38 MiB per language pack, ~100 MiB RAM) covering 75 languages, for mobile/desktop/browser (WebAssembly). Streaming + full-context second pass, punctuation/capitalization, word timestamps, built-in Silero VAD, paragraph splitting (`tinypar`), and spoken-language ID (`tinylid`, 78 languages). Runs ~120x real-time on Apple Silicon (M5 Pro, 4 threads).
- **Runtime code:** [github.com/dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) (Rust / C API / WebAssembly — ships the same `models/` packs). Live demo: https://dkaraush.github.io/tinyasr/web/ · Benchmarks: https://dkaraush.github.io/tinyasr/benchmark.html (also `benchmark.svg` in this repo).
- **License:** Apache 2.0 (see `LICENSE`).


> **LFS budget note (2026-12-30):** The 41 `models/*` packs are committed as LFS pointers in this repo but were **not uploaded** — the account's GitHub LFS budget is exhausted (Piper 1.43 GB + Paradee mirrors). Local copies are intact in `~/repos/TinyASR/models/`. Until the budget resets/raises: fetch any pack directly from HF, e.g. `hf download TelegramMessenger/TinyASR models/en-ru-uk.tzf.gz --local-dir .` — or run `git lfs push origin main` after the budget is restored to upload the committed pointers.

## Clone this mirror

```bash
git lfs install
git clone https://github.com/chemcoder-2020/TinyASR.git
cd TinyASR
```

(LFS is required — the `*.tzf.gz` / `*.bin.gz` / `*.tpar.gz` / `silero_vad.onnx.gz` packs are LFS-tracked. Without `git lfs install` first you will get pointer files instead of weights.)

Original HF clone (alternative, no GitHub copy needed):

```bash
git lfs install
git clone https://huggingface.co/TelegramMessenger/TinyASR
# or download just what you need:
hf download TelegramMessenger/TinyASR models/en-ru-uk.tzf.gz --local-dir .
```

## What is (and is not) in this mirror

The full HF repo is ~11.4 GB. This mirror carries the usable runtime set (~1.36 GB):

| Included here | On HF only (fetch on demand, see below) |
|---|---|
| `models/` — 38 ASR language packs (`*.tzf.gz`, INT4) + `tinylid.bin.gz` (LID) + `tinypar.tpar.gz` (paragraphs) + `silero_vad.onnx.gz` (VAD) | `checkpoints/float32/<pack>/` — float32 `.safetensors` training/master weights (~250 MB each, ~10 GB total), `config.json`, `tokens.json`, SentencePiece tokenizers |
| `train/` — training/fine-tuning/QAT/export scripts + recipes (`zipformer_tdt`, `zapformer_c6`) | |
| `checkpoints/manifest.json`, `checkpoints/README.md` — inventory with architecture, origin (original vs dequantized), sizes, SHA-256 | |
| `benchmark.svg`, `LICENSE` | |

**Get a float32 checkpoint on demand** (only needed for fine-tuning / re-export):

```bash
# One pack's float32 weights + tokenizer + config:
hf download TelegramMessenger/TinyASR --include "checkpoints/float32/en-ru-uk/*" --local-dir .

# Or a single runtime pack:
hf download TelegramMessenger/TinyASR models/en-ru-uk.tzf.gz --local-dir .
```

## Use the models — inference (Rust runtime)

The `.tzf.gz` packs are **not** loaded by PyTorch/ONNX directly — they run in the tinyasr Rust library (C API + WASM). Build it from upstream (its repo already includes these same `models/` packs; or copy packs from this mirror's `models/` into it):

```bash
git clone https://github.com/dkaraush/tinyasr.git
cd tinyasr
cargo build --release --features c-api
# library: target/release/libtinyasr.a
# headers: include/tinyasr.h (ASR) and include/tinylid.h (spoken-language ID)
```

Then load a pack (e.g. `models/en-ru-uk.tzf.gz` for English/Russian/Ukrainian; `en-es-it-pt`, `hi-mr-ur`, `ja`, `zh`, `yue`, … — 38 packs total) plus `models/silero_vad.onnx.gz`, `models/tinypar.tpar.gz`, and optionally `models/tinylid.bin.gz` for language ID. Audio in: mono 16 kHz. Output: punctuated, capitalized text with word timestamps; streaming partials via the first pass, higher-accuracy full-context result via the second pass (`beam=4`).

Browser: use the [live WebAssembly demo](https://dkaraush.github.io/tinyasr/web/) or build the `wasm` target from the same repo (SIMD128). Real-world integration reference: [Telegram-Android](https://github.com/TelegramMessenger/Telegram-Android).

## Fine-tune / train (Python, needs GPU + icefall)

Full instructions in [`train/README.md`](train/README.md). Short version: Linux + NVIDIA CUDA, matching PyTorch/torchaudio/k2 build, stock [icefall](https://github.com/k2-fsa/icefall), then `pip install -r train/requirements.txt`.

```bash
pip install -r train/requirements.txt
git clone https://github.com/k2-fsa/icefall.git && pip install -e icefall --no-deps

# 1) Data: mono 16 kHz JSONL cuts -> Lhotse manifests
python3 train/prepare_cuts.py --input train.jsonl --lang en \
  --out-cuts data/train.jsonl.gz --out-mix data/mix.json

# 2) Fine-tune a float32 checkpoint (dry-run first; fetch the checkpoint per above)
EXP_DIR="$PWD/exp/finetune" INIT_CKPT="$PWD/checkpoints/float32/bn/model.safetensors" \
TOK_DIR="$PWD/checkpoints/float32/bn/tokenizer" MIX_JSON="$PWD/data/mix.json" \
DEV_CUTS="$PWD/data/valid.jsonl.gz" MODEL_LANGS=bn GPUS=0 \
bash train/finetune.sh --dry-run

# Dequantized packs (ar, bg-sr-hr-bs-sl-mk, fr-de, he, hi-mr-ur, ja, my,
# nl-sv-no-da-is-af, tr-az, zh): use --partial-init so training-only heads init fresh.
```

QAT + export back to `.tzf.gz` runtime packs: `train/qat_and_export.sh` (Zapformer) or `train/support/export_tzf2.py` (Zipformer) — see `train/README.md` §4. Validate streaming + full-context output against the baseline pack after export.

## Citation / credits

Models by Telegram Messenger (Apache 2.0). Runtime library: [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr). Training code is bundled in `train/` (Zipformer v9a + Zapformer v10 recipes on stock icefall/k2).
