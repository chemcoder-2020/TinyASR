# Float32 Checkpoints

All 40 shipped tinyasr models (38 ASR language packs, `tinylid`, and `tinypar`) have float32 checkpoints under `checkpoints/float32/<model_id>/`.

- `model.safetensors`: original float32 training/master weights (30 models), with QAT parametrizations unwrapped where present.
- `model.dequantized.safetensors`: float32 tensors expanded from the shipped INT4 runtime file and adjusted to training layout (10 models).
- `config.json` and `tokens.json`: model configuration and exact token IDs.
- `tokenizer/`: SentencePiece BPE `tokenizer.model` files for all 38 ASR packs.
- `manifest.json`: model inventory with architecture, weight origin, file size, and SHA-256 checksums.

Use `train/run.py --partial-init` when fine-tuning dequantized checkpoints, as training-only auxiliary heads are not stored in the runtime binary.

| Model | Float32 origin |
| --- | --- |
| `am.tzf.gz` | original |
| `ar.tzf.gz` | dequantized |
| `be.tzf.gz` | original |
| `bg-sr-hr-bs-sl-mk.tzf.gz` | dequantized |
| `bn.tzf.gz` | original |
| `el.tzf.gz` | original |
| `en-es-it-pt.tzf.gz` | original |
| `en-fa.tzf.gz` | original |
| `en-km.tzf.gz` | original |
| `en-ru-uk.tzf.gz` | original |
| `fa.tzf.gz` | original |
| `fr-de.tzf.gz` | dequantized |
| `gu-bn-pa-si-or-as.tzf.gz` | original |
| `he.tzf.gz` | dequantized |
| `hi-mr-ur.tzf.gz` | dequantized |
| `hu-fi-et.tzf.gz` | original |
| `id-ms.tzf.gz` | original |
| `ja.tzf.gz` | dequantized |
| `ka-hy.tzf.gz` | original |
| `kk-ky.tzf.gz` | original |
| `ko.tzf.gz` | original |
| `ku.tzf.gz` | original |
| `lt-lv.tzf.gz` | original |
| `mn.tzf.gz` | original |
| `my.tzf.gz` | dequantized |
| `nl-sv-no-da-is-af.tzf.gz` | dequantized |
| `pl-cs-sk.tzf.gz` | original |
| `ro-sq.tzf.gz` | original |
| `ta-te-kn-ml.tzf.gz` | original |
| `tg.tzf.gz` | original |
| `th-lo.tzf.gz` | original |
| `tinylid.bin.gz` | original |
| `tinypar.tpar.gz` | original |
| `tk.tzf.gz` | original |
| `tr-az.tzf.gz` | dequantized |
| `tt-ba.tzf.gz` | original |
| `uz.tzf.gz` | original |
| `vi.tzf.gz` | original |
| `yue.tzf.gz` | original |
| `zh.tzf.gz` | dequantized |

The optional end-of-utterance (EOU) head in `en-ru-uk` and `en-es-it-pt` is included as `eou_head.dequantized.safetensors`.
