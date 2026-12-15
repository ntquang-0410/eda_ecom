# Final clean eval zh→vi — Qwen3-4B LoRA (seed 42)

Inference: `padding_side='left'`, `pad_token=eos`, regex-cleaned, retry empty with `min_new_tokens`.

| Tập | Dòng | COMET-da | Empty | ≥0.8 | Ref len | Hyp len |
|---|---:|---:|---:|---:|---:|---:|
| standard | 231 | **0.8238** | 0 | 69.70% | 293.5 | 284.0 |
| super | 231 | **0.8120** | 0 | 60.61% | 318.7 | 284.0 |

## Theo pair_type

- **standard**: attribute=0.8241, description=0.8744, title=0.7982
- **super**: attribute=0.8241, description=0.8825, title=0.7639

Model chấm: `Unbabel/wmt22-comet-da`. Greedy decoding, max_seq=1536.
