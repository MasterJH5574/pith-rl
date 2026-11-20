| Model | Instruction / effort treatment | Task successes | Wrote source | Any draft emits PTX | Mean generated tokens, including failures |
|---|---|---:|---:|---:|---:|
| GPT-OSS-120B | Historical instructions | 0/3 | 3/3 | 1/3 | 13,815 |
| GPT-OSS-120B | Retained coding profile | 0/3 | 2/3 | 1/3 | 9,397 |
| GPT-OSS-120B | Neutral coding profile | 0/3 | 2/3 | 0/3 | 15,087 |
| GPT-OSS-120B | Retained / low effort | 0/3 | 3/3 | 0/3 | 3,783 |
| GPT-OSS-120B | Neutral / low effort | 0/3 | 3/3 | 0/3 | 2,778 |
| Qwen3-Coder-30B-A3B | Historical instructions | 0/3 | 3/3 | 1/3 | 8,125 |
| Qwen3-Coder-30B-A3B | Retained coding profile | 0/3 | 3/3 | 0/3 | 9,515 |
| Qwen3-Coder-30B-A3B | Neutral coding profile | 0/3 | 3/3 | 0/3 | 9,952 |
| Qwen3-Coder-Next | Historical instructions | 0/3 | 3/3 | 0/3 | 8,584 |
| Qwen3-Coder-Next | Retained coding profile | 0/3 | 3/3 | 0/3 | 16,687 |
| Qwen3-Coder-Next | Neutral coding profile | 0/3 | 2/3 | 0/3 | 40,563 |

All GPT-OSS treatments use high reasoning effort unless explicitly marked low; Qwen Coder uses its non-thinking template. Token means include failures and are **not tokens to success**. Source writing includes an unchanged reference copy. PTX compilation is audited after the rollout and does not imply a model-observed milestone, launchability, eligibility or numerical correctness.
