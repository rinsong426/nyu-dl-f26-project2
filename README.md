# Deep Learning Project 2 (NYU Tandon, Fall 2026): LoRA + GRPO on Qwen2.5-0.5B-Instruct

Rin Song (Kaggle: rinsong). Improve `Qwen2.5-0.5B-Instruct` on integer arithmetic with a LoRA adapter of at most 1M trainable parameters,
trained with GRPO (Kaggle competition `nyu-dl-f26-project-2`). Report: [`report.pdf`](report.pdf).

**Final model:** frozen Qwen2.5-0.5B-Instruct + LoRA (rank 4 on q/k/v/o, rank 1 on gate/up/down, alpha = 2r),
**955,392 trainable parameters**. Validation accuracy **99.0%** (easy 100 / medium 100 / hard 97),
Kaggle public **0.97778** (runs S7_hard and S8_a).

## Files
| File | What it is |
|---|---|
| `p2_grpo.py` | Everything: prompts, answer parser, rewards, LoRA setup, SFT warm start, GRPO loop, evaluation, `submission.csv` writer. All experiment configs are in `CONFIGS` (S1-S7). |
| `run_s8.py` | S8 runs (continue from the S7_hard adapter with seeds 21 and 22). |
| `project2_lora_grpo.ipynb` | Colab/Kaggle notebook that runs the configs and shows the logs. |
| `adapters/` | Final LoRA adapter (`adapter_config.json`, `adapter_model.safetensors`). |
| `submissions/` | Final `submission.csv`. |
| `report.pdf` | Project report. |

## Data
Put the competition CSVs (`train.csv`, `validation.csv`, `test.csv`, `sample_submission.csv`) in `./data`
(or pass `--data_dir`). Only the train split is used for training; validation is used for model selection.

## Reproduce
Each training run writes `runs/<name>/{config.json, train_log.jsonl, metrics.json, val_predictions.csv, adapter/, submission.csv}`
and prints the validation accuracy and the number of trainable parameters.
```bash
pip install -r requirements.txt
python p2_grpo.py --config S1_base        # frozen model baseline
python p2_grpo.py --config S2_baseline    # starter setup
python p2_grpo.py --config S3_guided
python p2_grpo.py --config S4_alllinear
python p2_grpo.py --config S5_final       # SFT warm start + 200 GRPO steps
python p2_grpo.py --config S6_hard        # continues from S5 (init_adapter path)
python p2_grpo.py --config S7_hard        # continues from S6_hard  -> final model
python run_s8.py                          # optional: continues from S7_hard
```
S6-S8 load the previous stage's adapter via `init_adapter` (a glob; on Kaggle the previous notebook's output was attached as an input).
Seeds are in each config (S1-S6 42, S6_hard_seed2 7, S7 11, S8 21/22). Hardware: one NVIDIA T4 (fp32 weights, fp16 autocast), 45-75 min per stage.

## Inference (exact script used for the submission)
```bash
python p2_grpo.py --predict_adapter adapters/S7_hard --prompt guided --out_csv submission.csv
```
Greedy decoding, at most 128 new tokens, answer taken from the last `FINAL: <int>` line.

## Results
| Run | Change | Params | Val | Val hard | Public |
|---|---|---|---|---|---|
| S1 | frozen base, guided prompt | 0 | 87.67 | - | 85.56 |
| S2 | starter: LoRA r=8 q,v, G=4, 64 tok | 540,672 | 94.67 | 85 | 91.67 |
| S3 | guided prompt, G=8, 128 tok, shaped reward | 540,672 | 97.33 | 92 | 95.00 |
| S4 | LoRA r=1 on all 7 linear layers | 549,888 | 96.33 | 89 | 93.89 |
| S5 | attn r=4 + MLP r=1, SFT warm start + GRPO | 955,392 | 98.67 | 96 | 96.67 |
| S6 | +150 hard-focused GRPO steps | 955,392 | 99.00 | 97 | 97.22 |
| **S7** | +150 hard-focused steps, lr 2e-5 | 955,392 | **99.00** | **97** | **97.78** |
| S8 | +150 steps, new seed | 955,392 | 99.00 | 97 | 97.78 |

## AI use
An AI coding assistant (Claude, Anthropic) was used, with the instructor's permission, to help write and debug the code and draft the report.
