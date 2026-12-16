"""S8: continue GRPO from the S7_hard adapter with two new seeds (S8_a seed 21, S8_b seed 22).
Kaggle: attach the output of the S7 notebook as an input so /kaggle/input/**/S7_hard/adapter exists."""
from dataclasses import replace
import p2_grpo as P

for name, seed in [("S8_a", 21), ("S8_b", 22)]:
    cfg = replace(P.CONFIGS["S7_hard"], name=name, seed=seed,
                  init_adapter="/kaggle/input/**/S7_hard/adapter",
                  description=f"Continue from S7_hard adapter, +150 hard-focused GRPO steps, seed {seed}.")
    P.run(cfg)
