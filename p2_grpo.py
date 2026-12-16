#!/usr/bin/env python
"""
NYU DL Fall 2026 - Project 2: arithmetic reasoning with LoRA + GRPO.

Base model : Qwen/Qwen2.5-0.5B-Instruct (frozen)
Trainable  : LoRA adapters only, <= 1,000,000 parameters
Training   : (optional SFT warm start on the model's own correct samples) -> GRPO
Inference  : one greedy completion per question, <= 128 new tokens,
             fixed prompt template, fixed answer parser (last "FINAL: <int>" line)

Usage (CLI):
    python p2_grpo.py --config S3_guided --data_dir data --out_dir runs
or from a notebook:
    import p2_grpo; p2_grpo.run(p2_grpo.CONFIGS["S3_guided"], "data", "runs")

Outputs per run (runs/<config name>/):
    config.json, train_log.jsonl, metrics.json, val_predictions.csv,
    test_outputs.csv, submission.csv, adapter/ (final LoRA checkpoint)
"""
import argparse
import glob
import json
import math
import os
import random
import re
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd
import torch

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
PARAM_LIMIT = 1_000_000
MAX_NEW_TOKENS_INFERENCE = 128  # competition rule

# ---------------------------------------------------------------------------
# 1. Prompt templates (fixed; never conditioned on row id or difficulty)
# ---------------------------------------------------------------------------
STARTER_SYSTEM = "You are a helpful assistant that solves arithmetic problems."
STARTER_USER = (
    "Compute the value of the expression: {expr}\n"
    "Show your work briefly, then end with a separate line of the form 'FINAL: <integer>'."
)

GUIDED_SYSTEM = (
    "You are a careful arithmetic solver. Work one operation per line. "
    "Follow the order of operations: parentheses first, then multiplication, "
    "then addition and subtraction from left to right. "
    "To multiply by a two-digit number, split it into tens and ones. "
    "End with a separate line 'FINAL: <integer>'."
)
GUIDED_USER = "Compute: {expr}"
# Worked examples taken from the provided TRAINING split (train_0001, train_0026, train_0005).
FEWSHOT = [
    ("54 + 5 * 9", "5 * 9 = 45\n54 + 45 = 99\nFINAL: 99"),
    ("(45 - 13) * 7", "45 - 13 = 32\n32 * 7 = 224\nFINAL: 224"),
    ("76 * 92 - 36",
     "76 * 92 = 76 * 90 + 76 * 2\n76 * 90 = 6840\n76 * 2 = 152\n"
     "6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956"),
]


# Finer decomposition: every two-digit x one-digit product is also split into tens and ones.
GUIDED2_SYSTEM = (
    "You are a careful arithmetic solver. Work one operation per line. "
    "Follow the order of operations: parentheses first, then multiplication, "
    "then addition and subtraction from left to right. "
    "To multiply by a two-digit number, split it into tens and ones, "
    "and split every two-digit times one-digit product into tens and ones too. "
    "End with a separate line 'FINAL: <integer>'."
)
FEWSHOT2 = [
    ("54 + 5 * 9", "5 * 9 = 45\n54 + 45 = 99\nFINAL: 99"),
    ("(45 - 13) * 7", "45 - 13 = 32\n32 * 7 = 30 * 7 + 2 * 7 = 210 + 14 = 224\nFINAL: 224"),
    ("76 * 92 - 36",
     "76 * 92 = 76 * 90 + 76 * 2\n76 * 9 = 70 * 9 + 6 * 9 = 630 + 54 = 684\n76 * 90 = 6840\n"
     "76 * 2 = 152\n6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956"),
]


def build_messages(expr, style):
    if style == "starter":
        return [{"role": "system", "content": STARTER_SYSTEM},
                {"role": "user", "content": STARTER_USER.format(expr=expr)}]
    if style in ("guided", "guided2"):
        system, shots = (GUIDED_SYSTEM, FEWSHOT) if style == "guided" else (GUIDED2_SYSTEM, FEWSHOT2)
        msgs = [{"role": "system", "content": system}]
        for q, a in shots:
            msgs += [{"role": "user", "content": GUIDED_USER.format(expr=q)},
                     {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": GUIDED_USER.format(expr=expr)})
        return msgs
    raise ValueError(f"unknown prompt style {style}")


def prompt_text(tok, expr, style):
    return tok.apply_chat_template(build_messages(expr, style), tokenize=False,
                                   add_generation_prompt=True)


# ---------------------------------------------------------------------------
# 2. Answer parser (fixed) and rewards
# ---------------------------------------------------------------------------
FINAL_LINE = re.compile(r"^\s*FINAL:\s*(-?[\d,]+)\s*\.?\s*$")


def parse_final(text):
    """Integer from the LAST line of the form 'FINAL: <int>', else None."""
    found = None
    for line in text.splitlines():
        m = FINAL_LINE.match(line)
        if m:
            digits = m.group(1).replace(",", "")
            if re.fullmatch(r"-?\d+", digits):
                found = int(digits)
    return found


def final_is_last_line(text):
    lines = [l for l in text.splitlines() if l.strip()]
    return bool(lines) and FINAL_LINE.match(lines[-1]) is not None


def reward_starter(text, answer):
    """Starter reward: 1.0 correct, 0.1 formatted but wrong, 0.0 otherwise."""
    pred = parse_final(text)
    if pred is None:
        return 0.0
    return 1.0 if pred == int(answer) else 0.1


def reward_shaped(text, answer):
    """Like the starter, but prefers FINAL as the last line (nothing rambling after it)."""
    pred = parse_final(text)
    if pred is None:
        return 0.0
    if pred == int(answer):
        return 1.0 if final_is_last_line(text) else 0.8
    return 0.1


REWARDS = {"starter": reward_starter, "shaped": reward_shaped}


# ---------------------------------------------------------------------------
# 3. Run configurations (the five submissions)
# ---------------------------------------------------------------------------
ALL_LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class Config:
    name: str
    description: str = ""
    prompt: str = "guided"                 # "starter" | "guided"
    train: bool = True                     # False -> frozen base model, no LoRA
    # LoRA
    lora_r: int = 8
    lora_alpha: int = 16
    lora_targets: tuple = ("q_proj", "v_proj")
    rank_pattern: dict = field(default_factory=dict)
    alpha_pattern: dict = field(default_factory=dict)
    lora_dropout: float = 0.0
    init_adapter: str = ""                 # continue training from a saved LoRA adapter (dir or glob)
    # optional SFT warm start (rejection sampling on the model's own correct answers)
    sft_warmstart: bool = False
    sft_samples: int = 4
    sft_temperature: float = 0.7
    sft_epochs: int = 1
    sft_lr: float = 1e-4
    # GRPO
    reward: str = "shaped"                 # "starter" | "shaped"
    group_size: int = 8
    prompts_per_step: int = 16
    max_steps: int = 120
    max_completion: int = 128
    temperature: float = 0.9
    lr: float = 5e-5
    warmup_steps: int = 5
    beta: float = 0.04                     # KL penalty weight
    scale_rewards: bool = True             # divide by group std (standard GRPO)
    skip_zero_var_groups: bool = True      # groups with identical rewards carry no signal
    difficulty_weights: dict = field(default_factory=lambda: {"easy": 1.0, "medium": 1.0, "hard": 1.0})
    max_grad_norm: float = 1.0
    # compute
    micro_batch: int = 8                   # sequences per forward/backward
    gen_batch_prompts: int = 16            # prompts per generate() call
    eval_batch: int = 64
    grad_ckpt: bool = True
    seed: int = 42
    log_every: int = 5


CONFIGS = {
    # 1) frozen base model, guided prompt, no training -> "frozen base" row of the report
    "S1_base": Config(
        name="S1_base", train=False, prompt="guided",
        description="Frozen Qwen2.5-0.5B-Instruct, guided few-shot prompt, no training."),
    # 2) re-implementation of the supplied starter GRPO configuration
    "S2_baseline": Config(
        name="S2_baseline", prompt="starter", reward="starter",
        lora_r=8, lora_alpha=16, lora_targets=("q_proj", "v_proj"),
        group_size=4, max_completion=64, beta=0.04,
        description="Starter config: LoRA r=8 on q,v (540,672 params), G=4, 64 completion tokens, reward 1/0.1/0."),
    # 3) same LoRA as the baseline; better prompt, G=8, 128 tokens, shaped reward, hard upweighted
    "S3_guided": Config(
        name="S3_guided", prompt="guided", reward="shaped",
        lora_r=8, lora_alpha=16, lora_targets=("q_proj", "v_proj"),
        group_size=8, max_completion=128,
        difficulty_weights={"easy": 0.5, "medium": 1.0, "hard": 2.0},
        description="Guided prompt + G=8 + 128 tokens + shaped reward + hard upweighting; LoRA unchanged from baseline."),
    # 4) controlled variation: same budget (~0.55M) spread over all linear layers at rank 1
    "S4_alllinear": Config(
        name="S4_alllinear", prompt="guided", reward="shaped",
        lora_r=1, lora_alpha=2, lora_targets=ALL_LINEAR,
        group_size=8, max_completion=128,
        difficulty_weights={"easy": 0.5, "medium": 1.0, "hard": 2.0},
        description="Same as S3 but LoRA placement = all 7 linear layers, r=1 (549,888 params): placement at equal budget."),
    # 5) final candidate: near-max budget (attention r=4 + MLP r=1), SFT warm start, longer GRPO
    "S5_final": Config(
        name="S5_final", prompt="guided", reward="shaped",
        lora_r=4, lora_alpha=8, lora_targets=ALL_LINEAR,
        rank_pattern={"gate_proj": 1, "up_proj": 1, "down_proj": 1},
        alpha_pattern={"gate_proj": 2, "up_proj": 2, "down_proj": 2},
        sft_warmstart=True, group_size=8, max_completion=128, max_steps=200,
        difficulty_weights={"easy": 0.5, "medium": 1.0, "hard": 2.0},
        description="Attention r=4 + MLP r=1 (955,392 params), SFT warm start on own correct samples, then 200 GRPO steps."),
    # 6) continue from the S5 adapter, GRPO focused on hard questions (easy/medium already at 100% on validation)
    "S6_hard": Config(
        name="S6_hard", prompt="guided", reward="shaped",
        lora_r=4, lora_alpha=8, lora_targets=ALL_LINEAR,
        rank_pattern={"gate_proj": 1, "up_proj": 1, "down_proj": 1},
        alpha_pattern={"gate_proj": 2, "up_proj": 2, "down_proj": 2},
        init_adapter="/kaggle/input/**/S5_final/adapter",
        group_size=12, prompts_per_step=12, max_completion=128, max_steps=150,
        temperature=1.0, lr=3e-5, warmup_steps=3,
        difficulty_weights={"easy": 0.1, "medium": 0.3, "hard": 3.0},
        description="Continue from S5 adapter: 150 more GRPO steps, hard-focused sampling, G=12, T=1.0, lr 3e-5."),
    # 6b) same as S6 with another seed (model selection on validation)
    "S6_hard_seed2": Config(
        name="S6_hard_seed2", prompt="guided", reward="shaped",
        lora_r=4, lora_alpha=8, lora_targets=ALL_LINEAR,
        rank_pattern={"gate_proj": 1, "up_proj": 1, "down_proj": 1},
        alpha_pattern={"gate_proj": 2, "up_proj": 2, "down_proj": 2},
        init_adapter="/kaggle/input/**/S5_final/adapter",
        group_size=12, prompts_per_step=12, max_completion=128, max_steps=150,
        temperature=1.0, lr=3e-5, warmup_steps=3, seed=7,
        difficulty_weights={"easy": 0.1, "medium": 0.3, "hard": 3.0},
        description="S6_hard with seed 7."),
    # 7) continue from the S6_hard adapter: same prompt, 150 more hard-focused steps, lower lr
    "S7_hard": Config(
        name="S7_hard", prompt="guided", reward="shaped",
        lora_r=4, lora_alpha=8, lora_targets=ALL_LINEAR,
        rank_pattern={"gate_proj": 1, "up_proj": 1, "down_proj": 1},
        alpha_pattern={"gate_proj": 2, "up_proj": 2, "down_proj": 2},
        init_adapter="/kaggle/input/**/S6_hard/adapter",
        group_size=12, prompts_per_step=12, max_completion=128, max_steps=150,
        temperature=1.0, lr=2e-5, warmup_steps=3, seed=11,
        difficulty_weights={"easy": 0.1, "medium": 0.3, "hard": 3.0},
        description="Continue from S6_hard adapter: 150 more hard-focused GRPO steps, lr 2e-5."),
    # 7b) continue from S6_hard with the finer-decomposition prompt (guided2)
    "S7_fine": Config(
        name="S7_fine", prompt="guided2", reward="shaped",
        lora_r=4, lora_alpha=8, lora_targets=ALL_LINEAR,
        rank_pattern={"gate_proj": 1, "up_proj": 1, "down_proj": 1},
        alpha_pattern={"gate_proj": 2, "up_proj": 2, "down_proj": 2},
        init_adapter="/kaggle/input/**/S6_hard/adapter",
        group_size=12, prompts_per_step=12, max_completion=128, max_steps=150,
        temperature=1.0, lr=3e-5, warmup_steps=3, seed=11,
        difficulty_weights={"easy": 0.1, "medium": 0.3, "hard": 3.0},
        description="Continue from S6_hard adapter with the finer-decomposition prompt (two-digit x one-digit split)."),
}


# ---------------------------------------------------------------------------
# 4. Utilities
# ---------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_and_dtypes():
    if torch.cuda.is_available():
        bf16 = torch.cuda.get_device_capability(0)[0] >= 8  # Ampere+; T4/P100 only emulate bf16 (slow)
        # bf16 GPUs (A100, L4, H100): weights + autocast in bf16.
        # Others (T4, P100): fp32 weights + fp16 autocast + GradScaler.
        return "cuda", (torch.bfloat16 if bf16 else torch.float32), (torch.bfloat16 if bf16 else torch.float16)
    return "cpu", torch.float32, None


def amp(device, amp_dtype):
    if device == "cuda" and amp_dtype is not None:
        return torch.autocast("cuda", dtype=amp_dtype)
    return nullcontext()


def find_data_dir(data_dir=None):
    cands = [data_dir] if data_dir else []
    cands += [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/train.csv", recursive=True)]
    cands += ["data", "."]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "train.csv")):
            return c
    raise FileNotFoundError("train.csv not found; put train/validation/test/sample_submission CSVs in ./data")


def load_data(data_dir):
    d = find_data_dir(data_dir)
    return {s: pd.read_csv(os.path.join(d, f"{s}.csv")) for s in ["train", "validation", "test"]}


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def eos_ids(tok, model):
    ids = set()
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    for t in ["<|im_end|>", "<|endoftext|>"]:
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            ids.add(i)
    gc_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gc_eos, int):
        ids.add(gc_eos)
    elif isinstance(gc_eos, (list, tuple)):
        ids.update(gc_eos)
    return sorted(ids)


# ---------------------------------------------------------------------------
# 5. Model loading
# ---------------------------------------------------------------------------
def load_tokenizer_and_model(cfg, device, w_dtype, model_id=MODEL_ID):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=w_dtype)
    return tok, model.to(device)


def attach_lora(model, cfg):
    from peft import LoraConfig, get_peft_model
    for p in model.parameters():
        p.requires_grad_(False)
    lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=list(cfg.lora_targets), rank_pattern=dict(cfg.rank_pattern),
                      alpha_pattern=dict(cfg.alpha_pattern), bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    n = count_trainable(model)
    if n > PARAM_LIMIT:
        raise ValueError(f"{n:,} trainable parameters exceeds the {PARAM_LIMIT:,} limit")
    return model


# ---------------------------------------------------------------------------
# 6. Generation
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate(model, tok, prompts, *, max_new_tokens, sample, temperature=1.0, num_return=1,
             batch_prompts=16, device="cpu", amp_dtype=None):
    """Returns (list of completion token-id lists incl. the stop token, list of decoded texts).
    Output order: prompt 0 x num_return, prompt 1 x num_return, ..."""
    from transformers import GenerationConfig
    stop = eos_ids(tok, model)
    gcfg = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, eos_token_id=stop,
                repetition_penalty=1.0, num_return_sequences=num_return)
    if sample:
        gcfg.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
    else:
        gcfg.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    gen_config = GenerationConfig(**gcfg)
    was_training = model.training
    model.eval()
    tok.padding_side = "left"
    ids_out, texts = [], []
    for i in range(0, len(prompts), batch_prompts):
        enc = tok(prompts[i:i + batch_prompts], return_tensors="pt", padding=True,
                  add_special_tokens=False, return_token_type_ids=False).to(device)
        with amp(device, amp_dtype):
            out = model.generate(**enc, generation_config=gen_config)
        comp = out[:, enc["input_ids"].shape[1]:].tolist()
        for seq in comp:
            cut = len(seq)
            for j, t in enumerate(seq):
                if t in stop:
                    cut = j + 1
                    break
            seq = seq[:cut]
            ids_out.append(seq)
            texts.append(tok.decode(seq, skip_special_tokens=True))
    if was_training:
        model.train()
    return ids_out, texts


# ---------------------------------------------------------------------------
# 7. Evaluation and submission
# ---------------------------------------------------------------------------
def evaluate(model, tok, cfg, df, device, amp_dtype, with_answers=True):
    prompts = [prompt_text(tok, e, cfg.prompt) for e in df["expression"]]
    _, texts = generate(model, tok, prompts, max_new_tokens=MAX_NEW_TOKENS_INFERENCE, sample=False,
                        batch_prompts=cfg.eval_batch, device=device, amp_dtype=amp_dtype)
    out = df.copy()
    out["output"] = texts
    out["pred"] = [parse_final(t) for t in texts]
    if not with_answers:
        return out, None
    out["correct"] = [p is not None and p == int(a) for p, a in zip(out["pred"], out["answer"])]
    m = {"overall": float(out["correct"].mean()),
         "format_ok": float(out["pred"].notna().mean())}
    for d, g in out.groupby("difficulty"):
        m[d] = float(g["correct"].mean())
    return out, m


def write_submission(test_out, path):
    sub = pd.DataFrame({"id": test_out["id"],
                        "answer": [int(p) if p is not None and not pd.isna(p) else 0 for p in test_out["pred"]]})
    sub.to_csv(path, index=False)
    return sub


def print_metrics(tag, m):
    print(f"[{tag}] val overall {m['overall']:.4f} | easy {m.get('easy', float('nan')):.4f} "
          f"| medium {m.get('medium', float('nan')):.4f} | hard {m.get('hard', float('nan')):.4f} "
          f"| FINAL parsed {m['format_ok']:.4f}")


# ---------------------------------------------------------------------------
# 8. Log-probabilities of completion tokens (only completion positions hit the LM head)
# ---------------------------------------------------------------------------
def completion_logprobs(model, input_ids, attn, comp_mask, device, amp_dtype):
    """Per-token log p(token) for completion tokens; returns (logp[N], seq_index[N])."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    with amp(device, amp_dtype):
        hidden = base.model(input_ids=input_ids, attention_mask=attn).last_hidden_state
    h = hidden[:, :-1]
    tgt = input_ids[:, 1:]
    sel = comp_mask[:, 1:].bool()
    h_sel = h[sel]
    with amp(device, amp_dtype):
        logits = base.lm_head(h_sel)
    logits = logits.float()
    logp = logits.gather(1, tgt[sel].unsqueeze(1)).squeeze(1) - torch.logsumexp(logits, dim=-1)
    seq_idx = sel.nonzero(as_tuple=True)[0]
    return logp, seq_idx


def pad_batch(seqs, pad_id, device):
    """seqs: list of (prompt_ids, completion_ids). Right-padded tensors + completion mask."""
    L = max(len(p) + len(c) for p, c in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), L), dtype=torch.long)
    cmask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (p, c) in enumerate(seqs):
        n = len(p) + len(c)
        ids[i, :n] = torch.tensor(p + c)
        attn[i, :n] = 1
        cmask[i, len(p):n] = 1
    return ids.to(device), attn.to(device), cmask.to(device)


# ---------------------------------------------------------------------------
# 9. Optional SFT warm start: rejection sampling on the model's OWN correct answers
#    (uses only training questions + training labels for verification)
# ---------------------------------------------------------------------------
def sft_warmstart(model, tok, cfg, train_df, device, amp_dtype, log):
    prompts = [prompt_text(tok, e, cfg.prompt) for e in train_df["expression"]]
    ids, texts = generate(model, tok, prompts, max_new_tokens=cfg.max_completion, sample=True,
                          temperature=cfg.sft_temperature, num_return=cfg.sft_samples,
                          batch_prompts=max(1, cfg.gen_batch_prompts // 2), device=device, amp_dtype=amp_dtype)
    tok.padding_side = "left"
    p_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    data = []
    for qi, ans in enumerate(train_df["answer"]):
        for k in range(cfg.sft_samples):
            j = qi * cfg.sft_samples + k
            if parse_final(texts[j]) == int(ans) and final_is_last_line(texts[j]):
                data.append((p_ids[qi], ids[j]))
                break
    log(f"SFT warm start: kept {len(data)}/{len(train_df)} questions with a correct self-generated solution")
    if not data:
        return 0
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.sft_lr)
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None
    model.train()
    rng = random.Random(cfg.seed)
    for ep in range(cfg.sft_epochs):
        rng.shuffle(data)
        tot, nb = 0.0, 0
        for i in range(0, len(data), cfg.micro_batch):
            batch = data[i:i + cfg.micro_batch]
            ids_t, attn, cmask = pad_batch(batch, tok.pad_token_id, device)
            logp, _ = completion_logprobs(model, ids_t, attn, cmask, device, amp_dtype)
            loss = -logp.mean()
            if scaler:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.max_grad_norm)
            if scaler:
                scaler.step(opt); scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
            tot += loss.item(); nb += 1
        log(f"SFT epoch {ep + 1}: mean NLL {tot / max(nb, 1):.4f}")
    return len(data)


# ---------------------------------------------------------------------------
# 10. GRPO
#   For each question q, sample G completions o_1..o_G, score rewards r_i, then
#     A_i = (r_i - mean(r)) / std(r)                       (group-relative advantage)
#   and minimise, per completion token t,
#     -ratio_t * A_i + beta * KL_t,  ratio_t = pi(o_t)/pi_old(o_t)  (=1 on-policy, gradient = grad log pi)
#     KL_t = exp(ref - logp) - (ref - logp) - 1              (k3 estimator vs the frozen base)
#   averaged over the tokens of each completion, then over completions.
# ---------------------------------------------------------------------------
def grpo_train(model, tok, cfg, train_df, device, amp_dtype, log, log_path):
    reward_fn = REWARDS[cfg.reward]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, cfg.warmup_steps)) * 0.5 * (1 + math.cos(math.pi * min(s, cfg.max_steps) / cfg.max_steps)))
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None

    w = train_df["difficulty"].map(cfg.difficulty_weights).fillna(1.0).to_numpy(dtype=float)
    w = w / w.sum()
    rng = np.random.default_rng(cfg.seed)
    exprs = train_df["expression"].tolist()
    answers = train_df["answer"].tolist()
    prompt_cache = {}
    G = cfg.group_size
    t0 = time.time()
    with open(log_path, "w") as flog:
        for step in range(cfg.max_steps):
            idx = rng.choice(len(train_df), size=min(cfg.prompts_per_step, len(train_df)), replace=False, p=w)
            prompts = [prompt_text(tok, exprs[i], cfg.prompt) for i in idx]
            comp_ids, texts = generate(model, tok, prompts, max_new_tokens=cfg.max_completion, sample=True,
                                       temperature=cfg.temperature, num_return=G,
                                       batch_prompts=cfg.gen_batch_prompts, device=device, amp_dtype=amp_dtype)
            R = torch.tensor([reward_fn(texts[k], answers[idx[k // G]]) for k in range(len(texts))],
                             dtype=torch.float32).view(-1, G)
            mean, std = R.mean(1, keepdim=True), R.std(1, keepdim=True, unbiased=False)
            A = (R - mean) / (std + 1e-4) if cfg.scale_rewards else (R - mean)
            keep_group = (std.squeeze(1) > 0) if cfg.skip_zero_var_groups else torch.ones(len(idx), dtype=torch.bool)

            seqs, advs = [], []
            for gi, qi in enumerate(idx):
                if not keep_group[gi]:
                    continue
                if qi not in prompt_cache:
                    prompt_cache[qi] = tok(prompts[gi], add_special_tokens=False)["input_ids"]
                for k in range(G):
                    seqs.append((prompt_cache[qi], comp_ids[gi * G + k]))
                    advs.append(A[gi, k].item())

            stats = {"step": step + 1, "reward_mean": R.mean().item(),
                     "acc_sampled": (R >= 0.8).float().mean().item(),
                     "frac_groups_used": keep_group.float().mean().item(),
                     "comp_len": float(np.mean([len(c) for c in comp_ids])),
                     "lr": sched.get_last_lr()[0]}
            kl_sum, n_tok = 0.0, 0
            if seqs:
                model.train()
                n_seq = len(seqs)
                for i in range(0, n_seq, cfg.micro_batch):
                    mb = seqs[i:i + cfg.micro_batch]
                    adv = torch.tensor(advs[i:i + cfg.micro_batch], device=device)
                    ids_t, attn, cmask = pad_batch(mb, tok.pad_token_id, device)
                    logp, sidx = completion_logprobs(model, ids_t, attn, cmask, device, amp_dtype)
                    tok_loss = -torch.exp(logp - logp.detach()) * adv[sidx]
                    if cfg.beta > 0:
                        with torch.no_grad(), model.disable_adapter():
                            ref, _ = completion_logprobs(model, ids_t, attn, cmask, device, amp_dtype)
                        d = ref - logp
                        kl = torch.exp(d) - d - 1
                        tok_loss = tok_loss + cfg.beta * kl
                        kl_sum += kl.detach().sum().item()
                        n_tok += kl.numel()
                    seq_sum = torch.zeros(len(mb), device=device).index_add_(0, sidx, tok_loss)
                    seq_len = torch.bincount(sidx, minlength=len(mb)).clamp(min=1)
                    loss = (seq_sum / seq_len).sum() / n_seq
                    if scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                if scaler:
                    scaler.unscale_(opt)
                stats["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
                if scaler:
                    scaler.step(opt); scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
            sched.step()
            stats["kl"] = kl_sum / max(n_tok, 1)
            stats["elapsed_min"] = (time.time() - t0) / 60
            flog.write(json.dumps(stats) + "\n"); flog.flush()
            if (step + 1) % cfg.log_every == 0 or step == 0:
                log(f"step {step + 1:4d}/{cfg.max_steps} | reward {stats['reward_mean']:.3f} | "
                    f"sampled acc {stats['acc_sampled']:.3f} | groups used {stats['frac_groups_used']:.2f} | "
                    f"len {stats['comp_len']:.0f} | kl {stats['kl']:.4f} | {stats['elapsed_min']:.1f} min")
    return time.time() - t0


# ---------------------------------------------------------------------------
# 11. One full run
# ---------------------------------------------------------------------------
def run(cfg, data_dir=None, out_root="runs", model_id=MODEL_ID, _loader=None):
    set_seed(cfg.seed)
    device, w_dtype, amp_dtype = device_and_dtypes()
    out_dir = os.path.join(out_root, cfg.name)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "run.log"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n"); logf.flush()

    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    log(f"=== {cfg.name}: {cfg.description}")
    log(f"device {gpu} | weights {w_dtype} | autocast {amp_dtype}")
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    data = load_data(data_dir)
    loader = _loader or load_tokenizer_and_model
    tok, model = loader(cfg, device, w_dtype, model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    metrics = {"config": cfg.name, "gpu": gpu, "trainable_params": 0}

    if cfg.train:
        if cfg.init_adapter:
            from peft import PeftModel
            hits = sorted(glob.glob(cfg.init_adapter, recursive=True)) or [cfg.init_adapter]
            for p in model.parameters():
                p.requires_grad_(False)
            model = PeftModel.from_pretrained(model, hits[0], is_trainable=True).to(device)
            log(f"continuing from adapter {hits[0]}")
            if count_trainable(model) > PARAM_LIMIT:
                raise ValueError("adapter exceeds the parameter limit")
        else:
            model = attach_lora(model, cfg)
        n = count_trainable(model)
        metrics["trainable_params"] = n
        log(f"trainable LoRA parameters: {n:,} (limit {PARAM_LIMIT:,})")
        if cfg.grad_ckpt and device == "cuda":
            model.get_base_model().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.get_base_model().config.use_cache = True  # generation still uses the KV cache in eval mode
        t_sft = 0.0
        if cfg.sft_warmstart:
            t = time.time()
            metrics["sft_kept"] = sft_warmstart(model, tok, cfg, data["train"], device, amp_dtype, log)
            t_sft = time.time() - t
            _, m_sft = evaluate(model, tok, cfg, data["validation"], device, amp_dtype)
            print_metrics("after SFT only", m_sft)
            metrics["val_sft_only"] = m_sft
            model.save_pretrained(os.path.join(out_dir, "adapter_sft_only"))
        t_grpo = grpo_train(model, tok, cfg, data["train"], device, amp_dtype, log,
                            os.path.join(out_dir, "train_log.jsonl"))
        metrics["train_minutes"] = (t_sft + t_grpo) / 60
        metrics["sft_minutes"] = t_sft / 60
        metrics["grpo_minutes"] = t_grpo / 60
        model.save_pretrained(os.path.join(out_dir, "adapter"))
        log(f"saved adapter to {os.path.join(out_dir, 'adapter')}")

    val_out, m = evaluate(model, tok, cfg, data["validation"], device, amp_dtype)
    print_metrics(cfg.name, m)
    metrics["val"] = m
    val_out.to_csv(os.path.join(out_dir, "val_predictions.csv"), index=False)

    test_out, _ = evaluate(model, tok, cfg, data["test"], device, amp_dtype, with_answers=False)
    test_out.to_csv(os.path.join(out_dir, "test_outputs.csv"), index=False)
    sub = write_submission(test_out, os.path.join(out_dir, "submission.csv"))
    metrics["test_final_parsed"] = float(test_out["pred"].notna().mean())
    log(f"wrote {len(sub)} rows to {os.path.join(out_dir, 'submission.csv')} "
        f"(FINAL parsed on {metrics['test_final_parsed']:.3f} of test)")
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    logf.close()
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return metrics


# ---------------------------------------------------------------------------
# 12. Exact inference script for a saved adapter (what produced the submission)
# ---------------------------------------------------------------------------
def predict(adapter_dir, prompt_style, data_dir=None, out_csv="submission.csv", model_id=MODEL_ID):
    from peft import PeftModel
    device, w_dtype, amp_dtype = device_and_dtypes()
    cfg = Config(name="predict", prompt=prompt_style)
    tok, model = load_tokenizer_and_model(cfg, device, w_dtype, model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir).to(device)
    data = load_data(data_dir)
    _, m = evaluate(model, tok, cfg, data["validation"], device, amp_dtype)
    print_metrics("predict", m)
    test_out, _ = evaluate(model, tok, cfg, data["test"], device, amp_dtype, with_answers=False)
    write_submission(test_out, out_csv)
    print(f"wrote {out_csv}")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS))
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--max_steps", type=int, default=None, help="override GRPO steps")
    ap.add_argument("--predict_adapter", default=None, help="run inference only with this adapter dir")
    ap.add_argument("--prompt", default="guided")
    ap.add_argument("--out_csv", default="submission.csv")
    a = ap.parse_args()
    if a.predict_adapter is not None:
        predict(a.predict_adapter, a.prompt, a.data_dir, a.out_csv)
    else:
        c = CONFIGS[a.config]
        if a.max_steps:
            c = replace(c, max_steps=a.max_steps)
        run(c, a.data_dir, a.out_dir)
