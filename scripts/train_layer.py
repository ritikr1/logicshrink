"""Quantise GPT-2 MLP blocks and (optionally) fine-tune them with gate-count proxies.

Only the MLPs of the blocks in --layers (c_fc 768->3072, c_proj 3072->768 each)
are quantised and trained; the rest of the model stays fp32 and frozen. Loss:

    KL(teacher || student) + lam * adder_proxy + cb * codebook_commitment

Fine-tuning text and evaluation text are separate: train on C4 (default), then
report perplexity on WikiText-2 test (`ppl`) and on held-out C4 validation
documents (`ppl_c4`).

Examples (all write <out>/<name>/weights.npz + metrics.json):
    int4 fine-tune             --bits 4
    adder proxy                --bits 4 --lam 3
    magnitude pruning          --bits 4 --prune 0.5
    ternary                    --bits 2 --tern-scale 1.4
    restricted value set       --bits 8 --allowed-k 15     (Xu et al. 2024 baseline; also --bits 4)
    no training                --bits 4 --steps 0 [--csd-round 0.25]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from logicshrink.constcost import cheapest_levels, load as load_const_costs  # noqa: E402
from logicshrink.csd import csd_cost, csd_round  # noqa: E402
from logicshrink.proxy import ChunkCodebook, FakeQuantLinear  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONST_COSTS = ROOT / "results" / "const_area_int8.json"


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cached(fn):
    """Cache token tensors in .cache/ so each dataset is downloaded and tokenised once."""
    def wrap(tok, split: str, max_tokens: int) -> torch.Tensor:
        path = ROOT / ".cache" / f"{fn.__name__}_{split}_{max_tokens}.pt"
        if path.exists():
            return torch.load(path)
        ids = fn(tok, split, max_tokens)
        path.parent.mkdir(exist_ok=True)
        torch.save(ids, path)
        return ids
    return wrap


@cached
def wikitext_tokens(tok, split: str, max_tokens: int) -> torch.Tensor:
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(t for t in ds["text"] if t.strip())
    return tok(text, return_tensors="pt").input_ids[0][:max_tokens]


@cached
def c4_tokens(tok, split: str, max_tokens: int) -> torch.Tensor:
    """First documents of the C4 (en) split, streamed, joined with EOS, until max_tokens."""
    from datasets import load_dataset
    ds = load_dataset("allenai/c4", "en", split=split, streaming=True)
    ids, n = [], 0
    for doc in ds:
        t = tok(doc["text"]).input_ids + [tok.eos_token_id]
        ids.append(torch.tensor(t)); n += len(t)
        if n >= max_tokens:
            break
    return torch.cat(ids)[:max_tokens]


@torch.no_grad()
def perplexity(model, ids: torch.Tensor, seq: int, device, max_windows: int) -> float:
    model.eval()
    nll, n = 0.0, 0
    for i in range(0, min(len(ids) - 1, seq * max_windows), seq):
        x = ids[i:i + seq + 1].to(device)
        if len(x) < 2:
            break
        logits = model(x[None, :-1]).logits[0]
        nll += F.cross_entropy(logits, x[1:], reduction="sum").item()
        n += len(x) - 1
    return math.exp(nll / n)


def conv1d_to_fq(conv, a, allowed) -> FakeQuantLinear:
    w = conv.weight.detach().t().contiguous()      # HF Conv1D stores (in, out)
    mask = None
    if a.prune > 0:
        thr = w.abs().flatten().cpu().kthvalue(int(a.prune * w.numel())).values.to(w.device)  # kthvalue unsupported on MPS
        mask = w.abs() > thr
    fq = FakeQuantLinear(w, conv.bias, a.bits, mask, allowed=allowed, tern_scale=a.tern_scale)
    if a.csd_round is not None:
        with torch.no_grad():
            z = (fq.weight / fq.scale).cpu().numpy()
            q = csd_round(z, fq.L, tol=a.csd_round)
            fq.weight.copy_(torch.from_numpy(q).float().to(fq.weight) * fq.scale)
    return fq


class FQWrap(torch.nn.Module):
    """Drop-in for HF Conv1D (same call signature)."""

    def __init__(self, fq):
        super().__init__()
        self.fq = fq

    def forward(self, x):
        return self.fq(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--layers", default="6", help="comma-separated block indices, e.g. 2,6,10")
    ap.add_argument("--bits", type=int, default=4, choices=[2, 3, 4, 5, 8])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="2e-5 is too small: Adam moves each weight ~lr/step, and one int4 level is ~0.06")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lam", type=float, default=0.0, help="weight on adder (CSD) proxy")
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--cb", type=float, default=0.0, help="weight on chunk-codebook loss")
    ap.add_argument("--cb-k", type=int, default=8)
    ap.add_argument("--cb-K", type=int, default=16, help="patterns per column block")
    ap.add_argument("--prune", type=float, default=0.0)
    ap.add_argument("--tern-scale", type=float, default=1.4, help="ternary scale = this * mean|w|")
    ap.add_argument("--allowed-k", type=int, default=0,
                    help="restrict to 0 and the k cheapest +/- constants (within --bits) by synthesised area")
    ap.add_argument("--csd-round", type=float, default=None, help="training-free CSD rounding tolerance")
    ap.add_argument("--train-data", default="c4", choices=["c4", "wikitext"])
    ap.add_argument("--train-tokens", type=int, default=2_000_000)
    ap.add_argument("--eval-windows", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    if a.lam > 0 and a.bits == 8:
        ap.error("--lam with --bits 8 is not supported (proxy would need a 255-level softmax per weight)")

    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    torch.manual_seed(a.seed)
    dev = pick_device(a.device)
    tok = GPT2TokenizerFast.from_pretrained(a.model)
    teacher = GPT2LMHeadModel.from_pretrained(a.model).to(dev).eval()
    student = GPT2LMHeadModel.from_pretrained(a.model).to(dev)
    for p in list(teacher.parameters()) + list(student.parameters()):
        p.requires_grad_(False)

    allowed = None
    if a.allowed_k:   # only constants representable at --bits (int4: |c| <= 7, int8: |c| <= 127)
        costs = {c: v for c, v in load_const_costs(CONST_COSTS).items() if c <= 2 ** (a.bits - 1) - 1}
        allowed = cheapest_levels(costs, a.allowed_k)
    layers = [int(x) for x in a.layers.split(",")]
    fqs = {}
    for li in layers:
        mlp = student.transformer.h[li].mlp
        for nm in ("c_fc", "c_proj"):
            fq = conv1d_to_fq(getattr(mlp, nm), a, allowed).to(dev)
            setattr(mlp, nm, FQWrap(fq))
            fqs[f"h{li}_{nm}"] = fq
    cbs = {k: ChunkCodebook(fq, a.cb_k, a.cb_K).to(dev) for k, fq in fqs.items()} if a.cb > 0 else {}

    evals = {"ppl": wikitext_tokens(tok, "test", a.seq * a.eval_windows + 1),
             "ppl_c4": c4_tokens(tok, "validation", a.seq * a.eval_windows + 1)}
    ppl_fp = {k: perplexity(teacher, ids, a.seq, dev, a.eval_windows) for k, ids in evals.items()}
    ppl_init = {k: perplexity(student, ids, a.seq, dev, a.eval_windows) for k, ids in evals.items()}
    print(f"fp32={ppl_fp}  quantised-init={ppl_init}")

    log = []
    if a.steps > 0:
        train_ids = (c4_tokens(tok, "train", a.train_tokens) if a.train_data == "c4"
                     else wikitext_tokens(tok, "train", a.train_tokens))
        params = [p for fq in fqs.values() for p in fq.parameters() if p.requires_grad]
        params += [p for cb in cbs.values() for p in cb.parameters()]
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        student.train()
        t0 = time.time()
        for step in range(a.steps):
            starts = torch.randint(0, len(train_ids) - a.seq - 1, (a.batch,))
            x = torch.stack([train_ids[s:s + a.seq] for s in starts]).to(dev)
            with torch.no_grad():
                t_logits = teacher(x).logits
            s_logits = student(x).logits
            kl = F.kl_div(F.log_softmax(s_logits, -1).flatten(0, 1),
                          F.log_softmax(t_logits, -1).flatten(0, 1),
                          log_target=True, reduction="batchmean")
            proxy = (sum(fq.adder_proxy(a.tau) for fq in fqs.values()) / len(fqs)
                     if a.lam > 0 else torch.zeros((), device=dev))
            cbl = (sum(cb(fqs[k]) for k, cb in cbs.items()) / len(cbs)
                   if cbs else torch.zeros((), device=dev))
            loss = kl + a.lam * proxy + a.cb * cbl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            if step % a.log_every == 0 or step == a.steps - 1:
                hard = np.mean([csd_cost(fq.int_weight().detach().cpu().numpy().astype(int)).mean()
                                for fq in fqs.values()])
                rec = dict(step=step, kl=kl.item(), proxy=float(proxy), cb=float(cbl), csd_per_w=float(hard),
                           sec=round(time.time() - t0, 1))
                log.append(rec)
                print(json.dumps(rec))

    ppl_final = {k: perplexity(student, ids, a.seq, dev, a.eval_windows) for k, ids in evals.items()}
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for k, fq in fqs.items():
        arrays[f"{k}_int"] = fq.int_weight().detach().cpu().numpy().astype(np.int8)
        arrays[f"{k}_scale"] = fq.scale.detach().cpu().numpy().ravel()
    np.savez_compressed(out / "weights.npz", **arrays)
    ints = [arrays[k] for k in arrays if k.endswith("_int")]
    nw = sum(w.size for w in ints)
    metrics = dict(vars(a), allowed=allowed,
                   ppl_fp=ppl_fp["ppl"], ppl_init=ppl_init["ppl"], ppl=ppl_final["ppl"],
                   ppl_c4_fp=ppl_fp["ppl_c4"], ppl_c4_init=ppl_init["ppl_c4"], ppl_c4=ppl_final["ppl_c4"],
                   csd_per_weight=float(sum(csd_cost(w).sum() for w in ints) / nw),
                   density=float(sum((w != 0).sum() for w in ints) / nw),
                   log=log)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"ppl final={ppl_final}  csd/weight={metrics['csd_per_weight']:.3f}  -> {out}")


if __name__ == "__main__":
    main()
