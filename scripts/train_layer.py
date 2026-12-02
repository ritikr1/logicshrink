"""Quantise one GPT-2 MLP block and (optionally) fine-tune it with gate-count proxies.

Only block `--layer`'s MLP (c_fc 768->3072, c_proj 3072->768) is quantised and
trained; the rest of the model stays fp32 and frozen. Loss:

    KL(teacher || student) + lam * adder_proxy + cb * codebook_commitment

Runs (all write runs/<name>/weights.npz + metrics.json):
    PTQ int4                 --bits 4 --steps 0
    CSD-aware rounding       --bits 4 --steps 0 --csd-round 0.25
    QAT baseline             --bits 4 --steps 600
    QAT + pruning baseline   --bits 4 --steps 600 --prune 0.5
    proxy                    --bits 4 --steps 600 --lam 0.1
    proxy + sharing          --bits 4 --steps 600 --lam 0.1 --cb 1.0
    ternary QAT              --bits 2 --steps 600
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
from logicshrink.csd import csd_cost, csd_round  # noqa: E402
from logicshrink.proxy import ChunkCodebook, FakeQuantLinear  # noqa: E402


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokens(tok, split: str, max_tokens: int) -> torch.Tensor:
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(t for t in ds["text"] if t.strip())
    ids = tok(text, return_tensors="pt").input_ids[0]
    return ids[:max_tokens]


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


def conv1d_to_fq(conv, bits: int, prune: float, csd_tol: float | None) -> FakeQuantLinear:
    w = conv.weight.detach().t().contiguous()      # HF Conv1D stores (in, out)
    mask = None
    if prune > 0:
        thr = w.abs().flatten().cpu().kthvalue(int(prune * w.numel())).values.to(w.device)  # kthvalue unsupported on MPS
        mask = w.abs() > thr
    fq = FakeQuantLinear(w, conv.bias, bits, mask)
    if csd_tol is not None:
        with torch.no_grad():
            z = (fq.weight / fq.scale).cpu().numpy()
            q = csd_round(z, fq.L, tol=csd_tol)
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
    ap.add_argument("--layer", type=int, default=6)
    ap.add_argument("--bits", type=int, default=4, choices=[2, 3, 4, 5])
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
    ap.add_argument("--csd-round", type=float, default=None, help="training-free CSD rounding tolerance")
    ap.add_argument("--train-tokens", type=int, default=2_000_000)
    ap.add_argument("--eval-windows", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()

    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    torch.manual_seed(a.seed)
    dev = pick_device(a.device)
    tok = GPT2TokenizerFast.from_pretrained(a.model)
    teacher = GPT2LMHeadModel.from_pretrained(a.model).to(dev).eval()
    student = GPT2LMHeadModel.from_pretrained(a.model).to(dev)
    for p in list(teacher.parameters()) + list(student.parameters()):
        p.requires_grad_(False)

    mlp = student.transformer.h[a.layer].mlp
    fqs = {}
    for nm in ("c_fc", "c_proj"):
        fq = conv1d_to_fq(getattr(mlp, nm), a.bits, a.prune, a.csd_round).to(dev)
        setattr(mlp, nm, FQWrap(fq))
        fqs[nm] = fq
    cbs = {nm: ChunkCodebook(fq, a.cb_k, a.cb_K).to(dev) for nm, fq in fqs.items()} if a.cb > 0 else {}

    test_ids = load_tokens(tok, "test", a.seq * a.eval_windows + 1)
    ppl_fp = perplexity(teacher, test_ids, a.seq, dev, a.eval_windows)
    ppl_init = perplexity(student, test_ids, a.seq, dev, a.eval_windows)
    print(f"ppl fp32={ppl_fp:.3f}  quantised-init={ppl_init:.3f}")

    log = []
    if a.steps > 0:
        train_ids = load_tokens(tok, "train", a.train_tokens)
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
            proxy = sum(fq.adder_proxy(a.tau) for fq in fqs.values()) / len(fqs)
            cbl = sum(cb(fqs[nm]) for nm, cb in cbs.items()) / max(len(cbs), 1) if cbs else torch.zeros((), device=dev)
            loss = kl + a.lam * proxy + a.cb * cbl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            if step % 50 == 0 or step == a.steps - 1:
                hard = np.mean([csd_cost(fq.int_weight().detach().cpu().numpy().astype(int)).mean() for fq in fqs.values()])
                rec = dict(step=step, kl=kl.item(), proxy=proxy.item(), cb=float(cbl), csd_per_w=float(hard),
                           sec=round(time.time() - t0, 1))
                log.append(rec)
                print(json.dumps(rec))

    ppl_final = perplexity(student, test_ids, a.seq, dev, a.eval_windows)
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for nm, fq in fqs.items():
        arrays[f"{nm}_int"] = fq.int_weight().detach().cpu().numpy().astype(np.int8)
        arrays[f"{nm}_scale"] = fq.scale.detach().cpu().numpy().ravel()
    np.savez_compressed(out / "weights.npz", **arrays)
    metrics = dict(vars(a), ppl_fp=ppl_fp, ppl_init=ppl_init, ppl=ppl_final,
                   csd_per_weight=float(np.mean([csd_cost(arrays[f"{n}_int"]).mean() for n in fqs])),
                   density=float(np.mean([(arrays[f"{n}_int"] != 0).mean() for n in fqs])),
                   log=log)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"ppl final={ppl_final:.3f}  csd/weight={metrics['csd_per_weight']:.3f}  -> {out}")


if __name__ == "__main__":
    main()
