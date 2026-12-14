"""跨词表 token 读出迁移探针（只读，CPU/GPU 均可）。

问题：C328 在固定 16 个 object 词上拟合的投影 P（token 读出
``u_k = logsumexp_j (P s_j)·w_k``）是否只是该词表的专用读出，还是共享的
“token → 文本 head 行空间”映射？本探针在 fit 词表上拟合 P，零样本迁移到
另一个固定候选词表（vehicle / animal），并与 within-group、迁移集重拟合 P、
恒等投影三个基线对比。

只读：不训练 encoder、不写 ckpt/优化器/M̄；所有路径与规模由参数显式给出。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev.common.cloze import load_images  # noqa: E402
from dev.common.ckpt import build_model, load_blob  # noqa: E402
from data_prepare.hf_datasets import image_transform  # noqa: E402
from model.token_cloze import TokenClozeHead, token_cloze_loss  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--fit-samples", required=True)
    p.add_argument("--transfer-samples", required=True)
    p.add_argument("--parquet", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--val-per-class", type=int, default=8)
    p.add_argument("--fit-epochs", type=int, default=200)
    p.add_argument("--fit-batch", type=int, default=64)
    p.add_argument("--fit-lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def load_rows(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            r["gold_index"] = r["candidate_ids"].index(r["target_id"])
            rows.append(r)
    if not rows:
        raise SystemExit(f"空样本表: {path}")
    return rows


def stratified(rows: list[dict], val_per_class: int, seed: int):
    rng = random.Random(seed)
    by_class: dict[int, list[dict]] = {}
    for r in rows:
        by_class.setdefault(int(r["gold_index"]), []).append(r)
    n_val = min(int(val_per_class), min(len(v) // 2 for v in by_class.values()))
    n_val = max(1, n_val)
    train, val = [], []
    for cls in sorted(by_class):
        items = list(by_class[cls])
        rng.shuffle(items)
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    n_train = min(len([r for r in train if int(r["gold_index"]) == cls])
                  for cls in by_class)
    train = _cap(train, n_train, seed + 1)
    val = _cap(val, n_val, seed + 2)
    return train, val, {"classes": len(by_class), "val_per_class": n_val,
                        "train_per_class": n_train}


def _cap(rows, cap, seed):
    rng = random.Random(seed)
    by_class = {}
    for r in rows:
        by_class.setdefault(int(r["gold_index"]), []).append(r)
    out = []
    for cls in sorted(by_class):
        out.extend(rng.sample(by_class[cls], min(cap, len(by_class[cls]))))
    rng.shuffle(out)
    return out


def cache_tokens(model, rows, images, image_size, device, batch_size):
    toks, valids = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            imgs = torch.stack([image_transform(images[r["row"]], image_size,
                                                train=False) for r in batch])
            src, valid = model.image_online(imgs.to(device))
            toks.append(src.float().cpu())
            valids.append(valid.cpu())
    return torch.cat(toks, 0), torch.cat(valids, 0)


def candidate_rows(head_weight, rows, device):
    idx = torch.tensor([r["candidate_ids"] for r in rows], dtype=torch.long,
                       device=device)
    return head_weight[idx].float()


def fit_readout(head, cache, rows, head_weight, epochs, batch, lr, device):
    tokens, valids = cache
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    n = len(rows)
    for _ in range(epochs):
        head.train()
        perm = torch.randperm(n)
        for b in range(0, n, batch):
            sel = perm[b:b + batch]
            src = tokens[sel].to(device)
            valid = valids[sel].to(device)
            batch_rows = [rows[i] for i in sel.tolist()]
            rows_w = candidate_rows(head_weight, batch_rows, device)
            gold = torch.tensor([r["gold_index"] for r in batch_rows], device=device)
            loss = token_cloze_loss(head, src, valid, rows_w, gold)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return head


@torch.no_grad()
def evaluate(head, cache, rows, head_weight, device, batch_size=64):
    tokens, valids = cache
    hits, ces, n = 0, 0.0, 0
    head.eval()
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        src = tokens[start:start + batch_size].to(device)
        valid = valids[start:start + batch_size].to(device)
        logits = head(src, valid, candidate_rows(head_weight, batch, device))
        gold = torch.tensor([r["gold_index"] for r in batch], device=device)
        hits += int(logits.argmax(1).eq(gold).sum())
        ces += float(F.cross_entropy(logits, gold, reduction="sum"))
        n += len(batch)
    return {"top1": hits / max(1, n), "ce": ces / max(1, n), "n": n}


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, strict=False, eval_mode=True)
    head_weight = model.text_decoder.head.weight.detach()
    dim = int(head_weight.shape[1])
    image_size = int(cfg.image_size)

    fit_rows = load_rows(args.fit_samples)
    tr_rows = load_rows(args.transfer_samples)
    # 图像行完全不相交：同一张图不能既在 P 的拟合集里、又出现在迁移评测里。
    fit_set = {int(r["row"]) for r in fit_rows}
    n_before = len(tr_rows)
    tr_rows = [r for r in tr_rows if int(r["row"]) not in fit_set]
    removed = n_before - len(tr_rows)
    if not tr_rows:
        raise SystemExit("迁移样本与 fit 图像行完全重叠：无法做无泄漏迁移")
    fit_tr, fit_va, fit_meta = stratified(fit_rows, args.val_per_class, args.seed)
    tr_tr, tr_va, tr_meta = stratified(tr_rows, args.val_per_class, args.seed + 1)
    needed = {r["row"] for r in fit_tr + fit_va + tr_tr + tr_va}
    images = load_images(args.parquet, needed)
    missing = needed - set(images)
    if missing:
        raise SystemExit(f"parquet 缺失 {len(missing)} 张图")
    fit_tr = [r for r in fit_tr if r["row"] in images]
    fit_va = [r for r in fit_va if r["row"] in images]
    tr_tr = [r for r in tr_tr if r["row"] in images]
    tr_va = [r for r in tr_va if r["row"] in images]
    print(f"fit train/val={len(fit_tr)}/{len(fit_va)} "
          f"transfer train/val={len(tr_tr)}/{len(tr_va)}", flush=True)

    cache_fit_tr = cache_tokens(model, fit_tr, images, image_size, device,
                                args.batch_size)
    cache_fit_va = cache_tokens(model, fit_va, images, image_size, device,
                                args.batch_size)
    cache_tr_tr = cache_tokens(model, tr_tr, images, image_size, device,
                               args.batch_size)
    cache_tr_va = cache_tokens(model, tr_va, images, image_size, device,
                               args.batch_size)

    def fit_and_eval(train_rows, train_cache, eval_sets):
        head = TokenClozeHead(dim).to(device)
        fit_readout(head, train_cache, train_rows, head_weight, args.fit_epochs,
                    args.fit_batch, args.fit_lr, device)
        out = {}
        for name, (rows, cache) in eval_sets.items():
            out[name] = evaluate(head, cache, rows, head_weight, device)
        return head, out

    _, within = fit_and_eval(fit_tr, cache_fit_tr,
                             {"fit_val": (fit_va, cache_fit_va)})
    _, transfer = fit_and_eval(fit_tr, cache_fit_tr,
                               {"transfer_val": (tr_va, cache_tr_va)})
    _, upper = fit_and_eval(tr_tr, cache_tr_tr,
                            {"transfer_val": (tr_va, cache_tr_va)})
    identity = TokenClozeHead(dim).to(device)
    with torch.no_grad():
        identity.proj.weight.zero_()
        identity.proj.weight.add_(torch.eye(dim, device=device))
    id_eval = evaluate(identity, cache_tr_va, tr_va, head_weight, device)
    chance = 1.0 / max(2, len(tr_va[0]["candidate_ids"]))
    summary = {
        "schema": "token-readout-transfer/v1",
        "ckpt": args.ckpt, "ckpt_step": blob.get("step"),
        "fit_samples": args.fit_samples, "transfer_samples": args.transfer_samples,
        "transfer_rows_removed_for_disjoint": removed,
        "fit_meta": fit_meta, "transfer_meta": tr_meta,
        "fit_val": within["fit_val"],
        "zero_shot_transfer": transfer["transfer_val"],
        "transfer_refit_upper": upper["transfer_val"],
        "transfer_identity": id_eval,
        "transfer_chance": chance,
        "boundary": "Read-only frozen-token linear readout transfer; fit/transfer image rows are disjoint; "
                    "no encoder training, no MI/retrieval/generation claim. Transfer uses the fit vocabulary's P "
                    "with the transfer vocabulary's head rows only.",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
