#!/usr/bin/env python3
"""构建实例保护用的**冻结实例码本**（jepa.instance_bank/v1）。

输入：一份配对 pooled 特征导出（前缀行）、对应 caption 文件、冻结词表。
输出（KB–MB 级）：
  A_image / A_text  [C,d]  词集→特征岭回归，用于商空间 z−P(z)·A
  keys              [N]    caption token ids 的确定性哈希（与训练侧同函数）
  codes             [N,d]  该样本图像 pooled 码的**商空间**表示（L2 归一化）
  lexicon_ids, meta

为什么冻结：自生成正例允许"文本与图像一起塌到常数"，损失先降、码本轮换后才回到
ln(K+1)，会用瞬态奖励塌缩（见 model/instance_retention.py 的说明与 DEV §2.2.125）。
冻结码本使正/负例都不随训练漂移，常数解立即付出 ln(K+1)。

泛化：任意配对特征导出 / caption 文件 / 词表；不写死 ckpt、run、维度或行数。

例：
  python dev/build_instance_bank.py \
    --features experiments/<run>/raw/features/fit4096.npz \
    --captions experiments/<run>/raw/features/fit4096_captions.json \
    --lexicon .trae/<run>/visual_lexicon_siglip.json \
    --out experiments/<run>/raw/instance_bank.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.eval_anchor_gate import load_captions, load_siglip_tokenizer, tokenize  # noqa: E402
from model.instance_retention import caption_key  # noqa: E402
from model.shared_concept import concept_labels  # noqa: E402


def fit_A(x: torch.Tensor, P: torch.Tensor, ridge: float) -> torch.Tensor:
    return torch.linalg.solve(P.t() @ P + ridge * torch.eye(P.size(1)), P.t() @ x)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True, help="fit/前缀行配对 pooled 特征 .npz")
    p.add_argument("--captions", required=True)
    p.add_argument("--lexicon", required=True)
    p.add_argument("--image-key", default="image_final_mean")
    p.add_argument("--text-key", default="text_final_mean")
    p.add_argument("--ridge", type=float, default=1e-3)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    lex = json.loads(Path(a.lexicon).read_text(encoding="utf-8"))
    ids = [int(v) for v in lex["ids"]]
    tok, pad = load_siglip_tokenizer(lex.get("model"))
    tlen = int(lex.get("text_len") or 64)
    b = np.load(a.features)
    zi = torch.from_numpy(b[a.image_key]).float()
    zt = torch.from_numpy(b[a.text_key]).float()
    ids_t, valid = tokenize(load_captions(a.captions, 0), tok, int(pad), tlen)
    n = zi.size(0)
    ids_t, valid = ids_t[:n], valid[:n]
    P, _, _ = concept_labels(ids_t, valid, torch.tensor(ids))
    P = P.float()
    A_i, A_t = fit_A(zi, P, a.ridge), fit_A(zt, P, a.ridge)
    codes = torch.nn.functional.normalize(zi - P @ A_i, dim=-1)
    keys = caption_key(ids_t, valid)
    out = {
        "schema": "jepa.instance_bank/v1",
        "A_image": A_i, "A_text": A_t,
        "keys": keys, "codes": codes,
        "lexicon_ids": ids,
        "meta": {
            "features": str(a.features), "captions": str(a.captions),
            "lexicon": str(a.lexicon), "rows": int(n), "dim": int(zi.size(1)),
            "classes": len(ids), "ridge": a.ridge,
            "boundary": ("冻结码本只覆盖导出前缀；键是 caption token ids 哈希，"
                         "长前缀相同的截断 caption 可能碰撞；商空间需要该行词集。"),
        },
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    print(f"wrote {a.out} rows={n} dim={zi.size(1)} classes={len(ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
