#!/usr/bin/env python3
"""配对 pooled 特征的**源必要性 / 实例识别**读数（只读、CPU、多臂可对照）。

口径（DEV §2.2.125，Lean N1–N5）：
- 解码器：fit 行岭回归（中心化），eval 行读数；
- 损失：K 路识别的**绝对** log-loss，`logits = -||ŷ - c_k||² / τ`，τ = 码均方能量/2；
- 基线：`agnostic`=均匀（ln K）；`shuf`=源跨行打乱（donor）；
- Δ = CE_agnostic − CE_own，norm = Δ/ln K；
- 可选 `--quotient word`：用 fit 行拟合「词集 → 特征」线性残差器，对 fit/eval 两侧做
  残差化后再测（去掉词集语义子空间；残差器不接触 eval 行，无泄漏）。

为什么需要它（不能只给既有入口加参数）：`compare_paired_pooled_retrieval.py` 是
**无标签余弦**口径，`eval_anchor_ap.py` 是**冻结锚的词 AP**；两者都不构造「拟合解码器
+ K 路绝对 log-loss」，也都不做词集商空间残差化；全空间余弦读数可能遮蔽
实例身份。跨 checkpoint 比较必须用 --reference-arm 固定目标码本；各 arm
自己的 tau/码本 CE 差不是同一任务上的信息保持量。

适用对象（换模型 / 换 run 仍可用）：任何成对的 pooled 特征导出（键名可配）、任意
caption 文件与词表；不写死 ckpt、run、维度或行数。

例：
  python dev/eval_instance_quotient.py \
    --arm pooled:fit4096.npz:eval1024.npz --arm control:fit4096.npz:eval1024.npz \
    --fit-captions fit4096_captions.json --eval-captions eval1024_captions.json \
    --lexicon visual_lexicon_siglip.json --quotient word --out quotient.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.eval_anchor_gate import load_captions, load_siglip_tokenizer, tokenize  # noqa: E402
from dev.common.ckpt import feature_tensor, load_feature_blob  # noqa: E402
from model.shared_concept import concept_labels  # noqa: E402


def load_pair(path: Path, image_key: str, text_key: str):
    """兼容两种导出：numpy .npz 与 torch.save（扩展名可能同为 .npz）。"""
    try:
        b = np.load(path)
        return (torch.from_numpy(b[image_key]).float(),
                torch.from_numpy(b[text_key]).float())
    except (ValueError, KeyError, OSError):
        b = torch.load(path, map_location="cpu", weights_only=False)
        return (b[image_key].float(), b[text_key].float())


def ridge(x, y, lam):
    xc = x - x.mean(0, keepdim=True)
    yc = y - y.mean(0, keepdim=True)
    w = torch.linalg.solve(xc.t() @ xc + lam * torch.eye(x.size(1)), xc.t() @ yc)
    return w, x.mean(0, keepdim=True), y.mean(0, keepdim=True)


def word_residualizer(x, P):
    """word -> feature 的线性残差器（只用调用方给的 fit 行拟合）。"""
    return torch.linalg.solve(P.t() @ P + 1e-3 * torch.eye(P.size(1)), P.t() @ x)


def kway(yhat, codes, tau):
    d2 = (yhat[:, None, :] - codes[None, :, :]).pow(2).sum(-1)
    logits = -d2 / tau
    logp = logits.log_softmax(-1)
    n = yhat.size(0)
    per_row = -logp[torch.arange(n), torch.arange(n)]
    top1 = float((logits.argmax(-1) == torch.arange(n)).float().mean())
    return float(per_row.mean()), top1, per_row


def readout(zi_f, zt_f, zi_e, zt_e, lam, *, target=None, decoder=None):
    """Fit/read one K-way instance task.

    ``target=(y_fit, y_eval)`` fixes the image codebook across arms.  It is
    required whenever CE differences between checkpoints are interpreted as
    information retention: otherwise each arm has a different K-way problem,
    target scale and temperature.  ``decoder=(W, mx, my)`` additionally freezes
    the source->target linear map (the cross-ckpt gauge/interface protocol).
    Both inputs are already quotient-residualized by the caller.
    """
    if target is None:
        y_fit, y_eval = zi_f, zi_e
    else:
        y_fit, y_eval = target
    y_mean = y_fit.mean(0, keepdim=True)
    if decoder is None:
        W, mx, my = ridge(zt_f, y_fit, lam)
    else:
        W, mx, my = decoder
    yhat = (zt_e - mx) @ W + my - y_mean
    codes = y_eval - y_mean
    tau = float(codes.pow(2).sum(-1).mean() / 2)
    ce_own, top1, per_row = kway(yhat, codes, tau)
    perm = torch.randperm(zt_e.size(0), generator=torch.Generator().manual_seed(2026))
    ce_shuf, _, _ = kway(yhat[perm], codes, tau)
    return {"ce_own": ce_own, "ce_shuf": ce_shuf, "top1": top1, "tau": tau,
            "per_row_ce": per_row, "decoder_fixed": decoder is not None,
            "target_fixed": target is not None}


def tensor_sha256(t: torch.Tensor) -> str:
    """Stable fingerprint for the exact float tensor used by a protocol."""
    a = t.detach().cpu().contiguous()
    return hashlib.sha256(a.numpy().tobytes()).hexdigest()


def bootstrap_ci(per_row, lnk, reps, seed):
    """查询行 bootstrap：码本固定，只对 query 行重采样。"""
    g = torch.Generator().manual_seed(seed)
    n = per_row.numel()
    idx = torch.randint(0, n, (reps, n), generator=g)
    means = per_row[idx].mean(1)
    return {"ce_own_ci95": [float(means.quantile(0.025)), float(means.quantile(0.975))],
            "delta_ci95": [float(lnk - means.quantile(0.975)),
                           float(lnk - means.quantile(0.025))],
            "delta": float(lnk - per_row.mean()),
            "reps": reps}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arm", action="append", required=True,
                   help="name:fit.npz:eval.npz（行对齐；fit 行拟合、eval 行读数）")
    p.add_argument("--image-key", default="image_final_mean")
    p.add_argument("--text-key", default="text_final_mean")
    p.add_argument("--fit-captions", default="")
    p.add_argument("--eval-captions", default="")
    p.add_argument("--labels-from-features", action="store_true",
                   help="直接读取 fit/eval 特征中的 text_ids/text_ids_valid；"
                        "要求所有 arm 的标签与首个 arm 完全一致。启用后无需 caption JSON")
    p.add_argument("--lexicon", required=True)
    p.add_argument("--quotient", choices=("none", "word", "anchor"), default="none")
    p.add_argument("--anchor", default="",
                   help="--quotient anchor 时的冻结锚 .pt（含 weight [C,d]）；投掉其行空间")
    p.add_argument("--reference-arm", default="",
                   help="共同目标码本参考 name:fit.npz:eval.npz。给出后所有臂使用该参考的"
                        "拟合图像目标、均值与 tau；跨 ckpt 比较必须同时固定这些量")
    p.add_argument("--residualizer", choices=("arm", "reference"), default="arm",
                   help="word 商空间残差器：arm=每臂自己的 fit（旧口径）；"
                        "reference=所有臂共用参考 fit 的残差器（跨 ckpt 信息保持口径）")
    p.add_argument("--fixed-decoder", action="store_true",
                   help="额外冻结参考臂的 text->image 岭回归，测坐标/读出可移植性；"
                        "默认每臂重新拟合 decoder，测同一目标的信息可读性")
    p.add_argument("--lambda", dest="lam", type=float, default=10.0)
    p.add_argument("--bootstrap", type=int, default=2000,
                   help="查询行 bootstrap 次数（码本固定；0=关闭）")
    p.add_argument("--pairs", default="",
                   help="逗号分隔的 a:b；delta_ce=CE_b-CE_a（保留旧口径），"
                        "另给 delta_ce_a_minus_b=CE_a-CE_b 及 CI")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    lex = json.loads(Path(a.lexicon).read_text(encoding="utf-8"))
    lex_ids = torch.tensor([int(v) for v in lex["ids"]])
    if a.labels_from_features:
        if a.fit_captions or a.eval_captions:
            raise SystemExit("--labels-from-features 与 caption JSON 只能二选一")
        # arm_specs is parsed below; do not load labels until paths are known.
        idf = vf = ide = ve = None
        tok = None
    else:
        if not a.fit_captions or not a.eval_captions:
            raise SystemExit("需要 --fit-captions/--eval-captions，或 --labels-from-features")
        tok, pad = load_siglip_tokenizer(lex.get("model"))
        tlen = int(lex.get("text_len") or 64)
        idf, vf = tokenize(load_captions(a.fit_captions, 0), tok, int(pad), tlen)
        ide, ve = tokenize(load_captions(a.eval_captions, 0), tok, int(pad), tlen)
        Pf, _, _ = concept_labels(idf, vf, lex_ids)
        Pe, _, _ = concept_labels(ide, ve, lex_ids)
        Pf, Pe = Pf.float(), Pe.float()

    if a.residualizer == "reference" and a.quotient != "word":
        raise SystemExit("--residualizer reference 只适用于 --quotient word")
    if a.fixed_decoder and not a.reference_arm:
        raise SystemExit("--fixed-decoder 需要 --reference-arm")

    out = {"protocol": {"quotient": a.quotient, "lambda": a.lam,
                        "image_key": a.image_key, "text_key": a.text_key,
                        "residualizer": a.residualizer,
                        "fixed_target": bool(a.reference_arm),
                        "fixed_decoder": bool(a.fixed_decoder),
                        "arms": {}}, "arms": {}}
    per_row_by_arm = {}
    proj = None
    if a.quotient == "anchor":
        if not a.anchor:
            raise SystemExit("--quotient anchor 需要 --anchor")
        obj = torch.load(a.anchor, map_location="cpu", weights_only=False)
        W = obj["weight"].float() if isinstance(obj, dict) else obj.float()
        gram = W @ W.t() + 1e-6 * torch.eye(W.size(0))
        proj = W.t() @ torch.linalg.solve(gram, W)      # d×d，投到锚行空间
        out["protocol"]["anchor"] = {"path": a.anchor, "rows": int(W.size(0))}

    arm_specs = {}
    for spec in a.arm:
        name, fit_path, eval_path = spec.split(":", 2)
        if name in arm_specs:
            raise SystemExit(f"重复 arm 名: {name}")
        arm_specs[name] = (fit_path, eval_path)

    if a.labels_from_features:
        ref_fit_ids = ref_fit_valid = ref_eval_ids = ref_eval_valid = None
        for name, (fit_path, eval_path) in arm_specs.items():
            fb = load_feature_blob(fit_path)
            eb = load_feature_blob(eval_path)
            required = ("text_ids", "text_ids_valid")
            if any(k not in fb or k not in eb for k in required):
                raise SystemExit(f"{name}: --labels-from-features 要求 fit/eval 均含 {required}")
            fi = feature_tensor(fb["text_ids"]).long()
            fv = feature_tensor(fb["text_ids_valid"]).bool()
            ei = feature_tensor(eb["text_ids"]).long()
            ev = feature_tensor(eb["text_ids_valid"]).bool()
            if fi.size(0) != fv.size(0) or ei.size(0) != ev.size(0):
                raise SystemExit(f"{name}: text_ids/valid 行数不一致")
            if ref_fit_ids is None:
                ref_fit_ids, ref_fit_valid = fi, fv
                ref_eval_ids, ref_eval_valid = ei, ev
            elif not (torch.equal(fi, ref_fit_ids) and torch.equal(fv, ref_fit_valid)
                      and torch.equal(ei, ref_eval_ids) and torch.equal(ev, ref_eval_valid)):
                raise SystemExit(f"{name}: token 标签/valid 与首个 arm 不一致，不能比较同一商空间")
        Pf, _, _ = concept_labels(ref_fit_ids, ref_fit_valid, lex_ids)
        Pe, _, _ = concept_labels(ref_eval_ids, ref_eval_valid, lex_ids)
        Pf, Pe = Pf.float(), Pe.float()

    ref_name = ""
    ref_Ai = ref_At = ref_target = ref_decoder = None
    if a.reference_arm:
        ref_name, fit_path, eval_path = a.reference_arm.split(":", 2)
        if ref_name not in arm_specs:
            raise SystemExit("--reference-arm 的 name 必须同时出现在 --arm 中")
        zi_f, zt_f = load_pair(Path(fit_path), a.image_key, a.text_key)
        zi_e, zt_e = load_pair(Path(eval_path), a.image_key, a.text_key)
        if a.quotient == "word":
            ref_Ai = word_residualizer(zi_f, Pf)
            ref_At = word_residualizer(zt_f, Pf)
            zi_f, zt_f = zi_f - Pf @ ref_Ai, zt_f - Pf @ ref_At
            zi_e, zt_e = zi_e - Pe @ ref_Ai, zt_e - Pe @ ref_At
        elif proj is not None:
            zi_f, zt_f = zi_f - zi_f @ proj, zt_f - zt_f @ proj
            zi_e, zt_e = zi_e - zi_e @ proj, zt_e - zt_e @ proj
        ref_target = (zi_f, zi_e)
        ref_decoder = ridge(zt_f, zi_f, a.lam)
        out["protocol"]["reference"] = {
            "name": ref_name, "fit": fit_path, "eval": eval_path,
            "target_fit_sha256": tensor_sha256(zi_f),
            "target_eval_sha256": tensor_sha256(zi_e),
            "text_residualizer_sha256": tensor_sha256(ref_At) if ref_At is not None else None,
            "image_residualizer_sha256": tensor_sha256(ref_Ai) if ref_Ai is not None else None,
            "decoder_w_sha256": tensor_sha256(ref_decoder[0]),
        }

    for name, (fit_path, eval_path) in arm_specs.items():
        zi_f, zt_f = load_pair(Path(fit_path), a.image_key, a.text_key)
        zi_e, zt_e = load_pair(Path(eval_path), a.image_key, a.text_key)
        if a.quotient == "word":
            if a.residualizer == "reference":
                Ai, At = ref_Ai, ref_At
            else:
                Ai, At = word_residualizer(zi_f, Pf), word_residualizer(zt_f, Pf)
            zi_f, zt_f = zi_f - Pf @ Ai, zt_f - Pf @ At
            zi_e, zt_e = zi_e - Pe @ Ai, zt_e - Pe @ At
        elif proj is not None:
            zi_f, zt_f = zi_f - zi_f @ proj, zt_f - zt_f @ proj
            zi_e, zt_e = zi_e - zi_e @ proj, zt_e - zt_e @ proj
        target = ref_target if a.reference_arm else None
        decoder = ref_decoder if a.fixed_decoder else None
        if target is not None and (zi_e.size(0) != target[1].size(0)
                                    or zt_e.size(0) != target[1].size(0)):
            raise SystemExit(f"{name}: eval 行数与 reference target 不一致")
        r = readout(zi_f, zt_f, zi_e, zt_e, a.lam,
                    target=target, decoder=decoder)
        per_row = r.pop("per_row_ce")
        k = target[1].size(0) if target is not None else zi_e.size(0)
        lnk = float(np.log(k))
        r.update({"ce_agnostic": lnk, "delta": lnk - r["ce_own"],
                  "delta_over_lnK": (lnk - r["ce_own"]) / lnk,
                  "chance_top1": 1.0 / k, "rows": k, "dim": int(zi_e.size(1))})
        y_fit, y_eval = target if target is not None else (zi_f, zi_e)
        task_codes = y_eval - y_fit.mean(0, keepdim=True)
        r["target_task_sha256"] = tensor_sha256(task_codes)
        if a.bootstrap > 0:
            r["bootstrap"] = bootstrap_ci(per_row, lnk, a.bootstrap, a.seed)
        out["arms"][name] = r
        out["protocol"]["arms"][name] = {"fit": fit_path, "eval": eval_path}
        per_row_by_arm[name] = per_row
        ci = r.get("bootstrap", {}).get("delta_ci95")
        extra = f" | Δci [{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else ""
        print(f"{name:16s} CE own {r['ce_own']:.4f} | shuf {r['ce_shuf']:.4f} "
              f"| Δ {r['delta']:+.4f} ({r['delta_over_lnK']:+.4f} lnK) "
              f"| top1 {r['top1']*100:.2f}% (chance {100.0/k:.3f}%){extra}")

    # 只有同 target/tau 的逐行 CE 才能直接配对；不同码本的 ΔCE 仍是两个有效读数，
    # 但其差混合了目标几何、尺度与温度变化，不能解释为同一任务上的退化/改善。
    rng = torch.Generator().manual_seed(a.seed)
    out["pairs"] = {}
    for spec in [s for s in a.pairs.split(",") if s.strip()]:
        x, y = spec.split(":")
        if x not in per_row_by_arm or y not in per_row_by_arm:
            continue
        same_task = (out["arms"][x]["target_task_sha256"]
                     == out["arms"][y]["target_task_sha256"])
        diff = per_row_by_arm[y] - per_row_by_arm[x]      # ΔCE = CE_y - CE_x
        n = diff.numel()
        means = diff[torch.randint(0, n, (max(a.bootstrap, 1), n), generator=rng)].mean(1)
        out["pairs"][spec] = {
            "delta_ce": float(diff.mean()),
            "ci95": [float(means.quantile(0.025)),
                     float(means.quantile(0.975))],
            "delta_ce_a_minus_b": float(-diff.mean()),
            "ci95_a_minus_b": [float(-means.quantile(0.975)),
                               float(-means.quantile(0.025))],
            "same_fixed_target": same_task,
            "note": ("delta_ce=CE_b-CE_a；负值表示 b 更好。delta_ce_a_minus_b 反号，"
                     "正值表示 b 更好。" if same_task else
                     "警告：两臂使用各自码本/温度；此差值混合任务定义变化，"
                     "不得解释为同一实例识别任务的退化或改善"),
        }
        print(f"pair {spec}: CE_b-CE_a {out['pairs'][spec]['delta_ce']:+.4f} "
              f"CI [{out['pairs'][spec]['ci95'][0]:+.4f},{out['pairs'][spec]['ci95'][1]:+.4f}]"
              + ("" if same_task else " [DIFFERENT TARGETS: NOT A RETENTION DELTA]"))

    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
