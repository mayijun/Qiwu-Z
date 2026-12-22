"""DEV §2.2.275：候选 K 两阶段岭条件均值算子与单目标 PGCT stop-grad 损失。

实现边界（见 math/dev.md §2.2.275）：
- 修正后 PGCT 只有单一目标 μ_tot = μ_lin + μ_nl + μ_pr，权重矩阵
  W_pred = W_lin + W_nl + λ_p W_pr（白化教师帧下的分量协方差份额）。
- 算子输入全部来自冻结教师特征：target 模态 full teacher g_m 为回归目标，
  另一模态 full teacher g_other 为共享条件 O，同模态 masked-view 教师 g_m_mask
  为私有上下文 C；均与训练梯度断开。
- 固定模式从 .pt 加载离线两阶段线性 ridge + RBF-KRR + 分量权重矩阵；
  在线模式在训练流上维护有界 FIFO（配对 g_i/g_t/c_i/c_t），达到 min_fit 后
  周期重拟合同一两阶段算子并用 OOF 预测估计分量权重矩阵，全部在 no_grad 下更新。
- 该目标没有共享/私有通道硬拆分；共享/私有只通过 W_pred 权重体现。有限样本
  岭残差界、留出交叉项与双目标冲突见 §2.2.275 的 Lean 定理与边界说明。
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path

import torch
import torch.nn as nn

PGCT_OPERATOR_SCHEMA = "jepa-pgct-operator/v1"


def _sym(W: torch.Tensor) -> torch.Tensor:
    return 0.5 * (W + W.t())


def _validate_psd(name: str, W: torch.Tensor, dim: int, tol: float = 1e-3) -> None:
    if W.ndim != 2 or tuple(W.shape) != (dim, dim):
        raise ValueError(f"{name} 形状必须为 ({dim}, {dim})，实际 {tuple(W.shape)}")
    if not torch.isfinite(W).all():
        raise ValueError(f"{name} 必须有限")
    if not torch.allclose(W, W.t(), atol=1e-4, rtol=1e-4):
        raise ValueError(f"{name} 必须对称")
    eig = torch.linalg.eigvalsh(W)
    scale = max(1.0, float(eig.abs().max()))
    if float(eig.min()) < -tol * scale:
        raise ValueError(
            f"{name} 必须半正定（最小特征值 {float(eig.min()):.6g}）")


def _linear_fit(X: torch.Tensor, Y: torch.Tensor, ridge: float):
    Xm = X.mean(0, keepdim=True)
    Ym = Y.mean(0, keepdim=True)
    Xc = X - Xm
    Yc = Y - Ym
    G = Xc.t() @ Xc
    scale = torch.trace(G).clamp_min(1e-12) / max(1, X.shape[1])
    eye = torch.eye(X.shape[1], dtype=X.dtype, device=X.device)
    W = torch.linalg.solve(G + float(ridge) * X.shape[0] * scale * eye, Xc.t() @ Yc)
    return {"xm": Xm, "ym": Ym, "W": W}


def _linear_pred(m, X: torch.Tensor) -> torch.Tensor:
    return (X - m["xm"]) @ m["W"] + m["ym"]


def _rbf_fit(X: torch.Tensor, Y: torch.Tensor, ridge: float):
    Xm = X.mean(0, keepdim=True)
    Ym = Y.mean(0, keepdim=True)
    Xc = X - Xm
    Yc = Y - Ym
    d2 = torch.cdist(Xc, Xc).square()
    pos = d2[d2 > 0]
    if pos.numel() > 0:
        med = torch.median(pos).clamp_min(1e-12)
    else:
        med = torch.tensor(1.0, dtype=X.dtype, device=X.device)
    K = torch.exp(-d2 / med)
    eye = torch.eye(X.shape[0], dtype=K.dtype, device=K.device)
    a = torch.linalg.solve(K + float(ridge) * X.shape[0] * eye, Yc)
    return {"xm": Xm, "xc": Xc, "ym": Ym, "med": med.reshape(()), "a": a}


def _rbf_pred(m, X: torch.Tensor) -> torch.Tensor:
    xc = m["xc"]
    a = m["a"]
    if xc.shape[0] == 0:
        return torch.zeros((X.shape[0], m["ym"].shape[1]), dtype=X.dtype, device=X.device)
    d2 = torch.cdist(X - m["xm"], xc).square()
    return torch.exp(-d2 / m["med"]) @ a + m["ym"]


def _fit_stages(O: torch.Tensor, C: torch.Tensor, G: torch.Tensor, ridge: float):
    """C837/C838 同构两阶段：线性共享 → 线性残差非线性 → 总残差 masked 上下文。"""
    lin = _linear_fit(O, G, ridge)
    e_lin = G - _linear_pred(lin, O)
    nl = _rbf_fit(O, e_lin, ridge)
    e_tot = e_lin - _rbf_pred(nl, O)
    pr = _rbf_fit(C, e_tot, ridge)
    return {"lin": lin, "nl": nl, "pr": pr}


def _predict_stages(stages, O: torch.Tensor, C: torch.Tensor):
    mu_lin = _linear_pred(stages["lin"], O)
    mu_nl = _rbf_pred(stages["nl"], O)
    mu_pr = _rbf_pred(stages["pr"], C)
    return mu_lin, mu_nl, mu_pr


def _component_weights(O: torch.Tensor, C: torch.Tensor, G: torch.Tensor,
                       ridge: float, cov_ridge: float, n_folds: int):
    """在留出折预测上估计白化教师帧的分量协方差权重矩阵。

    用同一数据拟合的算子做 OOF 预测，避免 in-sample 过拟合把残差份额压低。
    返回 (W_lin, W_nl, W_pr) 对称半正定矩阵；对应修正单目标 W_pred。
    """
    n, dim = G.shape
    n_folds = max(2, int(n_folds))
    if n < max(4 * n_folds, 8):
        raise ValueError(f"PGCT 分量权重至少需要 {max(4 * n_folds, 8)} 行，实际 {n}")
    oof_lin = torch.zeros_like(G)
    oof_nl = torch.zeros_like(G)
    oof_pr = torch.zeros_like(G)
    idx_all = torch.arange(n, device=G.device)
    for fold in range(n_folds):
        val = idx_all[fold::n_folds]
        train = idx_all[(idx_all - fold) % n_folds != 0]
        if val.numel() == 0 or train.numel() < 2:
            raise ValueError("PGCT OOF 折划分出现空折或过小训练折")
        stages = _fit_stages(O[train], C[train], G[train], ridge)
        ml, mn, mp = _predict_stages(stages, O[val], C[val])
        oof_lin[val] = ml
        oof_nl[val] = mn
        oof_pr[val] = mp
    a = oof_lin - oof_lin.mean(0, keepdim=True)
    b = oof_nl - oof_nl.mean(0, keepdim=True)
    c = oof_pr - oof_pr.mean(0, keepdim=True)
    res = G - (oof_lin + oof_nl + oof_pr)
    res = res - res.mean(0, keepdim=True)
    S_a = a.t() @ a / n
    S_b = b.t() @ b / n
    S_c = c.t() @ c / n
    S_r = res.t() @ res / n
    S_sum = _sym(S_a + S_b + S_c + S_r)
    scale = torch.trace(S_sum).clamp_min(1e-12) / dim
    reg = S_sum + float(cov_ridge) * scale * torch.eye(dim, dtype=G.dtype, device=G.device)
    eigval, eigvec = torch.linalg.eigh(reg)
    eigval = eigval.clamp_min(max(1e-12, 1e-12 * float(scale)))
    inv_sqrt = eigvec @ torch.diag(eigval.rsqrt()) @ eigvec.t()
    W_lin = _sym(inv_sqrt @ S_a @ inv_sqrt)
    W_nl = _sym(inv_sqrt @ S_b @ inv_sqrt)
    W_pr = _sym(inv_sqrt @ S_c @ inv_sqrt)
    return W_lin, W_nl, W_pr


def fit_pgct_operator(g_image: torch.Tensor, c_image: torch.Tensor,
                      g_text: torch.Tensor, c_text: torch.Tensor,
                      ridge: float = 1e-2, cov_ridge: float = 1e-4,
                      n_folds: int = 2) -> dict:
    """从冻结教师 full/masked 特征拟合候选 K 固定算子（image/text 两模态）。

    输入形状均为 [n, dim]，float32。image 目标使用 O=g_text、C=c_image；
    text 目标使用 O=g_image、C=c_text（同 C837/C838）。返回可直接 torch.save 的
    嵌套字典，schema=jepa-pgct-operator/v1。
    """
    te = dict(dtype=torch.float32, device=g_image.device)
    tensors = {k: v.to(**te) for k, v in (
        ("g_image", g_image), ("c_image", c_image),
        ("g_text", g_text), ("c_text", c_text))}
    n, dim = tensors["g_image"].shape
    for name, x in tensors.items():
        if x.ndim != 2 or x.shape[0] != n or x.shape[1] != dim:
            raise ValueError(f"{name} 形状必须一致 [n,d]，实际 {tuple(x.shape)}")
    if n < 4:
        raise ValueError("PGCT 算子至少需要 4 行配对教师特征")
    specs = {}
    dev_type = g_image.device.type
    amp_ctx = (torch.autocast(device_type=dev_type, enabled=False)
               if dev_type in ("cuda", "cpu") else contextlib.nullcontext())
    with torch.no_grad(), amp_ctx:
        for mod, O, C, G in (
                ("image", tensors["g_text"], tensors["c_image"], tensors["g_image"]),
                ("text", tensors["g_image"], tensors["c_text"], tensors["g_text"])):
            stages = _fit_stages(O, C, G, ridge)
            W_lin, W_nl, W_pr = _component_weights(
                O, C, G, ridge, cov_ridge, n_folds)
            for k in ("lin", "nl", "pr"):
                for _, t in stages[k].items():
                    if not torch.isfinite(t).all():
                        raise ValueError(f"PGCT {mod}/{k} 拟合出现非有限值")
            for wname, W in (("W_lin", W_lin), ("W_nl", W_nl), ("W_pr", W_pr)):
                _validate_psd(f"{mod}.{wname}", W.detach().cpu(), dim)
            specs[mod] = {
                "lin": stages["lin"],
                "nl": stages["nl"],
                "pr": stages["pr"],
                "W_lin": W_lin.detach().cpu(),
                "W_nl": W_nl.detach().cpu(),
                "W_pr": W_pr.detach().cpu(),
            }
    return {
        "schema": PGCT_OPERATOR_SCHEMA,
        "dim": int(dim),
        "image": {k: {kk: vv.detach().cpu() for kk, vv in v.items()}
                  if isinstance(v, dict) else v
                  for k, v in specs["image"].items()},
        "text": {k: {kk: vv.detach().cpu() for kk, vv in v.items()}
                 if isinstance(v, dict) else v
                 for k, v in specs["text"].items()},
        "meta": {
            "ridge": float(ridge),
            "cov_ridge": float(cov_ridge),
            "n_folds": int(n_folds),
            "n_rows": int(n),
            "dim": int(dim),
        },
    }


def load_pgct_operator_file(path: str, dim: int | None = None) -> dict:
    """加载并校验固定 PGCT 算子文件。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"raw_teacher_pgct_basis 不存在: {path}")
    op = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(op, dict):
        raise ValueError("PGCT 算子文件必须为 dict")
    if str(op.get("schema", "")) != PGCT_OPERATOR_SCHEMA:
        raise ValueError(
            f"PGCT 算子 schema 必须为 {PGCT_OPERATOR_SCHEMA}，实际 {op.get('schema')}")
    file_dim = int(op.get("dim", 0) or 0)
    if dim is not None and file_dim != int(dim):
        raise ValueError(
            f"PGCT 算子 dim={file_dim} 与模型 dim={int(dim)} 不一致")
    dim = file_dim if dim is None else int(dim)
    if dim < 1:
        raise ValueError("PGCT 算子 dim 必须 >=1")
    out = {"schema": PGCT_OPERATOR_SCHEMA, "dim": dim}
    for mod in ("image", "text"):
        src = op.get(mod)
        if not isinstance(src, dict):
            raise ValueError(f"PGCT 算子缺少 {mod} 部分")
        dst = {}
        for stage in ("lin", "nl", "pr"):
            s = src.get(stage)
            if not isinstance(s, dict):
                raise ValueError(f"PGCT {mod}.{stage} 缺失")
            if stage == "lin":
                need = ("xm", "ym", "W")
                for k in need:
                    if k not in s:
                        raise ValueError(f"PGCT {mod}.lin 缺少 {k}")
                xm = s["xm"].float().reshape(1, dim)
                ym = s["ym"].float().reshape(1, dim)
                W = s["W"].float()
                if W.shape != (dim, dim) or not torch.isfinite(W).all():
                    raise ValueError(f"PGCT {mod}.lin.W 形状/有限性错误")
                dst[stage] = {"xm": xm, "ym": ym, "W": W}
            else:
                for k in ("xm", "xc", "ym", "med", "a"):
                    if k not in s:
                        raise ValueError(f"PGCT {mod}.{stage} 缺少 {k}")
                xm = s["xm"].float().reshape(1, dim)
                ym = s["ym"].float().reshape(1, dim)
                xc = s["xc"].float()
                a = s["a"].float()
                med = s["med"].float().reshape(())
                if (xc.ndim != 2 or xc.shape[1] != dim or xc.shape[0] < 1
                        or a.shape != xc.shape):
                    raise ValueError(f"PGCT {mod}.{stage} xc/a 形状错误")
                if not (torch.isfinite(xc).all() and torch.isfinite(a).all()
                        and torch.isfinite(med).all() and float(med) > 0.0):
                    raise ValueError(f"PGCT {mod}.{stage} 参数必须有限且 med>0")
                dst[stage] = {"xm": xm, "xc": xc, "ym": ym, "med": med, "a": a}
        for k in ("W_lin", "W_nl", "W_pr"):
            if k not in src:
                raise ValueError(f"PGCT {mod} 缺少 {k}")
            W = src[k].float()
            _validate_psd(f"{mod}.{k}", W, dim)
            dst[k] = W
        out[mod] = dst
    return out


def save_pgct_operator_file(path: str, op: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(op, path)


def masked_text_for_pgct(txt: torch.Tensor, pad_id: int, ratio: float,
                          seed: int) -> torch.Tensor:
    """C838 同构文本 masked view：每个 caption 非 pad token 随机替换为 pad,
    保留至少 1 个有效 token；按行确定性 seed（训练时由 step/micro_step 传入）。"""
    if txt.ndim != 2:
        raise ValueError("txt 必须为 [B,L]")
    out = txt.detach().clone()
    B = int(txt.size(0))
    for r in range(B):
        ids = txt[r].detach().cpu()
        valid = torch.nonzero(ids != int(pad_id), as_tuple=False).squeeze(1)
        n_valid = int(valid.numel())
        if n_valid <= 1:
            continue
        n_mask = min(max(1, int(round(float(ratio) * n_valid))), n_valid - 1)
        gen = torch.Generator(device="cpu").manual_seed(
            int(seed) + r * 17 + 1000003)
        pick = valid[torch.randperm(n_valid, generator=gen)[:n_mask]]
        out[r, pick.to(out.device)] = int(pad_id)
    return out


def masked_image_for_pgct(img: torch.Tensor, patch_size: int, ratio: float,
                          seed: int) -> torch.Tensor:
    """C838 同构图像 masked view：16×16 patch 随机保持，遮罩 patch 置 raw-0
    （随后 SigLIP2Frontend._prepare_inputs 会归一化为 -1；与 C838 导出一致）。
    输入 img 必须为 [B,3,H,W] 的 [0,1] 原始像素张量。"""
    if img.ndim != 4:
        raise ValueError("img 必须为 [B,3,H,W]")
    B, _, H, W = img.shape
    ps = int(patch_size)
    if ps < 1 or H % ps != 0 or W % ps != 0:
        raise ValueError(f"图像尺寸 {H}x{W} 必须能被 patch_size={ps} 整除")
    gh, gw = H // ps, W // ps
    n_patch = gh * gw
    masks = []
    for r in range(B):
        gen = torch.Generator(device="cpu").manual_seed(
            int(seed) + r * 17)
        keep = torch.rand(n_patch, generator=gen) >= float(ratio)
        if not bool(keep.any()):
            keep[0] = True
        m = keep.view(gh, gw).repeat_interleave(ps, dim=0).repeat_interleave(ps, dim=1)
        masks.append(m)
    mask = torch.stack(masks, 0).to(device=img.device, dtype=img.dtype)
    return img * mask.unsqueeze(1)


class PGCTOperator(nn.Module):
    """固定/在线候选 K 两阶段岭条件均值算子（所有 buffer 无梯度）。

    固定模式：加载 raw_teacher_pgct_basis 文件，所有算子 buffer 为 non-persistent。
    在线模式：维护配对 FIFO + 算子 buffer（持久化），从训练流冻结教师特征上
    周期重拟合；未达到 online_min_fit 且无初始 basis 时 ready=False，损失为 0。
    """

    _STAGES = ("lin", "nl", "pr")

    def __init__(self, cfg):
        super().__init__()
        self.dim = int(cfg.dim)
        self.mode = str(getattr(cfg, "raw_teacher_pgct_mode", "fixed") or "fixed").lower()
        if self.mode not in ("fixed", "online"):
            raise ValueError("raw_teacher_pgct_mode 只支持 fixed|online")
        self.private_weight = float(
            getattr(cfg, "raw_teacher_pgct_private_weight", 1.0))
        self.metric_norm = str(
            getattr(cfg, "raw_teacher_pgct_metric_norm", "none") or "none").lower()
        if self.metric_norm not in ("none", "trace"):
            raise ValueError("raw_teacher_pgct_metric_norm 只支持 none|trace")
        self.ridge = float(getattr(cfg, "raw_teacher_pgct_ridge", 1e-2))
        self.cov_ridge = float(getattr(cfg, "raw_teacher_pgct_cov_ridge", 1e-4))
        self.capacity = int(getattr(cfg, "raw_teacher_pgct_online_capacity", 128))
        self.min_fit = int(getattr(cfg, "raw_teacher_pgct_online_min_fit", 32))
        self.refit_every = int(getattr(cfg, "raw_teacher_pgct_online_refit_every", 20))
        basis_path = str(getattr(cfg, "raw_teacher_pgct_basis", "") or "")
        self._support_n = {"image": {"lin": 0, "nl": 0, "pr": 0},
                           "text": {"lin": 0, "nl": 0, "pr": 0}}
        self._ready = False
        self._q_count = 0
        self._q_ptr = 0
        self._since_refit = 0

        initial = None
        if basis_path:
            initial = load_pgct_operator_file(basis_path, self.dim)
        if self.mode == "fixed":
            if initial is None:
                raise ValueError("raw_teacher_pgct_mode=fixed 需要 raw_teacher_pgct_basis 非空")
            for mod in ("image", "text"):
                self._register_fixed_modality(mod, initial[mod])
            self._assert_metric_trace_valid()
            self._ready = True
        else:
            self._register_online_buffers(initial)
            if self._ready:
                self._assert_metric_trace_valid()

    def _register_modality_common(self, mod: str, spec: dict, capacity: int,
                                  persistent: bool) -> None:
        d = self.dim
        for stage in self._STAGES:
            s = spec[stage]
            self.register_buffer(f"{mod}_{stage}_xm",
                                 s["xm"].float().reshape(1, d).clone(),
                                 persistent=persistent)
            self.register_buffer(f"{mod}_{stage}_ym",
                                 s["ym"].float().reshape(1, d).clone(),
                                 persistent=persistent)
            if stage == "lin":
                self.register_buffer(f"{mod}_lin_W",
                                     s["W"].float().clone(), persistent=persistent)
                self._support_n[mod]["lin"] = 0
            else:
                xc = s["xc"].float()
                a = s["a"].float()
                n = int(xc.shape[0])
                xc_pad = torch.zeros(capacity, d, dtype=torch.float32)
                a_pad = torch.zeros(capacity, d, dtype=torch.float32)
                if n > capacity:
                    raise ValueError(
                        f"PGCT {mod}.{stage} 支持点数 {n} 超过容量 {capacity}")
                xc_pad[:n].copy_(xc)
                a_pad[:n].copy_(a)
                self.register_buffer(f"{mod}_{stage}_xc", xc_pad,
                                     persistent=persistent)
                self.register_buffer(f"{mod}_{stage}_a", a_pad,
                                     persistent=persistent)
                self.register_buffer(f"{mod}_{stage}_med",
                                     s["med"].float().reshape(()).clone(),
                                     persistent=persistent)
                self.register_buffer(f"{mod}_{stage}_n",
                                     torch.tensor([n], dtype=torch.long),
                                     persistent=persistent)
                self._support_n[mod][stage] = n
        for name in ("W_lin", "W_nl", "W_pr"):
            self.register_buffer(f"{mod}_{name}", spec[name].float().clone(),
                                 persistent=persistent)

    def _register_fixed_modality(self, mod: str, spec: dict) -> None:
        cap = max(1, int(spec["nl"]["xc"].shape[0]), int(spec["pr"]["xc"].shape[0]))
        self._register_modality_common(mod, spec, cap, persistent=False)

    def _register_online_buffers(self, initial: dict | None) -> None:
        d = self.dim
        cap = self.capacity
        zero_spec = None
        if initial is None:
            anchor = torch.zeros(1, d, dtype=torch.float32)
            zero_spec = {}
            for mod in ("image", "text"):
                spec = {}
                for stage in ("lin", "nl", "pr"):
                    if stage == "lin":
                        spec[stage] = {"xm": anchor, "ym": anchor,
                                       "W": torch.zeros(d, d)}
                    else:
                        spec[stage] = {
                            "xm": anchor, "ym": anchor,
                            "xc": torch.zeros(0, d), "a": torch.zeros(0, d),
                            "med": torch.tensor(1.0),
                        }
                for name in ("W_lin", "W_nl", "W_pr"):
                    spec[name] = torch.zeros(d, d)
                zero_spec[mod] = spec
        else:
            for mod in ("image", "text"):
                for stage in ("nl", "pr"):
                    n = int(initial[mod][stage]["xc"].shape[0])
                    if n > cap:
                        raise ValueError(
                            f"在线 PGCT 初始 basis {mod}.{stage} 支持点 {n} "
                            f"超过容量 {cap}")
        for mod in ("image", "text"):
            spec = initial[mod] if initial is not None else zero_spec[mod]
            self._register_modality_common(mod, spec, cap, persistent=True)
        for name in ("g_image", "g_text", "c_image", "c_text"):
            self.register_buffer(
                "q_" + name, torch.zeros(cap, d, dtype=torch.float32),
                persistent=True)
        self.register_buffer("q_count", torch.zeros((), dtype=torch.long),
                             persistent=True)
        self.register_buffer("q_ptr", torch.zeros((), dtype=torch.long),
                             persistent=True)
        self.register_buffer("q_since_refit", torch.zeros((), dtype=torch.long),
                             persistent=True)
        if initial is not None:
            self._ready = True
            for mod in ("image", "text"):
                for stage in ("lin", "nl", "pr"):
                    self._support_n[mod][stage] = (
                        0 if stage == "lin" else int(initial[mod][stage]["xc"].shape[0]))
        self.register_buffer("online_ready",
                             torch.tensor([1 if self._ready else 0], dtype=torch.long),
                             persistent=True)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                               missing_keys, unexpected_keys, error_msgs):
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)
        if self.mode == "online":
            try:
                self._q_count = int(state_dict[prefix + "q_count"].item())
                self._q_ptr = int(state_dict[prefix + "q_ptr"].item())
                self._since_refit = int(state_dict[prefix + "q_since_refit"].item())
                self._ready = bool(state_dict[prefix + "online_ready"].item())
                for mod in ("image", "text"):
                    for stage in ("nl", "pr"):
                        key = prefix + f"{mod}_{stage}_n"
                        if key in state_dict:
                            self._support_n[mod][stage] = int(state_dict[key].item())
            except Exception:
                # 缺失键保留构造时状态；allowed_missing 负责旧 ckpt 兼容。
                pass

    @property
    def ready(self) -> bool:
        return bool(self._ready)

    def predict(self, modality: str, O: torch.Tensor, C: torch.Tensor):
        """返回 (mu_lin, mu_nl, mu_pr, mu_tot, W_pred)，均为 float32。"""
        if modality not in ("image", "text"):
            raise ValueError(f"未知 PGCT 模态 {modality}")
        O = O.float()
        C = C.float()
        d = self.dim
        if O.ndim != 2 or O.shape[1] != d or C.shape != O.shape:
            raise ValueError(f"PGCT {modality} 输入形状必须为 [B,{d}]")

        def _get(name):
            return getattr(self, f"{modality}_{name}").float()

        amp_ctx = (torch.autocast(device_type=O.device.type, enabled=False)
                   if O.device.type in ("cuda", "cpu") else contextlib.nullcontext())
        with amp_ctx:
            mu_lin = (O - _get("lin_xm")) @ _get("lin_W") + _get("lin_ym")
            # 注：mu_lin 与其它 stage 的预测仍保留未归一化原始输出。NL/PR 分支
            # 在下面计算；W 的迹归一化只作用于损失度量，不改变条件均值目标。
            preds = {"lin": mu_lin}
            for stage in ("nl", "pr"):
                X = O if stage == "nl" else C
                n = int(self._support_n[modality][stage])
                if n <= 0:
                    mu = torch.zeros_like(O)
                else:
                    xc = _get(f"{stage}_xc")[:n]
                    a = _get(f"{stage}_a")[:n]
                    med = _get(f"{stage}_med")
                    d2 = torch.cdist(X - _get(f"{stage}_xm"), xc).square()
                    mu = torch.exp(-d2 / med) @ a + _get(f"{stage}_ym")
                preds[stage] = mu
            mu_tot = preds["lin"] + preds["nl"] + preds["pr"]
            W_pred = (_get("W_lin") + _get("W_nl")
                      + self.private_weight * _get("W_pr"))
            if self.metric_norm == "trace":
                # §2.2.276：按模态 trace 归一化 W_pred -> tr=d；退化 trace 用
                # tensor 分支返回 0（不在每步同步 GPU）；构造/重拟合时已校验>eps。
                tr = torch.diagonal(W_pred).sum()
                eps = torch.tensor(1e-8, dtype=tr.dtype, device=tr.device)
                scale = torch.where(tr > eps, float(d) / tr.clamp_min(1e-8),
                                    torch.zeros_like(tr))
                W_pred = W_pred * scale
        return preds["lin"], preds["nl"], preds["pr"], mu_tot, W_pred

    def _raw_W_pred(self, modality: str) -> torch.Tensor:
        return (getattr(self, f"{modality}_W_lin").float()
                + getattr(self, f"{modality}_W_nl").float()
                + self.private_weight * getattr(self, f"{modality}_W_pr").float())

    def _assert_metric_trace_valid(self) -> None:
        """trace 归一化要求每个模态 tr(W_pred)>0 且有限，避免静默除零/放大噪声。"""
        if self.metric_norm != "trace":
            return
        for mod in ("image", "text"):
            tr = float(torch.trace(self._raw_W_pred(mod)).detach().item())
            if not (math.isfinite(tr) and tr > 1e-8):
                raise ValueError(
                    f"PGCT metric_norm=trace 需要 {mod} tr(W_pred)>1e-8 且有限，"
                    f"当前={tr}")

    def refit_from_queue(self) -> None:
        if self.mode != "online":
            raise RuntimeError("仅 online 模式支持 refit_from_queue")
        n = int(self._q_count)
        if n < self.min_fit:
            raise RuntimeError(
                f"PGCT 在线队列仅 {n} 行，小于 min_fit={self.min_fit}")
        dev_type = self.q_g_image.device.type
        amp_ctx = (torch.autocast(device_type=dev_type, enabled=False)
                   if dev_type in ("cuda", "cpu") else contextlib.nullcontext())
        with torch.no_grad(), amp_ctx:
            gi = self.q_g_image[:n].float()
            gt = self.q_g_text[:n].float()
            ci = self.q_c_image[:n].float()
            ct = self.q_c_text[:n].float()
            op = fit_pgct_operator(
                gi, ci, gt, ct, ridge=self.ridge,
                cov_ridge=self.cov_ridge, n_folds=2)
            for mod in ("image", "text"):
                spec = op[mod]
                d = self.dim
                for stage in ("lin", "nl", "pr"):
                    getattr(self, f"{mod}_{stage}_xm").copy_(spec[stage]["xm"])
                    getattr(self, f"{mod}_{stage}_ym").copy_(spec[stage]["ym"])
                    if stage == "lin":
                        getattr(self, f"{mod}_lin_W").copy_(spec[stage]["W"])
                        self._support_n[mod]["lin"] = 0
                    else:
                        xc = spec[stage]["xc"]
                        a = spec[stage]["a"]
                        m = int(xc.shape[0])
                        xc_buf = getattr(self, f"{mod}_{stage}_xc")
                        a_buf = getattr(self, f"{mod}_{stage}_a")
                        xc_buf.zero_()
                        a_buf.zero_()
                        xc_buf[:m].copy_(xc)
                        a_buf[:m].copy_(a)
                        getattr(self, f"{mod}_{stage}_med").copy_(spec[stage]["med"])
                        getattr(self, f"{mod}_{stage}_n").fill_(m)
                        self._support_n[mod][stage] = m
                for name in ("W_lin", "W_nl", "W_pr"):
                    getattr(self, f"{mod}_{name}").copy_(spec[name])
            self._assert_metric_trace_valid()
        self._ready = True
        self._since_refit = 0
        self.online_ready.fill_(1)
        self.q_since_refit.fill_(0)
        self._sync_queue_counters()

    def _sync_queue_counters(self) -> None:
        self.q_count.fill_(int(self._q_count))
        self.q_ptr.fill_(int(self._q_ptr))
        self.q_since_refit.fill_(int(self._since_refit))
        self.online_ready.fill_(1 if self._ready else 0)

    def observe(self, g_image: torch.Tensor, g_text: torch.Tensor,
                c_image: torch.Tensor, c_text: torch.Tensor,
                valid: torch.Tensor | None = None) -> None:
        """在线模式：把当前配对冻结教师特征写入 FIFO 并在条件满足时重拟合。

        必须在损失计算完成后调用（因果：当前样本不参与自身目标算子）。
        """
        if self.mode != "online" or not self.training:
            return
        with torch.no_grad():
            B = int(g_image.size(0))
            if valid is None:
                rows = list(range(B))
            else:
                rows = [r for r in range(B) if bool(valid[r].item())]
            if not rows:
                return
            gi = g_image.detach().float()
            gt = g_text.detach().float()
            ci = c_image.detach().float()
            ct = c_text.detach().float()
            cap = self.capacity
            buf = {
                "g_image": self.q_g_image, "g_text": self.q_g_text,
                "c_image": self.q_c_image, "c_text": self.q_c_text,
            }
            for r in rows:
                p = self._q_ptr
                buf["g_image"][p].copy_(gi[r])
                buf["g_text"][p].copy_(gt[r])
                buf["c_image"][p].copy_(ci[r])
                buf["c_text"][p].copy_(ct[r])
                self._q_ptr = (p + 1) % cap
                self._q_count = min(cap, self._q_count + 1)
                self._since_refit += 1
            if (self._q_count >= self.min_fit
                    and (not self._ready or self._since_refit >= self.refit_every)):
                try:
                    self.refit_from_queue()
                except Exception:
                    # 保留旧算子与队列计数，下一个样本继续尝试；避免单步数值失败静默生效。
                    self._sync_queue_counters()
                    raise
            else:
                self._sync_queue_counters()

    @torch.no_grad()
    def weight_summary(self) -> dict:
        if not self._ready:
            return {"ready": False}
        out = {"ready": True, "mode": self.mode, "metric_norm": self.metric_norm}
        for mod in ("image", "text"):
            W = self._raw_W_pred(mod)
            raw_tr = float(torch.trace(W).detach())
            out[f"{mod}_trace_raw"] = raw_tr
            if self.metric_norm == "trace" and raw_tr > 1e-8:
                W = W * (float(self.dim) / raw_tr)
            out[f"{mod}_trace"] = float(torch.trace(W).detach())
            out[f"{mod}_min_eig"] = float(
                torch.linalg.eigvalsh(_sym(W)).min().detach())
        return out


def pgct_loss_from_operator(operator: PGCTOperator | None,
                            g_image: torch.Tensor, g_text: torch.Tensor,
                            c_image: torch.Tensor, c_text: torch.Tensor,
                            z_image: torch.Tensor, z_text: torch.Tensor,
                            valid: torch.Tensor | None = None,
                            center_image: torch.Tensor | None = None,
                            center_text: torch.Tensor | None = None,
                            training: bool = False,
                            stopgrad: bool = True):
    """单目标修正 PGCT stop-grad 损失（teacher/operator detach）。

    返回 (loss_scalar, info_dict)。operator 未 ready 或无可利用行时返回 0 标量，
    info.active=False；训练时在线算子只使用本步 teacher 特征更新，不回传学生梯度。
    """
    z_zero = z_image.sum() * 0.0 + z_text.sum() * 0.0
    info = {"active": False, "ready": bool(operator is not None and operator.ready),
            "stopgrad": bool(stopgrad), "valid_rows": 0}
    if operator is None:
        return z_zero, info
    B = int(g_image.size(0))
    dev = g_image.device
    if valid is None:
        valid = torch.ones(B, dtype=torch.bool, device=dev)
    else:
        valid = valid.to(device=dev, dtype=torch.bool).reshape(-1)
    if valid.numel() != B:
        raise ValueError("PGCT valid mask 行数必须与输入 batch 一致")
    if not operator.ready:
        # 在线模式无初始 basis 时先用训练特征填充 FIFO；当前步仍返回 0。
        if training and bool(valid.any()):
            operator.observe(
                g_image.detach().float(), g_text.detach().float(),
                c_image.detach().float(), c_text.detach().float(), valid)
        return z_zero, info
    if not bool(valid.any()):
        return z_zero, info

    gi = g_image.detach().float()
    gt = g_text.detach().float()
    ci = c_image.detach().float()
    ct = c_text.detach().float()
    zi = z_image.reshape(B, -1).float()
    zt = z_text.reshape(B, -1).float()
    # 目标/权重侧 stop-grad 开关：默认 True；False 仅保留计算图供未来可训练算子诊断。
    ctx = torch.no_grad() if stopgrad else contextlib.nullcontext()
    with ctx:
        _, _, _, mu_i, W_i = operator.predict("image", gt, ci)
        _, _, _, mu_t, W_t = operator.predict("text", gi, ct)
        if center_image is not None:
            mu_i = mu_i - center_image.float().reshape(1, -1)
        if center_text is not None:
            mu_t = mu_t - center_text.float().reshape(1, -1)
        if stopgrad:
            mu_i = mu_i.detach()
            mu_t = mu_t.detach()
            W_i = W_i.detach()
            W_t = W_t.detach()
    # 因果在线更新：使用当前样本更新下一时刻算子；不进入损失计算图。
    if training and operator.mode == "online":
        operator.observe(gi, gt, ci, ct, valid)

    m = valid
    r_i = zi[m] - mu_i[m].to(device=zi.device)
    r_t = zt[m] - mu_t[m].to(device=zt.device)
    W_i_d = W_i.to(device=zi.device, dtype=torch.float32)
    W_t_d = W_t.to(device=zt.device, dtype=torch.float32)
    dim = float(zi.shape[1])
    loss_i = ((r_i @ W_i_d) * r_i).sum(dim=-1).mean() / dim
    loss_t = ((r_t @ W_t_d) * r_t).sum(dim=-1).mean() / dim
    loss = 0.5 * (loss_i + loss_t)
    with torch.no_grad():
        cos_i = torch.nn.functional.cosine_similarity(
            zi[m], mu_i[m].to(zi.device), dim=-1, eps=1e-12).mean()
        cos_t = torch.nn.functional.cosine_similarity(
            zt[m], mu_t[m].to(zt.device), dim=-1, eps=1e-12).mean()
        info = {
            "active": True,
            "ready": True,
            "stopgrad": bool(stopgrad),
            "valid_rows": int(m.sum().item()),
            "image_loss": float(loss_i.detach().mean()),
            "text_loss": float(loss_t.detach().mean()),
            "image_cos": float(cos_i),
            "text_cos": float(cos_t),
            "image_W_trace": float(torch.trace(W_i_d).detach()),
            "text_W_trace": float(torch.trace(W_t_d).detach()),
            "mode": operator.mode,
            "metric_norm": getattr(operator, "metric_norm", "none"),
        }
    return loss, info
