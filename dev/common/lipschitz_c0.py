"""C0 Lipschitz 经验标定：两点比、JVP 幂迭代与内容退化诊断。

数学口径见 DEV §3.16.15。所有读数都只是**已测样本/方向上的下界或近似**，
不是全局或局部区域的 Lipschitz 上界，不能用来认证 q<1。

实现只依赖通用 checkpoint/eval 张量；不绑定实验编号、run、维度或数据集。
输入图像按 [0,1] 处理；uint8 自动除以 255。文本只能测离散 argmax 重编码的
两点差，不能对 token ids 直接做 JVP。
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import torch

_nullcontext = contextlib.nullcontext


def rms(x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """有效元素的 RMS；valid=[B,L] 只屏蔽 token，不屏蔽特征维。"""
    if valid is None:
        return x.float().square().mean().sqrt()
    v = valid.to(device=x.device, dtype=x.dtype)
    while v.ndim < x.ndim:
        v = v.unsqueeze(-1)
    denom = v.expand_as(x).sum().clamp_min(1.0)
    return (x.float().square() * v).sum().div(denom).sqrt()


def l2(x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """整条张量的欧氏范数；给 valid 时只保留有效 token。"""
    if valid is not None:
        v = valid.to(dtype=x.dtype)
        while v.ndim < x.ndim:
            v = v.unsqueeze(-1)
        x = x * v
    return x.float().norm()


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    t = torch.tensor(values, dtype=torch.float64)
    return {
        "n": len(values),
        "mean": float(t.mean()),
        "median": float(t.median()),
        "p90": float(t.quantile(0.9)),
        "max": float(t.max()),
        "min": float(t.min()),
    }


def _vocab_size(tok) -> int:
    """词表大小：字符级 tok 用 ``itos``，HF 适配器用 ``vocab_size``。"""
    size = getattr(tok, "vocab_size", None)
    if isinstance(size, int) and size > 1:
        return size
    itos = getattr(tok, "itos", None)
    if itos is not None:
        return len(itos)
    raise ValueError("tokenizer 缺少 vocab_size / itos，无法生成离散替换 token")


def _find_text_embedding(module):
    """定位文本塔的 token embedding；用于 Z→logits→软 embedding 松弛。

    字符塔与 SigLIP2 子词塔都把 token id 映射到连续向量，松弛方式相同。HF 文本塔
    通常还有位置 embedding，因此按 ``num_embeddings`` 最大者选取（token 词表远大于
    位置表）；同尺寸多候选时不猜，直接跳过该读数。
    """
    named = [(name, m) for name, m in module.named_modules()
             if isinstance(m, torch.nn.Embedding)]
    if not named:
        return None
    named.sort(key=lambda item: (-int(item[1].num_embeddings),
                                 "token" not in item[0]))
    if len(named) > 1 and named[0][1].num_embeddings == named[1][1].num_embeddings:
        return None
    return named[0][1]


def _clone_batch(img, ids, valid, index):
    return (img[index:index + 1].clone(), ids[index:index + 1].clone(),
            None if valid is None else valid[index:index + 1].clone())


def _perturb_images(img, generator, relative_scale):
    """各样本各向同性高斯扰动；按样本输入 RMS 缩放并保留合法像素范围。"""
    noise = torch.randn(img.shape, generator=generator, device=img.device,
                        dtype=img.dtype)
    scale = img.flatten(1).square().mean(dim=1).sqrt().clamp_min(1e-6)
    shape = (img.shape[0],) + (1,) * (img.ndim - 1)
    return (img + relative_scale * scale.reshape(shape) * noise).clamp(0.0, 1.0)


def _perturb_latent(z, valid, generator, relative_scale):
    noise = torch.randn(z.shape, generator=generator, device=z.device, dtype=z.dtype)
    if valid is not None:
        noise = noise * valid.unsqueeze(-1).to(noise.dtype)
    scale = rms(z, valid).clamp_min(1e-6)
    return z + relative_scale * scale * noise


def _jvp_power_autograd(fn, z0, valid, generator, steps, tolerance):
    """J^T J 幂迭代：先 JVP 得 Jv，再在同一 z0 的输出上 VJP 得 J^T(Jv)。

    有限步结果是该点最大奇异值的近似；随机初始化可能漏掉正交方向，
    残差小也只说明收敛到当前向量所代表的奇异方向。
    """
    v = torch.randn(z0.shape, generator=generator, device=z0.device, dtype=z0.dtype)
    if valid is not None:
        v = v * valid.unsqueeze(-1).to(v.dtype)
    v = v / l2(v, valid).clamp_min(1e-12)
    sigma = 0.0
    residual = float("inf")
    for _ in range(steps):
        v = v.detach()
        backends = ([torch.nn.attention.SDPBackend.MATH]
                    if z0.device.type == "cpu" else None)
        ctx = (torch.nn.attention.sdpa_kernel(backends)
               if backends is not None else _nullcontext())
        with ctx:
            _, jv = torch.autograd.functional.jvp(fn, z0, v, create_graph=False)
            z = z0.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                out = fn(z)
                if not out.requires_grad:
                    # 冻结前端以 torch.no_grad() 运行（stop-gradient）：该路径没有
                    # Jacobian 可测，返回 None 而不是伪造 0。
                    return None, None
                jtjv, = torch.autograd.grad(out, z, grad_outputs=jv,
                                            create_graph=False, retain_graph=False)
        if valid is not None:
            jtjv = jtjv * valid.unsqueeze(-1).to(jtjv.dtype)
        # valid 是输入 token mask；decoder 输出形状可能不同，不能用它掩 jv。
        sigma_new = float(jv.norm() / v.norm().clamp_min(1e-12))
        scale = max(sigma_new * sigma_new, 1e-12)
        residual = float(l2(jtjv - sigma_new * sigma_new * v, valid) / scale)
        v = jtjv / l2(jtjv, valid).clamp_min(1e-12)
        converged = abs(sigma_new - sigma) <= tolerance * max(1.0, sigma_new)
        sigma = sigma_new
        if converged:
            break
    return sigma, residual


def _pair_record(name, xa, xb, ya, yb, valid_x=None, valid_y=None):
    dx = float(l2(xa - xb, valid_x))
    dy = float(l2(ya - yb, valid_y))
    rx = float((rms(xa - xb, valid_x) / rms(xa, valid_x).clamp_min(1e-12)))
    ry = float((rms(ya - yb, valid_y) / rms(ya, valid_y).clamp_min(1e-12)))
    return {
        "target": name,
        "pair_l2": dy / max(dx, 1e-12),
        "rms_ratio": ry / max(rx, 1e-12),
        "input_l2": dx,
        "output_l2": dy,
        "input_rms": float(rms(xa, valid_x)),
        "output_rms": float(rms(ya, valid_y)),
        "input_relative_rms": rx,
        "output_relative_rms": ry,
    }


def run_audit(args):
    from dev.common.ckpt import build_model, load_blob

    torch.manual_seed(args.seed)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable; use --device cpu")
    if device.type == "cpu":
        # CPU flash attention 没有反向实现；C0 的 JVP/VJP 使用显式 math SDPA。
        # 当前 PyTorch 的 CPU 后端选择由 sdpa_kernel context 在 JVP 段设置。
        pass
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    data = torch.load(args.eval_pt, map_location="cpu", weights_only=False)
    images = data["images"].float()
    if images.max() > 1.5:
        images = images / 255.0
    ids = data["text_ids"].long()
    pad_id = int(tok.pad_id)
    valid = ids != pad_id
    n = min(args.samples, ids.shape[0])
    images, ids, valid = images[:n], ids[:n], valid[:n]
    images = images.to(device)
    ids, valid = ids.to(device), valid.to(device)

    def encode_image(x):
        out = model.image_online(x)
        return out if isinstance(out, tuple) else (out, None)

    def encode_text(t):
        out = model.text_online(t, pad_id=pad_id)
        return out if isinstance(out, tuple) else (out, None)

    def decode_image(z):
        return model.image_decoder(z)

    def decode_text_logits(z, v):
        return model.text_decoder(z, valid=v)

    def predict(z):
        return model.predictor(z)

    soft_embedding = _find_text_embedding(model.text_online)
    soft_cycle_supported = soft_embedding is not None
    vocab_size = _vocab_size(tok)

    def text_soft_cycle(z, v, text_ids):
        """Z→logits→soft token embedding→text encoder 的连续松弛。

        只适用于 patch token embedding；SigLIP/HF 词表塔的输入适配器不同，
        不支持时跳过，不把该读数伪装成通用闭环。
        """
        logits = decode_text_logits(z, v)
        probs = logits.softmax(dim=-1)
        soft_ids = probs @ soft_embedding.weight
        if model.text_online.embed_proj is not None:
            soft_ids = model.text_online.embed_proj(soft_ids)

        def replace_embedding(_module, _args, _output):
            return soft_ids

        # forward hook 只替换本次 embedding 输出，finally 立即移除。
        handle = soft_embedding.register_forward_hook(replace_embedding)
        try:
            out = model.text_online(text_ids, pad_id=pad_id)
        finally:
            handle.remove()
        return out[0] if isinstance(out, tuple) else out

    records = []
    jvp = []
    with torch.no_grad():
        zi, vi = encode_image(images)
        zt, vt = encode_text(ids)

        # 输入编码器两点扰动。逐样本独立噪声，避免把不同样本混为一对。
        # 文本离散替换需要 CPU 生成的索引；仅在 CPU 小探针中支持该 RNG 路径。
        for i in range(n):
            img1 = _perturb_images(images[i:i + 1], generator, args.input_scale)
            zi1, vi1 = encode_image(img1)
            records.append(_pair_record(
                "image_encoder", images[i:i + 1], img1, zi[i:i + 1], zi1,
                valid_y=vi[i:i + 1]))
            ids1 = ids[i:i + 1].clone()
            # 文本离散输入不能加高斯；改为随机替换少量非 pad token，并单独计数。
            content = valid[i].nonzero(as_tuple=False).flatten()
            if content.numel():
                k = max(1, int(round(content.numel() * args.text_replace_frac)))
                chosen = content[torch.randperm(content.numel(), generator=generator)[:k]]
                replacements = torch.randint(1, vocab_size, (k,), generator=generator)
                ids1[0, chosen] = replacements.to(device)
            zt1, vt1 = encode_text(ids1)
            records.append(_pair_record(
                "text_encoder_discrete", ids[i:i + 1].float(), ids1.float(),
                zt[i:i + 1], zt1, valid_x=valid[i:i + 1], valid_y=vt[i:i + 1]))

            # decoder 输入是同一 Z 上的扰动；文本 decoder 保持原 valid。
            # 输出侧不用输入 valid 掩图像素/logits；仅输入 Z 差按 valid 计量。
            dz = _perturb_latent(zi[i:i + 1], vi[i:i + 1], generator, args.latent_scale)
            out0 = decode_image(zi[i:i + 1])
            out1 = decode_image(dz)
            records.append(_pair_record(
                "image_decoder", zi[i:i + 1], dz, out0, out1,
                valid_x=vi[i:i + 1]))
            dt = _perturb_latent(zt[i:i + 1], vt[i:i + 1], generator, args.latent_scale)
            logits0 = decode_text_logits(zt[i:i + 1], vt[i:i + 1])
            logits1 = decode_text_logits(dt, vt[i:i + 1])
            records.append(_pair_record(
                "text_decoder_logits", zt[i:i + 1], dt, logits0, logits1,
                valid_x=vt[i:i + 1]))
            if args.soft_cycle and soft_cycle_supported:
                cyc0 = text_soft_cycle(zt[i:i + 1], vt[i:i + 1], ids[i:i + 1])
                cyc1 = text_soft_cycle(dt, vt[i:i + 1], ids[i:i + 1])
                records.append(_pair_record(
                    "text_soft_cycle", zt[i:i + 1], dt, cyc0, cyc1,
                    valid_x=vt[i:i + 1], valid_y=vt[i:i + 1]))
            pred0 = predict(zi[i:i + 1])
            pred1 = predict(dz)
            records.append(_pair_record(
                "predictor", zi[i:i + 1], dz, pred0, pred1,
                valid_x=vi[i:i + 1]))

            if args.text_reencode:
                # argmax 是离散映射：只报告端点差，不声称可微 Lipschitz。
                tok0 = logits0.argmax(dim=-1)
                tok1 = logits1.argmax(dim=-1)
                zr0, _ = encode_text(tok0)
                zr1, _ = encode_text(tok1)
                records.append(_pair_record(
                    "text_argmax_reencode", zi[i:i + 1], dz, zr0, zr1,
                    valid_y=vt[i:i + 1]))

        if args.jvp_steps > 0:
            for i in range(min(args.jvp_samples, n)):
                z = zi[i:i + 1].detach()
                v = vi[i:i + 1]
                zt_i = zt[i:i + 1].detach()
                vt_i = vt[i:i + 1]
                probes = [("predictor", lambda q: predict(q), z, v),
                          ("image_decoder", lambda q: decode_image(q), z, v)]
                if args.soft_cycle and soft_cycle_supported:
                    probes.append((
                        "text_soft_cycle",
                        lambda q, _v=vt_i, _ids=ids[i:i + 1]: text_soft_cycle(q, _v, _ids),
                        zt_i, vt_i))
                for target, fn, zin, vin in probes:
                    sigma, residual = _jvp_power_autograd(
                        fn, zin, vin, generator, args.jvp_steps, args.jvp_tolerance)
                    jvp.append({
                        "target": target, "index": i,
                        "jvp_l2": sigma, "residual": residual,
                        "status": "ok" if sigma is not None else "no_grad_path",
                    })

    groups = {}
    for r in records:
        groups.setdefault(r["target"], []).append(r)
    summary = {name: {
        "pair_l2": summarize([r["pair_l2"] for r in rows]),
        "rms_ratio": summarize([r["rms_ratio"] for r in rows]),
        "input_l2": summarize([r["input_l2"] for r in rows]),
        "output_l2": summarize([r["output_l2"] for r in rows]),
        "input_rms": summarize([r["input_rms"] for r in rows]),
        "output_rms": summarize([r["output_rms"] for r in rows]),
    } for name, rows in groups.items()}
    jvp_summary = {}
    for row in jvp:
        jvp_summary.setdefault(row["target"], []).append(row)
    jvp_summary = {k: {
        "status": sorted({r["status"] for r in rows}),
        "jvp_l2": summarize([r["jvp_l2"] for r in rows if r["jvp_l2"] is not None]),
        "residual_max": max((r["residual"] for r in rows
                             if r["residual"] is not None), default=None),
    } for k, rows in jvp_summary.items()}

    result = {
        "schema": "lipschitz-c0/v1",
        "status": "EMPIRICAL_LOWER_BOUND_NOT_CERTIFICATE",
        "math_scope": "DEV §3.16.15; pair_l2 is a witnessed lower bound only for nonzero perturbations; JVP is local finite-power-iteration approximation",
        "ckpt": str(args.ckpt),
        "eval_pt": str(args.eval_pt),
        "step": blob.get("step") or blob.get("global_step"),
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
        "samples": n,
        "input_scale": args.input_scale,
        "latent_scale": args.latent_scale,
        "text_replace_frac": args.text_replace_frac,
        "soft_cycle": bool(args.soft_cycle and soft_cycle_supported),
        "soft_cycle_scope": "softmax embedding relaxation, not discrete argmax"
                            if args.soft_cycle and soft_cycle_supported else "disabled",
        "norm": "global tensor L2; rms_ratio is auxiliary per-element RMS ratio",
        "q_certificate": None,
        "summary": summary,
        "jvp": jvp_summary,
        "rows": records if args.save_rows else [],
        "jvp_rows": jvp if args.save_rows else [],
    }
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return result
