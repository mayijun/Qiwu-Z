"""Unit / integration invariants for dev.common.endpoint_eval (tiny CPU model)."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from model import MultimodalJEPA
from model.config import build_config
from model.image_recon import (
    image_reconstruction_mse,
    masked_image_reconstruction_mse,
    normalize_image_target,
)
from training.losses import text_reconstruction_loss

from dev.common import endpoint_eval as ee

BASE_KW = dict(
    dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8,
    text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
    flow_enabled=False, score_enabled=False,
)

RECORDS = [
    {"id": f"r{i}", "source_caption": f"caption number {i}",
     "image_path": f"img_{i}", "subtype": "object", "variant_id": f"v{i}"}
    for i in range(6)
]


def _fake_render(tok, text, text_len, pad_id):
    h = hashlib.sha256(str(text).encode()).digest()
    ids = [1, 2, 3, 5 + h[0] % 20, 5 + h[1] % 20, 5 + h[2] % 20, 5 + h[3] % 20, int(pad_id)]
    ids = ids[:text_len]
    content = [i for i in range(text_len) if 3 <= i <= 6 and ids[i] != int(pad_id)]
    return ids, content


def _fake_loader(rec):
    idx = int(str(rec["image_path"]).split("_")[-1])
    g = torch.Generator().manual_seed(idx + 17)
    return torch.rand(3, 16, 16, generator=g)


class _FakeTok:
    pad_id = 0
    mask_id = 4


class EndpointEvalTests(unittest.TestCase):
    def _build_model(self):
        torch.manual_seed(0)
        cfg = build_config("tiny", **BASE_KW)
        model = MultimodalJEPA(cfg, 64).eval()
        return cfg, model

    def test_stride_and_right_half_mask(self):
        self.assertEqual(ee.stride_indices(10, 4), [0, 2, 5, 7])
        self.assertEqual(ee.stride_indices(3, 5), [0, 1, 2])
        mask, meta = ee.right_half_mask(16, 16, 8, 0.5)
        self.assertEqual(tuple(mask.shape), (1, 4))
        self.assertTrue(bool(mask[0, 1]) and bool(mask[0, 3]))
        self.assertFalse(bool(mask[0, 0]) and bool(mask[0, 2]))
        self.assertEqual(meta["cols_masked"], 1)
        with self.assertRaises(ValueError):
            ee.right_half_mask(16, 16, 8, 1.0)

    def test_row_mse_replicas_both_reductions(self):
        cfg = build_config("tiny", **BASE_KW)
        g = torch.Generator().manual_seed(3)
        pred = torch.rand(3, 3, 16, 16, generator=g)
        target = torch.rand(3, 3, 16, 16, generator=g)
        patch_mask = torch.zeros(3, 4, dtype=torch.bool)
        patch_mask[0, 0] = True
        patch_mask[1, 1:] = True
        patch_mask[2, 3] = True
        for reduction in ("pixel_mean", "patch_sum_mean"):
            cfg.image_recon_reduction = reduction
            rows = ee.image_reconstruction_mse_rows(cfg, pred, target)
            mrows = ee.masked_image_reconstruction_mse_rows(cfg, pred, target, patch_mask)
            self.assertEqual(tuple(rows.shape), (3,))
            self.assertEqual(tuple(mrows.shape), (3,))
            for i in range(3):
                ref = image_reconstruction_mse(cfg, pred[i:i + 1], target[i:i + 1])
                mref = masked_image_reconstruction_mse(
                    cfg, pred[i:i + 1], target[i:i + 1], patch_mask[i:i + 1])
                self.assertAlmostEqual(float(rows[i]), float(ref), places=6)
                self.assertAlmostEqual(float(mrows[i]), float(mref), places=6)
        # normalize_image_target must remain the shared affine target protocol
        cfg.image_recon_reduction = "pixel_mean"
        cfg.rgb_normalization = "fixed"
        cfg.rgb_mean = (0.5, 0.5, 0.5)
        cfg.rgb_scale = (0.5, 0.5, 0.5)
        rows = ee.image_reconstruction_mse_rows(cfg, pred, target)
        ref = image_reconstruction_mse(cfg, pred[1:2], target[1:2])
        self.assertAlmostEqual(float(rows[1]), float(ref), places=6)
        self.assertTrue(torch.equal(normalize_image_target(cfg, target),
                                    (target - 0.5) / 0.5))

    def _run_detail(self, tmpdir, batch_size, counters=None, device="cpu"):
        cfg, model = self._build_model()
        model.to(device)
        records_path = Path(tmpdir) / "records.jsonl"
        if not records_path.exists():
            records_path.write_text(
                "".join(json.dumps(r) + "\n" for r in RECORDS), encoding="utf-8")
        ckpt_path = Path(tmpdir) / "ckpt.pt"
        if not ckpt_path.exists():
            ckpt_path.write_bytes(b"fake-ckpt")
        tok = _FakeTok()
        render_cache = ee.RenderCache(tok, cfg.text_len, tok.pad_id, render_fn=_fake_render)
        ctx = ee.EvalContext(
            cfg=cfg, tok=tok, model=model, blob={"step": 7},
            ckpt_path=str(ckpt_path), device=torch.device(device),
            batch_size=batch_size, seed=42, bootstrap=20,
            render_cache=render_cache, image_loader=_fake_loader)
        if counters is not None:
            def _make_hook(name):
                def _hook(_module, hook_args):
                    counters[f"{name}_calls"] = counters.get(f"{name}_calls", 0) + 1
                    if hook_args and torch.is_tensor(hook_args[0]):
                        first = hook_args[0]
                        if name == "text_online" and first.ndim >= 1:
                            counters["text_rows"] = (
                                counters.get("text_rows", 0) + int(first.size(0)))
                    if name == "text_online":
                        counters["text_calls"] = counters.get("text_calls", 0) + 1
                return _hook

            for mod_name in ("image_online", "text_online", "image_decoder",
                             "text_decoder", "img_from_txt", "txt_from_img"):
                mod = getattr(model, mod_name, None)
                if mod is not None:
                    mod.register_forward_pre_hook(_make_hook(mod_name))
        tag = f"{str(device).replace(':', '_')}_b{batch_size}"
        args = SimpleNamespace(
            ckpt=str(ckpt_path), records=str(records_path), device=device,
            batch_size=batch_size, samples=4, t2i_samples=0, bootstrap=20,
            seed=42, source="detail", parquet="", parquet_samples=0,
            ratios="0.5,0.33", modes="cm,base", ratio=0.5,
            skip_text=False, skip_image=False, skip_training_style=True,
            text_output=str(Path(tmpdir) / f"gen_{tag}.json"),
            grounded_output=str(Path(tmpdir) / f"grounded_{tag}.json"),
            t2i_output=str(Path(tmpdir) / f"t2i_{tag}.json"),
            image_comp_output=str(Path(tmpdir) / f"imgcomp_{tag}.json"),
        )
        with torch.inference_mode():
            ee._run_detail(ctx, args)
        outs = {}
        for name, key in (("gen", "text_output"), ("grounded", "grounded_output"),
                          ("t2i", "t2i_output"), ("imgcomp", "image_comp_output")):
            outs[name] = json.loads(Path(getattr(args, key)).read_text(encoding="utf-8"))
        return outs

    def _assert_close(self, a, b, path="", atol=3e-4):
        if isinstance(a, dict):
            self.assertIsInstance(b, dict, path)
            self.assertEqual(set(a), set(b), path)
            for k in a:
                self._assert_close(a[k], b[k], f"{path}.{k}", atol)
        elif isinstance(a, list):
            self.assertIsInstance(b, list, path)
            self.assertEqual(len(a), len(b), path)
            for i, (x, y) in enumerate(zip(a, b)):
                self._assert_close(x, y, f"{path}[{i}]", atol)
        elif isinstance(a, float) or isinstance(b, float):
            if isinstance(a, float) and math.isnan(a):
                self.assertTrue(isinstance(b, float) and math.isnan(b), path)
                return
            self.assertTrue(math.isfinite(float(a)) and math.isfinite(float(b)), path)
            self.assertAlmostEqual(float(a), float(b), delta=atol,
                                   msg=f"{path}: {a} vs {b}")
        else:
            self.assertEqual(a, b, path)

    def test_detail_batch_matches_sequential_and_dedups(self):
        with tempfile.TemporaryDirectory() as td:
            outs1 = self._run_detail(td, batch_size=1)
            counters = {"text_calls": 0, "text_rows": 0}
            outs3 = self._run_detail(td, batch_size=3, counters=counters)
            self._assert_close(outs1, outs3)

            # dedup: 4 selected records -> semantic_pool absent collapses base/cm;
            # unique queries = gen/grounded q_own50,q_don,q_np,q_own33 + t2i own
            # (donor reuses next own) = 5 rows/record + 2 boundary = 22 rows total.
            self.assertLessEqual(counters["text_rows"], 22)
            self.assertLess(counters["text_calls"], 16)
            # branch stacking / cache reuse upper bounds on total forwards.
            self.assertLessEqual(counters["image_online_calls"], 8)
            self.assertLessEqual(counters["image_decoder_calls"], 12)
            self.assertLessEqual(counters["txt_from_img_calls"], 8)
            self.assertLessEqual(counters["img_from_txt_calls"], 6)
            self.assertLessEqual(counters["text_decoder_calls"], 6)
            # base/cm identical when semantic_pool is absent
            for row in outs3["gen"]["text_content"]["records_out"]:
                for suffix in ("ce_own", "top1_own", "ce_donor", "top1_donor",
                               "ce_no_prefix", "top1_no_prefix",
                               "ce_prior_all", "top1_prior_all",
                               "no_prefix_minus_own", "donor_minus_own"):
                    self.assertEqual(row[f"base_{suffix}"], row[f"cm_{suffix}"])
            for rs in ("0.5", "0.33"):
                self.assertEqual(
                    outs3["grounded"]["results"][rs]["base"]["records_out"],
                    outs3["grounded"]["results"][rs]["cm"]["records_out"])

            gen = outs3["gen"]
            self.assertEqual(gen["schema"], "gen-endpoints/v2")
            self.assertEqual(gen["n_samples"], 4)
            self.assertEqual(set(gen["text_content"]),
                             {"n_scored", "summary", "comparisons", "records_out"})
            self.assertEqual(set(gen["text_baseline"]["records_out"][0]),
                             {"k", "record_index", "id", "n_content", "n_prefix",
                              "n_suffix", "base_ce_own", "base_top1_own",
                              "base_ce_donor", "base_top1_donor",
                              "base_ce_no_prefix", "base_top1_no_prefix",
                              "base_ce_prior_all", "base_top1_prior_all",
                              "base_no_prefix_minus_own", "base_donor_minus_own"})
            self.assertEqual(set(gen["image"]["records_out"][0]),
                             {"k", "record_index", "id", "mse_self", "mse_prior",
                              "mse_mean_image", "prior_minus_self",
                              "mean_minus_self", "prior_minus_mean"})

            gr = outs3["grounded"]
            self.assertEqual(gr["schema"], "e041-grounded-endpoint/v1")
            self.assertEqual(set(gr["results"]), {"0.5", "0.33"})
            for rs in ("0.5", "0.33"):
                for mode in ("cm", "base"):
                    entry = gr["results"][rs][mode]
                    self.assertIn("summary", entry)
                    self.assertIn("comparisons", entry)
                    self.assertEqual(len(entry["records_out"]), 4)
                    self.assertEqual(entry["summary"]["n_errors"], 0)
            self.assertEqual(set(gr["results"]["0.5"]["cm"]["records_out"][0]),
                             {"k", "record_index", "id", "subtype", "variant_id",
                              "n_content", "n_prefix", "n_suffix", "ce_own",
                              "top1_own", "ce_donor", "top1_donor", "ce_zero",
                              "top1_zero", "ce_text", "top1_text", "ce_np_own",
                              "top1_np_own", "ce_np_donor", "top1_np_donor",
                              "donor_minus_own", "zero_minus_own",
                              "text_minus_own", "prefix_gain_grounded",
                              "np_donor_minus_np_own", "reader_delta_suffix",
                              "reader_cos_suffix", "np_reader_delta",
                              "np_reader_cos"})

            t2i = outs3["t2i"]
            self.assertEqual(t2i["schema"], "t2i-source-usage/v1")
            self.assertEqual(t2i["n_samples"], 4)
            self.assertEqual(set(t2i["records_out"][0]),
                             {"k", "record_index", "id", "image_path", "own",
                              "donor", "zero_attention", "query_only",
                              "donor_minus_own", "zero_minus_own",
                              "query_only_minus_own"})

            comp = outs3["imgcomp"]
            self.assertEqual(comp["schema"], "p015-image-comp-endpoint/v1")
            self.assertEqual(comp["summary"]["n_scored"], 4)
            self.assertEqual(set(comp["records_out"] if "records_out" in comp else comp["rows"][0]),
                             {"k", "record_index", "id", "subtype", "variant_id",
                              "masked_mse_own", "masked_mse_zero",
                              "masked_mse_shuffle", "masked_mse_allmask",
                              "masked_mse_mean_image", "mse_self", "mse_prior"})

    def test_stacked_branches_match_original_single_branch_protocol(self):
        with tempfile.TemporaryDirectory() as td:
            outs = self._run_detail(td, batch_size=1)
        cfg, model = self._build_model()
        tok = _FakeTok()
        pad_id = tok.pad_id
        mask_id = tok.mask_id
        render = ee.RenderCache(tok, cfg.text_len, pad_id, render_fn=_fake_render)
        idx_sel = ee.stride_indices(len(RECORDS), 4)
        rec0 = RECORDS[idx_sel[0]]
        rec1 = RECORDS[idx_sel[1]]
        img0 = _fake_loader(rec0).unsqueeze(0)
        img1 = _fake_loader(rec1).unsqueeze(0)

        def single_ce(z, target_ids, valid, loss_valid, suffix_start=None,
                      source_is_text=True):
            loss, logits, ce_valid = text_reconstruction_loss(
                model.text_decoder, z, target_ids, pad_id,
                source_is_text=source_is_text, valid=valid, loss_valid=loss_valid)
            tgt = target_ids[ce_valid]
            per = F.cross_entropy(logits, tgt, reduction="none")
            top = (logits.argmax(dim=-1) == tgt).float()
            all_ce, all_top = float(per.mean()), float(top.mean())
            if suffix_start is None:
                return {"ce": float(per.mean()), "top1": float(top.mean()),
                        "ce_all": all_ce, "top1_all": all_top}
            suf = per[suffix_start:]
            top_suf = top[suffix_start:]
            return {"ce": float(suf.mean()), "top1": float(top_suf.mean()),
                    "ce_all": all_ce, "top1_all": all_top,
                    "ce_suffix": float(suf.mean()),
                    "top1_suffix": float(top_suf.mean())}

        with torch.inference_mode():
            # ---- gen text record 0 ----
            ids0, content0 = render.get(rec0["source_caption"])
            ids1, content1 = render.get(rec1["source_caption"])
            n_c = len(content0)
            ksplit = n_c // 2
            suffix = content0[ksplit:]
            prefix = content0[:ksplit]
            q_own = list(ids0)
            for p in suffix:
                q_own[p] = mask_id
            q_don = list(ids0)
            for p in suffix:
                q_don[p] = mask_id
            don_tokens = [ids1[p] for p in content1]
            for j, p in enumerate(prefix):
                q_don[p] = don_tokens[j] if j < len(don_tokens) else mask_id
            q_np = list(ids0)
            for p in content0:
                q_np[p] = mask_id
            target_ids = torch.tensor([ids0])
            loss_mask = torch.zeros_like(target_ids, dtype=torch.bool)
            loss_mask[0, content0] = True
            sem = torch.zeros_like(target_ids, dtype=torch.bool)
            sem[0, content0] = True
            gen_row = outs["gen"]["text_content"]["records_out"][0]
            for mode, sm in (("base", None), ("cm", sem)):
                for kind, q in (("own", q_own), ("don", q_don), ("np", q_np)):
                    z, v = model.text_online(
                        torch.tensor([q]), pad_id=pad_id, semantic_mask=sm)
                    ref = single_ce(z, target_ids, v, loss_mask,
                                    suffix_start=ksplit, source_is_text=True)
                    key = "donor" if kind == "don" else (
                        "no_prefix" if kind == "np" else "own")
                    self.assertAlmostEqual(gen_row[f"{mode}_ce_{key}"],
                                           ref["ce_suffix"], places=5)
                    self.assertAlmostEqual(gen_row[f"{mode}_top1_{key}"],
                                           ref["top1_suffix"], places=5)
                    if kind == "np":
                        self.assertAlmostEqual(gen_row[f"{mode}_ce_prior_all"],
                                               ref["ce_all"], places=5)

            # ---- grounded record 0 ratio 0.5 cm ----
            g_row = outs["grounded"]["results"]["0.5"]["cm"]["records_out"][0]
            g_suffix = content0[ksplit:]
            q_own_g = list(ids0)
            for p in g_suffix:
                q_own_g[p] = mask_id
            q_np_g = list(ids0)
            for p in content0:
                q_np_g[p] = mask_id
            g_mask = torch.zeros_like(target_ids, dtype=torch.bool)
            g_mask[0, g_suffix] = True
            z_own, vt = model.text_online(
                torch.tensor([q_own_g]), pad_id=pad_id, semantic_mask=sem)
            z_np, _ = model.text_online(
                torch.tensor([q_np_g]), pad_id=pad_id, semantic_mask=sem)
            it0, vi0 = model.image_online(img0)
            it1, vi1 = model.image_online(img1)
            it_zero = torch.zeros_like(it0)
            reads = {
                "own": model.txt_from_img(z_own, it0, q_valid=vt, source_valid=vi0),
                "don": model.txt_from_img(z_own, it1, q_valid=vt, source_valid=vi1),
                "zero": model.txt_from_img(z_own, it_zero, q_valid=vt, source_valid=vi0),
                "np_own": model.txt_from_img(z_np, it0, q_valid=vt, source_valid=vi0),
                "np_don": model.txt_from_img(z_np, it1, q_valid=vt, source_valid=vi1),
            }
            ref_g = {}
            for name, read in reads.items():
                ref_g[name] = single_ce(read, target_ids, vt, g_mask,
                                        suffix_start=None, source_is_text=False)
            ref_g["text"] = single_ce(z_own, target_ids, vt, g_mask,
                                      suffix_start=None, source_is_text=True)
            self.assertAlmostEqual(g_row["ce_own"], ref_g["own"]["ce"], places=5)
            self.assertAlmostEqual(g_row["ce_donor"], ref_g["don"]["ce"], places=5)
            self.assertAlmostEqual(g_row["ce_zero"], ref_g["zero"]["ce"], places=5)
            self.assertAlmostEqual(g_row["ce_np_own"], ref_g["np_own"]["ce"], places=5)
            self.assertAlmostEqual(g_row["ce_np_donor"], ref_g["np_don"]["ce"], places=5)
            self.assertAlmostEqual(g_row["ce_text"], ref_g["text"]["ce"], places=5)
            sp = torch.tensor(g_suffix)
            d = z_own.size(-1)
            delta_ref = float((reads["own"][0, sp] - reads["don"][0, sp]).norm(
                dim=-1).mean().item() / math.sqrt(d))
            self.assertAlmostEqual(g_row["reader_delta_suffix"], delta_ref, places=5)
            np_delta = float((reads["np_own"][0, sp] - reads["np_don"][0, sp]).norm(
                dim=-1).mean().item() / math.sqrt(d))
            self.assertAlmostEqual(g_row["np_reader_delta"], np_delta, places=5)

            # ---- t2i record 0 ----
            t_row = outs["t2i"]["records_out"][0]
            all_mask = torch.ones(1, int(cfg.n_patches), dtype=torch.bool)
            q_all, _ = model.image_online(img0, mask=all_mask)
            _, valid_i = model.image_online(img0)
            src_own, sv_own = model.text_online(torch.tensor([ids0]), pad_id=pad_id)
            src_don, sv_don = model.text_online(torch.tensor([ids1]), pad_id=pad_id)

            def t2i_branch(z):
                pred = model.image_decoder(z, valid=valid_i)
                return float(image_reconstruction_mse(cfg, pred, img0))

            z_own_t = model.img_from_txt(q_all, src_own, q_valid=valid_i,
                                         source_valid=sv_own)
            z_don_t = model.img_from_txt(q_all, src_don, q_valid=valid_i,
                                         source_valid=sv_don)
            from unittest import mock
            with mock.patch.object(model.img_from_txt, "_attend",
                                   return_value=q_all.new_zeros(q_all.shape)):
                z_zero_t = model.img_from_txt(q_all, src_own, q_valid=valid_i,
                                              source_valid=sv_own)
            z_qo_t = model.img_from_txt(q_all, torch.zeros_like(src_own),
                                        q_valid=valid_i,
                                        source_valid=torch.zeros_like(sv_own))
            self.assertAlmostEqual(t_row["own"], t2i_branch(z_own_t), places=5)
            self.assertAlmostEqual(t_row["donor"], t2i_branch(z_don_t), places=5)
            self.assertAlmostEqual(t_row["zero_attention"], t2i_branch(z_zero_t), places=5)
            self.assertAlmostEqual(t_row["query_only"], t2i_branch(z_qo_t), places=5)

            # ---- image_comp record 0 ----
            c_row = outs["imgcomp"]["rows"][0]
            height, width = int(img0.shape[-2]), int(img0.shape[-1])
            mask1, meta = ee.right_half_mask(height, width, int(cfg.vision_patch), 0.5)
            pm = ee.patch_mask_to_pixel_mask(
                mask1, int(cfg.vision_patch), height, width).to(dtype=img0.dtype)
            img_zero_c = img0 * pm
            img_shuf_c = img1 * (1.0 - pm) + img0 * pm
            z_own_c, v_own_c = model.image_online(img0, mask=mask1)
            pred_own_c = model.image_decoder(z_own_c, valid=v_own_c)
            z_zero_c, v_zero_c = model.image_online(img_zero_c, mask=mask1)
            pred_zero_c = model.image_decoder(z_zero_c, valid=v_zero_c)
            z_shuf_c, v_shuf_c = model.image_online(img_shuf_c, mask=mask1)
            pred_shuf_c = model.image_decoder(z_shuf_c, valid=v_shuf_c)
            z_all_c, v_all_c = model.image_online(
                img0, mask=torch.ones_like(mask1))
            pred_all_c = model.image_decoder(z_all_c, valid=v_all_c)
            z_self_c, v_self_c = model.image_online(img0)
            pred_self_c = model.image_decoder(z_self_c, valid=v_self_c)
            imgs_sel = [_fake_loader(RECORDS[i]).unsqueeze(0)
                        for i in idx_sel]
            mean_img_c = torch.stack(
                [im.float() for im in imgs_sel], dim=0).mean(dim=0).to(img0.dtype)
            self.assertAlmostEqual(
                c_row["masked_mse_own"],
                float(masked_image_reconstruction_mse(cfg, pred_own_c, img0, mask1)),
                places=5)
            self.assertAlmostEqual(
                c_row["masked_mse_zero"],
                float(masked_image_reconstruction_mse(cfg, pred_zero_c, img0, mask1)),
                places=5)
            self.assertAlmostEqual(
                c_row["masked_mse_shuffle"],
                float(masked_image_reconstruction_mse(cfg, pred_shuf_c, img0, mask1)),
                places=5)
            self.assertAlmostEqual(
                c_row["masked_mse_allmask"],
                float(masked_image_reconstruction_mse(cfg, pred_all_c, img0, mask1)),
                places=5)
            self.assertAlmostEqual(
                c_row["masked_mse_mean_image"],
                float(masked_image_reconstruction_mse(cfg, mean_img_c, img0, mask1)),
                places=5)
            self.assertAlmostEqual(
                c_row["mse_self"],
                float(image_reconstruction_mse(cfg, pred_self_c, img0)), places=5)
            self.assertAlmostEqual(
                c_row["mse_prior"],
                float(image_reconstruction_mse(cfg, pred_all_c, img0)), places=5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cpu_cuda_consistency(self):
        with tempfile.TemporaryDirectory() as td:
            cpu = self._run_detail(td, batch_size=3, device="cpu")
            gpu1 = self._run_detail(td, batch_size=1, device="cuda")
            gpu3 = self._run_detail(td, batch_size=3, device="cuda")
            # batch-size invariance on CUDA (same tolerance as CPU test)
            self._assert_close(gpu1, gpu3, atol=3e-4)
            # cross-device consistency (same CPU-initialized weights moved to CUDA)
            self._assert_close(cpu, gpu3, atol=2e-3)
            self._assert_close(cpu, gpu1, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
