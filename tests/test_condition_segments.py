"""编码器条件段与 Z token 槽协议（§4.1.19）：分段掩码、条件优先截断、条件保持 query 与响应掩码 CE 不变量。"""

import json
import unittest

import torch

from data_prepare.format_pairs import (
    build_format_messages,
    build_format_pair_rows,
    tool_schema,
)
from data_prepare.hf_datasets import (
    CONDITION_SEGMENT_KINDS,
    SEGMENT_KIND_IDS,
    _make_stream,
    render_chat_template,
)
from model.config import build_config
from model.jepa import MultimodalJEPA


class _Tok:
    pad_id = 0
    mask_id = 4
    all_special_ids = [0]

    def encode_unpadded(self, text, add_special_tokens=False):
        words = str(text).split()
        if not words:
            return []
        return [sum(ord(c) for c in w) % 40 + 5 for w in words]

    def encode(self, text, length):
        ids = self.encode_unpadded(text)[:length]
        return ids + [0] * (length - len(ids))


def _tiny_model(**overrides):
    base = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
        patch_size=8, text_max_len=16, flow_heads=2, flow_depth=1,
        psi_enabled=False, flow_enabled=False, score_enabled=False,
        cross_text_all_mask_query=True,
    )
    base.update(overrides)
    cfg = build_config("tiny", **base)
    model = MultimodalJEPA(cfg, 16)
    model.train()
    return cfg, model


class SegmentProtocolRenderTests(unittest.TestCase):
    def test_three_way_masks_are_disjoint_and_condition_is_preserved(self):
        tok = _Tok()
        msgs = build_format_messages(
            "a small cat sitting on a mat", "json", include_image=False)
        out = render_chat_template(tok, msgs, 128, tok.pad_id)
        cond = torch.tensor(out["condition_mask"], dtype=torch.bool)
        align = torch.tensor(out["alignment_mask"], dtype=torch.bool)
        ctrl = torch.tensor(out["control_mask"], dtype=torch.bool)
        self.assertTrue(cond.any() and align.any() and ctrl.any())
        self.assertFalse((cond & align).any())
        self.assertFalse((cond & ctrl).any())
        self.assertFalse((align & ctrl).any())
        kinds = set(out["segment_kind_ids"])
        self.assertIn(SEGMENT_KIND_IDS["format_instruction"], kinds)
        self.assertIn(SEGMENT_KIND_IDS["content"], kinds)
        self.assertIn(SEGMENT_KIND_IDS["control"], kinds)

        # 条件优先截断：只裁 content，condition/control 槽位数量与 token 逐位不变。
        protected = int((~align).sum().item()) - int(
            torch.tensor(out["segment_kind_ids"]).eq(SEGMENT_KIND_IDS["pad"]).sum().item())
        self.assertGreater(sum(out["alignment_mask"]), 2)
        self.assertGreater(sum(out["alignment_mask"]), 2)
        tight = render_chat_template(tok, msgs, protected + 2, tok.pad_id)
        self.assertEqual(sum(tight["condition_mask"]), sum(out["condition_mask"]))
        self.assertEqual(sum(tight["alignment_mask"]), 2)
        cond_ids_full = [i for i, m in zip(out["ids"], out["condition_mask"]) if m]
        cond_ids_tight = [i for i, m in zip(tight["ids"], tight["condition_mask"]) if m]
        self.assertEqual(cond_ids_full, cond_ids_tight)

    def test_template_change_does_not_shift_semantic_and_condition_slots(self):
        tok = _Tok()
        msgs = build_format_messages("cat", "tool_use", include_image=False)
        base = render_chat_template(tok, msgs, 160, tok.pad_id,
                                    chat_template={"align_tool_calls": True})
        alt = render_chat_template(
            tok, msgs, 160, tok.pad_id,
            chat_template={"align_tool_calls": True, "role_suffix": "\n\n",
                           "turn_suffix": "\n---\n"})
        def _semantic_seq(rendered):
            return [i for i, m in zip(rendered["ids"],
                                      rendered["condition_mask"])
                    if m] + [i for i, m in zip(rendered["ids"],
                                               rendered["alignment_mask"]) if m]
        self.assertEqual(_semantic_seq(base), _semantic_seq(alt))
        self.assertGreater(sum(base["control_mask"]), sum(alt["control_mask"]) - 999)

    def test_condition_overflow_raises_instead_of_silent_truncation(self):
        tok = _Tok()
        msgs = build_format_messages("cat", "tool_use", include_image=False)
        with self.assertRaises(ValueError):
            render_chat_template(tok, msgs, 8, tok.pad_id,
                                 chat_template={"align_tool_calls": True})

    def test_tool_call_alignment_is_opt_in(self):
        tok = _Tok()
        msgs = build_format_messages("cat", "tool_use", include_image=False)
        off = render_chat_template(tok, msgs, 160, tok.pad_id)
        on = render_chat_template(tok, msgs, 160, tok.pad_id,
                                  chat_template={"align_tool_calls": True})
        self.assertEqual(sum(off["alignment_mask"]), 0)
        self.assertGreater(sum(on["alignment_mask"]), 0)
        self.assertIn(SEGMENT_KIND_IDS["tool_call"], set(on["segment_kind_ids"]))
        self.assertIn(SEGMENT_KIND_IDS["tool_schema"], set(on["segment_kind_ids"]))

    def test_stream_propagates_condition_mask_and_segment_kinds(self):
        from PIL import Image
        import numpy as np
        tok = _Tok()
        img = Image.fromarray(np.zeros((8, 8, 3), dtype="uint8"))
        msgs = build_format_messages("cat", "json", include_image=False)
        ds = [{"image": img, "messages_json": json.dumps(msgs)}]
        item = next(_make_stream(
            ds, "image", "messages_json", tok, tok.pad_id, 128, 8,
            chat_template={"align_roles": ["assistant"], "align_tool_calls": True,
                           "include_input_image": False, "user_prompt": "",
                           "messages_key": "messages_json"}, repeat=False))
        alignment = item[2]["text_alignment"]
        self.assertEqual(len(alignment["condition_mask"]), 128)
        self.assertEqual(len(alignment["segment_kind_ids"]), 128)
        self.assertTrue(any(alignment["condition_mask"]))
        self.assertTrue(any(alignment["mask"]))
        self.assertTrue(set(alignment["segment_kind_ids"]).issubset(
            set(SEGMENT_KIND_IDS.values())))

    def test_format_pairs_share_content_and_swap_condition(self):
        rows = list(build_format_pair_rows([{"image": "img", "caption": "a cat"}]))
        self.assertEqual([r["format_kind"] for r in rows],
                         ["plain", "json", "tool_use"])
        self.assertEqual(len({r["pair_id"] for r in rows}), 1)
        self.assertEqual(len({r["caption"] for r in rows}), 1)
        json_msg = next(r for r in rows if r["format_kind"] == "json")["messages"]
        tool_msg = next(r for r in rows if r["format_kind"] == "tool_use")["messages"]
        json_parts = [p for m in json_msg if m["role"] == "user"
                      for p in m["content"]]
        tool_parts = [p for m in tool_msg if m["role"] == "user"
                      for p in m["content"]]
        self.assertEqual(
            [p["type"] for p in json_parts if p["type"] in CONDITION_SEGMENT_KINDS],
            ["format_instruction"])
        self.assertEqual(
            [p["type"] for p in tool_parts if p["type"] in CONDITION_SEGMENT_KINDS],
            ["tool_schema"])
        self.assertEqual(json.loads(json_msg[1]["content"][0]["text"]),
                         {"caption": "a cat"})
        self.assertEqual(tool_msg[1]["tool_calls"][0]["arguments"],
                         {"caption": "a cat"})
        self.assertEqual(tool_schema()[0]["function"]["name"], "describe_image")

    def test_format_pair_manifest_spec_carries_messages_key(self):
        from data_prepare.format_pairs import format_pair_manifest_spec
        spec = format_pair_manifest_spec("/tmp/pairs.parquet")
        self.assertEqual(spec["messages_key"], "messages_json")
        self.assertEqual(spec["chat_template"]["messages_key"], "messages_json")
        self.assertTrue(spec["chat_template"]["align_tool_calls"])
        self.assertFalse(spec["chat_template"]["include_input_image"])


class ConditionQueryAndLossTests(unittest.TestCase):
    def _batch(self):
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0]])
        align = torch.zeros(1, 16, dtype=torch.bool)
        align[0, 6:8] = True
        cond = torch.zeros(1, 16, dtype=torch.bool)
        cond[0, 2:4] = True
        return img, txt, align, cond

    def test_preserve_condition_query_makes_condition_visible_to_cross_ce(self):
        img, txt, align, cond = self._batch()
        txt2 = txt.clone()
        txt2[0, 2:4] = torch.tensor([11, 12])
        for preserve, expect_same in ((False, True), (True, False)):
            cfg, model = _tiny_model(
                cross_text_mask_preserve_condition=preserve)
            torch.manual_seed(0)
            _, parts_a, _ = model(
                img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
                text_alignment_mask=align, text_condition_mask=cond,
                diagnostics=False)
            torch.manual_seed(0)
            _, parts_b, _ = model(
                img, txt2, pad_id=0, mask_id=10, step=1, total_steps=10,
                text_alignment_mask=align, text_condition_mask=cond,
                diagnostics=False)
            same = torch.allclose(parts_a["cross_txt"], parts_b["cross_txt"])
            self.assertEqual(same, expect_same,
                             f"preserve={preserve} cross_txt={parts_a['cross_txt']} vs {parts_b['cross_txt']}")

    def test_overlapping_condition_and_alignment_masks_raise(self):
        img, txt, align, _cond = self._batch()
        cfg, model = _tiny_model(cross_text_mask_preserve_condition=True)
        with self.assertRaises(ValueError):
            model(img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
                  text_alignment_mask=align, text_condition_mask=align,
                  diagnostics=False)

    def test_preserve_condition_requires_query_mask_path(self):
        with self.assertRaises(ValueError):
            build_config("tiny", cross_text_mask_preserve_condition=True,
                         cross_text_all_mask_query=False,
                         cross_text_query_mask_choices=())

    def test_b1_single_sample_forward_backward_with_condition_masks(self):
        img, txt, align, cond = self._batch()
        cfg, model = _tiny_model(cross_text_mask_preserve_condition=True)
        total, parts, stats = model(
            img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            text_alignment_mask=align, text_condition_mask=cond,
            diagnostics=True)
        self.assertTrue(torch.isfinite(total))
        self.assertGreater(float(stats.get("condition_tokens", 0.0)), 0.0)
        self.assertEqual(int(stats.get("cross_text_condition_preserved", 0)), 1)
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))


if __name__ == "__main__":
    unittest.main()
