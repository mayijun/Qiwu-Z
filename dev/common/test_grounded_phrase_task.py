"""D013: grounded phrase-token (GPT-P) task construction primitives tests."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dev.common import grounded_phrase_task as gpt


class GroundedPhraseTaskTest(unittest.TestCase):
    def test_self_test(self):
        self.assertTrue(gpt.self_test()["ok"])

    def test_pure_helpers(self):
        sent = "A red square near a blue circle ."
        phrase = {"first_word_index": 1, "phrase": "red square"}
        cs, ce = gpt.phrase_char_span(sent, phrase)
        self.assertEqual(sent[cs:ce], "red square")
        self.assertIsNone(gpt.phrase_char_span(sent, {
            "first_word_index": 6, "phrase": "a blue circle"}))
        offsets = [(0, 1), (2, 5), (6, 12), (13, 17), (0, 0), (0, 0)]
        self.assertEqual(gpt.positions_for_char_span(offsets, (cs, ce)), [1, 2])
        self.assertEqual(gpt.positions_for_char_span(offsets, (0, 0)), [])
        boxes = {"7": [[10, 20, 110, 120], [200, 150, 300, 250]]}
        patches = gpt.region_patches_for_phrase(boxes, "7", 400, 300, 256, 16)
        self.assertTrue(patches)
        self.assertEqual(patches, sorted(set(patches)))
        self.assertTrue(all(0 <= p < 16 * 16 for p in patches))
        self.assertEqual(gpt.region_patches_for_phrase(boxes, "8", 400, 300,
                                                       256, 16), [])

    def test_xml_size_and_deterministic_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "ent"
            (root / "Sentences").mkdir(parents=True)
            (root / "Annotations").mkdir(parents=True)
            for iid, sent in (
                ("102", "A [/EN#A1/cat a cat] sits .\n"),
                ("101", "A [/EN#B1/dog a dog] runs .\n"),
            ):
                (root / "Sentences" / f"{iid}.txt").write_text(
                    sent, encoding="utf-8")
                (root / "Annotations" / f"{iid}.xml").write_text(
                    "<annotation><size><width>500</width><height>375</height>"
                    "</size><object><name>A1</name><bndbox><xmin>100</xmin>"
                    "<ymin>100</ymin><xmax>300</xmax><ymax>300</ymax>"
                    "</bndbox></object><object><name>B1</name><bndbox>"
                    "<xmin>50</xmin><ymin>50</ymin><xmax>150</xmax>"
                    "<ymax>150</ymax></bndbox></object></annotation>",
                    encoding="utf-8")
            self.assertEqual(gpt.read_xml_size(root / "Annotations" / "101.xml"),
                             (500, 375))
            tok = gpt._stub_tokenizer()
            recs, stats = gpt.build_manifest(root, "/img", tok, max_records=1)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["image_id"], "101")
            recs2, _ = gpt.build_manifest(root, "/img", tok, max_records=8)
            self.assertEqual([r["image_id"] for r in recs2], ["101", "102"])
            self.assertEqual(stats["n_records"], 1)
            for r in recs2:
                self.assertEqual(len(r["tokens"]), gpt.DEFAULT_TEXT_LEN)
                self.assertEqual(r["task"], gpt.TASK_NAME)
                self.assertEqual(r["task_schema"], gpt.TASK_SCHEMA)
                self.assertEqual(r["image_path"], f"/img/{r['image_id']}.jpg")
                self.assertIn("region_patch_indices", r)
                self.assertEqual(r["query_tokens"], [
                    tok.mask_id if i in set(r["target_positions"]) else r["tokens"][i]
                    for i in range(len(r["tokens"]))])

if __name__ == "__main__":
    unittest.main()
