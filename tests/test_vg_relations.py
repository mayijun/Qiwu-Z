"""C257 VG 关系导出的过滤、split 与几何回归。"""
import json
import tempfile
import unittest
from pathlib import Path

from data_prepare.vg_relations import export_split, load_image_data, load_relationships


def _meta(vg_id=1, coco_id=10):
    return {vg_id: {"image_id": vg_id, "coco_id": coco_id,
                    "flickr_id": 99, "width": 100, "height": 80}}


def _rel(rid=1, predicate="holding", sb=(1, 1, 20, 20), ob=(30, 30, 50, 50)):
    return {
        "image_id": 1,
        "relationships": [{
            "relationship_id": rid,
            "predicate": predicate,
            "subject": {"object_id": 100 + rid, "name": "man",
                        "x": sb[0], "y": sb[1], "w": sb[2] - sb[0], "h": sb[3] - sb[1]},
            "object": {"object_id": 200 + rid, "name": "cup",
                       "x": ob[0], "y": ob[1], "w": ob[2] - ob[0], "h": ob[3] - ob[1]},
        }],
    }


class VgRelationExportTests(unittest.TestCase):
    def test_filters_coco_split_and_writes_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "train.jsonl"
            summary = export_split(
                image_data=_meta(), relationship_rows=[_rel()],
                selected_coco_ids={10}, selected_vg_ids=None,
                split="train", output=out)
            self.assertEqual(summary["relationships"], 1)
            self.assertEqual(summary["images"], 1)
            rec = json.loads(out.read_text().splitlines()[0])
            self.assertEqual(rec["coco_image_id"], 10)
            self.assertEqual(rec["predicate"], "holding")
            self.assertEqual(rec["subject"]["box"], [1.0, 1.0, 20.0, 20.0])
            self.assertTrue(summary["output_sha256"])

    def test_excluded_coco_id_yields_empty_not_error(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "val.jsonl"
            summary = export_split(
                image_data=_meta(), relationship_rows=[_rel()],
                selected_coco_ids={999}, selected_vg_ids=None,
                split="val", output=out)
            self.assertEqual(summary["relationships"], 0)
            self.assertEqual(out.read_text(), "")

    def test_rejects_bad_boxes_same_object_and_overlap(self):
        rows = [
            _rel(1, sb=(-5, 1, 20, 20)),
            _rel(2, ob=(30, 30, 200, 50)),
            _rel(3, sb=(1, 1, 20, 20), ob=(1, 1, 20, 20)),
        ]
        rows.append({"image_id": 1, "relationships": [{
            "relationship_id": 4, "predicate": "on",
            "subject": {"object_id": 1, "name": "a", "x": 1, "y": 1, "w": 10, "h": 10},
            "object": {"object_id": 1, "name": "a", "x": 20, "y": 20, "w": 10, "h": 10},
        }]})
        with tempfile.TemporaryDirectory() as td:
            summary = export_split(
                image_data=_meta(), relationship_rows=rows,
                selected_coco_ids={10}, selected_vg_ids=None,
                split="train", output=Path(td) / "train.jsonl")
            self.assertEqual(summary["relationships"], 0)
            self.assertIn("box_out_of_bounds", summary["rejected"])
            self.assertEqual(summary["rejected"]["same_object"], 1)
            self.assertEqual(summary["rejected"]["near_identical_boxes"], 1)

    def test_json_and_zip_loaders(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "image_data.json"
            p.write_text(json.dumps(list(_meta().values())), encoding="utf-8")
            self.assertEqual(load_image_data(p)[1]["coco_id"], 10)
            rp = Path(td) / "relationships.json"
            rp.write_text(json.dumps([_rel()]), encoding="utf-8")
            self.assertEqual(len(list(load_relationships(rp))), 1)


if __name__ == "__main__":
    unittest.main()
