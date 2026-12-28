"""autodl_gc 空间管理逻辑单测（纯本地，不访问远端）。"""
import datetime as dt
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev import autodl_gc as gc


class TestCkptBlockLogic(unittest.TestCase):
    def _args(self, **kw):
        inv = {"open": set(), "ps": []}
        base = dict(
            path="/root/autodl-tmp/jepa_c672/ckpt_s7000.pt",
            name="ckpt_s7000.pt",
            mtime=1000.0,
            inv=inv,
            ps_prefixes=[],
            active_started=None,
            gpu_busy=False,
            min_age=3600.0,
            pins=[],
            recent_refs=set(),
            local_refs=set(),
            allow_baseline=False,
            now=10000.0,
        )
        base.update(kw)
        return base

    def test_old_unreferenced_ckpt_allowed_under_active_lease(self):
        self.assertIsNone(gc._ckpt_block_reason(**self._args(active_started=5000.0)))

    def test_ckpt_created_during_active_lease_blocked(self):
        a = self._args(mtime=6000.0, active_started=5000.0)
        self.assertEqual(gc._ckpt_block_reason(**a), "created_during_active_lease")

    def test_gpu_busy_without_lease_requires_older_than_day(self):
        a = self._args(gpu_busy=True, mtime=10000.0 - 3600.0 * 13)
        self.assertEqual(gc._ckpt_block_reason(**a), "gpu_compute_recent")
        a2 = self._args(gpu_busy=True, mtime=10000.0 - 25 * 3600.0)
        self.assertIsNone(gc._ckpt_block_reason(**a2))

    def test_base_ckpt_recent_ref_blocked(self):
        a = self._args(
            path="/root/autodl-tmp/jepa_e008_ckpts/ckpt_train_s6500.pt",
            name="ckpt_train_s6500.pt",
            active_started=5000.0,
            local_refs={"ckpt_train_s6500.pt"},
        )
        self.assertEqual(gc._ckpt_block_reason(**a), "recent_or_production_reference")

    def test_ps_path_prefix_protects_active_workdir(self):
        a = self._args(
            path="/root/autodl-tmp/jepa_e031_work/out/ckpt_s7000.pt",
            ps_prefixes=["/root/autodl-tmp/jepa_e031_work/out"],
            active_started=5000.0,
        )
        self.assertEqual(gc._ckpt_block_reason(**a), "open_or_running")

    def test_recent_pinned_age_blocked(self):
        self.assertEqual(
            gc._ckpt_block_reason(**self._args(recent_refs={"ckpt_s7000.pt"})),
            "recent_or_production_reference",
        )
        self.assertEqual(
            gc._ckpt_block_reason(**self._args(pins=["/root/autodl-tmp/jepa_c672/ckpt_s7000.pt"])),
            "pinned",
        )
        self.assertEqual(gc._ckpt_block_reason(**self._args(mtime=9900.0)), "inside_min_age")

    def test_ps_prefix_helpers(self):
        ps = (
            "python /root/JEPA/experiments/e031_tmp/scripts/train.py "
            "--out /root/autodl-tmp/jepa_e031_work/out "
            "--resume /root/autodl-tmp/jepa_e008_ckpts/ckpt_train_s6500.pt"
        )
        prefixes = gc._ps_path_prefixes(ps)
        self.assertTrue(gc._under_ps_prefix("/root/autodl-tmp/jepa_e031_work/out/ckpt.pt", prefixes))
        self.assertTrue(gc._under_ps_prefix("/root/autodl-tmp/jepa_e008_ckpts/ckpt_train_s6500.pt", prefixes))
        self.assertFalse(gc._under_ps_prefix("/root/autodl-tmp/jepa_c672/ckpt.pt", prefixes))

    def test_ps_prefix_drops_container_roots_and_ancestors(self):
        ps = "python train.py --data-root /root/autodl-tmp --out /root/autodl-tmp/jepa_e031_work/out --logdir /root/tf-logs"
        prefixes = gc._ps_path_prefixes(ps)
        self.assertNotIn("/root/autodl-tmp", prefixes)
        self.assertNotIn("/root", prefixes)
        self.assertFalse(gc._under_ps_prefix("/root/autodl-tmp/jepa_c672/ckpt.pt", prefixes))
        self.assertTrue(gc._under_ps_prefix("/root/autodl-tmp/jepa_e031_work/out/ckpt.pt", prefixes))

    def test_active_lease_started_ts_ignores_released_and_other_hosts(self):
        now = time.time()
        future = dt.datetime.fromtimestamp(now + 3600).astimezone().isoformat(timespec="seconds")
        leases = [
            {"host": "westb4090", "started_at": "2026-12-28T07:11:53+08:00", "expires_at": future},
            {
                "host": "westb4090",
                "started_at": "2026-12-28T01:00:00+08:00",
                "expires_at": future,
                "released_at": "2026-12-28T02:00:00+08:00",
            },
            {"host": "other", "started_at": "2026-12-28T03:00:00+08:00", "expires_at": future},
        ]
        ts = gc._active_lease_started_ts(leases, "westb4090")
        self.assertIsNotNone(ts)
        self.assertAlmostEqual(ts, dt.datetime.fromisoformat("2026-12-28T07:11:53+08:00").timestamp(), delta=1.0)


class TestPathFenceAndParser(unittest.TestCase):
    def test_tmp_cache_path_fence(self):
        self.assertEqual(gc.normalize_remote_path("/tmp/torchinductor_root"), "/tmp/torchinductor_root")
        self.assertTrue(gc.is_exact_artifact_path("/tmp/torchinductor_root", directory=True))
        self.assertFalse(gc.is_exact_artifact_path("/tmp/torchinductor_root", directory=False))
        with self.assertRaises(gc.GCError):
            gc.normalize_remote_path("/tmp/other")

    def test_recent_experiment_ckpt_names_synthetic(self):
        old = gc.ROOT
        try:
            with tempfile.TemporaryDirectory() as d:
                exp = Path(d) / "experiments" / "2026-12-28_e999-test" / "scripts"
                exp.mkdir(parents=True)
                (exp / "run.sh").write_text(
                    "BASE_CKPT=/root/autodl-tmp/jepa_e008_ckpts/ckpt_train_s6500.pt\n"
                    "--resume /root/x/old.pt\n",
                    encoding="utf-8",
                )
                raw = Path(d) / "experiments" / "2026-12-28_e999-test" / "raw"
                raw.mkdir(parents=True)
                (raw / "x.json").write_text('{"p": "/root/y/ignored.pt"}', encoding="utf-8")
                gc.ROOT = Path(d)
                names = gc.recent_experiment_ckpt_names(days=1)
                self.assertIn("ckpt_train_s6500.pt", names)
                self.assertIn("old.pt", names)
                self.assertNotIn("ignored.pt", names)
        finally:
            gc.ROOT = old

    def test_parser_sweep_and_reclaim_all_stale(self):
        p = gc.build_parser()
        a = p.parse_args(["sweep", "--host", "h", "--yes"])
        self.assertEqual(a.func, "sweep")
        self.assertTrue(a.yes)
        self.assertEqual(a.ckpt_min_bytes, 256 * 1024 * 1024)
        a2 = p.parse_args(["plan", "--host", "h", "--reclaim-all-stale", "--allow-no-exit-metadata"])
        self.assertTrue(a2.reclaim_all_stale)
        self.assertTrue(a2.allow_no_exit_metadata)


if __name__ == "__main__":
    unittest.main()
