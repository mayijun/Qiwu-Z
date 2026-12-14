"""C281 学习曲线汇总纯函数测试（无 GPU / checkpoint）。"""
from dev.probe_pair_learning_progress import curve_progress


def test_curve_progress_positive_when_loss_falls():
    out = curve_progress([10.0, 8.0, 7.0, 6.0])
    assert out["valid"] is True
    assert out["early_progress"] == 2.0
    assert abs(out["late_progress"] - 3.5) < 1e-9
    assert out["last_progress"] == 4.0
    assert out["monotonic_nonincreasing"] is True


def test_curve_progress_negative_when_loss_rises():
    out = curve_progress([1.0, 1.2, 1.4, 1.6])
    assert out["early_progress"] < 0
    assert out["late_progress"] < 0
    assert out["monotonic_nonincreasing"] is False


def test_curve_progress_rejects_missing_values():
    assert curve_progress([1.0, None, 0.5])["valid"] is False
    assert curve_progress([1.0])["valid"] is False
