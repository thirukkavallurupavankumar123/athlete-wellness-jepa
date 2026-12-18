"""R0 adapter: V2 fold data -> V1 trainer inputs must be bit-identical to experiments/robustness_dev run.load_split."""
import numpy as np
import pytest

from v2 import data as D
from v2.r0.adapter import to_v1_dict


@pytest.mark.parametrize("q", ["2020-Q4", "2021-Q1", "2021-Q2", "2021-Q3"])
def test_adapter_bit_identical_to_v1_split(real_day, q):
    from experiments.robustness_dev import run
    a, b = to_v1_dict(D.load_fold(real_day, D.fold(q)), q), run.load_split(q)
    for k in ("xtr", "xev", "it", "iv", "idtr", "idev", "sd", "ath14"):
        assert np.array_equal(a[k], b[k]), k
    assert a["xtr"].dtype == b["xtr"].dtype == np.float32
    for part in ("train", "ev"):
        for k in ("y_raw", "y_standardized", "target_wellness"):
            assert np.array_equal(getattr(a[part], k), getattr(b[part], k)), (part, k)
        assert np.array_equal(a[part].window_id, np.asarray(b[part].window_id).astype(str))
    for k in ("Btr", "Bev"):
        assert np.array_equal(a[k][:, :7], b[k][:, :7]) and np.array_equal(a[k][:, 14:], b[k][:, 14:])
        assert np.isnan(a[k][:, 7:14]).all()     # persistence unused by the plain/blend readouts
    for k in run.EXPECTED[q]:
        if k != "inner_slice":
            assert a["checks"][k] == run.EXPECTED[q][k], k
    assert a["checks"]["inner_slice"] == run.EXPECTED[q]["inner_slice"]
