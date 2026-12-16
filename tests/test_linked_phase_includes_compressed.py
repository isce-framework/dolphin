"""The phase-linked outputs include the compressed SLCs' reference dates."""

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from dolphin.stack import CompressedSlcPlan, MiniStackPlanner
from dolphin.workflows.config import InterferogramNetwork
from dolphin.workflows.single import _name_crlbs, _name_slcs, _output_indexes
from dolphin.workflows.wrapped_phase import create_ifgs

D0 = datetime(2019, 8, 13)
STEP = timedelta(days=6)


def _d(i):
    return D0 + i * STEP


def _real(i):
    return f"{_d(i):%Y%m%d}.h5"


def _comp(ref_i, start_i=0, end_i=None):
    end_i = ref_i if end_i is None else end_i
    return f"compressed_{_d(ref_i):%Y%m%d}_{_d(start_i):%Y%m%d}_{_d(end_i):%Y%m%d}.h5"


def _dates(f):
    stem = Path(f).stem.replace("compressed_", "")
    return [datetime.strptime(p, "%Y%m%d") for p in stem.split("_")]


def _ministack(files, **kw):
    planner = MiniStackPlanner(
        file_list=files,
        dates=[_dates(f) for f in files],
        is_compressed=["compressed" in f for f in files],
        output_folder=Path("out"),
        compressed_slc_plan=CompressedSlcPlan.ALWAYS_FIRST,
        **kw,
    )
    (ms,) = planner.plan(100)
    return ms


def test_outputs_include_the_compressed_reference_date():
    ms = _ministack([_comp(5, 0, 5), *(_real(i) for i in range(6, 10))])
    names = _name_slcs(ms)
    assert names == [f"{_d(i):%Y%m%d}.slc.tif" for i in range(5, 10)]
    assert _name_crlbs(ms)[0] == f"crlb_{_d(5):%Y%m%d}.tif"
    assert _output_indexes(ms) == [0, 1, 2, 3, 4]
    # ... while the new compressed SLC still only uses the real SLCs
    assert ms.first_real_slc_idx == 1


def test_compressed_slcs_with_the_same_reference_date_are_output_once():
    ms = _ministack(
        [_comp(0, 0, 5), _comp(0, 6, 9), *(_real(i) for i in range(10, 13))]
    )
    names = _name_slcs(ms)
    assert len(names) == len(set(names))
    assert names.count(f"{_d(0):%Y%m%d}.slc.tif") == 1


def _phase_linked(tmp_path, idxs):
    out = []
    for i in idxs:
        p = tmp_path / f"{_d(i):%Y%m%d}.slc.tif"
        p.touch()
        out.append(p)
    return out


@pytest.mark.parametrize("ref", [2, 5, 8, 13])
@pytest.mark.parametrize("bw", [1, 2, 3])
def test_max_bandwidth_uses_all_dates(tmp_path, ref, bw):
    idxs = list(range(ref, 15))  # compressed reference date through the last
    pl = _phase_linked(tmp_path, idxs)
    net = InterferogramNetwork(max_bandwidth=bw)
    net._directory = tmp_path / "ifgs"
    got = {p.name for p in create_ifgs(net, pl, True, _d(ref), dry_run=True)}
    n = len(idxs)
    want = {
        f"{_d(idxs[i]):%Y%m%d}_{_d(idxs[j]):%Y%m%d}.int.vrt"
        for i in range(n)
        for j in range(i + 1, min(i + bw, n - 1) + 1)
    }
    assert got == want


@pytest.mark.parametrize("ref", [11, 12, 13])
def test_manual_nearest_3_includes_the_compressed_date(tmp_path, ref):
    idxs = list(range(8, 15))
    pl = _phase_linked(tmp_path, idxs)
    indexes = [(-2, -1), (-3, -1), (-4, -1), (-3, -2), (-4, -2), (-4, -3)]
    net = InterferogramNetwork(indexes=indexes)
    net._directory = tmp_path / "ifgs"
    got = {p.name for p in create_ifgs(net, pl, True, _d(ref), dry_run=True)}
    win = [_d(i) for i in idxs[-4:]]
    want = {
        f"{a:%Y%m%d}_{b:%Y%m%d}.int.vrt"
        for k, a in enumerate(win)
        for b in win[k + 1 :]
    }
    assert got == want
    # every window date, including the compressed reference date, is a node
    assert any(f"{_d(ref):%Y%m%d}" in n for n in got) == (_d(ref) in win)
