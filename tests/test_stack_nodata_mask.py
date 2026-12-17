"""The nodata mask of a stack is made once, and reused."""

import numpy as np
import pytest
from osgeo import gdal

from dolphin import masking
from dolphin.workflows.wrapped_phase import _get_mask


def _write_stack(tmp_path, arrays):
    files = []
    for i, arr in enumerate(arrays):
        f = tmp_path / f"slc_{i}.tif"
        ds = gdal.GetDriverByName("GTiff").Create(
            str(f), arr.shape[1], arr.shape[0], 1, gdal.GDT_CFloat32
        )
        ds.SetGeoTransform((0, 5, 0, 0, 0, -5))
        ds.GetRasterBand(1).WriteArray(arr)
        ds = None
        files.append(f)
    vrt = tmp_path / "stack.vrt"
    gdal.BuildVRT(str(vrt), [str(f) for f in files], separate=True)
    return vrt


@pytest.fixture
def stack(tmp_path):
    a = np.ones((20, 30), dtype=np.complex64)
    b = a.copy()
    a[:, :3] = 0  # not covered by the first date
    b[:2, :] = np.nan  # not covered by the second date
    return _write_stack(tmp_path, [a, b]), a, b


def test_mask_is_the_intersection_of_the_footprints(tmp_path, stack):
    vrt, a, b = stack
    out = masking.create_stack_nodata_mask(vrt, tmp_path / "mask.tif")
    mask = gdal.Open(str(out)).ReadAsArray()
    expected = (a != 0) & ~np.isnan(b) & (b != 0)
    np.testing.assert_array_equal(mask.astype(bool), expected)
    assert not mask[:, :3].any()
    assert not mask[:2].any()
    assert mask[2:, 3:].all()


def test_existing_mask_is_reused_only_for_the_same_inputs(tmp_path, stack):
    vrt, _, _ = stack
    out = tmp_path / "mask.tif"
    masking.create_stack_nodata_mask(vrt, out, source_key="a|b")
    mtime = out.stat().st_mtime_ns
    masking.create_stack_nodata_mask(vrt, out, source_key="a|b")
    assert out.stat().st_mtime_ns == mtime  # reused
    masking.create_stack_nodata_mask(vrt, out, source_key="a|b|c")
    assert out.stat().st_mtime_ns != mtime  # other inputs: made again


def test_no_partial_file_left(tmp_path, stack):
    vrt, _, _ = stack
    masking.create_stack_nodata_mask(vrt, tmp_path / "mask.tif")
    assert [p.name for p in tmp_path.glob(".*.tmp")] == []


def test_get_mask_uses_the_given_mask_without_scanning_the_stack(
    tmp_path, stack, monkeypatch
):
    vrt, _, _ = stack
    shared = masking.create_stack_nodata_mask(vrt, tmp_path / "shared.tif")

    def fail(*args, **kwargs):
        raise AssertionError("must not be called when a nodata mask is given")

    monkeypatch.setattr(masking, "mask_nodata_in_bands", fail)
    monkeypatch.setattr("dolphin.workflows.wrapped_phase.make_nodata_mask", fail)
    work = tmp_path / "work"
    work.mkdir()
    out = _get_mask(
        output_dir=work,
        output_bounds=None,
        output_bounds_wkt=None,
        output_bounds_epsg=None,
        like_filename=vrt,
        layover_shadow_mask=None,
        cslc_file_list=[],
        nodata_mask_file=shared,
        stack_file=vrt,
        compressed_band_indexes=[1, 2],
    )
    assert out is not None
    np.testing.assert_array_equal(
        gdal.Open(str(out)).ReadAsArray(), gdal.Open(str(shared)).ReadAsArray()
    )
    assert not (work / "nodata_mask.tif").exists()


def test_get_mask_ignores_a_mask_of_another_size(tmp_path, stack):
    vrt, _, _ = stack
    small = tmp_path / "small.tif"
    ds = gdal.GetDriverByName("GTiff").Create(str(small), 4, 4, 1, gdal.GDT_Byte)
    ds.GetRasterBand(1).WriteArray(np.ones((4, 4), dtype=np.uint8))
    ds = None
    work = tmp_path / "work"
    work.mkdir()
    # Falls back to making one for this stack (here: only the stack scan applies)
    out = _get_mask(
        output_dir=work,
        output_bounds=None,
        output_bounds_wkt=None,
        output_bounds_epsg=None,
        like_filename=vrt,
        layover_shadow_mask=None,
        cslc_file_list=[],
        nodata_mask_file=small,
        stack_file=vrt,
        compressed_band_indexes=[1, 2],
    )
    assert out is None or gdal.Open(str(out)).RasterXSize == 30
