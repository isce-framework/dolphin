from __future__ import annotations

import logging
import tempfile
import warnings
from enum import IntEnum
from os import fspath
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from osgeo import gdal
from pyproj import CRS, Transformer
from shapely import from_wkt, geometry, ops, to_geojson

from dolphin import io
from dolphin._types import Bbox, PathOrStr

gdal.UseExceptions()

logger = logging.getLogger("dolphin")


class MaskingError(ValueError):
    """Exception indicating the mask was improperly built, no valid pixels remain."""


class MaskConvention(IntEnum):
    """Enum for masking conventions to indicate the nodata value as 0 or 1.

    In numpy, 1 indicates nodata
    https://numpy.org/doc/stable/reference/maskedarray.generic.html#what-is-a-masked-array

    In SNAPHU (and isce2, and some water masks), the binary mask you pass has the
    opposite convention, where 0s mean the pixel is invalid (nodata).
    """

    ZERO_IS_NODATA = 0
    ONE_IS_NODATA = 1

    # Semantic aliases for the above:
    SNAPHU = 0
    NUMPY = 1

    def get_nodata_value(self) -> int:
        """Return the nodata value for this convention."""
        return int(not self.value)


def combine_mask_files(
    mask_files: Sequence[PathOrStr],
    output_file: PathOrStr,
    dtype: str = "uint8",
    output_convention: MaskConvention = MaskConvention.ZERO_IS_NODATA,
    input_conventions: Sequence[MaskConvention] | None = None,
    combine_method: Literal["any", "all"] = "any",
    raise_on_empty: bool = True,
):
    """Combine multiple mask files into a single mask file.

    All `mask_files` must be the same size and projected on the same grid.

    Parameters
    ----------
    mask_files : list of Path or str
        list of mask files to combine.
    output_file : PathOrStr
        Path to the combined output file.
    dtype : str, optional
        Data type of output file. Default is uint8.
    output_convention : MaskConvention, optional
        Convention to use for output mask. Default is SNAPHU,
        where 0 indicates invalid pixels.
    input_conventions : list of MaskConvention, optional
        Convention to use for each input mask. Default is None,
        where it is assumed all masks use the "0 is invalid" convention.
    combine_method : str, optional, default = 'any', choices = ['any', 'all']
        Logical operation to use to combine masks. Default is 'any',
        which means the output is masked where *any* of the input masks indicated
        a masked pixel (the masked region grows larger).
        If 'all', the only pixels masked are those in which *all* input masks
        indicated a masked pixel (the masked region shrinks).
    raise_on_empty : bool
        If True, raises a `MaskingError` on the creation of a mask file with
        no valid pixels.
        Otherwise, raises a warning.
        Default is True.

    Raises
    ------
    ValueError
        If `input_conventions` passed and is different length as `mask_files`
        If all mask_files are not the same shape

    """
    output_file = Path(output_file)
    xsize, ysize = io.get_raster_xysize(mask_files[0])

    if combine_method not in ["any", "all"]:
        msg = "combine_method must be 'any' or 'all'"
        raise ValueError(msg)

    if input_conventions is None:
        input_conventions = [MaskConvention.ZERO_IS_NODATA] * len(mask_files)
    elif isinstance(input_conventions, MaskConvention):
        input_conventions = [input_conventions] * len(mask_files)

    if len(input_conventions) != len(mask_files):
        msg = (
            f"input_conventions ({len(input_conventions)}) must have the same"
            f" length as mask_files ({len(mask_files)})"
        )
        raise ValueError(msg)

    from dolphin.io._blocks import iter_blocks

    block_shape = (512, 512)

    # Pre-create the output file
    io.write_arr(
        arr=None,
        output_name=output_file,
        like_filename=mask_files[0],
        dtype=dtype,
        nbands=1,
        nodata=None,
    )

    num_valid = 0
    for block in iter_blocks(
        arr_shape=(ysize, xsize),
        block_shape=block_shape,
    ):
        rows = slice(block.row_start, block.row_stop)
        cols = slice(block.col_start, block.col_stop)
        row_stop: int = block.row_stop  # type: ignore[assignment]
        col_stop: int = block.col_stop  # type: ignore[assignment]
        block_rows = row_stop - block.row_start
        block_cols = col_stop - block.col_start

        # Uses the numpy convention (1 = invalid, 0 = valid) for combining logic
        if combine_method == "any":
            mask_total = np.zeros((block_rows, block_cols), dtype=bool)
        else:
            mask_total = np.ones((block_rows, block_cols), dtype=bool)

        for input_convention, mask_file in zip(
            input_conventions, mask_files, strict=False
        ):
            mask = io.load_gdal(mask_file, rows=rows, cols=cols)
            nd = io.get_raster_nodata(mask_file)
            if nd is not None:
                nodata_pixels = np.isnan(mask) if np.isnan(nd) else (mask == nd)
            else:
                nodata_pixels = np.zeros_like(mask, dtype=bool)
            mask = mask.astype(bool)
            # Fill nodata with the convention's "mask" value
            mask[nodata_pixels] = bool(input_convention.value)
            if input_convention != MaskConvention.NUMPY:
                mask = ~mask

            if combine_method == "any":
                np.logical_or(mask_total, mask, out=mask_total)
            elif combine_method == "all":
                np.logical_and(mask_total, mask, out=mask_total)

        num_valid += mask_total.size - mask_total.sum()

        # Convert to output convention
        if output_convention == MaskConvention.SNAPHU:
            mask_total = ~mask_total

        io.write_block(
            mask_total.astype(dtype), output_file, block.row_start, block.col_start
        )

    if num_valid == 0:
        msg = "No valid pixels left in mask"
        if raise_on_empty:
            raise MaskingError(msg)
        else:
            warnings.warn(msg, stacklevel=2)


def load_mask_as_numpy(mask_file: PathOrStr) -> _LazyMask:
    """Load `mask_file` as a lazy block-reading boolean array.

    The returned object supports ``arr[row_slice, col_slice]`` and ``.all()``
    so it can be used anywhere the previous full-array return was used, while
    avoiding loading the entire raster into memory at once.

    The mask file is expected to use 0 for invalid data and 1 for good data.
    The output follows the numpy masking convention where True indicates
    nodata and False indicates valid data (i.e. the values are inverted).

    Parameters
    ----------
    mask_file : PathOrStr
        Path to the mask file.

    Returns
    -------
    _LazyMask
        A lazy array-like where True values indicate nodata (invalid) pixels
        and False values indicate valid data pixels.

    """
    return _LazyMask(mask_file)


class _LazyMask:
    """Lazy raster reader for boolean masks.

    Reads blocks on demand via ``__getitem__``, avoiding full-array allocation.
    Supports the ``[row_slice, col_slice]`` and ``.all()`` interface that
    callers of :func:`load_mask_as_numpy` rely on.
    """

    def __init__(self, filename: PathOrStr):
        self.filename = filename
        self._reader = io.RasterReader.from_file(filename)
        self.shape = self._reader.shape

    def __getitem__(self, key):
        rows, cols = key
        # Delegate to RasterReader which uses rasterio.windows.Window.from_slices
        # and handles open-ended slices, nodata detection, and masking consistently.
        block = self._reader[rows, cols]
        # Convention: 0=invalid → True (nodata), non-zero=valid → False
        # RasterReader returns np.ma.MaskedArray when nodata is set;
        # fill masked (nodata) pixels with 0 so they become True after inversion.
        if isinstance(block, np.ma.MaskedArray):
            return ~block.filled(0).astype(bool)
        return ~block.astype(bool)

    def __array__(self, dtype=None):
        """Materialize the full mask as a numpy array."""
        arr = self[slice(None), slice(None)]
        if dtype is not None:
            arr = arr.astype(dtype)
        return arr

    def all(self):
        """Check if all pixels are masked (nodata)."""
        from dolphin.io._blocks import iter_blocks

        for block in iter_blocks(arr_shape=self.shape, block_shape=(512, 512)):
            chunk = self[
                slice(block.row_start, block.row_stop),
                slice(block.col_start, block.col_stop),
            ]
            if not chunk.all():
                return False
        return True


def create_bounds_mask(
    bounds: Bbox | tuple[float, float, float, float] | None,
    bounds_wkt: str | None,
    output_filename: PathOrStr,
    like_filename: PathOrStr,
    bounds_epsg: int = 4326,
    overwrite: bool = False,
) -> None:
    """Create a boolean raster mask where 1 is inside the given bounds and 0 is outside.

    Parameters
    ----------
    bounds : tuple, optional
        (min x, min y, max x, max y) of the area of interest
    bounds_wkt : tuple, optional
        Well known text (WKT) string describing Polygon of the area of interest.
        Alternative to bounds. Cannot pass both bounds and bounds_wkt.
    like_filename : Filename
        Reference file to copy the shape, extent, and projection.
    output_filename : Filename
        Output filename for the mask
    bounds_epsg : int, optional
        EPSG code of the coordinate system of the bounds.
        Default is 4326 (lat/lon coordinates for the bounds).
    overwrite : bool, optional
        Overwrite the output file if it already exists, by default False

    Raises
    ------
    ValueError
        If neither bounds nor bounds_wkt, or both bounds and bounds_wkt, is passed.

    """
    if bounds is None and bounds_wkt is None:
        raise ValueError("Must pass either `bounds` or `bounds_wkt`")
    if bounds is not None and bounds_wkt is not None:
        raise ValueError("Cannot pass both `bounds` and `bounds_wkt`")

    if Path(output_filename).exists():
        if not overwrite:
            logger.info(f"Skipping {output_filename} since it already exists.")
            return
        else:
            logger.info(f"Overwriting {output_filename} since overwrite=True.")
            Path(output_filename).unlink()

    # Create a polygon from the bounds or wkt
    bounds_poly = geometry.box(*bounds) if bounds is not None else from_wkt(bounds_wkt)

    # Geojson default is 4326, so we need it in that system
    # Transform bounds if necessary
    if bounds_epsg != 4326:
        # Pass the Pyproj transformer to `shapely.ops.transform`
        transformer = Transformer.from_crs(
            CRS.from_epsg(bounds_epsg), 4326, always_xy=True
        )
        bounds_poly_lonlat = ops.transform(transformer.transform, bounds_poly)
    else:
        bounds_poly_lonlat = bounds_poly

    logger.info(f"Creating mask for bounds {bounds_poly_lonlat}")

    # Create the output raster
    io.write_arr(
        arr=None,
        output_name=output_filename,
        dtype=bool,
        nbands=1,
        like_filename=like_filename,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        temp_vector_file = Path(tmpdir) / "temp.geojson"
        with open(temp_vector_file, "w") as f:
            f.write(to_geojson(bounds_poly_lonlat))

        # Open the input vector file
        src_ds = gdal.OpenEx(fspath(temp_vector_file), gdal.OF_VECTOR)
        dst_ds = gdal.Open(fspath(output_filename), gdal.GA_Update)

        # Now burn in the union of all polygons
        gdal.Rasterize(dst_ds, src_ds, burnValues=[1])
        src_ds = dst_ds = None

    logger.info(f"Created {output_filename}")


def mask_nodata_in_bands(
    stack_file: PathOrStr,
    band_indexes: Sequence[int],
    mask_file: PathOrStr,
    chunk_rows: int = 512,
) -> None:
    """Set `mask_file` to 0 (invalid) where any of the given bands is 0 or NaN.

    Used to bring the nodata footprint of the compressed SLCs into the mask, since
    the polygon-based nodata mask is only built from the real SLCs.
    The mask is modified in place, in row strips, and only where it is currently
    valid, so running it more than once is harmless.

    Parameters
    ----------
    stack_file : PathOrStr
        Raster (e.g. the SLC stack VRT) on the same grid as `mask_file`.
    band_indexes : Sequence[int]
        1-based band numbers of `stack_file` to check.
    mask_file : PathOrStr
        Mask to update (uint8, 0 is nodata).
    chunk_rows : int
        Number of rows to read at a time.

    """
    if not band_indexes:
        return
    src_ds = gdal.Open(fspath(stack_file))
    mask_ds = gdal.Open(fspath(mask_file), gdal.GA_Update)
    xsize, ysize = mask_ds.RasterXSize, mask_ds.RasterYSize
    if (src_ds.RasterXSize, src_ds.RasterYSize) != (xsize, ysize):
        msg = f"{stack_file} and {mask_file} are not the same shape"
        raise ValueError(msg)
    mask_band = mask_ds.GetRasterBand(1)
    bands = [src_ds.GetRasterBand(int(i)) for i in band_indexes]

    n_newly_masked = 0
    for row in range(0, ysize, chunk_rows):
        nrows = min(chunk_rows, ysize - row)
        cur_mask = mask_band.ReadAsArray(0, row, xsize, nrows)
        valid = cur_mask != 0
        if not valid.any():
            continue
        bad = np.zeros(valid.shape, dtype=bool)
        for b in bands:
            arr = b.ReadAsArray(0, row, xsize, nrows)
            bad |= (arr == 0) | np.isnan(arr)
        bad &= valid
        if bad.any():
            cur_mask[bad] = 0
            mask_band.WriteArray(cur_mask, 0, row)
            n_newly_masked += int(bad.sum())
    mask_band.FlushCache()
    src_ds = mask_ds = None
    logger.info(
        f"Masked {n_newly_masked} more pixels in {mask_file} from nodata/NaN in"
        f" {len(band_indexes)} compressed SLC band(s)"
    )


# Name of the mask made once for the whole stack, in the top-level work directory
STACK_NODATA_MASK_NAME = "stack_nodata_mask.tif"


def create_stack_nodata_mask(
    stack_file: PathOrStr,
    output_file: PathOrStr,
    band_indexes: Sequence[int] | None = None,
    source_key: str | None = None,
    chunk_rows: int = 512,
) -> Path:
    """Write a mask which is valid only where every band of `stack_file` has data.

    A pixel is invalid (0) if it is 0 or NaN in any of the bands, so the mask is the
    intersection of the footprints of all the inputs. It is made once, in row
    strips, and meant to be reused by every later step of a workflow (phase linking,
    PS selection, compressed SLCs, ...) instead of being recomputed by each.

    An existing `output_file` is reused if it was made from the same `source_key`.

    Parameters
    ----------
    stack_file : PathOrStr
        Raster (e.g. the SLC stack VRT) to read the footprints from.
    output_file : PathOrStr
        Path of the uint8 GeoTIFF to write (1 valid, 0 nodata), on the grid of
        `stack_file`.
    band_indexes : Sequence[int], optional
        1-based band numbers of `stack_file` to use. Default is all of them.
    source_key : str, optional
        String identifying the inputs (e.g. their file names), stored in the output
        metadata. If an existing `output_file` has a different key it is rebuilt.
    chunk_rows : int
        Number of rows to read at a time.

    Returns
    -------
    Path
        `output_file`

    """
    output_file = Path(output_file)
    if output_file.exists():
        ds = gdal.Open(fspath(output_file))
        existing_key = ds.GetMetadataItem("SOURCE_KEY") if ds is not None else None
        ds = None
        if existing_key == source_key:
            logger.info(f"Reusing existing nodata mask {output_file}")
            return output_file
        logger.info(f"{output_file} was made from other inputs: making it again")

    src_ds = gdal.Open(fspath(stack_file))
    xsize, ysize = src_ds.RasterXSize, src_ds.RasterYSize
    if band_indexes is None:
        band_indexes = range(1, src_ds.RasterCount + 1)
    bands = [src_ds.GetRasterBand(int(i)) for i in band_indexes]

    # Write to a temporary name so an interrupted run is not mistaken for a mask
    tmp_file = output_file.with_name(f".{output_file.name}.tmp")
    tmp_file.unlink(missing_ok=True)
    dst_ds = gdal.GetDriverByName("GTiff").Create(
        fspath(tmp_file),
        xsize,
        ysize,
        1,
        gdal.GDT_Byte,
        options=[
            "COMPRESS=LZW",
            "TILED=YES",
            "BLOCKXSIZE=256",
            "BLOCKYSIZE=256",
            "BIGTIFF=IF_SAFER",
        ],
    )
    dst_ds.SetGeoTransform(src_ds.GetGeoTransform())
    dst_ds.SetProjection(src_ds.GetProjection())
    dst_band = dst_ds.GetRasterBand(1)
    for row in range(0, ysize, chunk_rows):
        nrows = min(chunk_rows, ysize - row)
        valid = np.ones((nrows, xsize), dtype=bool)
        for b in bands:
            arr = b.ReadAsArray(0, row, xsize, nrows)
            valid &= (arr != 0) & ~np.isnan(arr)
        dst_band.WriteArray(valid.astype(np.uint8), 0, row)
    if source_key is not None:
        dst_ds.SetMetadataItem("SOURCE_KEY", source_key)
    dst_band.FlushCache()
    src_ds = dst_ds = None
    tmp_file.replace(output_file)
    logger.info(f"Created nodata mask {output_file} from {len(bands)} band(s)")
    return output_file
