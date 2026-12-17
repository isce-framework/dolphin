from __future__ import annotations

import datetime
import logging
import time
from pathlib import Path
from typing import NamedTuple, Optional, Sequence, cast

from opera_utils import get_dates, make_nodata_mask

from dolphin import Bbox, Filename, interferogram, masking, ps
from dolphin._log import log_runtime, setup_logging
from dolphin.io import VRTStack
from dolphin.utils import get_nearest_date_idx
from dolphin.workflows import UnwrapMethod

from . import InterferogramNetwork, sequential
from .config import DisplacementWorkflow

logger = logging.getLogger("dolphin")


class WrappedPhaseOutput(NamedTuple):
    """Output files of the wrapped_phase workflow.

    Attributes
    ----------
    ifg_file_list : list[Path]
        list of Paths to virtual interferograms created.
    crlb_files : list[Path]
        Paths to the output Cramer Rao Lower Bound (CRLB) files.
    closure_phase_files : list[Path]
        Paths to the output closure phase files.
    comp_slc_file_list : list[Path]
        Paths to the compressed SLC files created from each ministack.
    temp_coh_files : list[Path]
        Paths to temporal coherence files created.
        In the case of a single phase linking step, this is from one phase linking step.
        In the case of sequential phase linking, this from each ministack, and one
        average of all ministacks.
    ps_looked_file : Path
        The multilooked boolean persistent scatterer file.
    amp_disp_looked_file : Path
        The multilooked amplitude dispersion file.
    shp_count_files : list[Path]
        Paths to the created SHP counts files.
        In the case of a single phase linking step, this is from one phase linking step.
        In the case of sequential phase linking, this from each ministack, and one
        average of all ministacks.
    similarity_files : list[Path]
        Paths to phase similarity files.
        In the case of a single phase linking step, this is from one phase linking step.
        In the case of sequential phase linking, this from each ministack, and one
        average of all ministacks.

    """

    ifg_file_list: list[Path]
    crlb_files: list[Path]
    closure_phase_files: list[Path]
    comp_slc_file_list: list[Path]
    temp_coh_files: list[Path]
    ps_looked_file: Path
    amp_disp_looked_file: Path
    shp_count_files: list[Path]
    similarity_files: list[Path]


@log_runtime
def run(
    cfg: DisplacementWorkflow,
    debug: bool = False,
    max_workers: int = 1,
    raise_on_empty: bool = True,
    tqdm_kwargs=None,
) -> WrappedPhaseOutput:
    """Run the displacement workflow on a stack of SLCs.

    Parameters
    ----------
    cfg : DisplacementWorkflow
        [`DisplacementWorkflow`][dolphin.workflows.config.DisplacementWorkflow] object
        for controlling the workflow.
    debug : bool, optional
        Enable debug logging, by default False.
    max_workers : int, optional
        Number of workers to use to process blocks during phase linking, by default 1.
    raise_on_empty : bool
        If True, raises a `MaskingError` on the creation of a mask file with
        no valid pixels.
        Otherwise, raises a warning.
        Default is True.
    tqdm_kwargs : dict, optional
        dict of arguments to pass to `tqdm` (e.g. `position=n` for n parallel bars)
        See https://tqdm.github.io/docs/tqdm/#tqdm-objects for all options.

    Returns
    -------
    WrappedPhaseOutput
        [`WrappedPhaseOutput`][dolphin.workflows.wrapped_phase.WrappedPhaseOutput]
        object containing the output files of the wrapped phase workflow.

    """
    t0 = time.perf_counter()
    setup_logging(debug=debug, filename=cfg.log_file)
    if tqdm_kwargs is None:
        tqdm_kwargs = {}
    work_dir = cfg.work_directory
    logger.info("Running wrapped phase estimation in %s", work_dir)

    input_file_list = cfg.cslc_file_list

    # #############################################
    # Make a VRT pointing to the input SLC files
    # #############################################
    subdataset = cfg.input_options.subdataset
    vrt_stack = VRTStack(
        input_file_list,
        subdataset=subdataset,
        outfile=cfg.work_directory / "slc_stack.vrt",
    )

    # Mark any files beginning with "compressed" as compressed
    is_compressed = ["compressed" in str(f).lower() for f in input_file_list]

    non_compressed_slcs = [
        f
        for f, is_comp in zip(input_file_list, is_compressed, strict=False)
        if not is_comp
    ]
    layover_shadow_mask = (
        cfg.layover_shadow_mask_files[0] if cfg.layover_shadow_mask_files else None
    )
    # Create a mask file from input bounding polygons and/or specified output bounds
    mask_filename = _get_mask(
        output_dir=cfg.work_directory,
        output_bounds=cfg.output_options.bounds,
        output_bounds_wkt=cfg.output_options.bounds_wkt,
        output_bounds_epsg=cfg.output_options.bounds_epsg,
        like_filename=vrt_stack.outfile,
        layover_shadow_mask=layover_shadow_mask,
        cslc_file_list=non_compressed_slcs,
        subdataset=subdataset,
        raise_on_empty=raise_on_empty,
        # A mask made once for the whole stack, in the directory above this block's
        nodata_mask_file=_find_stack_nodata_mask(cfg.work_directory.parent),
        stack_file=vrt_stack.outfile,
        # Intersect the footprints of all the inputs (real and compressed SLCs)
        compressed_band_indexes=list(range(1, len(input_file_list) + 1)),
    )

    nodata_mask = masking.load_mask_as_numpy(mask_filename) if mask_filename else None
    # ###############
    # PS selection
    # ###############
    ps_output = cfg.ps_options._output_file
    ps_output.parent.mkdir(parents=True, exist_ok=True)
    if ps_output.exists():
        logger.info(f"Skipping making existing PS file {ps_output}")
    else:
        logger.info(f"Creating persistent scatterer file {ps_output}")
        try:
            existing_amp: Optional[Path] = cfg.amplitude_mean_files[0]
            existing_disp: Optional[Path] = cfg.amplitude_dispersion_files[0]
        except IndexError:
            existing_amp = existing_disp = None

        kwargs = tqdm_kwargs | {"desc": f"PS ({ps_output.parent})"}
        ps.create_ps(
            reader=vrt_stack,
            like_filename=vrt_stack.outfile,
            output_file=ps_output,
            output_amp_mean_file=cfg.ps_options._amp_mean_file,
            output_amp_dispersion_file=cfg.ps_options._amp_dispersion_file,
            amp_dispersion_threshold=cfg.ps_options.amp_dispersion_threshold,
            existing_amp_dispersion_file=existing_disp,
            nodata_mask=nodata_mask,
            existing_amp_mean_file=existing_amp,
            block_shape=cfg.worker_settings.block_shape,
            **kwargs,
        )

    # Save a looked version of the PS mask too
    strides_dict = cfg.output_options.strides.model_dump()
    ps_looked_file, amp_disp_looked_file = ps.multilook_ps_files(
        strides=strides_dict,
        ps_mask_file=cfg.ps_options._output_file,
        amp_dispersion_file=cfg.ps_options._amp_dispersion_file,
    )

    # #########################
    # phase linking/EVD step
    # #########################
    pl_path = cfg.phase_linking._directory
    pl_path.mkdir(parents=True, exist_ok=True)

    input_dates = _get_input_dates(
        input_file_list, is_compressed, cfg.input_options.cslc_date_fmt
    )

    extra_reference_date = cfg.output_options.extra_reference_date
    if extra_reference_date:
        new_compressed_slc_reference_idx = get_nearest_date_idx(
            [date_tup[0] for date_tup in input_dates], extra_reference_date
        )
    else:
        new_compressed_slc_reference_idx = None

    phase_linked_slcs = sorted(pl_path.glob("2*.tif"))
    if len(phase_linked_slcs) > 0:
        logger.info(f"Skipping EVD step, {len(phase_linked_slcs)} files already exist")
        comp_slc_list = sorted(pl_path.glob("compressed*tif"))
        temp_coh_files = sorted(pl_path.glob("temporal_coherence*tif"))
        shp_count_files = sorted(pl_path.glob("shp_count*tif"))
        similarity_files = sorted(pl_path.glob("*similarity*tif"))
        crlb_files = sorted(pl_path.rglob("crlb*tif"))
        closure_phase_files = sorted(pl_path.rglob("closure_phase*tif"))
    else:
        logger.info(f"Running sequential EMI step in {pl_path}")
        kwargs = tqdm_kwargs | {"desc": f"Phase linking ({pl_path})"}

        # Figure out if we should compute phase similarity based on single-ref,
        # or using nearest-3 interferograms
        is_single_ref = _is_single_reference_network(
            cfg.interferogram_network, cfg.unwrap_options.unwrap_method
        )
        similarity_nearest_n = None if is_single_ref else 3

        # TODO: Need a good way to store the nslc attribute in the PS file...
        # If we pre-compute it from some big stack, we need to use that for SHP
        # finding, not use the size of `slc_vrt_file`
        shp_nslc = None
        (
            phase_linked_slcs,
            crlb_files,
            closure_phase_files,
            comp_slc_list,
            temp_coh_files,
            shp_count_files,
            similarity_files,
        ) = sequential.run_wrapped_phase_sequential(
            slc_vrt_stack=vrt_stack,
            output_folder=pl_path,
            ministack_size=cfg.phase_linking.ministack_size,
            output_reference_idx=cfg.phase_linking.output_reference_idx,
            new_compressed_reference_idx=new_compressed_slc_reference_idx,
            half_window=cfg.phase_linking.half_window.model_dump(),
            strides=strides_dict,
            use_evd=cfg.phase_linking.use_evd,
            beta=cfg.phase_linking.beta,
            zero_correlation_threshold=cfg.phase_linking.zero_correlation_threshold,
            mask_file=mask_filename,
            ps_mask_file=ps_output,
            amp_mean_file=cfg.ps_options._amp_mean_file,
            amp_dispersion_file=cfg.ps_options._amp_dispersion_file,
            shp_method=cfg.phase_linking.shp_method,
            shp_alpha=cfg.phase_linking.shp_alpha,
            shp_nslc=shp_nslc,
            baseline_lag=cfg.phase_linking.baseline_lag,
            compressed_slc_plan=cfg.phase_linking.compressed_slc_plan,
            max_num_compressed=cfg.phase_linking.max_num_compressed,
            similarity_nearest_n=similarity_nearest_n,
            cslc_date_fmt=cfg.input_options.cslc_date_fmt,
            write_crlb=cfg.phase_linking.write_crlb,
            write_closure_phase=cfg.phase_linking.write_closure_phase,
            block_shape=cfg.worker_settings.block_shape,
            max_workers=max_workers,
            **kwargs,
        )
    # Dump the used options for JSON parsing
    logger.info(
        "wrapped_phase complete",
        extra={
            "elapsed": time.perf_counter() - t0,
            "phase_linking_options": cfg.phase_linking.model_dump(mode="json"),
        },
    )

    # ###################################################
    # Form interferograms from estimated wrapped phase
    # ###################################################

    ifg_network = cfg.interferogram_network
    existing_ifgs = list(ifg_network._directory.glob("*.int.vrt"))
    if len(existing_ifgs) > 0:
        logger.info(f"Skipping interferogram step, {len(existing_ifgs)} exists")
        return WrappedPhaseOutput(
            existing_ifgs,
            crlb_files,
            closure_phase_files,
            comp_slc_list,
            temp_coh_files,
            ps_looked_file,
            amp_disp_looked_file,
            shp_count_files,
            similarity_files,
        )

    logger.info(f"Creating virtual interferograms from {len(phase_linked_slcs)} files")
    # The reference is the last compressed SLC. The input files are sorted by date, so
    # (e.g. in forward mode) a compressed SLC may fall between real SLCs: we cannot
    # assume the compressed SLCs are the first `sum(is_compressed)` files.
    last_compressed_idx = max(
        (i for i, is_comp in enumerate(is_compressed) if is_comp), default=0
    )
    ref_idx = cfg.phase_linking.output_reference_idx or last_compressed_idx

    def base_phase_date(filename):
        """Get the base phase of either real of compressed slcs."""
        return get_dates(filename, fmt=cfg.input_options.cslc_date_fmt)[0]

    # `ref_idx` counts compressed SLCs first, as the ministack does, not the
    # date-sorted input list.
    _compressed = [f for f, c in zip(input_file_list, is_compressed, strict=False) if c]
    if _compressed and ref_idx < len(_compressed):
        reference_date = base_phase_date(_compressed[ref_idx])
    else:
        reference_date = [base_phase_date(f) for f in input_file_list][ref_idx]

    # TODO: remove this bad back to get around spurt's required input
    # Reading direct nearest-3 ifgs is not working due to some slicing problem
    # so we need to just give it single reference ifgs, all referenced to the beginning
    # of the stack
    # For spurt / networks of unwrapping, we ignore this this "changeover" date
    # It will get applied in the `timeseries/` step
    is_using_spurt = cfg.unwrap_options.unwrap_method == UnwrapMethod.SPURT
    # Same thing for nearest-N interferograms: we just form then normally, then
    # do a final, post-timeseries re-reference.
    is_using_short_baseline_ifgs = cfg.interferogram_network.max_bandwidth is not None

    if is_using_spurt or is_using_short_baseline_ifgs:
        extra_reference_date = None
    else:
        extra_reference_date = cfg.output_options.extra_reference_date

    ifg_file_list: list[Path] = []
    ifg_file_list = create_ifgs(
        interferogram_network=ifg_network,
        phase_linked_slcs=phase_linked_slcs,
        contained_compressed_slcs=any(is_compressed),
        reference_date=reference_date,
        extra_reference_date=extra_reference_date,
        file_date_fmt=cfg.input_options.cslc_date_fmt,
    )
    return WrappedPhaseOutput(
        ifg_file_list,
        crlb_files,
        closure_phase_files,
        comp_slc_list,
        temp_coh_files,
        ps_looked_file,
        amp_disp_looked_file,
        shp_count_files,
        similarity_files,
    )


def create_ifgs(
    interferogram_network: InterferogramNetwork,
    phase_linked_slcs: Sequence[Path],
    contained_compressed_slcs: bool,
    reference_date: datetime.datetime,
    extra_reference_date: datetime.datetime | None = None,
    dry_run: bool = False,
    file_date_fmt: str = "%Y%m%d",
) -> list[Path]:
    """Create the list of interferograms for the `phase_linked_slcs`.

    Parameters
    ----------
    interferogram_network : InterferogramNetwork
        Parameters to determine which ifgs to form.
    phase_linked_slcs : Sequence[Path]
        Paths to phase linked SLCs.
    contained_compressed_slcs : bool
        Flag indicating that the inputs to phase linking contained compressed SLCs.
        Needed because the network must be handled differently if we started with
        compressed SLCs.
    reference_date : datetime.datetime
        Date/datetime of the "base phase" for the `phase_linked_slcs`
    extra_reference_date : datetime.datetime, optional
        If provided, makes another set of interferograms referenced to this
        for all dates later than it.
    dry_run : bool
        Flag indicating that the ifgs should not be written to disk.
        Default = False (ifgs will be created).
    file_date_fmt : str, optional
        The format string to use when parsing the dates from the file names.
        Default is "%Y%m%d".

    Returns
    -------
    list[Path]
        List of output VRTInterferograms

    Raises
    ------
    ValueError
        If invalid parameters are passed which lead to 0 interferograms being formed
    NotImplementedError
        Currently raised for max-temporal-baseline networks when
        `contained_compressed_slcs` is True

    """
    ifg_dir = interferogram_network._directory
    if not dry_run:
        ifg_dir.mkdir(parents=True, exist_ok=True)

    ifg_file_list: list[Path] = []

    secondary_dates = [get_dates(f, fmt=file_date_fmt)[0] for f in phase_linked_slcs]
    # TODO: if we manually set an ifg network (i.e. not rely on spurt),
    # we may still want to just pass it right to `Network`
    # The phase-linked outputs include the reference date of the compressed SLCs
    # (see `run_wrapped_phase_single`), so those are ordinary dates in the network
    reference_in_outputs = _as_date(reference_date) in {
        _as_date(d) for d in secondary_dates
    }
    if extra_reference_date is None and (
        not contained_compressed_slcs
        or (reference_in_outputs and interferogram_network.reference_idx is None)
    ):
        # When there are no compressed SLCs/extra reference, or the compressed
        # reference date is already one of the outputs,
        # we can directly pass options to `Network` and get the ifg list
        network = interferogram.Network(
            slc_list=phase_linked_slcs,
            reference_idx=interferogram_network.reference_idx,
            max_bandwidth=interferogram_network.max_bandwidth,
            max_temporal_baseline=interferogram_network.max_temporal_baseline,
            indexes=interferogram_network.indexes,
            outdir=ifg_dir,
            # The dates come from the names of phase_linked_slcs
            dates=secondary_dates,
            write=not dry_run,
            verify_slcs=not dry_run,
            date_format=file_date_fmt,
        )
        if len(network.ifg_list) == 0:
            msg = "No interferograms were created"
            raise ValueError(msg)
        ifg_file_list = [ifg.path for ifg in network.ifg_list]  # type: ignore[misc]
        assert all(p is not None for p in ifg_file_list)

        return ifg_file_list

    # When we started with compressed SLCs, we need to do some extra work to get the
    # interferograms we want.
    # The total SLC phases we have to work with are
    # 1. reference date (might be before any dates in the filenames)
    # 2. the secondary of all phase-linked SLCs (which are the names of the files)
    if extra_reference_date is None:
        # To get the ifgs from the reference date to secondary(conj), this means
        # a `.conj()` on the phase-linked SLCs (currently `day1.conj() * day2`)
        single_ref_ifgs = [
            interferogram.convert_pl_to_ifg(
                f,
                reference_date=reference_date,
                output_dir=ifg_dir,
                dry_run=dry_run,
                date_format=file_date_fmt,
            )
            for f in phase_linked_slcs
        ]
    else:
        manual_reference_idx = get_nearest_date_idx(
            secondary_dates, extra_reference_date
        )
        # The first part simply takes a `.conj()` of the phase linking outputs
        single_ref_ifgs = [
            interferogram.convert_pl_to_ifg(
                f,
                reference_date=reference_date,  # this is the `phase_linking.output_idx`
                output_dir=ifg_dir,
                dry_run=dry_run,
                date_format=file_date_fmt,
            )
            for f in phase_linked_slcs[: manual_reference_idx + 1]
        ]
        # the second part now uses the "extra" date as the ifg reference
        extra_ref_file = phase_linked_slcs[manual_reference_idx]
        for f in phase_linked_slcs[manual_reference_idx + 1 :]:
            v = interferogram.VRTInterferogram(
                ref_slc=extra_ref_file,
                sec_slc=f,
                outdir=ifg_dir,
                write=not dry_run,
                verify_slcs=not dry_run,
                date_format=file_date_fmt,
            )
            single_ref_ifgs.append(v.path)  # type: ignore[arg-type]

    if interferogram_network.reference_idx == 0:
        ifg_file_list.extend(single_ref_ifgs)

    # For other networks, we have to combine other ones formed from the `Network`
    # Say we had inputs like:
    #  compressed_1_2_3 , slc_4, slc_5, slc_6
    # the compressed one is referenced to "1"
    # There will be 3 PL outputs for days 4, 5, 6, referenced to day "1":
    # (1, 4), (1, 5), (1, 6)
    # If we requested max-bw-2 interferograms, we want
    # (1, 4), (1, 5), (4, 5), (4, 6), (5, 6)
    # (the same as though we had normal SLCs (1, 4, 5, 6) )
    if interferogram_network.indexes:
        # TODO: if there are any (0, X) indexes, we need to pull from `single_ref_ifgs`
        # ifgs_ref_date = single_ref_ifgs[:...]
        network = interferogram.Network(
            slc_list=phase_linked_slcs,
            indexes=interferogram_network.indexes,
            outdir=ifg_dir,
            # Manually specify the dates, which come from the names of phase_linked_slcs
            dates=secondary_dates,
            write=not dry_run,
            verify_slcs=not dry_run,
            date_format=file_date_fmt,
        )
        # Using `cast` to assert that the paths are not None
        if len(network.ifg_list) == 0:
            msg = "No interferograms were created"
            raise ValueError(msg)
        ifg_file_list = cast(list[Path], [ifg.path for ifg in network.ifg_list])
        assert all(p is not None for p in ifg_file_list)
        # The manual indexes only address real dates; add the pairs that start
        # at the compressed SLC's reference epoch.
        if contained_compressed_slcs and extra_reference_date is None:
            ifg_file_list.extend(
                compressed_reference_ifgs(
                    interferogram_network.indexes,
                    reference_date,
                    secondary_dates,
                    single_ref_ifgs,
                    anchor=interferogram_network.compressed_reference_anchor,
                )
            )

    if interferogram_network.max_bandwidth is not None:
        max_b = interferogram_network.max_bandwidth
        # Max bandwidth is easier: take the first `max_b` from `phase_linked_slcs`
        # (which are the (ref_date, ...) interferograms),...
        ifgs_ref_date = single_ref_ifgs[:max_b]
        # ...then combine it with the results from the `Network`
        network_rest = interferogram.Network(
            slc_list=phase_linked_slcs,
            max_bandwidth=max_b,
            indexes=interferogram_network.indexes,
            outdir=ifg_dir,
            # Manually specify the dates, which come from the names of phase_linked_slcs
            dates=secondary_dates,
            write=not dry_run,
            verify_slcs=not dry_run,
            date_format=file_date_fmt,
        )
        # Using `cast` to assert that the paths are not None
        ifgs_others = cast(list[Path], [ifg.path for ifg in network_rest.ifg_list])
        ifg_file_list.extend(ifgs_ref_date + ifgs_others)

    if interferogram_network.max_temporal_baseline is not None:
        # Other types: TODO
        msg = (
            "max-temporal-baseline networks not yet supported when "
            " starting with compressed SLCs"
        )
        raise NotImplementedError(msg)

    # Dedupe, in case different options made the same ifg
    requested_ifgs = set(ifg_file_list)
    # remove ones we aren't using (in the case of a single index)
    written_ifgs = set(ifg_dir.glob("*.int*"))
    for p in written_ifgs - requested_ifgs:
        p.unlink()

    if len(set(get_dates(ifg_file_list[0], fmt=file_date_fmt))) == 1:
        same_date_ifg = ifg_file_list.pop(0)
        same_date_ifg.unlink()
    return ifg_file_list


def _get_input_dates(
    input_file_list: Sequence[Path], is_compressed: Sequence[bool], date_fmt: str
) -> list[list[datetime.datetime]]:
    input_dates = [get_dates(f, fmt=date_fmt) for f in input_file_list]
    # For any that aren't compressed, take the first date.
    # this is because the official product name of OPERA/Sentinel1 has both
    # "acquisition_date" ... "generation_date" in the filename
    # For compressed, we want the first 3 dates: (base phase, start, end)
    # TODO: this is a bit hacky, perhaps we can make this some input option
    # so that the user can specify how to get dates from their files (or even
    # directly pass in dates?)
    return [
        dates[:1] if not is_comp else dates[:3]
        for dates, is_comp in zip(input_dates, is_compressed, strict=False)
    ]


def _find_stack_nodata_mask(directory: Path) -> Path | None:
    """Return the stack-wide nodata mask in `directory`, if one was made."""
    candidate = directory / masking.STACK_NODATA_MASK_NAME
    return candidate if candidate.exists() else None


def _same_grid_size(file_a: Filename, file_b: Filename) -> bool:
    """Whether two rasters have the same number of rows and columns."""
    from osgeo import gdal

    sizes = []
    for f in (file_a, file_b):
        ds = gdal.Open(str(f))
        if ds is None:
            return False
        sizes.append((ds.RasterYSize, ds.RasterXSize))
        ds = None
    return sizes[0] == sizes[1]


def _get_mask(
    output_dir: Path,
    output_bounds: Bbox | tuple[float, float, float, float] | None,
    output_bounds_wkt: str | None,
    output_bounds_epsg: int | None,
    like_filename: Filename,
    layover_shadow_mask: Filename | None,
    cslc_file_list: Sequence[Filename],
    subdataset: str | None = None,
    raise_on_empty: bool = True,
    stack_file: Filename | None = None,
    compressed_band_indexes: Sequence[int] = (),
    nodata_mask_file: Filename | None = None,
) -> Path | None:
    mask_files: list[Path] = []
    if nodata_mask_file is not None and not _same_grid_size(
        nodata_mask_file, like_filename
    ):
        logger.warning(
            f"{nodata_mask_file} is not the same size as {like_filename}: making the"
            " nodata mask for this stack instead"
        )
        nodata_mask_file = None

    if nodata_mask_file is not None:
        # A mask made once for the whole run (valid where all the inputs are valid):
        # use it as is, instead of making a new one from the inputs.
        logger.info(f"Using the existing nodata mask {nodata_mask_file}")
        mask_files.append(Path(nodata_mask_file))
        # It already covers every input
        stack_file = None
    else:
        # Make the nodata mask from the polygons, if we're using OPERA CSLCs
        try:
            polygon_mask_file = output_dir / "nodata_mask.tif"
            make_nodata_mask(
                opera_file_list=cslc_file_list,
                out_file=polygon_mask_file,
                buffer_pixels=800,
                dset_name=subdataset,
            )
            mask_files.append(polygon_mask_file)
        except Exception as e:
            logger.warning(f"Could not make nodata mask: {e}")

    # Also mask outside the area of interest if we've specified a small bounds
    if output_bounds is not None or output_bounds_wkt is not None:
        if output_bounds_epsg is None:
            raise ValueError("Must supply output_bounds_epsg for bounds")
        # Make a mask just from the bounds
        bounds_mask_filename = output_dir / "bounds_mask.tif"
        masking.create_bounds_mask(
            bounds=output_bounds,
            bounds_wkt=output_bounds_wkt,
            bounds_epsg=output_bounds_epsg,
            output_filename=bounds_mask_filename,
            like_filename=like_filename,
        )
        mask_files.append(bounds_mask_filename)

    if layover_shadow_mask is not None:
        mask_files.append(Path(layover_shadow_mask))

    if not mask_files:
        return None

    combined_mask_filename = output_dir / "combined_mask.tif"
    if not combined_mask_filename.exists():
        masking.combine_mask_files(
            mask_files=mask_files,
            output_file=combined_mask_filename,
            output_convention=masking.MaskConvention.ZERO_IS_NODATA,
            raise_on_empty=raise_on_empty,
        )
    if stack_file is not None and compressed_band_indexes:
        # The nodata polygons are a union of the footprints: also mask the pixels
        # which are nodata/NaN in any of the given bands, so the mask is the
        # intersection of the inputs' footprints (what phase linking and the
        # compressed SLC end up with). This is done even if the combined mask
        # already existed (it is idempotent).
        masking.mask_nodata_in_bands(
            stack_file=stack_file,
            band_indexes=compressed_band_indexes,
            mask_file=combined_mask_filename,
        )
    return combined_mask_filename


def _is_single_reference_network(
    ifg_network: InterferogramNetwork, unwrap_method: UnwrapMethod
):
    return (
        unwrap_method != UnwrapMethod.SPURT
        and ifg_network.max_bandwidth is None
        and ifg_network.max_temporal_baseline is None
    )


def _as_date(d) -> datetime.date:
    return d.date() if isinstance(d, datetime.datetime) else d


def compressed_reference_ifgs(
    indexes: Sequence[tuple[int, int]],
    reference_date: datetime.datetime,
    secondary_dates: Sequence[datetime.datetime],
    single_ref_ifgs: Sequence[Path],
    anchor: bool = False,
) -> list[Path]:
    """Interferograms from the compressed reference epoch for a manual network.

    ``single_ref_ifgs[i]`` is the (reference -> ``secondary_dates[i]``) pair.
    By default, return the pair to the newest date only when the reference is
    the second-to-last date, since otherwise the newest interval has no
    interferogram. With ``anchor``, return the pair to the earliest in-window
    date after the reference at every run. Only negative indexes are handled.
    """
    flat = [i for pair in indexes for i in pair]
    if not flat or any(i >= 0 for i in flat):
        return []
    ref = _as_date(reference_date)
    dates = [_as_date(d) for d in secondary_dates]
    all_dates = sorted({*dates, ref})
    if anchor:
        # Shortest baseline, and inside the window the indexes address.
        window = all_dates[-max(abs(i) for i in flat) :]
        later = [d for d in dates if d > ref and d in window]
        if not later:
            return []
        first = min(later)
        return [p for d, p in zip(dates, single_ref_ifgs, strict=True) if d == first]
    if len(all_dates) < 2 or all_dates[-2] != ref:
        return []
    newest = all_dates[-1]
    return [p for d, p in zip(dates, single_ref_ifgs, strict=True) if d == newest]
