import os
from pathlib import Path

import dask.dataframe as dd
import numpy as np
import pandas as pd
import zarr
from anndata import AnnData
from anndata.io import read_elem
from dask import delayed

from insitupy.images.io import _get_zarr_store
from insitupy.utils.utils import _encode_xenium_cell_ids

ATERA_METADATA_FILE = "experiment.spatial"
ATERA_CELL_FEATURE_MATRIX_FILE = "cell_feature_matrix.zarr.zip"
ATERA_CELLS_FILE = "cells.zarr.zip"
ATERA_TRANSCRIPTS_FILE = "transcripts.zarr.zip"
ATERA_MORPHOLOGY_DIR = "morphology_2d"

# upper bound of transcript rows per dask partition; one spatial tile of a WTA bundle can hold
# far more rows than fit comfortably into memory at once
MAX_TRANSCRIPT_ROWS_PER_PARTITION = 5_000_000


def _read_pixel_size_from_ome(path: str | os.PathLike | Path) -> float:
    """Read the pixel size (microns) from the OME-XML of the first ``morphology_2d/*.ome.tif``.

    Fallback for bundles without ``experiment.spatial`` (or without ``pixel_size`` in it).
    """
    import xml.etree.ElementTree as ET

    import tifffile

    files = sorted((Path(path) / ATERA_MORPHOLOGY_DIR).glob("*.ome.tif"))
    if not files:
        raise ValueError(
            f"Cannot determine the pixel size: '{ATERA_METADATA_FILE}' is missing and "
            f"'{ATERA_MORPHOLOGY_DIR}/' contains no '*.ome.tif' image."
        )
    with tifffile.TiffFile(files[0]) as tif:
        ome_xml = tif.ome_metadata
    if not ome_xml:
        raise ValueError(f"Cannot determine the pixel size: '{files[0].name}' has no OME metadata.")

    pixels = next((el for el in ET.fromstring(ome_xml).iter() if el.tag.endswith("Pixels")), None)
    size = None if pixels is None else pixels.get("PhysicalSizeX")
    if size is None:
        raise ValueError(f"Cannot determine the pixel size: no PhysicalSizeX in the OME metadata of '{files[0].name}'.")
    unit = pixels.get("PhysicalSizeXUnit", "µm")
    factor = {"µm": 1.0, "um": 1.0, "nm": 1e-3, "mm": 1e3}.get(unit)
    if factor is None:
        raise ValueError(f"Unsupported PhysicalSizeXUnit '{unit}' in '{files[0].name}'.")
    return float(size) * factor


def _packed_rgba_to_hex(values) -> list[str]:
    """Convert 10x packed ``0xRRGGBBAA`` colors (stored as int32) to ``#rrggbb`` strings.

    The alpha channel is dropped. Negative int32 values (red channel >= 0x80) are handled by
    masking to the unsigned 32-bit range first.
    """
    return [f"#{(int(v) & 0xFFFFFFFF) >> 8:06x}" for v in np.asarray(values).ravel()]


def _read_obs_colors(obs_group: zarr.Group) -> dict[str, list[str]]:
    """Read the optional per-category ``color`` arrays of the categorical ``obs`` columns."""
    colors = {}
    for col in obs_group.group_keys():
        col_group = obs_group[col]
        if "color" in col_group and "categories" in col_group:
            colors[col] = _packed_rgba_to_hex(col_group["color"][:])
    return colors


def _read_table_from_atera(path: str | os.PathLike | Path) -> AnnData:
    """Read the cell-by-gene table of an Atera bundle from ``cell_feature_matrix.zarr.zip``.

    The store is an AnnData zarr store inside a zip archive. Only "Gene Expression" features are
    kept (as in ``read_xenium``); 10x's flags ``highly_variable`` and ``filtered`` are renamed with
    an ``atera_`` prefix so that scanpy does not pick them up silently. Category colors that 10x
    stores for categorical ``obs`` columns (e.g. ``azimuth_*``) are kept in
    ``uns["{column}_colors"]`` as ``#rrggbb``.
    """
    path = Path(path)
    store = _get_zarr_store(path / ATERA_CELL_FEATURE_MATRIX_FILE, mode="r", zipped=True)
    try:
        group = zarr.open_group(store, mode="r")
        obs = read_elem(group["obs"])
        var = read_elem(group["var"])
        X = read_elem(group["X"])
        obsm = read_elem(group["obsm"]) if "obsm" in group else {}
        obs_colors = _read_obs_colors(group["obs"])
    finally:
        store.close()

    # keep only gene expression features (drops control probes/codewords and unassigned codewords)
    gex_mask = (var["feature_type"] == "Gene Expression").to_numpy()
    X = X[:, gex_mask]
    X.indices = X.indices.astype(np.int32)  # halves memory; number of genes is far below 2**31

    var = var.loc[gex_mask, ["feature_name", "feature_type", "genome", "highly_variable", "filtered"]]
    var = var.rename(columns={
        "feature_type": "feature_types",
        "highly_variable": "atera_highly_variable",
        "filtered": "atera_filtered",
    })
    var["gene_ids"] = var.index.astype(str)
    var.index = pd.Index(var.pop("feature_name").astype(str).to_numpy())

    # the index (barcode) is also stored as a column
    obs = obs.drop(columns=["barcode"], errors="ignore")
    obs = obs.rename(columns={"cell_id": "atera_cell_id", "filtered": "atera_filtered"})
    obs.index = pd.Index(obs.index.astype(str).to_numpy())

    # string annotations (e.g. the azimuth_* cell type labels) arrive as plain strings if the store
    # does not encode them as categoricals; make them categorical so that plotting and color
    # handling treat them as annotations. Numeric columns (e.g. azimuth_*_score) stay numeric.
    for col in obs.columns:
        if pd.api.types.is_string_dtype(obs[col].dtype) and not isinstance(obs[col].dtype, pd.CategoricalDtype):
            obs[col] = obs[col].astype("category")

    adata = AnnData(X=X, obs=obs, var=var, obsm=dict(obsm))
    adata.var_names_make_unique()

    # 10x category colors -> scanpy convention (uns["{col}_colors"]); only if they match the categories
    renames = {"cell_id": "atera_cell_id", "filtered": "atera_filtered"}
    for col, hex_colors in obs_colors.items():
        col = renames.get(col, col)
        if col in adata.obs.columns and isinstance(adata.obs[col].dtype, pd.CategoricalDtype):
            if len(hex_colors) == len(adata.obs[col].cat.categories):
                adata.uns[f"{col}_colors"] = np.array(hex_colors, dtype=object)

    # cell centroids are given in microns
    coord_cols = ["centroid_column", "centroid_row"]
    adata.obsm["spatial"] = adata.obs[coord_cols].to_numpy()
    adata.obs = adata.obs.drop(columns=coord_cols)

    return adata


def _read_transcript_tile(
    transcripts_file: Path,
    tile_key: str,
    start: int,
    stop: int,
    feature_dtype: pd.CategoricalDtype,
) -> pd.DataFrame:
    """Read rows ``[start, stop)`` of one spatial tile of ``transcripts.zarr.zip``.

    Opens its own store so that it can run in independent dask tasks.
    """
    store = _get_zarr_store(transcripts_file, mode="r", zipped=True)
    try:
        tile = zarr.open_group(store, mode="r")["grid"][tile_key]
        location = tile["location"][start:stop]
        gene_offset = tile["gene_offset"][:]
        quality_score = tile["quality_score"][start:stop]
        overlaps_nucleus = tile["overlaps_nucleus"][start:stop]
        cell_id = tile["cell_id"][start:stop]
        codeword_index = tile["codeword_identity"][start:stop]
    finally:
        store.close()

    # rows of a tile are sorted by gene and gene_offset[g] = [start, end) gives the rows of gene g
    gene_codes = np.searchsorted(gene_offset[:, 1].astype(np.int64), np.arange(start, stop), side="right")

    return _build_transcript_frame(
        location, gene_codes, quality_score, overlaps_nucleus, cell_id, codeword_index, feature_dtype
    )


def _build_transcript_frame(
    location,
    gene_codes,
    quality_score,
    overlaps_nucleus,
    cell_id,
    codeword_index,
    feature_dtype: pd.CategoricalDtype,
) -> pd.DataFrame:
    """Assemble transcript rows into a DataFrame with Xenium column names and dtypes."""
    return pd.DataFrame({
        "x_location": location[:, 0].astype(np.float32),
        "y_location": location[:, 1].astype(np.float32),
        "z_location": location[:, 2].astype(np.float32),
        "feature_name": pd.Categorical.from_codes(gene_codes, dtype=feature_dtype),
        "qv": quality_score.ravel().astype(np.float32),
        "overlaps_nucleus": overlaps_nucleus.ravel().astype(np.uint8),
        "cell_id": _encode_xenium_cell_ids(cell_id),
        "codeword_index": codeword_index.ravel().astype(np.uint32),
    })


def _read_atera_transcripts_for_genes(path: str | os.PathLike | Path, genes: list[str]) -> pd.DataFrame:
    """Read only the transcripts of ``genes`` from ``transcripts.zarr.zip`` (eager).

    Rows of each ``grid/<tile>`` are sorted by gene and ``gene_offset[g] = [start, end)`` gives the
    rows of gene ``g``, so each gene is read as one slice per array and only the overlapping zarr
    chunks are decoded. Columns and dtypes equal those of :func:`_read_transcripts_from_atera`
    (``feature_name`` is categorical over *all* gene names).

    Raises:
        KeyError: If a gene is not in the bundle (the message lists close matches).
    """
    import difflib

    transcripts_file = Path(path) / ATERA_TRANSCRIPTS_FILE
    store = _get_zarr_store(transcripts_file, mode="r", zipped=True)
    try:
        root = zarr.open_group(store, mode="r")
        if "gene_names" not in root.attrs:
            raise ValueError(f"'{ATERA_TRANSCRIPTS_FILE}' has no 'gene_names' attribute; cannot select genes.")
        gene_names = [str(g) for g in root.attrs["gene_names"]]

        # deduplicate, keep order
        genes = list(dict.fromkeys(str(g) for g in genes))
        index = {name: i for i, name in enumerate(gene_names)}
        missing = [g for g in genes if g not in index]
        if missing:
            parts = []
            for g in missing:
                close = difflib.get_close_matches(g, gene_names, n=5, cutoff=0.6)
                parts.append(f"'{g}'" + (f" (close matches: {close})" if close else ""))
            raise KeyError(f"Gene(s) not found in the transcripts of '{path}': " + ", ".join(parts))
        gene_idx = [index[g] for g in genes]

        grid = root["grid"]
        tile_keys = list(grid.attrs.get("grid_keys") or sorted(grid.group_keys()))
        feature_dtype = pd.CategoricalDtype(categories=gene_names)

        frames = []
        for key in tile_keys:
            tile = grid[key]
            gene_offset = tile["gene_offset"][:]
            for g in gene_idx:
                start, stop = int(gene_offset[g, 0]), int(gene_offset[g, 1])
                if stop <= start:
                    continue
                frames.append(_build_transcript_frame(
                    tile["location"][start:stop],
                    np.full(stop - start, g, dtype=np.int64),
                    tile["quality_score"][start:stop],
                    tile["overlaps_nucleus"][start:stop],
                    tile["cell_id"][start:stop],
                    tile["codeword_identity"][start:stop],
                    feature_dtype,
                ))
        if not frames:
            # no transcripts of these genes: empty frame with the right schema
            key = tile_keys[0]
            tile = grid[key]
            frames.append(_build_transcript_frame(
                tile["location"][0:0], np.zeros(0, dtype=np.int64), tile["quality_score"][0:0],
                tile["overlaps_nucleus"][0:0], tile["cell_id"][0:0], tile["codeword_identity"][0:0],
                feature_dtype,
            ))
    finally:
        store.close()

    return pd.concat(frames, ignore_index=True)


def _read_transcripts_from_atera(path: str | os.PathLike | Path) -> dd.DataFrame:
    """Lazily read ``transcripts.zarr.zip`` into a dask DataFrame with Xenium column names.

    One partition per row range of a spatial tile (at most ``MAX_TRANSCRIPT_ROWS_PER_PARTITION``
    rows). Coordinates are in microns.
    """
    transcripts_file = Path(path) / ATERA_TRANSCRIPTS_FILE
    store = _get_zarr_store(transcripts_file, mode="r", zipped=True)
    try:
        root = zarr.open_group(store, mode="r")
        gene_names = [str(g) for g in root.attrs["gene_names"]]
        grid = root["grid"]
        tile_keys = list(grid.attrs.get("grid_keys") or sorted(grid.group_keys()))
        tile_sizes = {key: grid[key]["location"].shape[0] for key in tile_keys}
    finally:
        store.close()

    feature_dtype = pd.CategoricalDtype(categories=gene_names)
    meta = _read_transcript_tile(transcripts_file, tile_keys[0], 0, 0, feature_dtype)

    parts = [
        delayed(_read_transcript_tile)(transcripts_file, key, start,
                                       min(start + MAX_TRANSCRIPT_ROWS_PER_PARTITION, tile_sizes[key]),
                                       feature_dtype)
        for key in tile_keys
        for start in range(0, tile_sizes[key], MAX_TRANSCRIPT_ROWS_PER_PARTITION)
    ]
    if not parts:
        return dd.from_pandas(meta, npartitions=1)
    return dd.from_delayed(parts, meta=meta)
