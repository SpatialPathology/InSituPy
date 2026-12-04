import json
import logging
import shutil
import zipfile

import numpy as np
import pandas as pd
import pytest
import zarr
from anndata.io import write_elem
from scipy import sparse

from insitupy import InSituData
from insitupy._exceptions import InvalidAteraDirectory
from insitupy._io import _atera
from insitupy._io._atera import (
    _read_atera_transcripts_for_genes,
    _read_table_from_atera,
    _read_transcripts_from_atera,
)
from insitupy.datasets import atera_test_dataset, xenium_test_dataset_v4_nucex
from insitupy.datasets.datasets import _atera_test_dataset_dir
from insitupy.io import read_atera
from insitupy.utils.utils import _encode_xenium_cell_ids, convert_int_to_xenium_hex


@pytest.fixture(scope="module")
def atera_dir():
    """Download (if needed) the tiny Atera test dataset and return its directory."""
    return _atera_test_dataset_dir()


@pytest.fixture(scope="module")
def atera_data(atera_dir):
    return read_atera(atera_dir, load_transcripts=True)


@pytest.fixture(scope="module")
def cells_store(atera_dir):
    store = zarr.storage.ZipStore(atera_dir / "cells.zarr.zip", mode="r")
    yield zarr.open_group(store, mode="r")
    store.close()


def test_metadata(atera_data, atera_dir):
    meta = json.loads((atera_dir / "experiment.spatial").read_text())
    assert atera_data.metadata["method"] == "Atera"
    assert atera_data.slide_id == meta["slide_id"]
    assert atera_data.sample_id == meta["region_name"]
    assert atera_data.metadata["method_params"]["pixel_size"] == meta["pixel_size"]


def test_table_contains_only_gene_expression(atera_data, atera_dir):
    table = atera_data.cells.table
    meta = json.loads((atera_dir / "experiment.spatial").read_text())
    assert table.n_obs == meta["num_cells"]
    assert (table.var["feature_types"] == "Gene Expression").all()
    assert table.n_vars == meta["panel_wta"]["panel_num_targets"]
    # var names are gene symbols, not Ensembl ids
    assert not table.var_names.str.startswith("ENSG").any()
    assert table.var["gene_ids"].str.startswith("ENSG").all()


def test_10x_flags_do_not_hijack_scanpy(atera_data):
    table = atera_data.cells.table
    # scanpy's pca/neighbors pick up var["highly_variable"] automatically if present
    assert "highly_variable" not in table.var.columns
    assert "atera_highly_variable" in table.var.columns
    assert "atera_filtered" in table.obs.columns


def test_packed_rgba_to_hex_handles_negative_int32():
    # 0x80000000 and up are stored as negative int32; alpha is dropped
    assert _atera._packed_rgba_to_hex(np.array([0x11223344], dtype=np.int64)) == ["#112233"]
    assert _atera._packed_rgba_to_hex(np.array([-1], dtype=np.int32)) == ["#ffffff"]
    assert _atera._packed_rgba_to_hex(np.array([0x80000000 - 2**32], dtype=np.int64)) == ["#800000"]
    assert _atera._packed_rgba_to_hex(np.array([2139062271], dtype=np.int32)) == ["#7f7f7f"]


def test_10x_category_colors_are_imported(atera_data, atera_dir):
    table = atera_data.cells.table
    store = zarr.storage.ZipStore(atera_dir / "cell_feature_matrix.zarr.zip", mode="r")
    try:
        obs = zarr.open_group(store, mode="r")["obs"]
        with_color = {k: obs[k]["color"][:] for k in obs.group_keys() if "color" in obs[k]}
        without_color = [k for k in obs.group_keys() if "color" not in obs[k]]
    finally:
        store.close()

    assert "azimuth_broad" in with_color
    for col, packed in with_color.items():
        cats = list(table.obs[col].cat.categories)
        stored = list(table.uns[f"{col}_colors"])
        assert len(stored) == len(cats) == len(packed)
        assert stored == [f"#{(int(v) & 0xFFFFFFFF) >> 8:06x}" for v in packed]
        assert all(len(c) == 7 and c.startswith("#") for c in stored)
    for col in without_color:
        assert f"{col}_colors" not in table.uns


def test_experiment_merges_identical_atera_colors_without_warning(atera_dir, caplog):
    from insitupy import InSituExperiment

    exp = InSituExperiment()
    for name in ("a", "b"):
        exp.add(read_atera(atera_dir), metadata={"uid": name})
    table = exp.data[0].cells.table
    with caplog.at_level(logging.WARNING):
        exp.sync_colors("azimuth_broad")
    assert not [r for r in caplog.records if "disagree" in r.getMessage()]
    stored = dict(zip(table.obs["azimuth_broad"].cat.categories, table.uns["azimuth_broad_colors"], strict=True))
    assert dict(exp.colors["azimuth_broad"]) == stored


def test_table_and_segmentation_are_aligned(atera_data, cells_store):
    table = atera_data.cells.table
    boundaries = atera_data.cells.boundaries
    assert list(table.obs_names) == list(boundaries.cell_names)
    # mask labels are the row position + 1
    assert int(np.asarray(cells_store["masks/1"][:]).max()) == table.n_obs


def test_multinucleated_cell_maps_to_one_cell(atera_data, cells_store):
    cell_index = cells_store["polygon_sets/0/cell_index"][:]
    multi = np.flatnonzero(np.bincount(cell_index) > 1)
    assert len(multi) > 0, "test data is expected to contain a multinucleated cell"
    cell_name = atera_data.cells.table.obs_names[multi[0]]
    nuclei = [i for i, c in atera_data.cells.boundaries.nucleus_to_cell_map.items() if c == cell_name]
    assert len(nuclei) >= 2


def test_spatial_coordinates_are_microns(atera_data, cells_store):
    centroids = cells_store["cell_summary"][:, :2]
    np.testing.assert_allclose(atera_data.cells.table.obsm["spatial"], centroids, rtol=1e-6)


def test_images(atera_dir, atera_data, cells_store):
    meta = json.loads((atera_dir / "experiment.spatial").read_text())
    assert list(atera_data.images.keys()) == ["nuclei"]
    nuclei = atera_data.images["nuclei"]
    nuclei = nuclei[0] if isinstance(nuclei, list) else nuclei
    assert nuclei.shape == cells_store["masks/1"].shape
    assert atera_data.images.metadata["nuclei"]["pixel_size"] == pytest.approx(meta["pixel_size"])

    with_stains = read_atera(atera_dir, load_cell_segmentation_images=True, verbose=False)
    assert set(with_stains.images.keys()) == {"nuclei", "atp1a1_cd45_e-cadherin", "18s", "alphasma_vimentin"}


def test_transcripts_are_opt_in(atera_dir):
    assert read_atera(atera_dir, verbose=False).transcripts is None


def test_transcripts(atera_data, atera_dir):
    tx = atera_data.transcripts.compute()
    store = zarr.storage.ZipStore(atera_dir / "transcripts.zarr.zip", mode="r")
    try:
        root = zarr.open_group(store, mode="r")
        gene_names = list(root.attrs["gene_names"])
        tile = root["grid"]["0,0"]
        gene_offset = tile["gene_offset"][:]
        n_rows = tile["location"].shape[0]
    finally:
        store.close()

    assert len(tx) == n_rows
    assert {"x_location", "y_location", "z_location", "feature_name", "qv",
            "overlaps_nucleus", "cell_id"} <= set(tx.columns)
    # feature name of each row follows the gene ranges in gene_offset
    expected = np.repeat(np.arange(len(gene_names)), gene_offset[:, 1] - gene_offset[:, 0])
    np.testing.assert_array_equal(tx["feature_name"].cat.codes.to_numpy(), expected)
    assigned = tx.loc[tx["cell_id"] != "UNASSIGNED", "cell_id"]
    assert len(assigned) > 0
    assert assigned.isin(atera_data.cells.table.obs_names).all()


def test_transcript_partitions_split_large_tiles(atera_dir, monkeypatch):
    whole = _read_transcripts_from_atera(atera_dir).compute()
    monkeypatch.setattr(_atera, "MAX_TRANSCRIPT_ROWS_PER_PARTITION", 100)
    split = _read_transcripts_from_atera(atera_dir)
    assert split.npartitions == int(np.ceil(len(whole) / 100))
    # a gene range crosses partition borders; the result must be identical
    split = split.compute().reset_index(drop=True)
    assert split.equals(whole.reset_index(drop=True))


def test_encode_xenium_cell_ids():
    ids = np.array([[7790, 1], [0, 1], [0xFFFFFFFF, 2], [0xFFFFFFFF, 0xFFFFFFFF]], dtype=np.uint32)
    encoded = _encode_xenium_cell_ids(ids)
    expected = [convert_int_to_xenium_hex(int(a), int(b)) for a, b in ids[:3]]
    assert list(encoded[:3]) == expected
    assert encoded[0] == "aaaabogo-1"
    assert encoded[3] == "UNASSIGNED"


@pytest.mark.parametrize("dtype", [np.uint32, np.int64])  # cells.zarr cell_id dtype varies by XOA version
def test_encode_xenium_cell_ids_matches_scalar_converter(dtype):
    # read_xenium and old boundaries stores now use the vectorized encoder instead of a loop over
    # convert_int_to_xenium_hex, so both must agree on random ids and on hex-digit edge values
    rng = np.random.default_rng(0)
    edges = [0, 1, 0xF, 0x10, 0xFF, 0x100, 0xFFFFFFF, 0x10000000, 0xFFFFFFFE]
    prefixes = np.concatenate([edges, rng.integers(0, 0xFFFFFFFF, size=500)])
    suffixes = np.concatenate([[1, 2] * (len(edges) // 2) + [1], rng.integers(1, 20, size=500)])
    ids = np.stack([prefixes, suffixes], axis=1).astype(dtype)

    encoded = _encode_xenium_cell_ids(ids)
    expected = [convert_int_to_xenium_hex(int(a), int(b)) for a, b in ids]
    assert list(encoded) == expected


def test_saveas_roundtrip(atera_data, tmp_path):
    out = tmp_path / "atera_project"
    atera_data.saveas(out, verbose=False)
    back = InSituData.read(out)
    back.load_all()
    assert back.metadata["method"] == "Atera"
    assert list(back.cells.table.obs_names) == list(atera_data.cells.table.obs_names)
    assert len(back.transcripts) == len(atera_data.transcripts)
    assert "nuclei" in back.images.keys()


def test_name_arguments_override_metadata(atera_dir):
    data = read_atera(atera_dir, dataset_name="my_slide", sample_name="my_sample", verbose=False)
    assert data.slide_id == "my_slide"
    assert data.sample_id == "my_sample"


def test_missing_files_raise(atera_dir, tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(atera_dir, broken)
    (broken / "cells.zarr.zip").unlink()
    with pytest.raises(InvalidAteraDirectory, match="cells.zarr.zip"):
        read_atera(broken)


def test_xenium_formatted_data_is_delegated():
    # preproduction Atera data has the Xenium format; use a tiny Xenium bundle as a stand-in
    xenium_dir = xenium_test_dataset_v4_nucex().path
    data = read_atera(xenium_dir, sample_name="atera_preview", verbose=False)
    assert data.metadata["method"] == "Atera"
    assert data.sample_id == "atera_preview"
    assert data.cells.table.n_obs > 0
    # transcripts are opt-in on this path, too (read_xenium would attach them)
    assert data.transcripts is None

    with_tx = read_atera(xenium_dir, load_transcripts=True, verbose=False)
    assert with_tx.transcripts is not None
    assert len(with_tx.transcripts.columns) > 0


def test_atera_markers_win_over_xenium_file(atera_dir, tmp_path):
    # a bundle that has both experiment.xenium and experiment.spatial is read as Atera
    both = tmp_path / "both"
    shutil.copytree(atera_dir, both)
    (both / "experiment.xenium").write_text("{}")
    assert read_atera(both, verbose=False).metadata["method_params"]["pixel_size"] > 0
    assert (both / "experiment.spatial").exists()


def test_bundle_without_experiment_spatial(atera_dir, tmp_path):
    meta = json.loads((atera_dir / "experiment.spatial").read_text())
    bundle = tmp_path / "no_spatial"
    shutil.copytree(atera_dir, bundle)
    (bundle / "experiment.spatial").unlink()

    data = read_atera(bundle, dataset_name="my_slide", sample_name="my_sample", verbose=False)
    assert data.slide_id == "my_slide"
    assert data.sample_id == "my_sample"
    assert data.metadata["method_params"]["pixel_size"] == pytest.approx(meta["pixel_size"], rel=1e-4)
    assert data.cells.table.n_obs == meta["num_cells"]
    assert list(data.images.keys()) == ["nuclei"]

    unnamed = read_atera(bundle, verbose=False)
    assert unnamed.slide_id is None
    assert unnamed.sample_id is None


@pytest.mark.parametrize("bump, expect_warning", [(1, True), (0, False)])
def test_untested_major_version_warning(atera_dir, tmp_path, caplog, bump, expect_warning):
    """An experiment.spatial newer than the highest tested major version logs a warning, but reads."""
    bundle = tmp_path / "bundle"
    shutil.copytree(atera_dir, bundle)
    meta = json.loads((bundle / "experiment.spatial").read_text())
    found = meta["major_version"] + bump
    meta["major_version"] = found
    (bundle / "experiment.spatial").write_text(json.dumps(meta))

    # `insitupy` loggers don't propagate, so attach caplog's handler to the source logger.
    logger = logging.getLogger("insitupy.io.data")
    caplog.set_level(logging.WARNING, logger="insitupy.io.data")
    logger.addHandler(caplog.handler)
    try:
        data = read_atera(bundle, verbose=False)
    finally:
        logger.removeHandler(caplog.handler)

    assert data.cells.table.n_obs == meta["num_cells"]
    warnings = [r for r in caplog.records if "major version" in r.getMessage()]
    assert bool(warnings) == expect_warning
    if expect_warning:
        assert "Atera" in warnings[0].getMessage() and str(found) in warnings[0].getMessage()


def test_invalid_directory_names_missing_files(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(InvalidAteraDirectory) as exc:
        read_atera(empty)
    assert "cell_feature_matrix.zarr.zip" in str(exc.value)
    assert "cells.zarr.zip" in str(exc.value)

    # only one of the two files is missing, and experiment.spatial is not required
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "cells.zarr.zip").write_bytes(b"")
    with pytest.raises(InvalidAteraDirectory) as exc:
        read_atera(partial)
    message = str(exc.value)
    assert "cell_feature_matrix.zarr.zip" in message
    assert "Missing: cell_feature_matrix.zarr.zip." in message
    assert "experiment.spatial" not in message


def _write_synthetic_table(directory, n_cells=1500, chunk=1000):
    """Write a minimal cell_feature_matrix.zarr.zip (zarr v2, vlen-utf8 string columns).

    Strings are plain (non-categorical) arrays whose length is not a multiple of ``chunk``, i.e.
    they end with a ragged chunk.
    """
    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(5)]
    obs = pd.DataFrame(
        {
            "barcode": [f"bc{i}" for i in range(n_cells)],
            "cell_id": [f"cell{i}" for i in range(n_cells)],
            "filtered": np.zeros(n_cells, dtype=bool),
            "centroid_column": rng.random(n_cells),
            "centroid_row": rng.random(n_cells),
            "azimuth_celltype_l1": np.where(np.arange(n_cells) % 2, "T cell", "B cell").astype(object),
            "azimuth_celltype_l1_score": rng.random(n_cells),
        },
        index=[f"bc{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(
        {
            "feature_name": genes + ["NegControl"],
            "feature_type": ["Gene Expression"] * 5 + ["Negative Control Probe"],
            "genome": "hg38",
            "highly_variable": False,
            "filtered": False,
        },
        index=[f"ENSG{i}" for i in range(6)],
    )
    X = sparse.random(n_cells, 6, density=0.5, format="csr", random_state=0, dtype=np.float32)

    store_dir = directory / "table.zarr"
    group = zarr.open_group(store_dir, mode="w", zarr_format=2)
    write_elem(group, "obs", obs)
    write_elem(group, "var", var)
    write_elem(group, "X", X)
    # force a small chunk size for the string columns so that the trailing chunk is ragged
    for name in ["_index", "barcode", "cell_id", "azimuth_celltype_l1"]:
        arr = group["obs"][name]
        values, attrs = arr[:], dict(arr.attrs)
        del group["obs"][name]
        new = group["obs"].create_array(name, shape=(n_cells,), chunks=(chunk,), dtype=arr.dtype)
        new[:] = values
        new.attrs.update(attrs)
    assert n_cells % chunk != 0

    with zipfile.ZipFile(directory / "cell_feature_matrix.zarr.zip", "w") as zf:
        for file in sorted(store_dir.rglob("*")):
            if file.is_file():
                zf.write(file, file.relative_to(store_dir).as_posix())
    shutil.rmtree(store_dir)


def test_azimuth_columns_and_ragged_string_chunks(tmp_path):
    _write_synthetic_table(tmp_path, n_cells=1500, chunk=1000)
    obs = _read_table_from_atera(tmp_path).obs

    assert len(obs) == 1500
    assert "azimuth_celltype_l1" in obs.columns
    assert isinstance(obs["azimuth_celltype_l1"].dtype, pd.CategoricalDtype)
    assert set(obs["azimuth_celltype_l1"].cat.categories) == {"T cell", "B cell"}
    assert pd.api.types.is_float_dtype(obs["azimuth_celltype_l1_score"])


def _sorted_subset(df):
    return df.sort_values(["feature_name", "x_location", "y_location", "z_location"]).reset_index(drop=True)


def _present_genes(atera_dir, n=3):
    """Names of the first ``n`` genes that have transcripts in the tiny bundle."""
    tx = _read_transcripts_from_atera(atera_dir).compute()
    return [str(g) for g in tx["feature_name"].astype(str).unique()[:n]], tx


def test_transcript_genes_match_filtered_full_read(atera_dir):
    genes, full = _present_genes(atera_dir)
    xd = read_atera(atera_dir, transcript_genes=genes, verbose=False)
    sub = xd.transcripts.compute()

    expected = full[full["feature_name"].astype(str).isin(genes)]
    assert 0 < len(sub) < len(full)
    pd.testing.assert_frame_equal(_sorted_subset(sub), _sorted_subset(expected))
    # categorical over all genes, so that subsets from different calls concatenate
    assert list(sub["feature_name"].cat.categories) == list(full["feature_name"].cat.categories)
    assert xd.metadata["method_params"]["transcript_genes"] == genes


def _write_synthetic_transcripts(directory, chunk=7):
    """Two tiles with gene-sorted rows; small chunks, gene ranges that cross chunk borders and
    end in the trailing (ragged) chunk."""
    rng = np.random.default_rng(1)
    genes = [f"G{i}" for i in range(5)]
    counts = {"0,0": [5, 0, 12, 3, 9], "1,0": [4, 8, 0, 10, 2]}
    store_dir = directory / "tx.zarr"
    root = zarr.open_group(store_dir, mode="w", zarr_format=2)
    root.attrs["gene_names"] = genes
    grid = root.create_group("grid")
    grid.attrs["grid_keys"] = list(counts)
    for key, cnt in counts.items():
        n = sum(cnt)
        tile = grid.create_group(key)
        offsets = np.concatenate([[0], np.cumsum(cnt)]).astype(np.uint32)
        data = {
            "gene_offset": np.stack([offsets[:-1], offsets[1:]], axis=1),
            "location": rng.random((n, 3), dtype=np.float32),
            "quality_score": rng.random((n, 1)).astype(np.float16),
            "codeword_identity": rng.integers(0, 50, (n, 1)).astype(np.uint32),
            "cell_id": rng.integers(1, 9, (n, 2)).astype(np.uint32),
            "overlaps_nucleus": rng.integers(0, 2, (n, 1)).astype(np.uint8),
        }
        for name, values in data.items():
            arr = tile.create_array(name, shape=values.shape,
                                    chunks=(min(chunk, values.shape[0]),) + values.shape[1:],
                                    dtype=values.dtype)
            arr[:] = values
    with zipfile.ZipFile(directory / "transcripts.zarr.zip", "w") as zf:
        for file in sorted(store_dir.rglob("*")):
            if file.is_file():
                zf.write(file, file.relative_to(store_dir).as_posix())
    shutil.rmtree(store_dir)


def test_transcript_genes_synthetic_two_tiles_edge_chunk(tmp_path):
    _write_synthetic_transcripts(tmp_path)
    full = _read_transcripts_from_atera(tmp_path).compute()
    assert len(full) == 29 + 24

    # G2 spans chunk borders, G4 of tile 0 ends in the trailing chunk, G1 is absent from tile 0
    genes = ["G4", "G1", "G2"]
    sub = _read_atera_transcripts_for_genes(tmp_path, genes)
    # the eager helper returns object cell ids, dask turns them into strings
    sub = sub.astype({"cell_id": full["cell_id"].dtype})
    expected = full[full["feature_name"].astype(str).isin(genes)]
    assert len(sub) == 9 + 2 + 8 + 12
    pd.testing.assert_frame_equal(_sorted_subset(sub), _sorted_subset(expected))

    # a duplicated gene is read once
    twice = _read_atera_transcripts_for_genes(tmp_path, ["G3", "G3"])
    assert len(twice) == 3 + 10


def test_transcript_genes_without_hits_keeps_schema(atera_dir):
    present, full = _present_genes(atera_dir, n=1000)
    absent = [g for g in full["feature_name"].cat.categories if g not in present]
    assert absent  # the tiny bundle lists genes without transcripts
    sub = _read_atera_transcripts_for_genes(atera_dir, absent[:1])
    assert len(sub) == 0
    pd.testing.assert_series_equal(sub.astype({"cell_id": full["cell_id"].dtype}).dtypes, full.dtypes)


def test_transcript_genes_unknown_gene_raises_with_close_matches(atera_dir):
    genes, _ = _present_genes(atera_dir, n=1)
    typo = genes[0][:-1] + "_"
    with pytest.raises(KeyError, match=typo) as exc:
        read_atera(atera_dir, transcript_genes=[genes[0], typo], verbose=False)
    assert genes[0] in str(exc.value)  # close match is suggested


def test_transcript_genes_empty_list_raises(atera_dir):
    with pytest.raises(ValueError, match="empty"):
        read_atera(atera_dir, transcript_genes=[], verbose=False)


def test_transcript_genes_rejected_for_xenium_formatted_data():
    xenium_dir = xenium_test_dataset_v4_nucex().path
    with pytest.raises(ValueError, match="load_transcripts=True"):
        read_atera(xenium_dir, transcript_genes=["ACTB"], verbose=False)


def test_saveas_skips_gene_subset_transcripts(atera_dir, tmp_path):
    genes, _ = _present_genes(atera_dir, n=2)
    xd = read_atera(atera_dir, transcript_genes=genes, verbose=False)
    out = tmp_path / "subset_project"
    with pytest.warns(UserWarning, match="subset"):
        xd.saveas(out, verbose=False)

    # everything else is saved, the transcripts and the marker are not on disk
    assert not (out / "transcripts").exists()
    back = InSituData.read(out)
    back.load_all()
    assert back.transcripts is None
    assert back.cells.table.n_obs == xd.cells.table.n_obs
    assert "transcript_genes" not in back.metadata["method_params"]
    # the object in memory is unchanged
    assert xd.transcripts is not None
    assert xd.metadata["method_params"]["transcript_genes"] == genes

    # the marker leaves with the transcripts
    del xd.transcripts
    assert "transcript_genes" not in xd.metadata["method_params"]
    out2 = tmp_path / "no_tx_project"
    xd.saveas(out2, verbose=False)  # no warning, nothing to skip


def test_gene_subset_marker_survives_crop(atera_dir, tmp_path):
    genes, _ = _present_genes(atera_dir, n=2)
    xd = read_atera(atera_dir, transcript_genes=genes, verbose=False)
    cropped = xd.crop(xlim=(0, 1e6), ylim=(0, 1e6), inplace=False, verbose=False)
    with pytest.warns(UserWarning, match="subset"):
        cropped.saveas(tmp_path / "cropped_subset", verbose=False)


def test_extract_gene_list_uses_known_categories_without_computing():
    import dask
    import dask.dataframe as dd

    from insitupy.interactive._transcript_viewer import prepare_gene_colors as extract_gene_list_lazy

    dtype = pd.CategoricalDtype(categories=["B", "A", "C"])
    meta = pd.DataFrame({"feature_name": pd.Categorical([], dtype=dtype)})

    def boom():
        raise RuntimeError("partition must not be computed")

    frame = dd.from_delayed([dask.delayed(boom)()], meta=meta)
    genes, colors = extract_gene_list_lazy(frame)
    assert genes == ["A", "B", "C"]
    assert colors == {}


def test_extract_gene_list_still_scans_non_categorical_frames():
    import dask.dataframe as dd

    from insitupy.interactive._transcript_viewer import prepare_gene_colors as extract_gene_list_lazy

    frame = dd.from_pandas(pd.DataFrame({"feature_name": ["B", "A", "B"]}), npartitions=1)
    genes, _ = extract_gene_list_lazy(frame)
    assert genes == ["A", "B"]


def test_extract_gene_list_scans_unknown_categoricals():
    # dask gives unknown categoricals a sentinel category; it must not become the gene list
    import dask.dataframe as dd

    from insitupy.interactive._transcript_viewer import prepare_gene_colors as extract_gene_list_lazy

    frame = dd.from_pandas(
        pd.DataFrame({"feature_name": pd.Categorical(["B", "A", "B"])}), npartitions=1
    )
    frame = frame.assign(feature_name=frame["feature_name"].cat.as_unknown())
    genes, _ = extract_gene_list_lazy(frame)
    assert genes == ["A", "B"]


def test_atera_test_dataset():
    data = atera_test_dataset()
    assert isinstance(data, InSituData)
    assert data.metadata["method"] == "Atera"
