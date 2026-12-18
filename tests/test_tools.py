"""Tests for tools: tl.dge, calc_distance_of_cells_from,
calculate_gex_diff_to_neighbors, pseudobulk_dge."""

import contextlib
import logging
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import issparse
from shapely.geometry import Polygon

from insitupy._core.data import InSituData
from insitupy.containers.cell_data import CellData
from insitupy.containers.results import DiffExprConfigCollector, DiffExprResults
from insitupy.experiment.data import InSituExperiment
from insitupy.preprocessing import normalize_and_transform
from insitupy.preprocessing.pseudobulk import neighborhoods_pseudobulk, pseudobulk
from insitupy.tools.dge import dge
from insitupy.tools.distance import calc_distance_of_cells_from
from insitupy.tools.neighbors import calculate_gex_diff_to_neighbors, mean_gex_diff_to_neighbors
from insitupy.tools.pseudobulk import pseudobulk_dge
from insitupy.utils.dge import create_deg_dataframe
from insitupy.utils.go import get_up_down_genes

# ── Helpers ───────────────────────────────────────────────────────────────────

@contextlib.contextmanager
def _capture_insitupy_logs(caplog, level, logger_name="insitupy.tools.dge"):
    """caplog's handler is attached at the root logger, but `insitupy` sets
    `propagate=False` (see insitupy/_logging.py), so records from `insitupy.*`
    loggers never reach it. Attach the handler directly to the source logger.
    """
    logger = logging.getLogger(logger_name)
    caplog.set_level(level, logger=logger_name)
    logger.addHandler(caplog.handler)
    try:
        yield
    finally:
        logger.removeHandler(caplog.handler)

def _make_insitudata_with_celltypes(n_per_type=15, n_genes=10, seed=0):
    """InSituData with two cell types ('A' and 'B') with distinct expression."""
    rng = np.random.default_rng(seed)
    n = n_per_type * 2

    # Cell type A: high expression of first 5 genes; B: high expression of last 5
    X_A = np.zeros((n_per_type, n_genes))
    X_A[:, :5] = rng.integers(20, 50, size=(n_per_type, 5))
    X_A[:, 5:] = rng.integers(0, 5, size=(n_per_type, 5))

    X_B = np.zeros((n_per_type, n_genes))
    X_B[:, :5] = rng.integers(0, 5, size=(n_per_type, 5))
    X_B[:, 5:] = rng.integers(20, 50, size=(n_per_type, 5))

    X = np.vstack([X_A, X_B]).astype(float)

    obs = pd.DataFrame(
        {"celltype": ["A"] * n_per_type + ["B"] * n_per_type},
        index=pd.Index([f"cell_{i}" for i in range(n)]),
    )
    var = pd.DataFrame(index=pd.Index([f"gene_{j}" for j in range(n_genes)]))
    table = AnnData(X=X, obs=obs, var=var)
    table.obsm["spatial"] = rng.random((n, 2)) * 100

    celldata = CellData(table=table, boundaries=None)
    xd = InSituData(
        path=None, metadata=None,
        slide_id="t", sample_id="s",
        method_name="t", method_params={},
    )
    xd.cells.add_celldata(cd=celldata, key="main", is_main=True)
    return xd


def _make_adata_with_spatial(n_cells=20, n_genes=8, seed=0):
    """Minimal AnnData with spatial coordinates and integer count matrix."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 30, size=(n_cells, n_genes)).astype(float)
    obs = pd.DataFrame(index=pd.Index([f"c{i}" for i in range(n_cells)]))
    var = pd.DataFrame(index=pd.Index([f"g{j}" for j in range(n_genes)]))
    table = AnnData(X=X, obs=obs, var=var)
    table.obsm["spatial"] = rng.random((n_cells, 2)) * 100
    return table


# ── tl.dge ────────────────────────────────────────────────────────────────────

class TestDge:
    # NOTE: dge() raises by default (assert_log1p=True) on marker-less raw integer counts
    # (AC-B2/AC-2) - the fixture builds raw counts, so every test here normalizes (log1p)
    # first. This is the correct altitude: DGE on raw counts is exactly the wrong-science
    # case the guard targets. See TestDgeLog1pGuard for the guard's own regression tests.

    def test_returns_diffexprresults(self):
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="log1p")
        result = dge(
            target=xd,
            target_cell_type_tuple=("celltype", "A"),
            ref_cell_type_tuple="rest",
            method="t-test",
            verbose=False,
        )
        assert isinstance(result, DiffExprResults)

    def test_main_is_dataframe_with_expected_columns(self):
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="log1p")
        result = dge(
            target=xd,
            target_cell_type_tuple=("celltype", "A"),
            ref_cell_type_tuple="rest",
            method="t-test",
            verbose=False,
        )
        for col in ("log2foldchange", "pvalue", "padj", "scores"):
            assert col in result.main.columns, f"Missing column: {col}"

    def test_main_index_is_gene_names(self):
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="log1p")
        result = dge(
            target=xd,
            target_cell_type_tuple=("celltype", "A"),
            ref_cell_type_tuple="rest",
            verbose=False,
        )
        gene_names = list(xd.cells.table.var_names)
        assert set(result.main.index) == set(gene_names)

    def test_explicit_ref_cell_type_tuple(self):
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="log1p")
        result = dge(
            target=xd,
            target_cell_type_tuple=("celltype", "A"),
            ref_cell_type_tuple=("celltype", "B"),
            verbose=False,
        )
        assert isinstance(result, DiffExprResults)
        assert result.main is not None


# ── tl.dge: create_deg_dataframe column correctness (AC-B1) ────────────────────

class TestCreateDegDataframe:
    def test_padj_is_bh_adjusted_and_excludes_raw_only_significant_gene(self):
        """Regression for AC-B1: `padj` must hold scanpy's `pvals_adj` (BH-corrected),
        not the raw `pvals`, and a gene that is only raw-significant (not BH-significant)
        must not be plotted/counted as significant downstream (get_up_down_genes)."""
        genes = ["g0", "g1", "g2"]
        logfc = np.array([2.0, -2.0, 0.1])
        pvals = np.array([0.01, 0.02, 0.5])
        # g0: raw p < 0.05 but BH-adjusted >= 0.05 - the "plotted-significant-when-it-isn't" case
        pvals_adj = np.array([0.08, 0.03, 0.6])
        scores = np.array([3.0, -3.0, 0.2])

        adata = AnnData(
            X=np.zeros((2, len(genes))),
            var=pd.DataFrame(index=pd.Index(genes)),
        )
        adata.uns["rank_genes_groups"] = {
            "names": np.array(genes, dtype=[("DATA", object)]),
            "logfoldchanges": np.array(logfc, dtype=[("DATA", float)]),
            "pvals": np.array(pvals, dtype=[("DATA", float)]),
            "pvals_adj": np.array(pvals_adj, dtype=[("DATA", float)]),
            "scores": np.array(scores, dtype=[("DATA", float)]),
        }

        res_dict = create_deg_dataframe(adata, groups="DATA")
        df = res_dict["DATA"]

        np.testing.assert_array_equal(df["pvalue"].to_numpy(), pvals)
        np.testing.assert_array_equal(df["padj"].to_numpy(), pvals_adj)
        np.testing.assert_allclose(df["neg_log10_pvals"].to_numpy(), -np.log10(pvals_adj))

        # concrete downstream regression: g0 must not appear as "up" under the default
        # pval_col="padj", even though it was raw-significant under the old (buggy) meaning.
        genes_up, genes_down = get_up_down_genes(df.set_index("gene"))
        assert "g0" not in genes_up
        assert "g1" in genes_down


# ── tl.dge: log1p input guard (AC-B2 / AC-2) ────────────────────────────────────

class TestDgeLog1pGuard:
    def test_markerless_raw_integer_counts_raises(self):
        xd = _make_insitudata_with_celltypes()
        with pytest.raises(ValueError, match="raw integer counts"):
            dge(
                target=xd,
                target_cell_type_tuple=("celltype", "A"),
                ref_cell_type_tuple="rest",
                verbose=False,
            )

    def test_markerless_raw_integer_counts_assert_log1p_false_proceeds(self):
        xd = _make_insitudata_with_celltypes()
        result = dge(
            target=xd,
            target_cell_type_tuple=("celltype", "A"),
            ref_cell_type_tuple="rest",
            assert_log1p=False,
            verbose=False,
        )
        assert isinstance(result, DiffExprResults)

    def test_sqrt_transformed_raises(self):
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="sqrt")
        with pytest.raises(ValueError, match="sqrt"):
            dge(
                target=xd,
                target_cell_type_tuple=("celltype", "A"),
                ref_cell_type_tuple="rest",
                verbose=False,
            )

    def test_scaled_raises(self):
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="log1p", scale=True)
        with pytest.raises(ValueError, match="scaled"):
            dge(
                target=xd,
                target_cell_type_tuple=("celltype", "A"),
                ref_cell_type_tuple="rest",
                verbose=False,
            )

    def test_sqrt_transformed_assert_log1p_false_proceeds(self):
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="sqrt")
        result = dge(
            target=xd,
            target_cell_type_tuple=("celltype", "A"),
            ref_cell_type_tuple="rest",
            assert_log1p=False,
            verbose=False,
        )
        assert isinstance(result, DiffExprResults)

    def test_log1p_normalized_does_not_raise(self):
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="log1p")
        result = dge(
            target=xd,
            target_cell_type_tuple=("celltype", "A"),
            ref_cell_type_tuple="rest",
            verbose=False,
        )
        assert isinstance(result, DiffExprResults)

    def test_markerless_non_integer_warns_but_proceeds(self):
        xd = _make_insitudata_with_celltypes()
        # hand-transform floats without going through normalize_and_transform, so no
        # marker is written - a legacy-store / externally-built-AnnData stand-in.
        table = xd.cells.table
        X = table.X.toarray() if issparse(table.X) else np.asarray(table.X)
        table.X = X / 3.14159

        with pytest.warns(UserWarning, match="cannot verify"):
            result = dge(
                target=xd,
                target_cell_type_tuple=("celltype", "A"),
                ref_cell_type_tuple="rest",
                verbose=False,
            )
        assert isinstance(result, DiffExprResults)


# ── tl.dge: ambiguity check restricted to a single object (AC-B3) ──────────────

class TestDgeCrossObjectAmbiguity:
    def test_exclude_ambiguous_does_not_drop_cross_object_id_collisions(self):
        """Two distinct InSituData objects whose cell tables coincidentally share
        obs_names (both built with the same default naming) are different physical
        cells. exclude_ambiguous_assignments=True must not drop them (AC-B3) - unlike
        the same-object case, which still deduplicates genuine duplicates."""
        xd_a = _make_insitudata_with_celltypes(seed=1)
        xd_b = _make_insitudata_with_celltypes(seed=2)
        normalize_and_transform(xd_a, transformation_method="log1p")
        normalize_and_transform(xd_b, transformation_method="log1p")

        # both objects use the same default obs_names ("cell_0".."cell_14" for celltype A) -
        # a coincidental hex-ID-style collision across two distinct slides/objects.
        assert set(xd_a.cells.table.obs_names[:15]) == set(xd_b.cells.table.obs_names[:15])

        result = dge(
            target=xd_a,
            target_cell_type_tuple=("celltype", "A"),
            ref=xd_b,
            ref_cell_type_tuple=("celltype", "A"),
            exclude_ambiguous_assignments=True,
            verbose=False,
        )

        # no cells were dropped despite the fully-overlapping obs_names
        assert result.config.target_cell_number == 15
        assert result.config.ref_cell_number == 15


# ── tl.dge: identical target/reference selection raises (AC-B19) ───────────────

class TestDgeIdenticalSelectionRaises:
    def test_default_tuples_raise_without_exclude_ambiguous(self):
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="log1p")
        with pytest.raises(ValueError, match="identical selection"):
            dge(target=xd, exclude_ambiguous_assignments=False, verbose=False)

    def test_default_tuples_raise_with_exclude_ambiguous(self):
        # previously crashed on an empty object once ambiguous cells were dropped
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="log1p")
        with pytest.raises(ValueError, match="identical selection"):
            dge(target=xd, exclude_ambiguous_assignments=True, verbose=False)


# ── tl.dge: NaN rows filtered before rank_genes_groups (section 4f) ────────────

class TestDgeNanFilter:
    def test_nan_rows_removed_and_logged(self, caplog):
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="log1p")

        table = xd.cells.table
        X = table.X.toarray() if issparse(table.X) else np.array(table.X)
        X[0, 0] = np.nan
        X[1, 1] = np.nan
        table.X = X

        with _capture_insitupy_logs(caplog, logging.WARNING):
            result = dge(
                target=xd,
                target_cell_type_tuple=("celltype", "A"),
                ref_cell_type_tuple="rest",
                verbose=False,
            )

        assert not result.main["log2foldchange"].isna().any()
        assert any("NaN" in rec.getMessage() for rec in caplog.records)

    def test_nan_wiping_out_a_group_raises(self):
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="log1p")

        table = xd.cells.table
        X = table.X.toarray() if issparse(table.X) else np.array(table.X)
        # celltype A occupies the first 15 rows (see _make_insitudata_with_celltypes)
        X[:15, :] = np.nan
        table.X = X

        with pytest.raises(ValueError, match="empty"):
            dge(
                target=xd,
                target_cell_type_tuple=("celltype", "A"),
                ref_cell_type_tuple="rest",
                verbose=False,
            )


# ── tl.dge: consider_neighbors ─────────────────────────────────────────────────

class TestDgeConsiderNeighbors:
    @pytest.mark.parametrize("method", ["wilcoxon", "t-test", "t-test_overestim_var"])
    def test_neighborhood_results_populated(self, method):
        # regression: dge() passed the removed `test=` keyword to mean_gex_diff_to_neighbors
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="log1p")
        result = dge(
            target=xd,
            target_cell_type_tuple=("celltype", "A"),
            ref_cell_type_tuple=("celltype", "B"),
            method=method,
            consider_neighbors=True,
            verbose=False,
        )
        assert isinstance(result.target_neighborhood, pd.DataFrame)
        assert isinstance(result.ref_neighborhood, pd.DataFrame)

    def test_rest_reference_neighborhood_covers_all_other_types(self):
        # "rest" is resolved to a list of cell types, which the neighbor test must accept
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="log1p")
        result = dge(
            target=xd,
            target_cell_type_tuple=("celltype", "A"),
            ref_cell_type_tuple="rest",
            consider_neighbors=True,
            verbose=False,
        )
        # only celltype B (15 cells) remains as "rest"
        assert (result.ref_neighborhood["n_target_cells"] == 15).all()

    def test_unsupported_method_raises_before_dge(self):
        xd = _make_insitudata_with_celltypes()
        normalize_and_transform(xd, transformation_method="log1p")
        with pytest.raises(ValueError, match="consider_neighbors"):
            dge(
                target=xd,
                target_cell_type_tuple=("celltype", "A"),
                ref_cell_type_tuple=("celltype", "B"),
                method="logreg",
                consider_neighbors=True,
                verbose=False,
            )


# ── tl.calc_distance_of_cells_from ───────────────────────────────────────────

class TestCalcDistanceOfCellsFrom:
    def test_missing_annotation_tuple_raises(self):
        xd = _make_insitudata_with_celltypes()
        with pytest.raises(ValueError, match="annotation_tuple"):
            calc_distance_of_cells_from(xd, annotation_tuple=None)

    @staticmethod
    def _xd_with_coords(types, xs, ys=None):
        n = len(types)
        obs = pd.DataFrame({"celltype": types}, index=pd.Index([f"c{i}" for i in range(n)]))
        table = AnnData(
            X=np.ones((n, 2)), obs=obs,
            var=pd.DataFrame(index=pd.Index(["g0", "g1"])),
        )
        table.obsm["spatial"] = np.column_stack(
            [xs, ys if ys is not None else np.zeros(n)]
        ).astype(float)
        xd = InSituData(
            path=None, metadata=None, slide_id="t", sample_id="s",
            method_name="t", method_params={},
        )
        xd.cells.add_celldata(cd=CellData(table=table, boundaries=None), key="main", is_main=True)
        return xd

    def test_cell_type_distance_known_values(self):
        xd = self._xd_with_coords(["A", "A", "A", "B", "B"], [0, 10, 30, 100, 103])
        calc_distance_of_cells_from(xd, cell_type_tuple=("celltype", "A"))
        calc_distance_of_cells_from(xd, cell_type_tuple=("celltype", "B"))
        d = xd.cells.table.obsm["distance_from"]
        np.testing.assert_allclose(d["A"].to_numpy(), [10, 10, 20, 70, 73])
        np.testing.assert_allclose(d["B"].to_numpy(), [100, 90, 70, 3, 3])

    def test_cell_type_distance_coincident_cells(self):
        xd = self._xd_with_coords(["A", "A", "B"], [5, 5, 50])
        calc_distance_of_cells_from(xd, cell_type_tuple=("celltype", "A"))
        d = xd.cells.table.obsm["distance_from"]["A"].to_numpy()
        np.testing.assert_allclose(d, [0, 0, 45])

    def test_cell_type_single_target_gives_nan(self):
        xd = self._xd_with_coords(["A", "B", "B"], [0, 10, 25])
        calc_distance_of_cells_from(xd, cell_type_tuple=("celltype", "A"))
        d = xd.cells.table.obsm["distance_from"]["A"].to_numpy()
        assert np.isnan(d[0])
        np.testing.assert_allclose(d[1:], [10, 25])

    def test_cell_type_list_of_values(self):
        xd = self._xd_with_coords(["A", "B", "C"], [0, 10, 40])
        calc_distance_of_cells_from(xd, cell_type_tuple=("celltype", ["A", "B"]))
        d = xd.cells.table.obsm["distance_from"]
        assert "A+B" in d.columns
        np.testing.assert_allclose(d["A+B"].to_numpy(), [10, 10, 30])

    def test_cell_type_region_restricts_sources_only(self):
        xd = self._xd_with_coords(["A", "B", "B", "B"], [0, 10, 20, 100])
        zone = Polygon([(5, -5), (25, -5), (25, 5), (5, 5)])
        gdf = gpd.GeoDataFrame(
            {"id": ["z_0"], "name": ["z"], "geometry": [zone], "color": ["#ff0000"]}
        )
        xd._regions.add_data(data=gdf, key="zones", scale_factor=1.0)
        calc_distance_of_cells_from(
            xd, cell_type_tuple=("celltype", "A"), region_tuple=("zones", "z")
        )
        d = xd.cells.table.obsm["distance_from"]["A"].to_numpy()
        # cells 1, 2 are inside the region and measure to the target outside it
        np.testing.assert_allclose(d[1:3], [10, 20])
        assert np.isnan(d[0]) and np.isnan(d[3])

    def test_cell_type_unknown_column_or_value_raises(self):
        xd = self._xd_with_coords(["A", "B"], [0, 1])
        with pytest.raises(KeyError):
            calc_distance_of_cells_from(xd, cell_type_tuple=("nope", "A"))
        with pytest.raises(ValueError, match="No cell"):
            calc_distance_of_cells_from(xd, cell_type_tuple=("celltype", "Z"))

    def test_annotation_and_cell_type_both_or_none_raises(self):
        xd = self._xd_with_coords(["A", "B"], [0, 1])
        with pytest.raises(ValueError, match="exactly one"):
            calc_distance_of_cells_from(xd)
        with pytest.raises(ValueError, match="exactly one"):
            calc_distance_of_cells_from(
                xd, annotation_tuple=("k", "n"), cell_type_tuple=("celltype", "A")
            )

    def test_distance_stored_in_obsm(self):
        xd = _make_insitudata_with_celltypes()

        # Add a rectangle annotation to the InSituData
        # parse_geopandas expects an "id" column (used as index)
        rect = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
        gdf = gpd.GeoDataFrame(
            {"id": ["boundary_0"], "name": ["boundary"], "geometry": [rect], "color": ["#ff0000"]}
        )
        xd._annotations.add_data(data=gdf, key="my_annot", scale_factor=1.0)

        calc_distance_of_cells_from(
            xd,
            annotation_tuple=("my_annot", "boundary"),
            key_to_save="boundary_dist",
        )

        table = xd.cells.table
        assert "distance_from" in table.obsm
        assert "boundary_dist" in table.obsm["distance_from"].columns

    def test_distance_values_are_nonnegative(self):
        xd = _make_insitudata_with_celltypes()
        rect = Polygon([(0, 0), (200, 0), (200, 200), (0, 200)])
        gdf = gpd.GeoDataFrame(
            {"id": ["roi_0"], "name": ["roi"], "geometry": [rect], "color": ["#ff0000"]}
        )
        xd._annotations.add_data(data=gdf, key="rois", scale_factor=1.0)

        calc_distance_of_cells_from(xd, annotation_tuple=("rois", "roi"))

        distances = xd.cells.table.obsm["distance_from"]["roi"]
        assert (distances >= 0).all()

    def test_region_restriction_includes_overlapping_regions(self):
        # AC-B10: a cell assigned to overlapping regions (stored as
        # "A & B") must still be included when restricting to a single
        # region name, instead of being excluded by an exact string match.
        xd = _make_insitudata_with_celltypes()

        # overlapping region polygons under key "zones"
        poly_a = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
        poly_b = Polygon([(5, 5), (15, 5), (15, 15), (5, 15)])
        zones_gdf = gpd.GeoDataFrame(
            {
                "id": ["A_0", "B_0"],
                "name": ["A", "B"],
                "geometry": [poly_a, poly_b],
                "color": ["#ff0000", "#0000ff"],
            }
        )
        xd._regions.add_data(data=zones_gdf, key="zones", scale_factor=1.0)

        # place one cell inside the overlap of A and B
        xd.cells.table.obsm["spatial"][0] = [7.0, 7.0]
        overlap_cell = xd.cells.table.obs_names[0]

        # annotation to compute distance from
        rect = Polygon([(0, 0), (200, 0), (200, 200), (0, 200)])
        annot_gdf = gpd.GeoDataFrame(
            {"id": ["roi_0"], "name": ["roi"], "geometry": [rect], "color": ["#ff0000"]}
        )
        xd._annotations.add_data(data=annot_gdf, key="rois", scale_factor=1.0)

        calc_distance_of_cells_from(
            xd,
            annotation_tuple=("rois", "roi"),
            region_tuple=("zones", "A"),
        )

        # the overlap cell is assigned "A & B" in obsm["regions"]["zones"];
        # restricting to region "A" must still include it (finite distance)
        assert xd.cells.table.obsm["regions"]["zones"][overlap_cell] == "A & B"
        distance = xd.cells.table.obsm["distance_from"]["roi"][overlap_cell]
        assert np.isfinite(distance)

    def test_key_to_save_overwrite_warns(self, caplog):
        xd = _make_insitudata_with_celltypes()
        rect = Polygon([(0, 0), (200, 0), (200, 200), (0, 200)])
        gdf = gpd.GeoDataFrame(
            {"id": ["roi_0"], "name": ["roi"], "geometry": [rect], "color": ["#ff0000"]}
        )
        xd._annotations.add_data(data=gdf, key="rois", scale_factor=1.0)

        calc_distance_of_cells_from(xd, annotation_tuple=("rois", "roi"), key_to_save="roi_dist")

        with _capture_insitupy_logs(caplog, logging.WARNING, logger_name="insitupy.tools.distance"):
            calc_distance_of_cells_from(xd, annotation_tuple=("rois", "roi"), key_to_save="roi_dist")

        assert any("Overwriting existing distances" in rec.getMessage() for rec in caplog.records)


# ── tl.calculate_gex_diff_to_neighbors ───────────────────────────────────────

class TestCalculateGexDiffToNeighbors:
    # NOTE: _make_adata_with_spatial builds raw integer counts with no transformation
    # marker; these tests exercise the function's I/O shape, not DGE scientific
    # correctness, so they opt out of the log1p guard (AC-B2/AC-2) via assert_log1p=False.
    def test_returns_four_tuple(self):
        adata = _make_adata_with_spatial(n_cells=20, n_genes=8)
        result = calculate_gex_diff_to_neighbors(
            adata, radius=200.0, strategy="mean", assert_log1p=False, verbose=False
        )
        assert isinstance(result, tuple)
        assert len(result) == 4

    def test_first_element_is_dataframe(self):
        adata = _make_adata_with_spatial(n_cells=20, n_genes=8)
        df, A, diffs, qc = calculate_gex_diff_to_neighbors(
            adata, radius=200.0, strategy="mean", assert_log1p=False, verbose=False
        )
        assert isinstance(df, pd.DataFrame)

    def test_adjacency_matrix_shape(self):
        adata = _make_adata_with_spatial(n_cells=20, n_genes=8)
        df, A, diffs, qc = calculate_gex_diff_to_neighbors(
            adata, radius=200.0, strategy="mean", assert_log1p=False, verbose=False
        )
        n = adata.n_obs
        assert A.shape == (n, n)

    def test_qc_stats_is_dict(self):
        adata = _make_adata_with_spatial(n_cells=20, n_genes=8)
        df, A, diffs, qc = calculate_gex_diff_to_neighbors(
            adata, radius=200.0, strategy="mean", assert_log1p=False, verbose=False
        )
        assert isinstance(qc, dict)

    def test_log1p_guard_fires_on_raw_counts(self):
        # Direct coverage of the AC-B2/AC-2 guard on this function (not only via dge):
        # a marker-less raw integer-count matrix must raise unless assert_log1p=False.
        adata = _make_adata_with_spatial(n_cells=20, n_genes=8)
        with pytest.raises(ValueError, match="raw integer counts"):
            calculate_gex_diff_to_neighbors(
                adata, radius=200.0, strategy="mean", verbose=False
            )

    def test_celltype_list_excludes_each_cells_own_type(self):
        # A0, A1 and B0 are mutual neighbors; C0 is far away and not a target.
        # With celltype ["A", "B"], A0 must keep B0 but drop A1 (own type), and
        # B0 must keep both A cells.
        adata = AnnData(
            X=np.ones((4, 2)),
            obs=pd.DataFrame({"celltype": ["A", "A", "B", "C"]},
                             index=pd.Index(["A0", "A1", "B0", "C0"])),
        )
        adata.obsm["spatial"] = np.array([[0, 0], [1, 0], [0, 1], [500, 500]], dtype=float)
        _, A, _, qc = calculate_gex_diff_to_neighbors(
            adata, radius=5.0, celltype_tuple=("celltype", ["A", "B"]),
            assert_log1p=False, verbose=False,
        )
        A = A.toarray()
        assert qc["n_cells_target"] == 3
        assert A[0, 1] == 0 and A[0, 2] > 0
        assert A[2, 0] > 0 and A[2, 1] > 0

    def test_wrapper_accepts_deprecated_test_argument(self):
        adata = _make_adata_with_spatial(n_cells=20, n_genes=8)
        adata.X = np.log1p(adata.X)  # the wrapper has no assert_log1p opt-out
        with pytest.warns(DeprecationWarning, match="'test' is deprecated"):
            _, _, _, qc = mean_gex_diff_to_neighbors(
                adata, radius=200.0, test="t-test", verbose=False
            )
        assert qc["test_used"] == "t-test"


# ── pp.pseudobulk / neighborhoods_pseudobulk (AC-B4, AC-A2, AC-B14) ────────────

def _make_experiment_with_celltypes(n_samples=1, add_counts_layer=False):
    """Build an InSituExperiment from `_make_insitudata_with_celltypes` samples."""
    exp = InSituExperiment()
    for i in range(n_samples):
        xd = _make_insitudata_with_celltypes(seed=i)
        if add_counts_layer:
            xd.cells.table.layers["counts"] = xd.cells.table.X.copy()
        exp._data.append(xd)
    exp._metadata = pd.DataFrame({"uid": [f"s{i}" for i in range(n_samples)]})
    return exp


class TestNeighborhoodsPseudobulkOwnTypeExclusion:
    """AC-B4: a cell type's own cells must not be counted in its own neighborhood."""

    def test_own_type_excluded_and_isolated_type_skipped(self, caplog):
        pytest.importorskip("decoupler")
        # A0/A1 are mutual neighbors (same type); B0 is a neighbor of both A0 and A1
        # but a different type; C0 is far from everything (isolated).
        # Type A's corrected neighborhood must equal B0's counts only - the pre-fix
        # code would additionally sum in A1 (the same-type neighbor of A0).
        X = np.array([
            [5, 3, 1],  # A0
            [2, 2, 2],  # A1
            [7, 0, 4],  # B0
            [1, 1, 1],  # C0 (isolated)
        ], dtype=float)
        obs = pd.DataFrame(
            {"celltype": ["A", "A", "B", "C"], "uid": ["s0"] * 4},
            index=["A0", "A1", "B0", "C0"],
        )
        var = pd.DataFrame(index=["g0", "g1", "g2"])
        adata = AnnData(X=X, obs=obs, var=var)
        coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1000.0, 1000.0]])
        adata.obsm["spatial"] = coords

        with _capture_insitupy_logs(
            caplog, logging.WARNING, logger_name="insitupy.preprocessing.pseudobulk"
        ):
            pdata = neighborhoods_pseudobulk(
                adata, coords, celltype_col="celltype", counts_layer=None,
                sample_col="uid", radius=2.0,
            )

        a_row = pdata[pdata.obs["celltype"] == "A"]
        assert a_row.shape[0] == 1
        np.testing.assert_array_equal(np.asarray(a_row.X).ravel(), X[2])  # B0 only

        # C is isolated (no other-type neighbor within radius) - skipped, not raised.
        assert "C" not in set(pdata.obs["celltype"])
        assert any(
            "no cells of another type" in r.message for r in caplog.records
        )


class TestPseudobulkUidScoping:
    """AC-B14: pseudobulk() must not leave a stray obs['uid'] column on user tables."""

    def test_uid_column_not_persisted_on_cell_tables(self):
        pytest.importorskip("decoupler")
        exp = _make_experiment_with_celltypes(n_samples=2)
        xd1, xd2 = exp._data[0], exp._data[1]
        # Simulate a pre-existing "uid" column with an unrelated value on one sample.
        xd2.cells.table.obs["uid"] = "orig_value"

        result = pseudobulk(exp, celltype_col="celltype", counts_layer=None)

        assert "uid" not in xd1.cells.table.obs.columns
        assert (xd2.cells.table.obs["uid"] == "orig_value").all()
        assert result.shape[0] > 0


class TestPseudobulkCountsLayerDefault:
    """AC-A2: counts_layer defaults to 'counts' and raises a clear error when absent."""

    def test_default_raises_without_counts_layer(self):
        pytest.importorskip("decoupler")
        exp = _make_experiment_with_celltypes(n_samples=1, add_counts_layer=False)
        with pytest.raises(ValueError, match="normalize_and_transform"):
            pseudobulk(exp, celltype_col="celltype")

    def test_explicit_none_or_present_counts_layer_proceeds(self):
        pytest.importorskip("decoupler")
        exp_none = _make_experiment_with_celltypes(n_samples=1, add_counts_layer=False)
        result_none = pseudobulk(exp_none, celltype_col="celltype", counts_layer=None)
        assert result_none.shape[0] > 0

        exp_counts = _make_experiment_with_celltypes(n_samples=1, add_counts_layer=True)
        result_counts = pseudobulk(exp_counts, celltype_col="celltype")
        assert result_counts.shape[0] > 0


# ── containers.results.DiffExprResults - index uniqueness (AC-B15 / #437) ──────

class TestDiffExprResultsIndexUniqueness:
    def test_duplicated_index_raises(self):
        config = DiffExprConfigCollector(mode="pseudobulk", method_params={})
        df = pd.DataFrame(
            {"log2foldchange": [1.0, 2.0, 3.0], "padj": [0.1, 0.2, 0.3]},
            index=["g0", "g0", "g1"],
        )
        with pytest.raises(ValueError, match="duplicate"):
            DiffExprResults(main=df, config=config)

    def test_unique_index_constructs_without_error(self):
        config = DiffExprConfigCollector(mode="pseudobulk", method_params={})
        df = pd.DataFrame(
            {"log2foldchange": [1.0, 2.0, 3.0], "padj": [0.1, 0.2, 0.3]},
            index=["g0", "g1", "g2"],
        )
        result = DiffExprResults(main=df, config=config)
        assert len(result.main) == 3


# ── containers.results.DiffExprResults - results without config ────────────────

def _dge_df():
    return pd.DataFrame(
        {"log2foldchange": [1.0, 2.0, 3.0], "padj": [0.1, 0.2, 0.3]},
        index=["g0", "g1", "g2"],
    )


class TestDiffExprResultsWithoutConfig:
    def test_roundtrip_without_config(self, tmp_path):
        result = DiffExprResults(main=_dge_df(), config=None)
        result.save(tmp_path / "r")
        assert not (tmp_path / "r" / "config.toml").exists()

        loaded = DiffExprResults.read(tmp_path / "r")
        assert loaded.config is None
        loaded.save(tmp_path / "r", overwrite=True)
        assert (tmp_path / "r" / "main.csv").is_file()

    def test_read_directory_without_config_toml_then_save(self, tmp_path):
        src = tmp_path / "handmade"
        src.mkdir()
        _dge_df().to_csv(src / "main.csv")
        loaded = DiffExprResults.read(src)
        assert loaded.config is None
        loaded.save(tmp_path / "other")
        assert (tmp_path / "other" / "main.csv").is_file()

    def test_overwrite_keeps_data_when_config_missing(self, tmp_path):
        src = tmp_path / "handmade"
        src.mkdir()
        _dge_df().to_csv(src / "main.csv")
        DiffExprResults.read(src).save(src, overwrite=True)
        assert len(pd.read_csv(src / "main.csv", index_col=0)) == 3

    def test_summary_with_and_without_config(self):
        config = DiffExprConfigCollector(mode="pseudobulk", method_params={})
        text = DiffExprResults(main=_dge_df(), config=config).summary()
        assert "Configuration:" in text
        assert "bound method" not in text
        assert "pseudobulk" in text
        assert "Configuration" not in DiffExprResults(main=_dge_df(), config=None).summary()

    def test_empty_dict_config_is_none(self):
        assert DiffExprResults(main=_dge_df(), config={}).config is None

    @pytest.mark.parametrize("bad", ["x", {"mode": "pseudobulk"}, 3])
    def test_invalid_config_raises(self, bad):
        with pytest.raises(TypeError, match="DiffExprConfigCollector"):
            DiffExprResults(main=_dge_df(), config=bad)


# ── tl.pseudobulk_dge ────────────────────────────────────────────────────────

class TestPseudobulkDge:
    def test_missing_pydeseq2_fails_before_any_work(self, monkeypatch):
        """pydeseq2 is optional: without it, pseudobulk_dge must raise an ImportError with the
        install hint up front, not after the filtering and QC plots."""
        monkeypatch.setitem(sys.modules, "pydeseq2", None)  # makes `import pydeseq2` fail
        pdata = AnnData(
            X=np.ones((4, 5)),
            obs=pd.DataFrame({"celltype": ["A"] * 4}, index=[f"s{i}" for i in range(4)]),
        )
        # The condition column is missing too: the dependency check must come first.
        with pytest.raises(ImportError, match=r'pip install "pydeseq2>=0\.5"'):
            pseudobulk_dge(
                pdata=pdata,
                dge_setup=("condition", "treated", "control"),
                celltype_col="celltype",
                celltype="A",
                plot_qc=False,
                verbose=False,
            )

    @pytest.mark.parametrize("installed, too_old", [("0.4.12", True), ("0.5.0", False), ("1.0.0", False)])
    def test_pydeseq2_version_floor(self, monkeypatch, installed, too_old):
        """pydeseq2 < 0.5 lacks the formula ``design=`` API used by pseudobulk_dge; such an
        install must be refused with an upgrade hint (0.4.12 < 0.5 must not compare as strings)."""
        import insitupy.tools.pseudobulk as psb

        monkeypatch.setattr(psb, "try_import", lambda *args, **kwargs: None)
        monkeypatch.setattr(psb, "version", lambda name: installed)
        if too_old:
            with pytest.raises(ImportError, match=r"requires pydeseq2>=0\.5, but 0\.4\.12"):
                psb._require_pydeseq2()
        else:
            psb._require_pydeseq2()

    def test_missing_condition_column_raises(self):
        pytest.importorskip("pydeseq2")
        pdata = AnnData(
            X=np.ones((4, 5)),
            obs=pd.DataFrame(
                {"celltype": ["A", "A", "B", "B"]},
                index=[f"s{i}" for i in range(4)],
            ),
            var=pd.DataFrame(index=[f"g{j}" for j in range(5)]),
        )
        with pytest.raises(ValueError, match="Condition column"):
            pseudobulk_dge(
                pdata=pdata,
                dge_setup=("condition", "treated", "control"),
                celltype_col="celltype",
                celltype="A",
                plot_qc=False,
                verbose=False,
            )

    def test_missing_target_condition_raises(self):
        pytest.importorskip("pydeseq2")
        pdata = AnnData(
            X=np.ones((4, 5)),
            obs=pd.DataFrame(
                {"condition": ["treated", "treated", "control", "control"],
                 "celltype": ["A", "A", "A", "A"]},
                index=[f"s{i}" for i in range(4)],
            ),
            var=pd.DataFrame(index=[f"g{j}" for j in range(5)]),
        )
        with pytest.raises(ValueError, match="Target condition"):
            pseudobulk_dge(
                pdata=pdata,
                dge_setup=("condition", "missing_cond", "control"),
                celltype_col="celltype",
                celltype="A",
                plot_qc=False,
                verbose=False,
            )

    def test_full_analysis(self):
        pytest.skip("requires real pseudobulk dataset with PyDESeq2")

    def test_does_not_mutate_caller_pdata_and_config_is_populated(self):
        """AC-B14: pseudobulk_dge must not mutate the caller's pdata (decoupler's
        filter_samples defaults to inplace=True) and config.method_params['pseudobulk']
        must be a populated dict, not None (the `{...}.update(...)` return-value bug)."""
        pytest.importorskip("pydeseq2")
        dc = pytest.importorskip("decoupler")

        rng = np.random.default_rng(0)
        n_per_sample = 20
        n_genes = 8
        uids, conds = [], []
        for cond in ("treated", "control"):
            for rep in range(4):
                uid = f"{cond}_{rep}"
                uids.extend([uid] * n_per_sample)
                conds.extend([cond] * n_per_sample)
        n = len(uids)
        X = rng.integers(5, 30, size=(n, n_genes)).astype(float)
        cond_arr = np.array(conds)
        X[cond_arr == "treated", :4] += 20  # inject a real DE signal
        obs = pd.DataFrame({"uid": uids, "condition": conds, "celltype": "cellA"})
        var = pd.DataFrame(index=[f"g{j}" for j in range(n_genes)])
        adata = AnnData(X=X, obs=obs, var=var)
        pdata = dc.pp.pseudobulk(
            adata=adata, sample_col="uid", groups_col="celltype", layer=None, mode="sum"
        )
        pdata.uns["pseudobulk_settings"] = {"celltype_col": "celltype", "mode": "sum"}

        snapshot_shape = pdata.shape
        snapshot_obs = pdata.obs.copy()

        result = pseudobulk_dge(
            pdata=pdata,
            dge_setup=("condition", "treated", "control"),
            celltype_col="celltype",
            celltype="cellA",
            plot_qc=False,
            min_cells=1,
            min_counts=1,
            filter_by_expr_kwargs={"min_count": 0, "min_total_count": 0, "large_n": 0, "min_prop": 0.0},
            filter_by_prop_kwargs={"min_prop": 0.0, "min_smpls": 1},
            verbose=False,
        )

        # Caller's pdata is untouched (shape and obs equal the pre-call snapshot).
        assert pdata.shape == snapshot_shape
        assert pdata.obs.equals(snapshot_obs)

        # method_params["pseudobulk"] is a populated dict, not None.
        pb_params = result.config.method_params["pseudobulk"]
        assert isinstance(pb_params, dict)
        assert pb_params["min_cells"] == 1
        assert pb_params["min_counts"] == 1


# ── ShapesData.add_data / InSituData convenience conversions ──────────────────

def _make_polygon_gdf(name: str, coords=None) -> gpd.GeoDataFrame:
    if coords is None:
        coords = [(0, 0), (10, 0), (10, 10), (0, 10)]
    poly = Polygon(coords)
    return gpd.GeoDataFrame(
        {"id": [f"{name}_0"], "name": [name], "geometry": [poly], "color": ["#ff0000"]}
    )


class TestAddDataScaleFactor:
    def test_raises_when_scale_factor_omitted(self):
        from insitupy.containers import AnnotationsData
        ann = AnnotationsData()
        gdf = _make_polygon_gdf("roi")
        with pytest.raises(ValueError, match="scale_factor is required"):
            ann.add_data(data=gdf, key="test")


class TestAnnotationsToRegions:
    def test_round_trip_geometry_preserved(self):
        xd = _make_insitudata_with_celltypes()
        gdf = _make_polygon_gdf("Tumor")
        xd._annotations.add_data(data=gdf, key="pathology", scale_factor=1.0)

        xd.annotations_to_regions(key="pathology")

        assert "pathology" in xd.regions.keys()
        region_geom = xd.regions["pathology"].geometry.iloc[0]
        annot_geom = xd.annotations["pathology"].geometry.iloc[0]
        assert region_geom.equals(annot_geom)

    def test_custom_region_key(self):
        xd = _make_insitudata_with_celltypes()
        gdf = _make_polygon_gdf("Tumor")
        xd._annotations.add_data(data=gdf, key="pathology", scale_factor=1.0)

        xd.annotations_to_regions(key="pathology", region_key="tumor_region")

        assert "tumor_region" in xd.regions.keys()
        assert "pathology" not in xd.regions.keys()

    def test_missing_key_raises(self):
        xd = _make_insitudata_with_celltypes()
        with pytest.raises(KeyError, match="not found"):
            xd.annotations_to_regions(key="nonexistent")

    def test_name_filter_applied(self):
        xd = _make_insitudata_with_celltypes()
        poly_a = Polygon([(0, 0), (5, 0), (5, 5), (0, 5)])
        poly_b = Polygon([(10, 10), (20, 10), (20, 20), (10, 20)])
        gdf = gpd.GeoDataFrame({
            "id": ["a_0", "b_0"],
            "name": ["Tumor", "Stroma"],
            "geometry": [poly_a, poly_b],
            "color": ["#ff0000", "#0000ff"],
        })
        xd._annotations.add_data(data=gdf, key="pathology", scale_factor=1.0)

        xd.annotations_to_regions(key="pathology", name_filter="Tumor")

        region_df = xd.regions["pathology"]
        assert list(region_df["name"]) == ["Tumor"]


class TestRegionsToAnnotations:
    def test_round_trip_geometry_preserved(self):
        xd = _make_insitudata_with_celltypes()
        gdf = _make_polygon_gdf("Tumor")
        xd._regions.add_data(data=gdf, key="pathology", scale_factor=1.0)

        xd.regions_to_annotations(key="pathology")

        assert "pathology" in xd.annotations.keys()
        annot_geom = xd.annotations["pathology"].geometry.iloc[0]
        region_geom = xd.regions["pathology"].geometry.iloc[0]
        assert annot_geom.equals(region_geom)

    def test_custom_annotation_key(self):
        xd = _make_insitudata_with_celltypes()
        gdf = _make_polygon_gdf("Tumor")
        xd._regions.add_data(data=gdf, key="pathology", scale_factor=1.0)

        xd.regions_to_annotations(key="pathology", annotation_key="pathology_annot")

        assert "pathology_annot" in xd.annotations.keys()
        assert "pathology" not in xd.annotations.keys()

    def test_missing_key_raises(self):
        xd = _make_insitudata_with_celltypes()
        with pytest.raises(KeyError, match="not found"):
            xd.regions_to_annotations(key="nonexistent")
