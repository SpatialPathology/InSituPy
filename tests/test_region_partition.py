"""Regions partition the tissue: overlap within one key raises / warns (GitHub #271)."""

import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from shapely.geometry import box

from insitupy._core.data import InSituData
from insitupy.containers.cell_data import CellData
from insitupy.containers.io import _read_shapesdata
from insitupy.containers.shapes_data import AnnotationsData, RegionsData
from insitupy.experiment.data import InSituExperiment
from insitupy.utils.geo import _region_overlaps


def _gdf(items):
    return gpd.GeoDataFrame(
        {
            "id": [n for n, _ in items],
            "name": [n for n, _ in items],
            "geometry": [g for _, g in items],
            "color": ["#ff0000"] * len(items),
        }
    )


OVERLAPPING = [("A", box(0, 0, 20, 20)), ("B", box(10, 0, 30, 20))]  # overlap 10x20 = 200
TOUCHING = [("A", box(0, 0, 20, 20)), ("B", box(20, 0, 40, 20))]


def test_region_overlaps_pairs_and_areas():
    df = _gdf(OVERLAPPING + [("C", box(100, 100, 110, 110)), ("D", box(12, 2, 14, 4))])
    res = {(a, b): area for a, b, area in _region_overlaps(df)}
    assert res[("A", "B")] == pytest.approx(200)
    assert res[("A", "D")] == pytest.approx(4)  # containment counts
    assert res[("B", "D")] == pytest.approx(4)
    assert not any("C" in pair for pair in res)


def test_region_overlaps_touching_and_tolerance():
    assert _region_overlaps(_gdf(TOUCHING)) == []
    sliver = _gdf([("A", box(0, 0, 20, 20)), ("B", box(19.9, 0, 40, 5))])  # 0.1 x 5 = 0.5 um2
    assert _region_overlaps(sliver) == []
    assert len(_region_overlaps(sliver, min_area=0.1)) == 1


def test_region_overlaps_invalid_polygon_does_not_raise():
    bowtie = box(0, 0, 1, 1).__class__([(0, 0), (10, 10), (10, 0), (0, 10)])  # self-intersecting
    df = _gdf([("A", bowtie), ("B", box(4, 0, 6, 10))])
    _region_overlaps(df)


def test_add_data_overlap_raises_and_stores_nothing():
    reg = RegionsData()
    with pytest.raises(ValueError, match='"A" and "B" overlap') as exc:
        reg.add_data(data=_gdf(OVERLAPPING), key="k", scale_factor=1.0)
    assert "separate region key" in str(exc.value)
    assert "k" not in reg.keys()


def test_add_data_touching_and_other_key_ok():
    reg = RegionsData()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reg.add_data(data=_gdf(TOUCHING), key="k1", scale_factor=1.0)
        # the same geometry in a different key is never a conflict
        reg.add_data(data=_gdf([("A", box(0, 0, 40, 20))]), key="k2", scale_factor=1.0)


def test_add_data_overlap_on_update_raises_and_keeps_old_state():
    reg = RegionsData()
    reg.add_data(data=_gdf(TOUCHING), key="k", scale_factor=1.0)
    with pytest.raises(ValueError, match="overlap"):
        reg.add_data(data=_gdf([("B", box(10, 0, 30, 20))]), key="k", scale_factor=1.0)
    assert reg["k"].loc["B", "geometry"].bounds == (20.0, 0.0, 40.0, 20.0)


def test_warn_mode_stores_with_warning():
    reg = RegionsData()
    with pytest.warns(UserWarning, match="overlap"):
        reg.add_data(data=_gdf(OVERLAPPING), key="k", scale_factor=1.0, _overlap="warn")
    assert len(reg["k"]) == 2


def test_annotations_may_overlap():
    ann = AnnotationsData()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ann.add_data(data=_gdf(OVERLAPPING), key="k", scale_factor=1.0)


def test_read_saved_overlapping_regions_warns_not_raises(tmp_path):
    reg = RegionsData()
    reg.add_data(data=_gdf(OVERLAPPING), key="k", scale_factor=1.0, _overlap="warn")
    reg.save(tmp_path / "regions")
    with pytest.warns(UserWarning, match="overlap"):
        loaded = _read_shapesdata(tmp_path / "regions", mode="regions")
    assert len(loaded["k"]) == 2


def test_annotations_to_regions_overlap_raises():
    ann = AnnotationsData()
    ann.add_data(data=_gdf(OVERLAPPING), key="k", scale_factor=1.0)
    with pytest.raises(ValueError, match="overlap"):
        ann.to_regions()


def _insitudata_with_regions(items):
    rng = np.random.default_rng(0)
    xd = InSituData(path=None, metadata=None, slide_id="s", sample_id="s1",
                    method_name="test", method_params={})
    n = 40
    table = AnnData(
        X=rng.integers(0, 20, size=(n, 3)).astype(float),
        obs=pd.DataFrame(index=pd.Index([f"c{i}" for i in range(n)])),
        var=pd.DataFrame(index=pd.Index([f"g{j}" for j in range(3)])),
    )
    table.obsm["spatial"] = np.column_stack([rng.random(n) * 28 + 1, rng.random(n) * 18 + 1])
    xd.cells.add_celldata(cd=CellData(table=table, boundaries=None), key="main", is_main=True)
    xd.regions.add_data(data=_gdf(items), key="k", scale_factor=1.0, _overlap="warn")
    return xd


def test_from_regions_overlap_error_by_default():
    xd = _insitudata_with_regions(OVERLAPPING)
    with pytest.raises(ValueError, match='"A" and "B" overlap'):
        InSituExperiment.from_regions(xd, region_key="k")


def test_from_regions_overlap_warn_duplicates_cells_ignore_is_silent():
    xd = _insitudata_with_regions(OVERLAPPING)
    with pytest.warns(UserWarning, match="overlap"):
        exp = InSituExperiment.from_regions(xd, region_key="k", on_overlap="warn")
    assert sum(d.cells.table.n_obs for d in exp.data) > xd.cells.table.n_obs
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*overlap.*")
        InSituExperiment.from_regions(xd, region_key="k", on_overlap="ignore")


def test_from_regions_touching_and_subset_ok():
    xd = _insitudata_with_regions(TOUCHING)
    exp = InSituExperiment.from_regions(xd, region_key="k")
    assert sum(d.cells.table.n_obs for d in exp.data) == xd.cells.table.n_obs
    # overlapping pair, but only one of the two is selected
    xd = _insitudata_with_regions(OVERLAPPING)
    InSituExperiment.from_regions(xd, region_key="k", region_names="A")


def test_from_regions_invalid_on_overlap():
    xd = _insitudata_with_regions(TOUCHING)
    with pytest.raises(ValueError, match="on_overlap"):
        InSituExperiment.from_regions(xd, region_key="k", on_overlap="nope")
