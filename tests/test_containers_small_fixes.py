"""Regression tests for container fixes from ultrareview Run C (R-C1, R-C2, R-C5, R-C7)."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from shapely.geometry import Point

from insitupy.containers.cell_data import CellData
from insitupy.containers.multi_cell_data import MultiCellData
from insitupy.containers.multi_spatial_units_data import MultiSpatialUnitsData
from insitupy.containers.spatial_units_data import SpatialUnitsData


def _geometry_only_units(names=("u1", "u2")):
    gdf = gpd.GeoDataFrame({"name": list(names),
                            "geometry": [Point(i, i).buffer(0.4) for i in range(len(names))]})
    return SpatialUnitsData(shapes=gdf, data=None, unit_type="niche")


def _celldata(n=3):
    table = AnnData(
        X=np.ones((n, 2)),
        obs=pd.DataFrame(index=pd.Index([f"c{i}" for i in range(n)])),
        var=pd.DataFrame(index=["g1", "g2"]),
    )
    table.obsm["spatial"] = np.arange(n * 2, dtype=float).reshape(n, 2)
    return CellData(table=table, boundaries=None)


def test_geometry_only_units_layer_round_trips(tmp_path):
    # R-C1: save() skips data.h5ad when there is no table; read() must load that layer back
    musd = MultiSpatialUnitsData()
    musd.add_units(_geometry_only_units(), key="niches", is_main=True)
    musd.save(tmp_path / "units")

    back = MultiSpatialUnitsData.read(tmp_path / "units")

    layer = back["niches"]
    assert layer.table is None
    assert len(layer) == 2
    assert "2 geometries" in repr(layer)


def test_units_repr_without_main_layer():
    # R-C2: an explicit is_main=False on the first layer leaves no main layer set
    musd = MultiSpatialUnitsData()
    musd.add_units(_geometry_only_units(), key="niches", is_main=False)

    text = repr(musd)

    assert "without main layer" in text
    assert "'niches'" in text


def test_cells_repr_without_main_layer():
    # R-C7: same for add_celldata() with an explicit is_main=False
    mcd = MultiCellData()
    mcd.add_celldata(cd=_celldata(), key="proseg", is_main=False)

    text = repr(mcd)

    assert "without main layer" in text
    assert "'proseg'" in text


def test_add_celldata_first_layer_becomes_main_by_default():
    # U-B6: the default (is_main=None) promotes the first layer only
    mcd = MultiCellData()
    mcd.add_celldata(cd=_celldata(3), key="a")
    mcd.add_celldata(cd=_celldata(4), key="b")

    assert mcd.main_key == "a"
    assert mcd.table.n_obs == 3
    assert "b" in mcd


def test_add_units_first_layer_becomes_main_by_default():
    # U-B6 (units): same default as cells
    musd = MultiSpatialUnitsData()
    musd.add_units(_geometry_only_units(), key="first")
    musd.add_units(_geometry_only_units(), key="second")

    assert musd.main_key == "first"


def test_celldata_without_main_layer_raises_instead_of_logging_empty():
    # U-B6: layers present but no main -> a clear error, not "object is empty" and None
    mcd = MultiCellData()
    mcd.add_celldata(cd=_celldata(), key="proseg", is_main=False)

    with pytest.raises(ValueError, match="No main layer set.*proseg"):
        mcd.table
    with pytest.raises(ValueError, match="No main layer set"):
        mcd.boundaries
    # an empty object keeps the old lenient behaviour
    assert MultiCellData().table is None

    mcd.set_main("proseg")
    assert mcd.table.n_obs == 3


def test_get_cell_layer_without_main_raises_clear_error():
    from insitupy.containers._utils import _get_cell_layer

    mcd = MultiCellData()
    mcd.add_celldata(cd=_celldata(), key="proseg", is_main=False)

    with pytest.raises(ValueError, match="No main layer set"):
        _get_cell_layer(mcd, None)


def test_image_data_missing_key_raises_keyerror_with_names():
    # U-B4: images["typo"] used to return None and fail later
    from insitupy.containers.image_data import ImageData

    images = ImageData()
    images._names = ["DAPI"]
    images._data = {"DAPI": object()}

    with pytest.raises(KeyError, match="'typo' not found.*DAPI"):
        images["typo"]
    assert images["DAPI"] is images._data["DAPI"]


def test_multicelldata_read_accepts_str_path(tmp_path):
    # R-C5: the path was joined with `/` before being converted to Path
    mcd = MultiCellData()
    mcd.add_celldata(cd=_celldata(), key="main", is_main=True)
    mcd.save(tmp_path / "cells")

    back = MultiCellData.read(str(tmp_path / "cells"))

    assert back.main_key == "main"
    assert back["main"].table.n_obs == 3
