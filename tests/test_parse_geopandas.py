import numpy as np
import pandas as pd
import pytest
from geopandas import GeoDataFrame
from shapely import Point
from shapely.geometry import Polygon

from insitupy._io.geo import parse_geopandas, read_qupath_geojson, write_qupath_geojson

d = {'id': ['i'],
    'objectType': ['o'],
    'name': ['n'],
    'color': ['c'],
    'geometry': [Point(0, 1)],
    'origin': ['manual']
    }

pdf = pd.DataFrame(d)

result_df = GeoDataFrame(d, geometry=d["geometry"])
result_df = result_df.set_index("id")

def test_dict_geopandas():
    assert parse_geopandas(d).equals(result_df)

def test_pandas_geopandas():
    assert parse_geopandas(pdf).equals(result_df)


def test_read_qupath_geojson_handles_non_literal_classification(monkeypatch):
    data = pd.DataFrame(
        {
            "classification": [
                '{"name": "tumor", "color": [1, 2, 3], "scale": [1, 1]}',
                "QColor(255, 0, 0)",
            ]
        }
    )

    def fake_read_file(file, engine):
        return data.copy()

    monkeypatch.setattr("insitupy._io.geo.geopandas.read_file", fake_read_file)

    result = read_qupath_geojson("dummy.geojson")

    assert result["name"].tolist() == ["tumor", "unclassified"]
    assert result["color"].tolist() == [[1, 2, 3], [0, 0, 0]]
    assert result["scale"].tolist() == [[1, 1], (1, 1)]
    assert "classification" not in result.columns


def test_write_qupath_geojson_preserves_numpy_colors(tmp_path):
    def _poly(x=0):
        return Polygon([(x, 0), (x + 10, 0), (x + 10, 10), (x, 10)])

    gdf = GeoDataFrame(
        {"name": ["A", "B"],
         "color": [np.array([250, 62, 62]), np.array([112, 112, 225])],  # numpy, like the zarr round trip
         "scale": [(1, 1), (1, 1)],
         "geometry": [_poly(0), _poly(20)]},
        geometry="geometry",
    )
    gdf.index = ["id0", "id1"]
    gdf.index.name = "id"
    gdf = gdf.set_crs(4326)

    out = tmp_path / "shapes.geojson"
    write_qupath_geojson(gdf.copy(), out)
    back = read_qupath_geojson(out)

    assert [list(c) for c in back["color"]] == [[250, 62, 62], [112, 112, 225]]


def test_write_qupath_geojson_does_not_mutate_input(tmp_path):
    # ShapesData.save() passes its live layers straight to the writer, so a mutation
    # here would add a "classification" column to the in-memory annotations
    gdf = GeoDataFrame(
        {"name": ["A"],
         "color": [[250, 62, 62]],
         "geometry": [Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])]},
        geometry="geometry",
    )
    gdf.index = ["id0"]
    gdf.index.name = "id"
    before_columns = list(gdf.columns)
    before_dtypes = gdf.dtypes.copy()

    write_qupath_geojson(gdf, tmp_path / "shapes.geojson")

    assert list(gdf.columns) == before_columns
    pd.testing.assert_series_equal(gdf.dtypes, before_dtypes)


def test_missing_uid_column_raises_value_error_naming_it():
    # U-B16: used to surface as a bare KeyError from set_index
    gdf = GeoDataFrame({"name": ["a"], "geometry": [Point(0, 1)]})

    with pytest.raises(ValueError, match="no 'id' column"):
        parse_geopandas(gdf)


def test_parse_geopandas_does_not_modify_input_gdf():
    # U-B16 side fix: the "origin" column was written into the caller's GeoDataFrame
    gdf = GeoDataFrame({"id": ["a"], "geometry": [Point(0, 1)]})

    out = parse_geopandas(gdf)

    assert "origin" not in gdf.columns
    assert out["origin"].iloc[0] == "manual"
