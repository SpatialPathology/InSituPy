"""The InSituPy version recorded on disk by the save paths.

``.ispy["version"]`` is the version of the last writer; each cell layer records its own
``version``. These tests pin that on-disk contract so a refactor of the save code cannot
drop it unnoticed. ``__version__`` is imported by name in each writing module, so it is
patched per module.
"""

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from shapely.geometry import Point

from insitupy._core.data import InSituData
from insitupy.containers.cell_data import CellData
from insitupy.experiment.data import InSituExperiment

_PATCH_TARGETS = (
    "insitupy._core.data.__version__",
    "insitupy.containers.cell_data.__version__",
    "insitupy.containers.multi_cell_data.__version__",
)


@pytest.fixture
def set_version(monkeypatch):
    def _set(value):
        for target in _PATCH_TARGETS:
            monkeypatch.setattr(target, value)
    return _set


def _make_xd(seed=0, n_cells=5, n_genes=3):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 10, size=(n_cells, n_genes)).astype(float)
    obs = pd.DataFrame(index=pd.Index([f"c{i}" for i in range(n_cells)]))
    var = pd.DataFrame(index=pd.Index([f"g{j}" for j in range(n_genes)]))
    cd = CellData(table=AnnData(X=X, obs=obs, var=var), boundaries=None)
    xd = InSituData(path=None, metadata=None, slide_id="s", sample_id="s",
                    method_name="t", method_params={})
    xd.cells.add_celldata(cd=cd, key="main", is_main=True)
    poly = gpd.GeoDataFrame({
        "id": ["r_0"], "name": ["Area"], "color": [[255, 0, 0]],
        "geometry": [Point(5, 5).buffer(5)],
    })
    xd._regions.add_data(data=poly, key="roi", scale_factor=1.0)
    return xd


def _version(path):
    return json.loads(path.read_text())["version"]


def _find(root, pattern):
    # cells are stored in timestamped subfolders (older ones can remain after save_cells);
    # the names sort chronologically, so take the newest
    matches = sorted((root / "cells").rglob(pattern))
    assert matches
    return matches[-1]


def _versions(root):
    return (
        _version(root / ".ispy"),
        _version(_find(root, ".multicelldata")),
        _version(_find(root, ".celldata")),
    )


def test_saveas_records_version(tmp_path, set_version):
    set_version("9.9.9")
    xd = _make_xd()
    xd.saveas(tmp_path / "xd")

    assert _versions(tmp_path / "xd") == ("9.9.9", "9.9.9", "9.9.9")


def test_partial_and_full_saves_update_version(tmp_path, set_version):
    set_version("9.9.9")
    xd = _make_xd()
    root = tmp_path / "xd"
    xd.saveas(root)

    # last writer wins in .ispy; the cell layer keeps the version that wrote it
    set_version("9.9.10")
    xd.save_geometries()
    assert _version(root / ".ispy") == "9.9.10"
    assert _version(_find(root, ".celldata")) == "9.9.9"

    set_version("9.9.11")
    xd.save_cells()
    assert _version(root / ".ispy") == "9.9.11"
    assert _version(_find(root, ".celldata")) == "9.9.11"

    set_version("9.9.12")
    xd.save()
    assert _version(root / ".ispy") == "9.9.12"


def test_experiment_saveas_records_version_per_dataset(tmp_path, set_version):
    set_version("9.9.9")
    exp = InSituExperiment()
    for i in range(2):
        exp._data.append(_make_xd(i))
    exp._metadata = pd.DataFrame({"uid": ["s0", "s1"]})
    dest = tmp_path / "exp"
    exp.saveas(dest)

    ispy_files = sorted(dest.rglob(".ispy"))
    assert len(ispy_files) == 2
    assert {_version(p) for p in ispy_files} == {"9.9.9"}
