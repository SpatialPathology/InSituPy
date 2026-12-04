import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix

from insitupy.plotting.expression_along_axis import (
    cell_abundance_along_axis,
    cell_expression_along_axis,
)

GENES = ["g0", "g1", "g2"]


def _make_adata(n=200, sparse=True, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.poisson(2.0, size=(n, len(GENES))).astype(np.float32)
    obs = pd.DataFrame(
        {"cell_type": rng.choice(["A", "B"], size=n)},
        index=[f"c{i}" for i in range(n)],
    )
    adata = AnnData(
        X=csr_matrix(X) if sparse else X,
        obs=obs,
        var=pd.DataFrame(index=GENES),
    )
    adata.obsm["distance_from"] = pd.DataFrame(
        {"region": rng.uniform(1, 100, size=n)}, index=adata.obs_names
    )
    return adata


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("sparse", [True, False])
def test_expression_along_axis_sparse_and_dense_x(tmp_path, sparse):
    # dense X used to crash with AttributeError (no .toarray())
    adata = _make_adata(sparse=sparse)
    out = tmp_path / "expr.png"
    cell_expression_along_axis(
        adata,
        axis=("distance_from", "region"),
        genes=GENES[:2],
        cell_type_column="cell_type",
        cell_type="A",
        save_only=True,
        savepath=out,
    )
    assert out.exists()


def test_expression_along_axis_dense_and_sparse_agree():
    from insitupy.plotting.expression_along_axis import _select_data

    kwargs = {
        "axis": ("distance_from", "region"),
        "genes": GENES,
        "cell_type_column": "cell_type",
        "cell_type": "A",
    }
    sp = _select_data(_make_adata(sparse=True), **kwargs)
    de = _select_data(_make_adata(sparse=False), **kwargs)
    pd.testing.assert_frame_equal(sp, de)


def test_expression_along_axis_scatter_size_is_used(monkeypatch):
    import insitupy.plotting.expression_along_axis as mod

    # the figure is closed by save_and_show_figure; capture it before that
    captured = {}
    monkeypatch.setattr(
        mod, "save_and_show_figure", lambda fig, **kw: captured.update(fig=fig)
    )
    adata = _make_adata()
    cell_expression_along_axis(
        adata,
        axis=("distance_from", "region"),
        genes=GENES[:1],
        cell_type_column="cell_type",
        cell_type="A",
        scatter_size=37,
        save_only=True,
        savepath=None,
    )
    fig = captured["fig"]
    sizes = {
        float(s)
        for ax in fig.axes
        for coll in ax.collections
        for s in coll.get_sizes()
    }
    assert 37.0 in sizes


def test_abundance_along_axis_without_groupby(tmp_path):
    # groupby=None is the documented default but used to raise KeyError
    adata = _make_adata()
    out = tmp_path / "abundance.png"
    cell_abundance_along_axis(
        adata,
        axis=("distance_from", "region"),
        save_only=True,
        savepath=out,
    )
    assert out.exists()


def test_abundance_along_axis_with_groupby(tmp_path):
    adata = _make_adata()
    out = tmp_path / "abundance_grouped.png"
    cell_abundance_along_axis(
        adata,
        axis=("distance_from", "region"),
        groupby="cell_type",
        save_only=True,
        savepath=out,
    )
    assert out.exists()
