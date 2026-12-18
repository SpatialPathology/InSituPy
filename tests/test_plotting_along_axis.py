import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix

from insitupy._core.data import InSituData
from insitupy._exceptions import InSituPyDeprecationWarning
from insitupy.containers.cell_data import CellData
from insitupy.experiment.data import InSituExperiment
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


def _make_xd(adata, second=None):
    xd = InSituData(path=None, metadata=None, slide_id="s", sample_id="x",
                    method_name="t", method_params={})
    xd.cells.add_celldata(cd=CellData(table=adata, boundaries=None), key="main", is_main=True)
    if second is not None:
        xd.cells.add_celldata(cd=CellData(table=second, boundaries=None), key="other")
    return xd


KW = {
    "axis": ("distance_from", "region"),
    "cell_type_column": "cell_type",
    "cell_type": "A",
    "save_only": True,
}


def test_insitudata_input_and_cells_layer(tmp_path):
    main = _make_adata(seed=0)
    other = _make_adata(seed=1)
    other.var_names = ["g0", "g1", "only_other"]
    xd = _make_xd(main, other)

    out = tmp_path / "xd.png"
    cell_expression_along_axis(xd, genes=["g0"], savepath=out, **KW)
    assert out.exists()

    # a gene that only exists in the second layer is found only with cells_layer
    with pytest.raises(KeyError):
        cell_expression_along_axis(xd, genes=["only_other"], savepath=None, **KW)
    plt.close("all")
    out2 = tmp_path / "other.png"
    cell_expression_along_axis(xd, genes=["only_other"], cells_layer="other", savepath=out2, **KW)
    assert out2.exists()

    with pytest.raises(ValueError, match="not in layers"):
        cell_abundance_along_axis(xd, axis=KW["axis"], cells_layer="nope", save_only=True)


def test_cells_layer_with_anndata_raises():
    with pytest.raises(ValueError, match="InSituData"):
        cell_abundance_along_axis(_make_adata(), axis=KW["axis"], cells_layer="main", save_only=True)


def test_layer_selects_expression_values():
    from insitupy.plotting.expression_along_axis import _select_data

    adata = _make_adata()
    adata.layers["raw"] = csr_matrix(np.arange(adata.n_obs * 3, dtype=np.float32).reshape(-1, 3))
    kwargs = {"axis": KW["axis"], "genes": ["g0"], "cell_type_column": "cell_type", "cell_type": "A"}
    from_x = _select_data(adata, **kwargs)
    from_raw = _select_data(adata, layer="raw", **kwargs)
    assert not np.allclose(from_x["g0"].values, from_raw["g0"].values)
    with pytest.raises(KeyError, match="nope"):
        _select_data(adata, layer="nope", **kwargs)


def test_adata_keyword_is_deprecated_alias(tmp_path):
    adata = _make_adata()
    kwargs = {k: v for k, v in KW.items() if k != "save_only"}
    out = tmp_path / "a.png"
    with pytest.warns(InSituPyDeprecationWarning, match="0.14"):
        cell_expression_along_axis(adata=adata, genes=["g0"], savepath=out, save_only=True, **kwargs)
    assert out.exists()
    out2 = tmp_path / "b.png"
    with pytest.warns(InSituPyDeprecationWarning, match="0.14"):
        cell_abundance_along_axis(adata=adata, axis=KW["axis"], savepath=out2, save_only=True)
    assert out2.exists()
    with pytest.raises(TypeError, match="both"):
        cell_abundance_along_axis(adata, adata=adata, axis=KW["axis"], save_only=True)


def test_experiment_input_not_implemented():
    exp = InSituExperiment()
    with pytest.raises(NotImplementedError, match="342"):
        cell_abundance_along_axis(exp, axis=KW["axis"], save_only=True)
    with pytest.raises(NotImplementedError, match="342"):
        cell_expression_along_axis(exp, genes=["g0"], **KW)


def test_unsupported_input_type_raises():
    with pytest.raises(TypeError):
        cell_abundance_along_axis(pd.DataFrame(), axis=KW["axis"], save_only=True)


def test_fit_reg_defaults_and_fit_kwargs(monkeypatch):
    import insitupy.plotting.expression_along_axis as mod

    calls = []

    def fake_fit(xs, ys, **kw):
        calls.append(kw)
        x = np.linspace(xs.min(), xs.max(), 5)
        return pd.DataFrame({"x": x, "y_pred": 0.5, "std": np.nan,
                             "conf_lower": np.nan, "conf_upper": np.nan})

    monkeypatch.setattr(mod, "smooth_fit", fake_fit)
    adata = _make_adata()
    cell_expression_along_axis(adata, genes=["g0"], fit_reg=True, **KW)
    cell_expression_along_axis(adata, genes=["g0"], fit_reg=True, fit_kwargs={"K": 7, "stderr": False}, **KW)
    # fast bootstrap standard error by default, user options override
    assert calls[0] == {"loess_bootstrap": True, "K": 100, "nsteps": 100, "random_state": 0}
    assert calls[1] == {"loess_bootstrap": True, "K": 7, "nsteps": 100, "random_state": 0, "stderr": False}


def test_fit_reg_default_fit_on_20k_cells(tmp_path):
    # the former analytic standard error needed about 10 s here (and crashed for 100k cells)
    pytest.importorskip("skmisc")
    n = 20000
    rng = np.random.default_rng(0)
    adata = _make_adata(n=n)
    adata.obs["cell_type"] = "A"
    adata.obsm["distance_from"] = pd.DataFrame(
        {"region": rng.uniform(1, 400, size=n)}, index=adata.obs_names
    )
    out = tmp_path / "fit.png"
    cell_expression_along_axis(adata, genes=["g0"], fit_reg=True, savepath=out, **KW)
    assert out.exists()


def test_fit_reg_without_confidence_band(tmp_path):
    pytest.importorskip("skmisc")
    out = tmp_path / "fit_nostd.png"
    cell_expression_along_axis(
        _make_adata(n=500), genes=["g0"], fit_reg=True,
        fit_kwargs={"stderr": False}, savepath=out, **KW,
    )
    assert out.exists()
