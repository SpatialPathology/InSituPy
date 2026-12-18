import importlib
import warnings

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

scatter_module = importlib.import_module("insitupy.plotting.scatter")


def _make_adata(n_obs: int = 40) -> ad.AnnData:
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({
        "num": rng.random(n_obs),
        "num2": rng.random(n_obs),
        "cat": pd.Categorical(rng.choice(["a", "b", "c"], n_obs)),
    })
    adata = ad.AnnData(X=rng.random((n_obs, 3)), obs=obs)
    adata.obsm["X_umap"] = rng.random((n_obs, 2))
    return adata


@pytest.fixture(params=["matplotlib", "datashader"])
def path(request, monkeypatch):
    if request.param == "matplotlib":
        monkeypatch.setattr(scatter_module, "_check_datashader", lambda: False)
    else:
        pytest.importorskip("datashader")
    yield request.param
    plt.close("all")


def test_single_ax_draws_into_user_figure(path):
    fig, axs = plt.subplots(1, 2)
    nums = set(plt.get_fignums())
    out = scatter_module.umap(_make_adata(), keys="num", ax=axs[0], return_fig=True)
    assert out is fig
    assert set(plt.get_fignums()) == nums
    assert axs[0].get_title() == "num"
    assert axs[1].get_title() == ""


def test_show_default_with_ax_neither_shows_nor_closes(path, monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append(1))
    fig, ax = plt.subplots()
    scatter_module.umap(_make_adata(), keys="num", ax=ax)
    assert not calls
    assert fig.number in plt.get_fignums()


def test_show_true_with_ax_shows(path, monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append(1))
    _, ax = plt.subplots()
    scatter_module.umap(_make_adata(), keys="num", ax=ax, show=True)
    assert calls


def test_without_ax_show_false_closes_created_figure(path):
    fig = scatter_module.umap(_make_adata(), keys="num", show=False, return_fig=True)
    assert fig.number not in plt.get_fignums()


def test_without_ax_default_shows(path, monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append(1))
    scatter_module.umap(_make_adata(), keys="num")
    assert calls


def test_sequence_of_axes(path):
    _, axs = plt.subplots(1, 2)
    scatter_module.umap(_make_adata(), keys=["num", "num2"], ax=list(axs))
    assert [a.get_title() for a in axs] == ["num", "num2"]


def test_single_ax_with_several_keys_raises(path):
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="Number of axes"):
        scatter_module.umap(_make_adata(), keys=["num", "num2"], ax=ax)


def test_wrong_length_raises(path):
    _, axs = plt.subplots(1, 3)
    with pytest.raises(ValueError, match="Number of axes"):
        scatter_module.umap(_make_adata(), keys=["num", "num2"], ax=list(axs))


def test_axes_from_two_figures_raise(path):
    _, a1 = plt.subplots()
    _, a2 = plt.subplots()
    with pytest.raises(ValueError, match="same figure"):
        scatter_module.umap(_make_adata(), keys=["num", "num2"], ax=[a1, a2])


def test_ax_with_interactive_raises():
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="static"):
        scatter_module.umap(_make_adata(), keys="num", ax=ax, interactive=True)
    plt.close("all")


def test_ax_with_layout_options_warns_once(path):
    fig, ax = plt.subplots(figsize=(3, 3))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        scatter_module.umap(_make_adata(), keys="num", ax=ax, figsize=(9, 9), wspace=0.2)
    msgs = [w for w in rec if issubclass(w.category, UserWarning) and "ignored because ax" in str(w.message)]
    assert len(msgs) == 1
    assert "figsize" in str(msgs[0].message) and "wspace" in str(msgs[0].message)
    assert tuple(fig.get_size_inches()) == (3.0, 3.0)


def test_savepath_with_ax_saves_whole_figure(path, tmp_path):
    fig, axs = plt.subplots(1, 2)
    out = tmp_path / "fig.png"
    scatter_module.umap(_make_adata(), keys="num", ax=axs[0], savepath=out)
    assert out.exists() and out.stat().st_size > 0


def test_categorical_legend_on_given_ax(path):
    _, ax = plt.subplots()
    scatter_module.umap(_make_adata(), keys="cat", ax=ax)
    assert ax.get_legend() is not None


def test_subfigure_axes(path, tmp_path):
    fig = plt.figure()
    sub = fig.subfigures(1, 2)
    ax = sub[0].subplots()
    out = scatter_module.umap(_make_adata(), keys="num", ax=ax, return_fig=True,
                              savepath=tmp_path / "s.png")
    assert out is fig
