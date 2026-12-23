"""Tests for tl.permutation_test_gex_diff (AC-B5 - permutation null unit fix).

The permutation null was computed in natural-log (log1p) units while the
observed statistic (`log2foldchange`) is in log2 units, making p-values
anti-conservative and z-scores inflated by ~1.44x (1 / ln(2)). This test
pins the corrected unit: with permutation shuffling neutralised (identity
permutation), the null must reproduce the observed log2foldchange, not be
off by a factor of ln(2).
"""

import math

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix

from insitupy.tools.neighbors import calculate_gex_diff_to_neighbors
from insitupy.tools.permutation import _single_permutation, permutation_test_gex_diff

# ── helpers ──────────────────────────────────────────────────────────────────


def _make_paired_adata(n_pairs=5, n_genes=4, seed=0):
    """Cells arranged as (A, B) pairs; each A cell's only neighbor within the
    default radius (20.0) is its paired B cell, and vice versa. This makes
    the neighbor-mean computation deterministic and identical between
    `calculate_gex_diff_to_neighbors` (observed) and `_single_permutation`
    (null) once permutation shuffling is neutralised.
    """
    rng = np.random.default_rng(seed)
    coords = []
    labels = []
    for i in range(n_pairs):
        coords.append([i * 25.0, 0.0])
        labels.append("A")
        coords.append([i * 25.0, 4.0])
        labels.append("B")
    coords = np.array(coords)
    labels = np.array(labels)

    n = len(labels)
    counts = rng.integers(1, 10, size=(n, n_genes)).astype(float)
    X = np.log1p(counts)

    obs = pd.DataFrame({"celltype": labels}, index=pd.Index([f"c{i}" for i in range(n)]))
    var = pd.DataFrame(index=pd.Index([f"g{j}" for j in range(n_genes)]))
    adata = AnnData(X=X, obs=obs, var=var)
    adata.obsm["spatial"] = coords
    return adata


# ── AC-B5: null and observed share log2 units ───────────────────────────────


def test_identity_permutation_reproduces_log2_observed(monkeypatch):
    # Neutralise shuffling: shuffled_labels stays equal to cell_labels, so
    # the single permutation's neighbor graph and gex_diff match the
    # observed computation exactly.
    monkeypatch.setattr(np.random, "shuffle", lambda x: None)

    adata = _make_paired_adata()

    observed_results, _, _, _ = calculate_gex_diff_to_neighbors(
        adata,
        celltype_tuple=("celltype", "A"),
        strategy="mean",
        assert_log1p=False,
        verbose=False,
    )

    perm_results = permutation_test_gex_diff(
        adata,
        observed_results=observed_results,
        celltype_tuple=("celltype", "A"),
        strategy="mean",
        n_permutations=1,
        n_jobs=1,
        random_seed=42,
        show_progress=False,
        verbose=False,
    )

    tested = perm_results["log2foldchange"].notna() & perm_results["perm_mean"].notna()
    assert tested.any()

    # Before the fix, this identity held only up to a factor of ln(2)
    # (perm_mean == log2foldchange * ln(2)); the fix makes both log2.
    np.testing.assert_allclose(
        perm_results.loc[tested, "perm_mean"].values,
        perm_results.loc[tested, "log2foldchange"].values,
        rtol=1e-8,
        atol=1e-10,
    )


# Positions 0--1--2 form a chain, while 3 and 4 are isolated. Radius=1
# connects the chain edges only. Expression values below are in log2 units;
# multiplying by ln(2) represents naturally log1p-transformed counts.
_GENES = ["depleted", "enriched", "flat", "skipped"]
_LABELS = np.array(["A", "B", "B", "A", "B"], dtype=object)
_LOG2_EXPR = np.array(
    [[0, 4, 0, 1], [4, 0, 0, 3], [2, 2, 0, 5], [6, 1, 0, 2], [1, 6, 0, 4]],
    dtype=float,
)
_GRAPH = csr_matrix(
    np.array(
        [[0, 1, 0, 0, 0], [1, 0, 1, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
        dtype=float,
    )
)

# Seeds 0--9 produce target sets (1,3), (3,4), (3,4), (0,3), (0,1),
# (1,4), (0,2), (0,1), (3,4), (0,1), respectively. With targets 3 and 4,
# neither has a neighbor. With targets 0 and 1, only cell 1 has a
# non-target neighbor (cell 2). The skipped gene is never tested.
_NAN = float("nan")
_EXPECTED_NULL = {
    "mean": np.array(
        [
            [3, -3, 0, _NAN],
            [_NAN] * 4,
            [_NAN] * 4,
            [-4, 4, 0, _NAN],
            [2, -2, 0, _NAN],
            [3, -3, 0, _NAN],
            [-3, 3, 0, _NAN],
            [2, -2, 0, _NAN],
            [_NAN] * 4,
            [2, -2, 0, _NAN],
        ],
        dtype=float,
    ),
    "max": np.array(
        [
            [2, -4, 0, _NAN],
            [_NAN] * 4,
            [_NAN] * 4,
            [-4, 4, 0, _NAN],
            [2, -2, 0, _NAN],
            [2, -4, 0, _NAN],
            [-3, 3, 0, _NAN],
            [2, -2, 0, _NAN],
            [_NAN] * 4,
            [2, -2, 0, _NAN],
        ],
        dtype=float,
    ),
}


@pytest.fixture(params=["dense", "csr"])
def small_adata(request):
    X = _LOG2_EXPR * np.log(2.0)
    if request.param == "csr":
        X = csr_matrix(X)
    adata = AnnData(
        X=X,
        obs=pd.DataFrame({"celltype": _LABELS.copy()}, index=[f"c{i}" for i in range(5)]),
        var=pd.DataFrame(index=_GENES),
    )
    adata.obsm["spatial"] = np.array([[0, 0], [0.75, 0], [1.5, 0], [10, 0], [20, 0]])
    # The implementation seeds NumPy's legacy global generator; don't
    # leave altered RNG state for tests elsewhere in the suite.
    state = np.random.get_state()  # noqa: NPY002 - restore the global RNG used by the implementation
    try:
        yield adata
    finally:
        np.random.set_state(state)  # noqa: NPY002 - restore the global RNG used by the implementation


@pytest.fixture
def observed_results():
    # In the observed labeling A={0,3}, cell 0's sole neighbor is cell 1;
    # cell 3 is isolated. Thus both strategies have the same observed
    # log2 contrasts, target minus neighbor, with the isolated cell omitted.
    return pd.DataFrame({"log2foldchange": [-4.0, 4.0, 0.0, -2.0]}, index=_GENES)


@pytest.mark.parametrize("strategy", ["mean", "max"])
def test_single_permutation_null_contrasts(small_adata, strategy):
    # Exercise the actual numerical routine with a fixed precomputed
    # graph (no mocked shuffle, graph-filtering, or contrast computation).
    observed = []
    for i in range(10):
        observed.append(
            _single_permutation(
                perm_idx=i,
                A_base=_GRAPH,
                cell_labels=small_adata.obs["celltype"].to_numpy(),
                X=small_adata.X,
                genes=_GENES,
                gene_indices=np.arange(len(_GENES)),
                celltype="A",
                strategy=strategy,
                use_distance_weighting=False,
                exclude_zeros_from_max=True,
                genes_to_test_mask=np.array([True, True, True, False]),
                random_seed=0,
            )
        )
    np.testing.assert_allclose(np.array(observed) / np.log(2.0), _EXPECTED_NULL[strategy], atol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(small_adata.obs["celltype"].to_numpy(), _LABELS)


@pytest.mark.parametrize("strategy", ["mean", "max"])
def test_permutation_statistics_match_hand_calculated_null(small_adata, observed_results, strategy):
    results = permutation_test_gex_diff(
        small_adata,
        observed_results,
        radius=1.0,
        celltype_tuple=("celltype", "A"),
        strategy=strategy,
        genes_to_test=_GENES[:3],
        n_permutations=10,
        n_jobs=1,
        random_seed=0,
        show_progress=False,
        verbose=False,
    )

    # Seven valid permutations: the other three must not appear in the
    # denominator. The observed depleted -4 ties one null contrast, so
    # p=(1+1)/(7+1)=1/4. This also guards the AC-B5 log-unit fix:
    # comparing the natural-log null to -4 log2 units would yield 1/8.
    if strategy == "mean":
        pvalues = [0.25, 0.25, 1.0, _NAN]
        padj = [0.375, 0.375, 1.0, _NAN]
        means = [5 / 7, -5 / 7, 0.0, _NAN]
        sd = math.sqrt(55 / 7 - (5 / 7) ** 2)
        stds = [sd, sd, 0.0, _NAN]
    else:
        # The enriched gene uses the lower tail here: all seven valid
        # contrasts are <= its observed +4.
        pvalues = [0.25, 1.0, 1.0, _NAN]
        padj = [0.75, 1.0, 1.0, _NAN]
        means = [3 / 7, -1.0, 0.0, _NAN]
        stds = [math.sqrt(45 / 7 - (3 / 7) ** 2), math.sqrt(69 / 7 - 1), 0.0, _NAN]

    zscores = [(-4 - means[0]) / stds[0], (4 - means[1]) / stds[1], _NAN, _NAN]
    for column, values in (
        ("perm_pvalue", pvalues),
        ("perm_padj", padj),
        ("perm_mean", means),
        ("perm_std", stds),
        ("perm_zscore", zscores),
    ):
        np.testing.assert_allclose(results[column].to_numpy(), values, atol=1e-12, equal_nan=True)

    pd.testing.assert_series_equal(results["log2foldchange"], observed_results["log2foldchange"])
    assert observed_results.columns.tolist() == ["log2foldchange"]


def test_all_permutations_without_neighbors_return_nan(small_adata, observed_results):
    # Seeds 1 and 2 both place A on the two isolated cells. No valid
    # null statistic exists: a plus-one correction alone cannot make p=1.
    results = permutation_test_gex_diff(
        small_adata,
        observed_results,
        radius=1.0,
        celltype_tuple=("celltype", "A"),
        n_permutations=2,
        n_jobs=1,
        random_seed=1,
        show_progress=False,
        verbose=False,
    )
    assert results.filter(regex="^perm_").shape == (4, 5)
    assert results.filter(regex="^perm_").isna().all().all()
