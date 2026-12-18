import functools
import logging
import os
import textwrap
import warnings
from numbers import Number
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import seaborn as sns
from anndata import AnnData
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.sparse import issparse
from sklearn.preprocessing import MinMaxScaler

from insitupy._constants import DEFAULT_CATEGORICAL_CMAP, _init_mpl_fontsize
from insitupy._core.data import InSituData
from insitupy._exceptions import InSituPyDeprecationWarning
from insitupy.containers._utils import _get_cell_layer, _has_table_layer
from insitupy.experiment.data import InSituExperiment
from insitupy.plotting.save import save_and_show_figure
from insitupy.utils._colors import _fallback_category_colors
from insitupy.utils._regression import smooth_fit
from insitupy.utils.utils import (
    convert_to_list,
)

logger = logging.getLogger(__name__)

# Defaults for the LOESS fit in `cell_expression_along_axis`. The analytic LOESS standard error
# scales badly with the number of cells (about 10 s for 20k cells, native crash for 100k), the
# bootstrap standard error takes below 1 s for 20k and a few seconds for 100k cells.
# The seed makes the confidence band identical between runs (`fit_kwargs={"random_state": None}`
# switches it off).
_FIT_DEFAULTS = {"loess_bootstrap": True, "K": 100, "nsteps": 100, "random_state": 0}


def _accept_adata_alias(func):
    """Keep the former keyword `adata` working as an alias of `data` (deprecated, removed in 0.14)."""
    @functools.wraps(func)
    def wrapper(*args, adata=None, **kwargs):
        if adata is not None:
            if args or "data" in kwargs:
                raise TypeError(f"{func.__name__}() got both `data` and the deprecated `adata`. Use `data` only.")
            warnings.warn(
                f"The `adata` argument of `{func.__name__}` is deprecated and will be removed in "
                "InSituPy 0.14. Pass the object as `data` (first argument) instead.",
                InSituPyDeprecationWarning, stacklevel=2,
            )
            kwargs["data"] = adata
        return func(*args, **kwargs)
    return wrapper


def _resolve_tables(data, cells_layer: str | None, name_column: str | None = None) -> list[tuple[str, AnnData]]:
    """Return `[(sample name, table)]` to plot from an `InSituData`, `AnnData` or experiment input.

    Experiments (and views) yield one entry per sample. Samples without the requested cell layer
    are skipped with one warning. Single objects yield one entry (name "" for `AnnData`).
    """
    if isinstance(data, InSituExperiment):
        if len(data._metadata) == 0:
            raise ValueError("The experiment contains no samples.")
        names, tables, missing, available = [], [], [], {}
        for i, (meta, xd) in enumerate(data.iterdata()):
            if name_column is not None:
                if name_column not in meta.index:
                    raise ValueError(f"`name_column` '{name_column}' not found in the experiment metadata.")
                name = meta[name_column]
            else:
                name = xd.sample_id
            name = f"sample {i}" if name is None or (not isinstance(name, str) and pd.isna(name)) else str(name)
            if not _has_table_layer(xd, cells_layer):
                missing.append(name)
                available[name] = list(xd.cells.keys()) if xd.cells is not None else []
                continue
            names.append(name)
            tables.append(_get_cell_layer(xd.cells, cells_layer).table)
        if not tables:
            raise ValueError(
                f"No sample has the cell layer {cells_layer!r} (absent or not loaded). "
                f"Available per sample: {available}"
            )
        if missing:
            warnings.warn(
                f"Cell layer {cells_layer!r} not found in sample(s) {missing} (absent or not loaded); "
                "they are left out of the plot.",
                UserWarning, stacklevel=3,
            )
        # keep hue levels distinct if sample names repeat
        counts = pd.Series(names).value_counts()
        names = [f"{n} ({i})" if counts[n] > 1 else n for i, n in enumerate(names)]
        return list(zip(names, tables, strict=True))
    if isinstance(data, InSituData):
        return [(str(data.sample_id) if data.sample_id is not None else "",
                 _get_cell_layer(data.cells, cells_layer).table)]
    if isinstance(data, AnnData):
        if cells_layer is not None:
            raise ValueError("`cells_layer` can only be used with an `InSituData` input, not with an `AnnData` object.")
        return [("", data)]
    raise TypeError(f"Expected `InSituData`, `InSituExperiment` or `AnnData`, got {type(data).__name__}.")


def _prepare_expression_data(
    tables: list[tuple[str, AnnData]],
    genes: list[str],
    *,
    cell_type_column: str,
    cell_type,
    axis,
    xlim,
    min_expression,
    layer,
) -> pd.DataFrame:
    """Select the cells of all tables and min-max scale each gene jointly over all samples.

    The result has the index levels `sample`, `cell_id`, `axis` and the cell type column.
    Samples without cells after filtering are dropped with one warning.
    """
    frames, empty = [], []
    for name, adata in tables:
        missing = [g for g in genes if g not in adata.var_names]
        if missing:
            where = f" in sample '{name}'" if name else ""
            raise KeyError(f"Gene(s) {missing} not found{where}.")
        df = _select_data(adata=adata, axis=axis, cell_type_column=cell_type_column,
                          cell_type=cell_type, genes=genes, min_expression=min_expression,
                          xlim=xlim, layer=layer, minmax_scale=False)
        if df.empty:
            empty.append(name)
            continue
        df = pd.concat({name: df}, names=["sample"])
        frames.append(df)

    if not frames:
        available = set()
        for _, adata in tables:
            available.update(adata.obs[cell_type_column].unique())
        raise ValueError(
            f"No data remaining after filtering for cell_type='{cell_type}'. "
            f"Available cell types: {sorted(available, key=str)}"
        )
    if empty and len(tables) > 1:
        warnings.warn(f"No cells left after filtering in sample(s) {empty}; they are left out of the plot.",
                      UserWarning, stacklevel=3)

    df = pd.concat(frames)
    scaler = MinMaxScaler()
    return pd.DataFrame(scaler.fit_transform(df), index=df.index, columns=df.columns)


@_accept_adata_alias
def cell_expression_along_axis(
    data: InSituData | InSituExperiment | AnnData,
    axis,
    genes: list[str],
    cell_type_column: str,
    cell_type: str | list[str],
    xlim: tuple[int | float, int | float] = (0, np.inf),
    min_expression: int | float = 0,
    xlabel: str | None = None,
    fit_reg: bool = False,
    kde: bool = False,
    max_cols: int = 4,
    savepath: str | os.PathLike | Path = None,
    save_only: bool = False,
    dpi_save: int = 300,
    fig_height: Number = 4,
    fig_marginal_ratio: Number = 0.15,
    scatter_size: Number = 2,
    wspace: Number = 0.15,
    hspace: Number = 0.25,
    font_scale_factor: Number = 1,
    *,
    cells_layer: str | None = None,
    layer: str | None = None,
    fit_kwargs: dict | None = None,
    layout: Literal["samples", "pooled"] = "samples",
    name_column: str | None = None,
):

    """
    Plot gene expression along a specified axis for selected cell types.

    This function visualizes gene expression for one or more genes along a continuous axis
    (e.g., pseudotime, spatial coordinate) for a specified cell type or group of cell types.
    It generates a grid of subplots with scatter plots, optional LOESS regression fits, and
    marginal KDE plots for both the axis and gene expression distributions. Expression values
    are min-max scaled to the range 0-1 per gene. For an `InSituExperiment` the scaling is joint:
    one scaler per gene over the selected cells of all samples, so that differences between samples
    are kept (a sample with generally lower expression does not reach 1).

    With an `InSituExperiment` (or a view), `layout="samples"` (default) draws one block per sample
    (stacked, titled with the sample name, common x range), `layout="pooled"` draws all samples into
    one block coloured by sample. In the pooled layout one fit is made per sample and gene (not over
    all cells), so the run time grows with samples x genes; `kde=True` draws a 2D KDE over all pooled
    cells. For a single `InSituData` or `AnnData` input `layout` has no effect.

    The former keyword argument `adata` is deprecated and will be removed in InSituPy 0.14. Pass
    the object as `data` instead.

    Args:
        data: `InSituData` object (the table of `cells_layer` is used), `InSituExperiment` (or a view
            of it; samples without `cells_layer` are skipped with a warning) or `AnnData` object
            containing single-cell data.
        axis: Key in the cell table `.obs` or a tuple (obsm key, column key) to use for the x-axis.
        genes (List[str]): List of gene names to plot.
        cell_type_column: Column in the cell table `.obs` with cell type annotations.
        cell_type (Union[str, List[str]]): Cell type(s) to include in the plot.
        xlim (Tuple[Union[int, float], Union[int, float]], optional): X-axis limits. Defaults to (0, np.inf).
        min_expression (Union[int, float], optional): Minimum expression threshold. Defaults to 0.
        xlabel (Optional[str], optional): Custom x-axis label. Defaults to axis name.
        fit_reg (bool, optional): Whether to overlay a LOESS regression line. Defaults to False.
        kde (bool, optional): Whether to overlay a 2D KDE plot. Defaults to False.
        max_cols (int, optional): Maximum number of columns in the subplot grid. Defaults to 4.
        savepath (Union[str, os.PathLike, Path], optional): Path to save the figure. Defaults to None.
        save_only (bool, optional): If True, saves the figure without displaying it. Defaults to False.
        dpi_save (int, optional): DPI for saved figure. Defaults to 300.
        fig_height (Number, optional): Height of each subplot row. Defaults to 4.
        fig_marginal_ratio (Number, optional): Ratio of marginal KDE height to main plot. Defaults to 0.15.
        scatter_size (Number, optional): Size of scatter plot points (matplotlib marker area in
            points^2). Defaults to 2.
        wspace (Number, optional): Horizontal spacing between subplots. Defaults to 0.15.
        hspace (Number, optional): Vertical spacing between subplot rows. Defaults to 0.25.
        font_scale_factor (Number, optional): Scaling factor for font sizes. Defaults to 1.
        cells_layer: Name of the cell layer to use if `data` is an `InSituData` object. If None, the
            main layer is used. Must be None for `AnnData` input.
        layer: Key in `.layers` of the cell table to read expression values from. If None, `.X` is used.
        fit_kwargs: Options forwarded to :func:`insitupy.utils._regression.smooth_fit` when
            `fit_reg=True`, overriding the defaults
            `{"loess_bootstrap": True, "K": 100, "nsteps": 100, "random_state": 0}`.
            The default bootstrap standard error keeps the fit fast for many cells (the analytic
            standard error, `{"loess_bootstrap": False}`, takes about 10 s for 20k cells and
            fails for 100k cells). Useful keys: `K` (number of bootstrap cycles), `nsteps`
            (number of prediction points), `stderr=False` (no confidence band, fastest),
            `loess_bootstrap=False` (analytic standard error, slow for many cells), `random_state`
            (seed of the bootstrap, default 0 so that the band is the same on every run; `None` for
            an unseeded band).
        layout: Only for `InSituExperiment` input. `"samples"` (default): one block per sample;
            `"pooled"`: all samples in one block, coloured by sample.
        name_column: Only for `InSituExperiment` input. Column of the experiment metadata with the
            sample names used for titles and legend. If None, `sample_id` is used. Repeated names
            get a ` (i)` suffix.

    Returns:
        None: Displays and/or saves the generated figure.
    """
    if layout not in ("samples", "pooled"):
        raise ValueError(f"`layout` must be 'samples' or 'pooled', got {layout!r}.")
    tables = _resolve_tables(data, cells_layer, name_column)
    is_experiment = isinstance(data, InSituExperiment)
    fit_opts = {**_FIT_DEFAULTS, **(fit_kwargs or {})}

    # reset matplotlib settings
    _init_mpl_fontsize(scale_factor=font_scale_factor)

    # make sure genes is a list
    genes = convert_to_list(genes)

    # select the data for plotting (scaled jointly over all samples)
    df_all = _prepare_expression_data(
        tables, genes, cell_type_column=cell_type_column, cell_type=cell_type,
        axis=axis, xlim=xlim, min_expression=min_expression, layer=layer,
    )
    sample_names = list(dict.fromkeys(df_all.index.get_level_values("sample")))

    # create xlabel string
    if xlabel is None:
        xlabel_str = " ".join(convert_to_list(axis))
        xlabel_str = textwrap.fill(xlabel_str, width=15)
    else:
        xlabel_str = xlabel

    num_genes = len(genes)
    num_rows = (num_genes + max_cols - 1) // max_cols
    num_cols = min(max_cols, num_genes)
    marg_height = fig_height * fig_marginal_ratio
    block_w = fig_height * (1-hspace) * num_cols + marg_height
    block_h = fig_height * (1-wspace) * num_rows + marg_height
    block_kw = dict(
        xlabel_str=xlabel_str, max_cols=max_cols, fig_height=fig_height,
        fig_marginal_ratio=fig_marginal_ratio, wspace=wspace, hspace=hspace,
        kde=kde, fit_reg=fit_reg, fit_opts=fit_opts, scatter_size=scatter_size,
    )

    if is_experiment and layout == "samples":
        # one unchanged single-sample block per sample, stacked as subfigures
        n = len(sample_names)
        title_h = 0.6  # inches reserved for the figure title
        name_h = 0.35  # inches reserved for the sample name above each block
        xlab_h = 0.5  # extra inches below each block for the two-line x label
        sub_h = block_h + name_h + xlab_h
        total_h = sub_h * n + title_h
        fig = plt.figure(figsize=(block_w, total_h))
        # the first (empty) row is the strip for the figure title
        gs = fig.add_gridspec(n + 1, 1, height_ratios=[title_h] + [sub_h] * n, hspace=0,
                              left=0, right=1, top=1, bottom=0)
        subfigs = [fig.add_subfigure(gs[i + 1, 0]) for i in range(n)]
        all_axes = []
        for subfig, name in zip(subfigs, sample_names, strict=True):
            sub_df = df_all.xs(name, level="sample", drop_level=True)
            subfig.subplots_adjust(top=1 - (0.12 * block_h + name_h) / sub_h, bottom=(0.11 * block_h + xlab_h) / sub_h)
            axes = _draw_expression_block(subfig, sub_df, genes, **block_kw)
            subfig.suptitle(name, y=1 - 0.05 / sub_h, va="top")
            all_axes.append(axes)
        # common x range so that the samples are comparable
        xvals = df_all.index.get_level_values("axis")
        xmin, xmax = float(np.nanmin(xvals)), float(np.nanmax(xvals))
        pad = 0.05 * (xmax - xmin)
        for axes in all_axes:
            for ax in axes[:, ::2].ravel():
                ax.set_xlim(xmin - pad, xmax + pad)
    elif is_experiment:
        fig = plt.figure(figsize=(block_w, block_h))
        palette = dict(zip(sample_names, DEFAULT_CATEGORICAL_CMAP.colors * (len(sample_names) // DEFAULT_CATEGORICAL_CMAP.N + 1), strict=False))
        _draw_expression_block(fig, df_all, genes, hue="sample", palette=palette, **block_kw)
        handles = [Line2D([0], [0], marker="o", linestyle="", color=palette[nm], label=nm) for nm in sample_names]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), title="Sample", frameon=False)
    else:
        fig = plt.figure(figsize=(block_w, block_h))
        _draw_expression_block(fig, df_all.droplevel("sample"), genes, **block_kw)
    fig.suptitle(f"Gene expression in '{cell_type}'")

    save_and_show_figure(savepath=savepath, fig=fig, save_only=save_only, dpi_save=dpi_save, tight=False)


def _draw_expression_block(
    container,
    df: pd.DataFrame,
    genes: list[str],
    *,
    xlabel_str: str,
    max_cols: int,
    fig_height: Number,
    fig_marginal_ratio: Number,
    wspace: Number,
    hspace: Number,
    kde: bool,
    fit_reg: bool,
    fit_opts: dict,
    scatter_size: Number,
    hue: str | None = None,
    palette: dict | None = None,
):
    """Draw the grid of gene panels (x-marginal on top, y-marginal right of each panel) into
    `container` (a `Figure` or `SubFigure`). Returns the axes array."""
    num_genes = len(genes)
    num_rows = (num_genes + max_cols - 1) // max_cols
    num_cols = min(max_cols, num_genes)
    marg_height = fig_height * fig_marginal_ratio
    axes = container.subplots(num_rows + 1, num_cols * 2,
                              sharey='row', sharex='col',
                              gridspec_kw={'height_ratios': [marg_height] + [fig_height]*num_rows,
                                           'width_ratios': [fig_height, marg_height]*num_cols,
                                           'wspace': wspace, 'hspace': hspace}
                              )

    for i, gene in enumerate(genes):
        row = i // num_cols + 1
        col = i % num_cols * 2

        if row == 1:
            # Histogram for the x-axis density
            if hue is None:
                sns.kdeplot(data=df, x="axis", ax=axes[0, col],
                            color='darkgray', fill=True)
            else:
                sns.kdeplot(data=df.reset_index(), x="axis", hue=hue, palette=palette,
                            common_norm=False, fill=True, alpha=0.3, legend=False,
                            ax=axes[0, col])

            # remove the empty axes in between the plots
            axes[0, col+1].remove()

            # remove values axis from histogram
            axes[0, col].get_yaxis().set_visible(False)
            axes[0, col].spines['left'].set_visible(False)
            axes[0, col].spines['right'].set_visible(False)
            axes[0, col].spines['top'].set_visible(False)

        # set xlabel in the last row
        if row == num_rows:
            axes[row, col].set_xlabel(xlabel_str)

        # set ylabel in the first column
        if col == 0 and row != 0:
            axes[row, col].set_ylabel("Scaled expression")

        # select data for current gene
        data_for_one_gene = df[[gene]].copy()

        if kde:
            # KDE plot
            sns.kdeplot(data=data_for_one_gene.reset_index("axis"),
                        x="axis", y=gene,
                        ax=axes[row, col],
                        fill=True, cmap="Reds", levels=8)

        # Scatter plot
        axis_values = data_for_one_gene.index.get_level_values('axis').values
        expr_values = data_for_one_gene[gene].values

        # drop NaNs
        not_nan = ~pd.isna(axis_values)
        axis_values = axis_values[not_nan]
        expr_values = expr_values[not_nan]

        # Check if we have enough data after dropping NaNs
        if len(axis_values) == 0:
            logger.warning(f"No valid data for gene '{gene}' after removing NaNs.")
            continue

        if hue is None:
            axes[row, col].scatter(
                x=axis_values,
                y=expr_values,
                alpha=0.5, color='k', s=scatter_size
                )
            groups = [(None, axis_values, expr_values, 'royalblue')]
        else:
            # one scatter call in random order (fixed seed) so that no sample hides the others
            sample_values = data_for_one_gene.index.get_level_values(hue).values[not_nan]
            order = np.random.default_rng(0).permutation(len(axis_values))
            point_colors = np.array([to_rgba(palette[v]) for v in sample_values])
            axes[row, col].scatter(
                x=axis_values[order],
                y=expr_values[order],
                alpha=0.5, c=point_colors[order], s=scatter_size
                )
            groups = [(v, axis_values[sample_values == v], expr_values[sample_values == v], palette[v])
                      for v in palette if (sample_values == v).any()]

        if fit_reg:
            # one fit per group (a single group without hue)
            for group, gx, gy, gcolor in groups:
                where = f"gene '{gene}'" + (f" in sample '{group}'" if group is not None else "")
                if len(gx) > 9:
                    try:
                        res = smooth_fit(
                            xs=gx,
                            ys=gy,
                            **fit_opts
                        )
                    except ValueError as e:
                        logger.warning(f"A ValueError occurred during loess regression: {e}")
                        res = None
                else:
                    logger.warning(f"Less than 10 data points left for {where} after filtering. Skipped LOESS regression.")
                    res = None

                if res is not None:
                    axes[row, col].plot(res["x"], res["y_pred"],
                                color=gcolor, linewidth=3,
                                )
                    if res["conf_lower"].notna().any():
                        # no band if the standard error was switched off via `fit_kwargs`
                        axes[row, col].fill_between(res["x"],
                                            res["conf_lower"],
                                            res["conf_upper"],
                                            color=gcolor,
                                            alpha=0.2 if hue is None else 0.15,
                                            )


        # Histogram for the gene expression
        if hue is None:
            sns.kdeplot(
                data=data_for_one_gene, y=gene, ax=axes[row, col+1], color='darkgray', fill=True
            )
        else:
            sns.kdeplot(
                data=data_for_one_gene.reset_index(), y=gene, hue=hue, palette=palette,
                common_norm=False, fill=True, alpha=0.3, legend=False, ax=axes[row, col+1],
            )

        # remove values axis from histogram
        axes[row, col+1].get_xaxis().set_visible(False)
        axes[row, col+1].spines['bottom'].set_visible(False)
        axes[row, col+1].spines['right'].set_visible(False)
        axes[row, col+1].spines['top'].set_visible(False)

        # Set labels
        #axes[row, col].set_ylabel(f"{gene} in '{cell_type}'")
        #axes[row, col].set_ylabel(f"{gene}")
        axes[row, col].set_title(f"{gene}", y=1.0#pad=-2
                                 )

    # Turn off empty subplots
    # total_plots = (num_rows + 1) * num_cols * 2
    for i in range(len(genes), num_cols * num_rows):
        row = i // num_cols + 1
        col = i % num_cols * 2
        axes[row, col].set_axis_off()
        axes[row, col + 1].set_axis_off()

        if row == 1:
            axes[0, col].set_axis_off()
            axes[0, col+1].set_axis_off()

        # add the xlabel to the plot above
        axes[row-1, col].set_xlabel(xlabel_str)
    return axes


def _select_data(
    adata,
    axis,
    genes: list[str],
    cell_type_column: str,
    cell_type: str | list[str],
    xlim: tuple[int | float, int | float] = (0, np.inf),
    min_expression: Number = None,
    sort: bool = True,
    minmax_scale: bool = True,
    verbose: bool = False,
    layer: str | None = None,
):
    # make sure genes is a list
    genes = convert_to_list(genes)

    # Check type of obs_val
    adata_obs = adata.obs.copy()
    if isinstance(axis, tuple):
        logger.info("Retrieve axis from .obsm.") if verbose else None
        obsm_key = axis[0]
        obsm_col = axis[1]
        #obs_val = f"distance_from_{obsm_col}"
        adata_obs["axis"] = adata.obsm[obsm_key][obsm_col]
    elif isinstance(axis, str):
        logger.info("Retrieve axis from .obs.") if verbose else None
        adata_obs["axis"] = adata.obs[axis]
    else:
        raise ValueError(f"Invalid type for `axis`: {type(axis)}. Expected str or tuple.")

    # Get data for plotting
    data = adata_obs[["axis", cell_type_column]].dropna()

    # Filter data for the specified cell type
    if isinstance(cell_type, str):
        selected_data = data[data[cell_type_column] == cell_type].copy()
    else:
        selected_data = data[data[cell_type_column].isin(cell_type)].copy()

    # Apply limits
    selected_data = selected_data[
        (selected_data["axis"] >= xlim[0]) &
        (selected_data["axis"] <= xlim[1])
        ]

    if layer is None:
        matrix = adata.X
    elif layer in adata.layers:
        matrix = adata.layers[layer]
    else:
        raise KeyError(f"Layer '{layer}' not found in the cell table. Available layers: {list(adata.layers.keys())}")

    for i, gene in enumerate(genes):
        # Add gene expression information
        gene_loc = adata.var_names.get_loc(gene)
        expr = matrix[:, gene_loc]
        if issparse(expr):
            expr = expr.toarray()
        expr = pd.Series(np.asarray(expr).flatten(), index=adata.obs_names)

        if min_expression is not None:
            # mask values below the threshold with NaN
            expr = expr.mask(expr < min_expression)

        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=pd.errors.PerformanceWarning)
            # add gene expression to dataframe
            selected_data[gene] = expr

        # if min_expression is not None:
        #     # Apply limits
        #     #data_for_one_celltype = data_for_one_celltype[data_for_one_celltype[gene] >= min_expression]

    # drop the cell type column
    #selected_data = selected_data.drop(cell_type_column, axis=1)

    # add axis column to index
    selected_data = selected_data.set_index(["axis", cell_type_column], append=True)
    selected_data.index.names = ["cell_id", "axis", cell_type_column]

    if sort:
        #selected_data = selected_data.sort_values("axis")
        selected_data = selected_data.sort_index(level='axis', ascending=True)

    if minmax_scale:
        scaler = MinMaxScaler()
        selected_data = pd.DataFrame(scaler.fit_transform(selected_data),
                    index=selected_data.index, columns=selected_data.columns
                    )

    return selected_data


@_accept_adata_alias
def cell_abundance_along_axis(
    data: InSituData | InSituExperiment | AnnData,
    axis: str | tuple[str, str],
    groupby: str | None = None,
    xlim: tuple = (0, np.inf),
    savepath: os.PathLike | None = None,
    figsize: tuple = (8,6),
    save_only: bool = False,
    dpi_save: int = 300,
    multiple: Literal["layer", "dodge", "stack", "fill"] = "stack",
    histplot_element: Literal["bars", "step", "poly"] = "bars",
    kde: bool = False,
    verbose: bool = True,
    *,
    cells_layer: str | None = None,
    layout: Literal["samples", "pooled"] = "samples",
    name_column: str | None = None,
    max_cols: int = 4,
    stat: str = "count",
    ):

    """
    Plot cell abundance along a specified axis.

    This function visualizes the distribution of cells along a continuous variable
    (e.g., pseudotime, spatial coordinate) using histograms or KDE plots. It supports
    grouping by a categorical variable and allows customization of the histogram style.

    The former keyword argument `adata` is deprecated and will be removed in InSituPy 0.14. Pass
    the object as `data` instead.

    Args:
        data (InSituData | InSituExperiment | AnnData): `InSituData` object (the table of `cells_layer`
            is used), `InSituExperiment` (or a view; samples without `cells_layer` are skipped with a
            warning) or `AnnData` object containing single-cell data.
        axis (Union[str, Tuple[str, str]]): Key for the x-axis. Can be a column in the cell table `.obs`
            or a tuple (obsm_key, obsm_col) for accessing values from the cell table `.obsm`.
        groupby (Optional[str], optional): Column in the cell table `.obs` to group cells by. Defaults to None.
        xlim (Tuple, optional): Range of x-axis values to include. Defaults to (0, np.inf).
        savepath (Optional[os.PathLike], optional): Path to save the figure. If None, the figure is not saved.
        figsize (Tuple, optional): Size of the figure in inches. Defaults to (8, 6).
        save_only (bool, optional): If True, saves the figure without displaying it. Defaults to False.
        dpi_save (int, optional): Resolution (DPI) for saving the figure. Defaults to 300.
        multiple (Literal["layer", "dodge", "stack", "fill"], optional): How to display multiple groups. Defaults to "stack".
        histplot_element (Literal["bars", "step", "poly"], optional): Style of histogram elements. Defaults to "bars".
        kde (bool, optional): If True, plots KDE instead of histogram. Defaults to False.
        verbose (bool, optional): If True, prints progress messages. Defaults to True.
        cells_layer: Name of the cell layer to use if `data` is an `InSituData` object. If None, the
            main layer is used. Must be None for `AnnData` input.
        layout: Only for `InSituExperiment` input. `"samples"` (default): one panel per sample
            (shared x axis, `groupby` colours identical in all panels, one legend); `"pooled"`: all
            cells in one panel, coloured by sample. `"pooled"` together with `groupby` raises a
            `ValueError` (one hue only).
        name_column: Only for `InSituExperiment` input. Column of the experiment metadata with the
            sample names. If None, `sample_id` is used.
        max_cols: Maximum number of panels per row for `layout="samples"`. Defaults to 4.
        stat: Aggregate statistic of the histogram, forwarded to `seaborn.histplot` (ignored for
            `kde=True`). To compare samples of different size use
            `layout="pooled", multiple="layer", stat="density"`. Defaults to "count".

    Returns:
        None: Displays and/or saves the generated plot.
    """
    if layout not in ("samples", "pooled"):
        raise ValueError(f"`layout` must be 'samples' or 'pooled', got {layout!r}.")
    is_experiment = isinstance(data, InSituExperiment)
    if is_experiment and layout == "pooled" and groupby is not None:
        raise ValueError("`layout='pooled'` uses one hue only (the sample); use `layout='samples'` with `groupby`.")
    tables = _resolve_tables(data, cells_layer, name_column)

    frames = []
    for name, adata in tables:
        frame = _abundance_frame(adata, axis, groupby, xlim, verbose)
        frames.append((name, frame))
    axis_col = frames[0][1].columns[0]

    if all(f.empty for _, f in frames):
        raise ValueError(
            f"No data remaining after applying xlim={xlim}. "
            f"Check your xlim parameter."
        )

    def _plot(ax, frame, palette, hue, legend):
        if not kde:
            return sns.histplot(
                data=frame, x=axis_col, hue=hue, palette=palette, multiple=multiple,
                element=histplot_element, alpha=1, stat=stat, ax=ax, legend=legend,
            )
        ax = sns.kdeplot(
            data=frame, x=axis_col, hue=hue, palette=palette, alpha=1, ax=ax,
            multiple=multiple, legend=legend,
        )
        ax.set_xlim(0, frame[axis_col].max())
        return ax

    if not is_experiment:
        data_ = frames[0][1]
        adata = tables[0][1]
        # get color palette
        color_key = f"{groupby}_colors"
        if groupby is None:
            colors = None
        elif color_key in adata.uns:
            colors = adata.uns[color_key]
        else:
            colors = DEFAULT_CATEGORICAL_CMAP.colors

        fig, ax = plt.subplots(1, 1, figsize=(figsize[0], figsize[1]))
        h = _plot(ax, data_, colors, groupby, True)
        # Move the legend outside of the plot
        if groupby is not None:
            sns.move_legend(h, "upper left", bbox_to_anchor=(1, 1))
        fig = h.get_figure()
    elif layout == "pooled":
        names = [n for n, f in frames if not f.empty]
        pooled = pd.concat([f.assign(sample=n) for n, f in frames if not f.empty], ignore_index=True)
        n_col = DEFAULT_CATEGORICAL_CMAP.N
        palette = {n: DEFAULT_CATEGORICAL_CMAP.colors[i % n_col] for i, n in enumerate(names)}
        fig, ax = plt.subplots(1, 1, figsize=(figsize[0], figsize[1]))
        h = _plot(ax, pooled, palette, "sample", True)
        sns.move_legend(h, "upper left", bbox_to_anchor=(1, 1))
        fig = h.get_figure()
    else:
        palette = None
        if groupby is not None:
            palette = _experiment_group_colors(data, tables, groupby, cells_layer)
        n = len(frames)
        ncols = min(n, max_cols)
        nrows = (n + max_cols - 1) // max_cols
        fig, axs = plt.subplots(nrows, ncols, figsize=(figsize[0] * ncols, figsize[1] * nrows),
                                sharex=True, squeeze=False)
        for ax, (name, frame) in zip(axs.ravel(), frames, strict=False):
            if frame.empty:
                ax.set_title(f"{name} (no cells)")
                continue
            _plot(ax, frame, palette, groupby, False)
            ax.set_title(name)
        for ax in axs.ravel()[n:]:
            ax.set_axis_off()
        if groupby is not None:
            present = sorted({c for _, f in frames for c in f[groupby].unique()}, key=str)
            handles = [Patch(facecolor=palette[c], label=str(c)) for c in present]
            fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0),
                       title=groupby, frameon=False)

    # save or show figure
    save_and_show_figure(savepath=savepath,
                         fig=fig,
                         save_only=save_only,
                         dpi_save=dpi_save,
                         tight=True
                         )


def _abundance_frame(adata, axis, groupby, xlim, verbose) -> pd.DataFrame:
    """Axis values (and `groupby` column) of one table, restricted to `xlim`."""
    adata_obs = adata.obs.copy()
    if isinstance(axis, tuple):
        logger.info("Retrieve axis from `.obsm`.") if verbose else None
        obsm_key = axis[0]
        obsm_col = axis[1]
        axis = f"distance_from_{obsm_col}"
        adata_obs[axis] = adata.obsm[obsm_key][obsm_col]
    elif isinstance(axis, str):
        logger.info("Retrieve axis from `.obs`.") if verbose else None
        adata_obs[axis] = adata.obs[axis]
    else:
        raise ValueError(f"Invalid type for `axis`: {type(axis)}. Expected str or tuple.")

    # get data for plotting
    frame = adata_obs[[axis]].dropna() if groupby is None else adata_obs[[axis, groupby]].dropna()

    # remove zeros
    xlim_mask = (frame[axis] > xlim[0]) & (frame[axis] <= xlim[1])
    return frame[xlim_mask].copy()


def _experiment_group_colors(experiment, tables, groupby, cells_layer) -> dict:
    """Colors per `groupby` category, identical in every sample (as in `pl.cellular_composition`)."""
    columns = [adata.obs[groupby] for _, adata in tables if groupby in adata.obs.columns]
    default_dict = _fallback_category_colors(columns, DEFAULT_CATEGORICAL_CMAP)
    color_dict = experiment.colors.get(groupby, cells_layer=cells_layer)
    if color_dict is None:
        experiment._sync_colors(groupby, cells_layer=cells_layer, implicit=True)
        color_dict = experiment.colors.get(groupby, cells_layer=cells_layer)
    # copy: never mutate exp.colors
    color_dict = dict(color_dict) if color_dict is not None else {}
    for cat, color in default_dict.items():
        color_dict.setdefault(cat, color)
    return color_dict
