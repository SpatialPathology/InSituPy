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
from scipy.sparse import issparse
from sklearn.preprocessing import MinMaxScaler

from insitupy._constants import DEFAULT_CATEGORICAL_CMAP, _init_mpl_fontsize
from insitupy._core.data import InSituData
from insitupy._exceptions import InSituPyDeprecationWarning
from insitupy.containers._utils import _get_cell_layer
from insitupy.experiment.data import InSituExperiment
from insitupy.plotting.save import save_and_show_figure
from insitupy.utils._regression import smooth_fit
from insitupy.utils.utils import (
    convert_to_list,
)

logger = logging.getLogger(__name__)

# Defaults for the LOESS fit in `cell_expression_along_axis`. The analytic LOESS standard error
# scales badly with the number of cells (about 10 s for 20k cells, native crash for 100k), the
# bootstrap standard error takes below 1 s for 20k and a few seconds for 100k cells.
_FIT_DEFAULTS = {"loess_bootstrap": True, "K": 100, "nsteps": 100}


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


def _resolve_adata(data, cells_layer: str | None) -> AnnData:
    """Return the AnnData table to plot from an `InSituData` or `AnnData` input."""
    if isinstance(data, InSituExperiment):
        raise NotImplementedError(
            "Along-axis plots do not support `InSituExperiment` yet (see GitHub issue #342). "
            "Pass a single `InSituData` object, e.g. `experiment.data[0]`."
        )
    if isinstance(data, InSituData):
        return _get_cell_layer(data.cells, cells_layer).table
    if isinstance(data, AnnData):
        if cells_layer is not None:
            raise ValueError("`cells_layer` can only be used with an `InSituData` input, not with an `AnnData` object.")
        return data
    raise TypeError(f"Expected `InSituData` or `AnnData`, got {type(data).__name__}.")


@_accept_adata_alias
def cell_expression_along_axis(
    data: InSituData | AnnData,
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
):

    """
    Plot gene expression along a specified axis for selected cell types.

    This function visualizes gene expression for one or more genes along a continuous axis
    (e.g., pseudotime, spatial coordinate) for a specified cell type or group of cell types.
    It generates a grid of subplots with scatter plots, optional LOESS regression fits, and
    marginal KDE plots for both the axis and gene expression distributions. Expression values
    are min-max scaled to the range 0-1 per gene.

    The former keyword argument `adata` is deprecated and will be removed in InSituPy 0.14. Pass
    the object as `data` instead.

    Args:
        data: `InSituData` object (the table of `cells_layer` is used) or `AnnData` object
            containing single-cell data. `InSituExperiment` objects are not supported yet.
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
            `fit_reg=True`, overriding the defaults `{"loess_bootstrap": True, "K": 100, "nsteps": 100}`.
            The default bootstrap standard error keeps the fit fast for many cells (the analytic
            standard error, `{"loess_bootstrap": False}`, takes about 10 s for 20k cells and
            fails for 100k cells). Useful keys: `K` (number of bootstrap cycles), `nsteps`
            (number of prediction points), `stderr=False` (no confidence band, fastest),
            `loess_bootstrap=False` (analytic standard error, slow for many cells).

    Returns:
        None: Displays and/or saves the generated figure.
    """
    adata = _resolve_adata(data, cells_layer)
    fit_opts = {**_FIT_DEFAULTS, **(fit_kwargs or {})}

    # reset matplotlib settings
    _init_mpl_fontsize(scale_factor=font_scale_factor)

    # make sure genes is a list
    genes = convert_to_list(genes)

    # select the data for plotting
    data_for_one_celltype = _select_data(
        adata=adata,
        axis=axis,
        cell_type_column=cell_type_column,
        cell_type=cell_type,
        genes=genes,
        min_expression=min_expression,
        xlim=xlim,
        layer=layer,
    )

    # Check if data is empty after selection
    if data_for_one_celltype.empty:
        available_cell_types = adata.obs[cell_type_column].unique()
        raise ValueError(
            f"No data remaining after filtering for cell_type='{cell_type}'. "
            f"Available cell types: {list(available_cell_types)}"
        )

    # create xlabel string
    if xlabel is None:
        xlabel_str = " ".join(convert_to_list(axis))
        xlabel_str = textwrap.fill(xlabel_str, width=15)
    else:
        xlabel_str = xlabel

    # Prepare a figure with subplots
    num_genes = len(genes)
    num_rows = (num_genes + max_cols - 1) // max_cols
    num_cols = min(max_cols, num_genes)
    marg_height = fig_height * fig_marginal_ratio
    fig, axes = plt.subplots(num_rows + 1, num_cols * 2,
                             figsize=(fig_height * (1-hspace) * num_cols + marg_height,
                                      fig_height * (1-wspace) * num_rows + marg_height),
                             sharey='row', sharex='col',
                             gridspec_kw={'height_ratios': [marg_height] + [fig_height]*num_rows,
                                          'width_ratios': [fig_height, marg_height]*num_cols
                                          }
                             )

    # Adjust the space between subplots
    plt.subplots_adjust(wspace=wspace, hspace=hspace)

    for i, gene in enumerate(genes):
        row = i // num_cols + 1
        col = i % num_cols * 2

        if row == 1:
            # Histogram for the x-axis density
            sns.kdeplot(data=data_for_one_celltype, x="axis", ax=axes[0, col],
                        color='darkgray', fill=True)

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
        data_for_one_gene = data_for_one_celltype[[gene]].copy()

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

        axes[row, col].scatter(
            x=axis_values,
            y=expr_values,
            alpha=0.5, color='k', s=scatter_size
            )

        if fit_reg:
            if len(axis_values) > 9:
                try:
                    # perform loess regression for the second half of the plot
                    res = smooth_fit(
                    xs=axis_values,
                    ys=expr_values, # make sure there are no NaN in the data
                    **fit_opts
                    )
                except ValueError as e:
                    logger.warning(f"A ValueError occurred during loess regression: {e}")
                    res = None
            else:
                logger.warning(f"Less than 10 data points left for gene {gene} after filtering. Skipped LOESS regression.")
                res = None

            if res is not None:
                axes[row, col].plot(res["x"], res["y_pred"],
                            color='royalblue', linewidth=3,
                            #label=reg_label
                            )
                if res["conf_lower"].notna().any():
                    # no band if the standard error was switched off via `fit_kwargs`
                    axes[row, col].fill_between(res["x"],
                                        res["conf_lower"],
                                        res["conf_upper"],
                                        color='royalblue',
                                        alpha=0.2,
                                        #label='95% CI of Loess Regression'
                                        )


        # Histogram for the gene expression
        sns.kdeplot(
            data=data_for_one_gene, y=gene, ax=axes[row, col+1], color='darkgray', fill=True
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

    plt.suptitle(f"Gene expression in '{cell_type}'")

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

    save_and_show_figure(savepath=savepath, fig=fig, save_only=save_only, dpi_save=dpi_save, tight=False)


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

# binning function
def _bin_data(data,
              #expr, axis,
              axis_name: str = "axis",
              resolution=5,
              #minmax_scale: bool = True,
              plot: bool = False
              ):

    # make a copy of the data
    data = data.copy()

    # get values
    axis_data = data.index.get_level_values(axis_name).values

    # get gene names
    genes = [elem for elem in data.columns if elem != axis_name]

    if resolution > 0:
        # calculate number of bins from resolution
        nbins = int((axis_data.max() - axis_data.min()) / resolution)
        data["bin"] = pd.cut(axis_data, bins=nbins)

        # calculate mean per bin
        binned_mean = data.groupby("bin")[genes].mean()

        # extract the center of each bin
        binned_mean.index = [elem.mid for elem in binned_mean.index]
        binned_mean.index.name = "axis"
    else:
        # no actual binning is performed - data is just formated in the same way
        binned_mean = data.droplevel(["cell_id", "cell_type"])
        binned_mean.index.name = "axis"

    if plot:
        _bin_qc_plot(binned_data=binned_mean, raw_data=data)

    return binned_mean

def _bin_qc_plot(
    binned_data, raw_data, xlabel='x'
):
    # extract values from binned data
    bin_center = binned_data.index.values
    genes = binned_data.columns
    n_genes = len(genes)

    # extract values from raw data
    raw_axis = raw_data.index.get_level_values("axis").values

    fig, axs = plt.subplots(n_genes, 2, figsize=(8, 4*n_genes),
                            sharex='col', sharey='row'
                            )

    if n_genes == 1:
        # reshape the axis array so that 2d indexing works later
        axs = axs.reshape(1,2)

    for i, gene in enumerate(genes):
        expr = binned_data[gene].values
        raw_expr = raw_data[gene].values

        not_nan = ~np.isnan(expr)

        # Check if we have enough data after dropping NaNs
        if not_nan.sum() < 2:
            logger.warning(f"Insufficient data for gene '{gene}' in QC plot.")
            continue

        try:
            # perform loess regression for the second half of the plot
            res = smooth_fit(
            xs=bin_center[not_nan],
            ys=expr[not_nan], # make sure there are no NaN in the data
            loess_bootstrap=False, nsteps=100
            )
        except ValueError as e:
            logger.warning(f"A ValueError occurred during loess regression: {e}")
            res = None

        # Plot the original data
        axs[i, 0].scatter(
            raw_axis, raw_expr, label='Original Data', alpha=0.5, color='k', s=1
            )

        # Plot the binned values
        axs[i, 0].plot(
            bin_center, expr,
            color='firebrick',
            alpha=0.5,
            linestyle='-', label='Binned Mean')

        # Add labels and legend
        axs[i, 0].set_xlabel(xlabel)
        axs[i, 0].set_ylabel(f"Expression of '{gene}'")
        axs[i, 0].legend()

        #axs[1].plot(binned_data["bin_center"], binned_data["minmax"])
        axs[i, 1].scatter(
            x=bin_center, y=expr,s=1, color="k", label="Binned Mean")
        if res is not None:
            axs[i, 1].plot(res["x"], res["y_pred"], color='royalblue',
                           label="Loess Regression")
            axs[i, 1].fill_between(res["x"],
                                   res["conf_lower"],
                                   res["conf_upper"],
                                   color='royalblue',
                                   alpha=0.2, label='Confidence Interval')

        axs[i, 1].legend()
        axs[i, 1].set_xlabel(xlabel)
        axs[i, 1].set_ylabel(f"Scaled expression of '{gene}'")

    # Show plot
    plt.tight_layout()
    plt.show()

@_accept_adata_alias
def cell_abundance_along_axis(
    data: InSituData | AnnData,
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
    ):

    """
    Plot cell abundance along a specified axis.

    This function visualizes the distribution of cells along a continuous variable
    (e.g., pseudotime, spatial coordinate) using histograms or KDE plots. It supports
    grouping by a categorical variable and allows customization of the histogram style.

    The former keyword argument `adata` is deprecated and will be removed in InSituPy 0.14. Pass
    the object as `data` instead.

    Args:
        data (InSituData | AnnData): `InSituData` object (the table of `cells_layer` is used) or
            `AnnData` object containing single-cell data. `InSituExperiment` objects are not supported yet.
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

    Returns:
        None: Displays and/or saves the generated plot.
    """
    adata = _resolve_adata(data, cells_layer)

    # check type of obs_val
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
    data = adata_obs[[axis]].dropna() if groupby is None else adata_obs[[axis, groupby]].dropna()

    # remove zeros
    xlim_mask = (data[axis] > xlim[0]) & (data[axis] <= xlim[1])
    data = data[xlim_mask].copy()

    # Check if data is empty after filtering
    if data.empty:
        raise ValueError(
            f"No data remaining after applying xlim={xlim}. "
            f"Check your xlim parameter."
        )

    # get color palette
    color_key = f"{groupby}_colors"
    if groupby is None:
        colors = None
    elif color_key in adata.uns:
        colors = adata.uns[color_key]
    else:
        colors = DEFAULT_CATEGORICAL_CMAP.colors

    # Create the histogram
    fig, ax = plt.subplots(1,1, figsize=(figsize[0], figsize[1]))

    if not kde:
        h = sns.histplot(
            data=data,
            x=axis,
            hue=groupby,
            palette=colors,
            multiple=multiple,
            element=histplot_element,
            alpha=1,
            ax=ax
            )
    else:
        h = sns.kdeplot(
            data=data,
            x=axis,
            hue=groupby,
            palette=colors,
            alpha=1,
            ax=ax,
            multiple=multiple
            )
        plt.xlim(0, data[axis].max())

    # Move the legend outside of the plot
    if groupby is not None:
        sns.move_legend(h, "upper left", bbox_to_anchor=(1, 1))

    # save or show figure
    save_and_show_figure(savepath=savepath,
                         fig=h.get_figure(),
                         save_only=save_only,
                         dpi_save=dpi_save,
                         tight=True
                         )
