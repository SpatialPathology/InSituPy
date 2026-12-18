import logging
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import KDTree

from insitupy._core.data import InSituData
from insitupy.containers._utils import _get_table_layer
from insitupy.utils._dge import _check_string_in_assignment

logger = logging.getLogger(__name__)


def calc_distance_of_cells_from(
    data: InSituData,
    annotation_tuple: tuple[str, str] = None,
    annotation_key: str | None = None,
    annotation_class: str | None = None,
    cells_layer: str | None = None,
    region_tuple: tuple[str, str] | None = None,
    region_key: str | None = None,
    region_name: str | None = None,
    key_to_save: str | None = None,
    units_layer: str | None = None,
    cell_type_tuple: tuple[str, str | list[str]] | None = None,
    ):

    """
    Calculate the distance of cells from an annotation class or from a cell type.

    Computes, for each cell, the distance (in the unit of ``obsm["spatial"]``, usually um)
    to the selected target and stores the result in
    ``data.cells[cells_layer].table.obsm["distance_from"][key_to_save]``. Exactly one of
    ``annotation_tuple`` and ``cell_type_tuple`` must be given.

    Annotation mode: the distance to the closest point of the annotation geometry. Cells
    lying inside the annotation get a distance of 0.

    Cell type mode: the distance to the closest cell of the given cell type(s). Targets are
    taken from the whole layer, also when ``region_tuple`` is set. The cell itself is excluded,
    so for a cell of the target type the value is the distance to the nearest *other* cell of
    that type (and not 0). If only one cell of the target type exists, its own value is NaN.

    Cells outside ``region_tuple`` (if given) and cells with non-finite coordinates get NaN.

    Args:
        data (InSituData): The input data containing cell and annotation information.
        annotation_tuple (Tuple[str, str]): Annotation specifier as ``(key, name)`` where
            ``key`` is the annotation category and ``name`` is the specific annotation class
            to calculate distances from.
        annotation_key (str, optional): Deprecated. Use ``annotation_tuple`` instead.
        annotation_class (str, optional): Deprecated. Use ``annotation_tuple`` instead.
        cells_layer (str, optional): Cell segmentation layer to use. Defaults to None (main layer).
        region_tuple (Tuple[str, str], optional): Region specifier as ``(key, name)`` used to
            restrict which cells get a distance value. Defaults to None (all cells).
        region_key (str, optional): Deprecated. Use ``region_tuple`` instead.
        region_name (str, optional): Deprecated. Use ``region_tuple`` instead.
        key_to_save (str, optional): Key under which to save the calculated distances in
            ``obsm["distance_from"]``. Defaults to None (uses the annotation name, or the cell
            type value; several values are joined with ``"+"``).
        units_layer (str, optional): Units layer to use instead of a cell layer (mutually
            exclusive with ``cells_layer``). Defaults to None.
        cell_type_tuple (Tuple[str, str | list[str]], optional): Cell type specifier as
            ``(obs_column, value)``. ``value`` may also be a list of values; the distance is
            then measured to the nearest cell of any of them. Mutually exclusive with
            ``annotation_tuple``.

    Returns:
        None
    """
    if annotation_key is not None or annotation_class is not None:
        warnings.warn(
            "'annotation_key' and 'annotation_class' are deprecated. "
            "Use 'annotation_tuple=(key, name)' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        annotation_tuple = (annotation_key, annotation_class)

    if (annotation_tuple is None) == (cell_type_tuple is None):
        raise ValueError(
            "Pass exactly one of 'annotation_tuple' or 'cell_type_tuple'."
        )

    if region_key is not None or region_name is not None:
        warnings.warn(
            "'region_key' and 'region_name' are deprecated. "
            "Use 'region_tuple=(key, name)' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        region_tuple = (region_key, region_name)

    if annotation_tuple is not None:
        annotation_key_resolved, annotation_name = annotation_tuple
        target_label = f'the annotation "{annotation_name}"'
        default_key = annotation_name
    else:
        ct_col, ct_value = cell_type_tuple
        ct_values = list(ct_value) if pd.api.types.is_list_like(ct_value) else [ct_value]
        target_label = f'cell type "{"+".join(map(str, ct_values))}" (obs column "{ct_col}")'
        default_key = "+".join(map(str, ct_values))

    # extract anndata object
    celldata, cells_layer_name = _get_table_layer(
        data, cells_layer=cells_layer, units_layer=units_layer,
        verbose=True, return_layer_name=True
        )
    layer_label = "units" if units_layer is not None else "cells"
    assign_kwargs = (
        {"cells_layers": [], "units_layers": units_layer} if units_layer is not None else {}
    )
    adata = celldata.table

    if region_tuple is None:
        logger.info('Calculate the distance of cells from %s', target_label)
        region_mask = np.ones(len(adata), dtype=bool)
    else:
        region_key_resolved, region_name_resolved = region_tuple
        logger.info('Calculate the distance of cells from %s within region "%s"', target_label, region_name_resolved)

        try:
            region_df = adata.obsm["regions"]
        except KeyError:
            data.assign_regions(keys=region_key_resolved, **assign_kwargs)
            region_df = adata.obsm["regions"]
        else:
            if region_key_resolved not in region_df.columns:
                data.assign_regions(keys=region_key_resolved, **assign_kwargs)

        # generate mask for selected region. Cells assigned to multiple
        # overlapping regions carry a " & "-joined string (e.g.
        # "Region A & Region B"); split on it so those cells are included
        # in a single-region run instead of being excluded by an exact
        # match (AC-B10).
        region_mask = region_df[region_key_resolved].apply(
            _check_string_in_assignment, string_to_check=region_name_resolved
        ).to_numpy(dtype=bool)

    indices = adata.obs_names[region_mask]

    if annotation_tuple is not None:
        min_dists = _min_dist_to_annotation(
            data, adata, region_mask, annotation_key_resolved, annotation_name
        )
    else:
        min_dists = _min_dist_to_cell_type(adata, region_mask, ct_col, ct_values)

    # add indices to minimum distances
    min_dists = pd.Series(min_dists, index=indices)

    # add results to CellData
    if key_to_save is None:
        key_to_save = default_key
    #adata.obs[key_to_save] = min_dists

    if "distance_from" in adata.obsm and key_to_save in adata.obsm["distance_from"].columns:
        logger.warning(
            "Overwriting existing distances in "
            "`.%s['%s'].table.obsm[\"distance_from\"][\"%s\"]`. "
            "Pass a distinct `key_to_save` to keep both.",
            layer_label, cells_layer_name, key_to_save,
        )

    obsm_keys = adata.obsm.keys()
    if "distance_from" not in obsm_keys:
        # add empty pandas dataframe with obs_names as index
        adata.obsm["distance_from"] = pd.DataFrame(index=adata.obs_names)

    adata.obsm["distance_from"][key_to_save] = min_dists
    logger.info('Saved distances to `.%s[%s].table.obsm["distance_from"]["%s"]`', layer_label, cells_layer_name, key_to_save)


def _min_dist_to_annotation(data, adata, region_mask, annotation_key, annotation_name):
    """Distance of the cells in ``region_mask`` to the closest point of an annotation."""
    # create geopandas points from cells
    x = adata.obsm["spatial"][:, 0][region_mask]
    y = adata.obsm["spatial"][:, 1][region_mask]
    cells = gpd.points_from_xy(x, y)

    # retrieve annotation information
    annot_df = data.annotations[annotation_key]
    class_df = annot_df[annot_df["name"] == annotation_name]

    # calculate distance of cells to their closest point
    scaled_geometries = class_df["geometry"].tolist()
    dists = np.array([cells.distance(geometry) for geometry in scaled_geometries])
    return dists.min(axis=0)


def _min_dist_to_cell_type(adata, source_mask, col, values):
    """Distance of the cells in ``source_mask`` to the nearest other cell of the given type(s).

    Targets come from all cells of the table. The cell itself is excluded.
    """
    if col not in adata.obs.columns:
        raise KeyError(
            f'Column "{col}" not found in `.obs`. Available columns: '
            f'{list(adata.obs.columns)[:10]}'
        )
    target_mask = adata.obs[col].isin(values).to_numpy()
    if not target_mask.any():
        present = adata.obs[col].dropna().unique()[:10].tolist()
        raise ValueError(
            f'No cell with value(s) {values} found in `.obs["{col}"]`. '
            f'Values present (up to 10): {present}'
        )

    coords = np.asarray(adata.obsm["spatial"])[:, :2].astype(float)
    finite = np.isfinite(coords).all(axis=1)
    target_mask = target_mask & finite
    if not target_mask.any():
        raise ValueError(f'All cells of type {values} have non-finite coordinates.')

    source_pos = np.flatnonzero(np.asarray(source_mask) & finite)
    target_pos = np.flatnonzero(target_mask)
    tree = KDTree(coords[target_pos])

    out = np.full(int(np.asarray(source_mask).sum()), np.nan)
    if len(source_pos) == 0:
        return out

    use_k2 = bool(target_mask[source_pos].any())
    if use_k2:
        dist, idx = tree.query(coords[source_pos], k=2 if len(target_pos) > 1 else 1)
        if len(target_pos) > 1:
            first_is_self = target_pos[idx[:, 0]] == source_pos
            res = np.where(first_is_self, dist[:, 1], dist[:, 0])
        else:
            # the only target cell: its own distance is undefined
            logger.info(
                "Only one cell of type %s; its own distance is NaN.", values
            )
            res = np.where(target_pos[idx] == source_pos, np.nan, dist)
    else:
        res, _ = tree.query(coords[source_pos], k=1)

    res = np.where(np.isinf(res), np.nan, res)
    # place results at the positions of the source cells (region cells, finite coords)
    region_pos = np.flatnonzero(np.asarray(source_mask))
    out[np.searchsorted(region_pos, source_pos)] = res
    return out
