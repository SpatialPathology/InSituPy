from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.ops import unary_union
from sklearn.cluster import DBSCAN

from insitupy._core.data import InSituData


def _cell_polygons_from_boundaries(
    xd: InSituData,
    cell_layer: str,
    cells_compartment: str,
    obs_names: np.ndarray,
    indices: np.ndarray,
    coords: np.ndarray,
    margin: float = 100.0,
):
    """
    Build one polygon per cell (`indices` into `obs_names`/`coords`) from
    the cell segmentation mask, for `distance_mode="boundary"`.

    Cells whose polygon can't be recovered (e.g. no matching segmentation
    value) fall back to their centroid `Point`, counted in the returned
    `n_missing` so the caller can warn about it.
    """
    from affine import Affine
    from rasterio.features import shapes as rasterio_shapes
    from shapely.geometry import Point
    from shapely.geometry import shape as shapely_shape

    boundaries = xd.cells[cell_layer].boundaries
    mask = boundaries[cells_compartment]
    if isinstance(mask, list):
        mask = mask[0]  # pyramid: use full resolution level
    pixel_size = boundaries.metadata[cells_compartment]["pixel_size"]
    value_by_name = dict(zip(
        boundaries.cell_names.compute(),
        boundaries.seg_mask_value.compute(),
    ))

    xy = coords[indices]
    cell_ids = obs_names[indices]
    values = np.array([value_by_name.get(cid, np.nan) for cid in cell_ids], dtype=float)

    xmin, ymin = xy.min(axis=0) - margin
    xmax, ymax = xy.max(axis=0) + margin
    col_min = max(int(xmin / pixel_size), 0)
    row_min = max(int(ymin / pixel_size), 0)
    col_max = min(int(np.ceil(xmax / pixel_size)), mask.shape[1])
    row_max = min(int(np.ceil(ymax / pixel_size)), mask.shape[0])

    polys_by_value = {}
    valid_values = set(values[~np.isnan(values)].astype(int).tolist())
    if valid_values and col_max > col_min and row_max > row_min:
        crop = mask[row_min:row_max, col_min:col_max].compute().astype(np.int32)
        bool_mask = np.isin(crop, list(valid_values))
        if bool_mask.any():
            transform = Affine(pixel_size, 0, col_min * pixel_size, 0, pixel_size, row_min * pixel_size)
            for geom, value in rasterio_shapes(crop, mask=bool_mask, transform=transform):
                value = int(value)
                poly = shapely_shape(geom)
                polys_by_value[value] = (
                    unary_union([polys_by_value[value], poly]) if value in polys_by_value else poly
                )

    n_missing = 0
    polygons = []
    for v, (x, y) in zip(values, xy):
        poly = polys_by_value.get(int(v)) if not np.isnan(v) else None
        if poly is None:
            poly = Point(x, y)
            n_missing += 1
        polygons.append(poly)
    return polygons, n_missing


def _polygon_radius_pairs(tree, geoms, radius):
    """For each geometry, the indices of `tree` geometries within `radius` (like `KDTree.query_radius`)."""
    return [
        np.asarray(tree.query(geom.buffer(radius), predicate="intersects"), dtype=int)
        for geom in geoms
    ]


def _radius_adjacency_matrix(geoms, radius, tree=None):
    """Sparse symmetric CSR adjacency: True where two geometries are mutually within `radius`."""
    import scipy.sparse as sp
    from shapely.strtree import STRtree

    if tree is None:
        tree = STRtree(geoms)
    rows, cols = [], []
    for i, geom in enumerate(geoms):
        for j in tree.query(geom.buffer(radius), predicate="intersects"):
            if j != i:
                rows.append(i)
                cols.append(int(j))
    n = len(geoms)
    return sp.coo_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(n, n)).tocsr()


def _connected_labels_within_radius(geoms, radius, tree=None):
    """Connected-component labels of `geoms` that are mutually within `radius` (polygon distance)."""
    from scipy.sparse.csgraph import connected_components

    graph = _radius_adjacency_matrix(geoms, radius, tree=tree)
    _, labels = connected_components(graph, directed=False)
    return labels


def spatial_clustering(
    data: InSituData,
    cell_layer: str = "proseg",
    celltype_col: str = "cell_type_final",
    celltype_labels: list = ["Endothelial", "Pericyte"],
    cluster_eps: float = 20.0,
    cluster_min_samples: int = 3,
    distance_mode: str = "centroid",
    cells_compartment: str = "cells",
    column_name: str = "vessel_id",
    object_name: str = "vessel",
    sample_id: str | None = None,
):
    """
    Cluster spatially neighboring cells into discrete objects.

    Groups spatially neighboring cells of the given `celltype_labels` into
    discrete objects via DBSCAN. Not specific to any particular structure --
    use it for vessels, immune aggregates, glands, or any other spatial
    grouping of cells.

    Cells with `celltype_col` in `celltype_labels` are clustered with
    DBSCAN (spatially neighboring cells -> one object). Membership is
    written to ``obs[column_name]`` (e.g. ``"N1_vessel_3"``); DBSCAN noise
    (label -1) stays NaN.

    Follow up with `spatial_clustering_into_polygons` to build each
    object's actual contour from the cell segmentation mask and store it
    as an annotation.

    See Also:
        For multiplexed/CODEX samples with protein staining, a channel's
        per-cell signal (via ``InSituData.quantify_signal``) can be turned
        into an obs column and used as `celltype_col` here (alone or
        combined with cell-type calls) to select the clustered cells by
        signal instead of/in addition to cell type.
        `spatial_clustering_into_polygons` also accepts a `signal_image`
        to sharpen the resulting contour with the raw staining instead of
        relying only on the cell segmentation mask.

    Args:
        data (InSituData): Sample-level data object containing cells.
        cell_layer (str, optional): Name of the CellData layer. Defaults
            to "proseg".
        celltype_col (str, optional): obs column holding cell type labels.
            Defaults to "cell_type_final".
        celltype_labels (list, optional): Cell types to cluster into
            objects (e.g. Endothelial/Pericyte for vessels). Defaults to
            ``["Endothelial", "Pericyte"]``.
        cluster_eps (float, optional): DBSCAN `eps` for clustering cells
            into objects. Defaults to 20.0.
        cluster_min_samples (int, optional): DBSCAN `min_samples`. Defaults
            to 3. With `distance_mode="boundary"` this instead means "drop
            connected groups smaller than this many cells" (set it to 1 to
            keep every group, however small) -- there is no DBSCAN
            core/border distinction in that mode.
        distance_mode ({"centroid", "boundary"}, optional): How distances
            for `cluster_eps` are measured. ``"centroid"`` uses Euclidean
            distance between cell centroids (fast, but can split touching
            cells that happen to be elongated, e.g. endothelial cells
            lining a vessel wall, since their centroids may be farther
            apart than their membranes). ``"boundary"`` uses the actual
            segmentation footprint of each cell (from
            ``.cells[cell_layer].boundaries``) and measures the shortest
            distance between cell outlines instead -- slower (builds
            per-cell polygons from the mask) but robust to elongated
            cells. Defaults to "centroid".
        cells_compartment (str, optional): "cells" or "nuclei" -- which
            segmentation mask to use when `distance_mode="boundary"`.
            Ignored otherwise. Defaults to "cells".
        column_name (str, optional): obs column to write object membership
            to. Freely choosable; required by
            `spatial_clustering_into_polygons` and `pseudobulk_annotation`.
            Defaults to "vessel_id".
        object_name (str, optional): Label for the objects -- used in ID
            strings (``f"{sample_id}_{object_name}_{n}"``) and log
            messages (e.g. "vessel", "niche", "gland"). Defaults to
            "vessel".
        sample_id (str, optional): Override for the sample label used in ID
            strings and log messages, instead of ``data.sample_id``.
            Defaults to None (use ``data.sample_id``).

    Returns:
        InSituData: The same `data` object, annotated in place with
        ``obs[column_name]``.
    """
    if distance_mode not in ("centroid", "boundary"):
        raise ValueError(f"`distance_mode` must be 'centroid' or 'boundary', got {distance_mode!r}.")

    xd = data
    current_sample_id = sample_id if sample_id is not None else xd.sample_id
    table = xd.cells[cell_layer].table

    # --- always create column_name, even if the sample gets skipped below --
    # --- (avoids a downstream KeyError in `spatial_clustering_into_polygons`)
    table.obs[column_name] = pd.array([np.nan] * table.n_obs, dtype="object")

    coords = table.obsm["spatial"]
    object_mask = table.obs[celltype_col].isin(celltype_labels).to_numpy()
    object_indices = np.where(object_mask)[0]
    object_coords = coords[object_mask]

    if object_coords.shape[0] == 0:
        print(f"[{current_sample_id}] skipped: 0 {object_name} cells")
        return data

    # --- cluster cells into objects --------------------------------------
    if distance_mode == "boundary":
        obs_names = table.obs_names.to_numpy()
        object_polys, n_missing = _cell_polygons_from_boundaries(
            xd, cell_layer, cells_compartment, obs_names, object_indices, coords
        )
        if n_missing:
            print(f"[{current_sample_id}] warning: {n_missing} cell(s) had no segmentation "
                  "polygon and fell back to their centroid")
        labels = _connected_labels_within_radius(object_polys, cluster_eps)
        sizes = np.bincount(labels, minlength=labels.max() + 1)
        labels = np.where(sizes[labels] >= max(cluster_min_samples, 1), labels, -1)
    else:
        labels = DBSCAN(eps=cluster_eps, min_samples=cluster_min_samples).fit(object_coords).labels_
    valid = labels != -1
    n_noise = (~valid).sum()

    if valid.sum() == 0:
        print(f"[{current_sample_id}] skipped: no {object_name} clusters found (eps/min_samples too strict?)")
        return data

    # --- write column_name to obs (the object-forming cells themselves) -
    object_id_labels = np.full(len(object_indices), np.nan, dtype=object)
    object_id_labels[valid] = [f"{current_sample_id}_{object_name}_{int(l)}" for l in labels[valid]]
    table.obs.iloc[object_indices, table.obs.columns.get_loc(column_name)] = object_id_labels

    n_clusters = len(pd.unique(labels[valid]))
    print(f"[{current_sample_id}] {object_coords.shape[0]} {object_name} cells -> {n_clusters} {object_name} objects "
          f"({n_noise} noise cells excluded)")

    return data


def spatial_clustering_with_bridges(
    data: InSituData,
    cell_layer: str = "proseg",
    celltype_col: str = "cell_type_final",
    core_labels: list = ["Endothelial"],
    bridge_labels: list = ["Pericyte"],
    cluster_eps: float = 20.0,
    cluster_min_samples: int = 3,
    bridge_eps: float | None = None,
    max_bridge_chain: int = 1,
    assign_bridge_cells: bool = True,
    distance_mode: str = "centroid",
    cells_compartment: str = "cells",
    column_name: str = "vessel_id",
    role_column: str | None = None,
    object_name: str = "vessel",
    sample_id: str | None = None,
):
    """
    Cluster core cells into objects, using bridge cells only to connect them.

    Like `spatial_clustering`, but with two distinct cell type roles:

    * **core cells** (`core_labels`, e.g. Endothelial) define the objects --
      they are clustered with DBSCAN exactly as in `spatial_clustering`.
    * **bridge cells** (`bridge_labels`, e.g. Pericyte) never start an
      object on their own. They are only used to *merge* core clusters:
      if a bridge cell (or a short chain of neighboring bridge cells) sits
      between two core clusters, those clusters are joined into one object.

    This solves the vessel case where a pericyte sits between two
    endothelial cells: clustering endothelial cells alone would split the
    vessel at the pericyte, while clustering both cell types together
    (``spatial_clustering(celltype_labels=["Endothelial", "Pericyte"])``)
    lets pericyte-only chains create and extend objects without any
    endothelium.

    The written ``obs[column_name]`` has exactly the same format as in
    `spatial_clustering`, so `spatial_clustering_into_polygons` and
    `pseudobulk_annotation` can be used downstream unchanged.

    Notes:
        * ``max_bridge_chain=0`` disables bridging and makes the result
          identical to ``spatial_clustering(celltype_labels=core_labels)``.
        * Core cells that DBSCAN calls noise stay NaN -- a bridge cell
          cannot rescue them into an object.
        * `max_bridge_chain` limits the length of each individual
          core-to-core connection (the number of bridge cells on the
          shortest path between the two), not the size of the whole
          connected bridge-cell network -- a long, continuous sheath of
          bridge cells (e.g. pericytes lining an entire vessel) can still
          merge two locally close core clusters through a short local
          hop, even though the full sheath has far more than
          `max_bridge_chain` cells. With `assign_bridge_cells`, bridge
          cells that are part of a chain too long to merge anything can
          still be assigned to an adjacent object (chain members without
          a core neighbor stay NaN).
        * With ``distance_mode="boundary"``, two core cells closer than
          `cluster_eps` always land in the same object -- there is no
          DBSCAN core/border distinction, so `cluster_min_samples` instead
          means "drop connected groups smaller than this many cells" (set
          it to 1 to keep every group, however small).

    Args:
        data (InSituData): Sample-level data object containing cells.
        cell_layer (str, optional): Name of the CellData layer. Defaults
            to "proseg".
        celltype_col (str, optional): obs column holding cell type labels.
            Defaults to "cell_type_final".
        core_labels (list, optional): Cell types that define the objects.
            Defaults to ``["Endothelial"]``.
        bridge_labels (list, optional): Cell types that may only connect
            core clusters. Must be disjoint from `core_labels`. Defaults to
            ``["Pericyte"]``.
        cluster_eps (float, optional): DBSCAN `eps` for clustering the core
            cells. Defaults to 20.0.
        cluster_min_samples (int, optional): DBSCAN `min_samples` for the
            core cells. Defaults to 3.
        bridge_eps (float, optional): Maximum distance for bridge-to-core
            and bridge-to-bridge contacts. Defaults to None (use
            `cluster_eps`).
        max_bridge_chain (int, optional): Maximum number of consecutive
            bridge cells allowed in one bridge. 1 means only a single
            pericyte may sit between two endothelial clusters; higher
            values allow longer pericyte chains to merge; 0 disables
            bridging. Defaults to 1.
        assign_bridge_cells (bool, optional): Whether bridge cells that
            touch an object (within `bridge_eps`) also get that object's ID
            in ``obs[column_name]`` -- useful so that e.g. mural cells end
            up inside the vessel contour built by
            `spatial_clustering_into_polygons`. Ambiguous bridge cells are
            assigned to the object of their nearest core cell. Defaults to
            True.
        distance_mode ({"centroid", "boundary"}, optional): How distances
            for `cluster_eps`/`bridge_eps` are measured. ``"centroid"``
            uses Euclidean distance between cell centroids (fast, but can
            split touching cells that happen to be elongated, e.g.
            endothelial cells lining a vessel wall, since their centroids
            may be farther apart than their membranes). ``"boundary"``
            uses the actual segmentation footprint of each cell (from
            ``.cells[cell_layer].boundaries``) and measures the shortest
            distance between cell outlines instead -- slower (builds
            per-cell polygons from the mask) but robust to elongated
            cells. Defaults to "centroid".
        cells_compartment (str, optional): "cells" or "nuclei" -- which
            segmentation mask to use when `distance_mode="boundary"`.
            Ignored otherwise. Defaults to "cells".
        column_name (str, optional): obs column to write object membership
            to. Defaults to "vessel_id".
        role_column (str, optional): Optional obs column recording whether
            a cell joined its object as "core" or "bridge". Defaults to
            None (not written).
        object_name (str, optional): Label for the objects -- used in ID
            strings (``f"{sample_id}_{object_name}_{n}"``) and log
            messages. Defaults to "vessel".
        sample_id (str, optional): Override for the sample label used in ID
            strings and log messages, instead of ``data.sample_id``.
            Defaults to None (use ``data.sample_id``).

    Returns:
        InSituData: The same `data` object, annotated in place with
        ``obs[column_name]`` (and ``obs[role_column]`` if requested).
    """
    from sklearn.neighbors import KDTree, radius_neighbors_graph

    overlap = set(core_labels) & set(bridge_labels)
    if overlap:
        raise ValueError(
            f"`core_labels` and `bridge_labels` must be disjoint, but {sorted(overlap)} "
            "appear in both."
        )
    if max_bridge_chain < 0:
        raise ValueError(f"`max_bridge_chain` must be >= 0, got {max_bridge_chain}.")
    if distance_mode not in ("centroid", "boundary"):
        raise ValueError(f"`distance_mode` must be 'centroid' or 'boundary', got {distance_mode!r}.")

    xd = data
    current_sample_id = sample_id if sample_id is not None else xd.sample_id
    table = xd.cells[cell_layer].table
    bridge_radius = cluster_eps if bridge_eps is None else bridge_eps

    # --- always create the columns, even if the sample gets skipped below ---
    # --- (avoids a downstream KeyError in `spatial_clustering_into_polygons`)
    table.obs[column_name] = pd.array([np.nan] * table.n_obs, dtype="object")
    if role_column is not None:
        table.obs[role_column] = pd.array([np.nan] * table.n_obs, dtype="object")
    id_col = table.obs.columns.get_loc(column_name)

    coords = table.obsm["spatial"]
    celltypes = table.obs[celltype_col]
    core_mask = celltypes.isin(core_labels).to_numpy()
    bridge_mask = celltypes.isin(bridge_labels).to_numpy()
    core_indices = np.where(core_mask)[0]
    bridge_indices = np.where(bridge_mask)[0]
    core_coords = coords[core_mask]
    bridge_coords = coords[bridge_mask]

    if core_coords.shape[0] == 0:
        print(f"[{current_sample_id}] skipped: 0 core cells ({', '.join(core_labels)})")
        return data

    # --- boundary mode: build one polygon per core/bridge cell up front ---
    core_polys = bridge_polys = core_tree = None
    if distance_mode == "boundary":
        from shapely.strtree import STRtree

        obs_names = table.obs_names.to_numpy()
        all_indices = np.concatenate([core_indices, bridge_indices])
        all_polys, n_missing = _cell_polygons_from_boundaries(
            xd, cell_layer, cells_compartment, obs_names, all_indices, coords
        )
        if n_missing:
            print(f"[{current_sample_id}] warning: {n_missing} cell(s) had no segmentation "
                  "polygon and fell back to their centroid")
        core_polys = all_polys[:len(core_indices)]
        bridge_polys = all_polys[len(core_indices):]
        core_tree = STRtree(core_polys)

    # --- 1. cluster the core cells (identical to `spatial_clustering`) -----
    if distance_mode == "boundary":
        labels = _connected_labels_within_radius(core_polys, cluster_eps, tree=core_tree)
        sizes = np.bincount(labels, minlength=labels.max() + 1)
        labels = np.where(sizes[labels] >= max(cluster_min_samples, 1), labels, -1)
    else:
        labels = DBSCAN(eps=cluster_eps, min_samples=cluster_min_samples).fit(core_coords).labels_
    valid = labels != -1
    n_noise = int((~valid).sum())

    if valid.sum() == 0:
        print(f"[{current_sample_id}] skipped: no {object_name} clusters found "
              "(eps/min_samples too strict?)")
        return data

    n_clusters_before = int(labels.max()) + 1  # labels are contiguous before noise filtering

    # --- which core cells does each bridge cell touch? --------------------
    bridge_to_core = None
    if bridge_coords.shape[0] > 0:
        if distance_mode == "boundary":
            bridge_to_core = _polygon_radius_pairs(core_tree, bridge_polys, bridge_radius)
        else:
            bridge_to_core = [
                neighbors.astype(int)
                for neighbors in KDTree(core_coords).query_radius(bridge_coords, r=bridge_radius)
            ]

    # --- 2. merge core clusters connected through bridge cells ------------
    parent = np.arange(n_clusters_before)

    def _find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(a, b):
        root_a, root_b = _find(a), _find(b)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    n_bridges = 0
    used_bridge_cells = set()
    if bridge_to_core is not None and max_bridge_chain > 0:
        n_b = bridge_coords.shape[0]
        if distance_mode == "boundary":
            bridge_adj = _radius_adjacency_matrix(bridge_polys, bridge_radius)
        else:
            bridge_adj = radius_neighbors_graph(
                bridge_coords, radius=bridge_radius, mode="connectivity"
            ).tocsr()

        # clusters each bridge cell directly touches
        clusters_of_bridge = [
            np.unique(labels[touched][labels[touched] != -1]) for touched in bridge_to_core
        ]

        # for each core cluster, grow outward through bridge-bridge contacts
        # (at most `max_bridge_chain` bridge cells) to find which *other*
        # clusters it reaches through a short enough pericyte chain -- this
        # measures the chain length of each individual connection, not the
        # size of the whole (possibly much larger) connected pericyte sheath
        for c in range(n_clusters_before):
            frontier = {b for b in range(n_b) if c in clusters_of_bridge[b]}
            if not frontier:
                continue
            visited = set(frontier)
            reached = {cl for b in frontier for cl in clusters_of_bridge[b] if cl != c}
            depth = 1
            current = frontier
            while depth < max_bridge_chain and current:
                next_frontier = set()
                for b in current:
                    neighbors = bridge_adj.indices[bridge_adj.indptr[b]:bridge_adj.indptr[b + 1]]
                    next_frontier.update(int(nb) for nb in neighbors if nb not in visited)
                if not next_frontier:
                    break
                visited.update(next_frontier)
                reached.update(cl for b in next_frontier for cl in clusters_of_bridge[b] if cl != c)
                current = next_frontier
                depth += 1

            for other in reached:
                if other > c:  # union+count each connected pair exactly once
                    _union(c, int(other))
                    n_bridges += 1
                    used_bridge_cells.update(visited)

    n_bridge_cells_used = len(used_bridge_cells)

    # --- 3. relabel the merged clusters into contiguous object IDs --------
    roots = np.array([_find(i) for i in range(n_clusters_before)])
    object_of_root = {root: n for n, root in enumerate(pd.unique(roots))}
    remap = np.array([object_of_root[root] for root in roots])
    object_labels = np.full(len(labels), -1, dtype=int)
    object_labels[valid] = remap[labels[valid]]
    n_objects = len(np.unique(object_labels[valid])) if valid.any() else 0

    # --- write object membership of the core cells ------------------------
    core_ids = np.full(len(core_indices), np.nan, dtype=object)
    core_ids[valid] = [f"{current_sample_id}_{object_name}_{int(o)}" for o in object_labels[valid]]
    table.obs.iloc[core_indices, id_col] = core_ids
    if role_column is not None:
        role_col = table.obs.columns.get_loc(role_column)
        core_roles = np.full(len(core_indices), np.nan, dtype=object)
        core_roles[valid] = "core"
        table.obs.iloc[core_indices, role_col] = core_roles

    # --- 4. optionally assign the bridge cells to their object ------------
    n_bridge_assigned = 0
    if assign_bridge_cells and bridge_to_core is not None:
        bridge_ids = np.full(len(bridge_indices), np.nan, dtype=object)
        for i, neighbors in enumerate(bridge_to_core):
            if neighbors.size == 0:
                continue
            candidate_objects = object_labels[neighbors]
            keep = candidate_objects != -1
            if not keep.any():
                continue
            neighbors, candidate_objects = neighbors[keep], candidate_objects[keep]
            if len(np.unique(candidate_objects)) == 1:
                chosen = candidate_objects[0]
            else:
                # ambiguous: take the object of the nearest core cell
                if distance_mode == "boundary":
                    distances = np.array([core_polys[n].distance(bridge_polys[i]) for n in neighbors])
                else:
                    distances = np.linalg.norm(core_coords[neighbors] - bridge_coords[i], axis=1)
                chosen = candidate_objects[np.argmin(distances)]
            bridge_ids[i] = f"{current_sample_id}_{object_name}_{int(chosen)}"
            n_bridge_assigned += 1
        table.obs.iloc[bridge_indices, id_col] = bridge_ids
        if role_column is not None:
            role_col = table.obs.columns.get_loc(role_column)
            bridge_roles = np.full(len(bridge_indices), np.nan, dtype=object)
            bridge_roles[~pd.isna(bridge_ids)] = "bridge"
            table.obs.iloc[bridge_indices, role_col] = bridge_roles

    print(f"[{current_sample_id}] {core_coords.shape[0]} core cells -> {n_clusters_before} cluster(s); "
          f"{n_bridges} bridge(s) of {n_bridge_cells_used} bridge cell(s) merged them into "
          f"{n_objects} {object_name} object(s) "
          f"({n_noise} noise core cells excluded, {n_bridge_assigned} bridge cells assigned)")

    return data


def _select_image_pyramid_level(data: InSituData, image_name: str, target_pixel_size: float):
    """Pick the pyramid level of `image_name` whose pixel size is closest to `target_pixel_size`.

    Mirrors the level-matching logic in `InSituData.quantify_signal`. This is a
    speed/memory choice (favor a resolution close to the segmentation mask's), not a
    correctness requirement -- polygon vectorization projects each raster into
    real-world coordinates independently of its native resolution, so the image and the
    mask never need to share a pixel grid.
    """
    img_pyramid = data.images[image_name]
    img_pixel_size = data.images.metadata[image_name]["pixel_size"]
    if not isinstance(img_pyramid, list):
        img_pyramid = [img_pyramid]
    level_pixel_sizes = [img_pixel_size * (2 ** i) for i in range(len(img_pyramid))]
    best_level = int(np.argmin([abs(ps - target_pixel_size) for ps in level_pixel_sizes]))
    return img_pyramid[best_level], level_pixel_sizes[best_level]


def _crop_signal_image(
    img, img_pixel_size: float, xmin: float, ymin: float, xmax: float, ymax: float,
    downsample_factor: int | None = None,
):
    """Crop `img` to the real-world window ``[xmin, xmax] x [ymin, ymax]`` (um).

    Returns ``(crop, transform)`` -- `crop` as a loaded NumPy array and the matching
    `Affine` transform for vectorizing it back into real-world coordinates -- or
    ``(None, None)`` if the window doesn't overlap the image.

    `downsample_factor`, if given, mean-coarsens the crop before loading it (mirrors
    `InSituData.quantify_signal`'s own downsampling) -- a speed/memory lever for windows
    much larger than a single object's crop (e.g. a whole tissue section's bounding box).
    The returned `transform`'s pixel size is scaled accordingly so vectorized coordinates
    stay correct in real-world space.
    """
    from affine import Affine

    col_min = max(int(xmin / img_pixel_size), 0)
    row_min = max(int(ymin / img_pixel_size), 0)
    col_max = min(int(np.ceil(xmax / img_pixel_size)), img.shape[1])
    row_max = min(int(np.ceil(ymax / img_pixel_size)), img.shape[0])
    if col_max <= col_min or row_max <= row_min:
        return None, None

    crop_dask = img[row_min:row_max, col_min:col_max]
    effective_pixel_size = img_pixel_size
    if downsample_factor is not None and downsample_factor > 1:
        import dask.array as da

        crop_dask = da.coarsen(
            np.mean, crop_dask, {0: downsample_factor, 1: downsample_factor}, trim_excess=True
        )
        effective_pixel_size = img_pixel_size * downsample_factor

    crop = crop_dask.compute()
    transform = Affine(
        effective_pixel_size, 0, col_min * img_pixel_size,
        0, effective_pixel_size, row_min * img_pixel_size,
    )
    return crop, transform


def _compute_global_signal_threshold(
    img, img_pixel_size: float, coords: np.ndarray, margin: float, column_name: str,
    downsample_factor: int | None = None,
) -> float:
    """Otsu threshold computed once from the crop covering all `column_name`-labeled cells.

    A single global threshold (rather than one recomputed per object) avoids inconsistent
    cutoffs between small per-object crops, whose local histograms are often not cleanly
    bimodal. Operates directly on the raw intensity scale (via
    `skimage.filters.threshold_otsu`) so the resulting value can be reused as-is against
    any other crop of the same image.
    """
    from skimage.filters import threshold_otsu

    xmin, ymin = coords.min(axis=0) - margin
    xmax, ymax = coords.max(axis=0) + margin
    crop, _ = _crop_signal_image(
        img, img_pixel_size, xmin, ymin, xmax, ymax, downsample_factor=downsample_factor
    )
    if crop is None or crop.size == 0 or crop.min() == crop.max():
        raise ValueError(
            "Cannot compute an Otsu threshold for `signal_image`: the crop covering all "
            f"'{column_name}'-labeled cells is empty or has no intensity variation. "
            "Pass a numeric `signal_threshold` instead."
        )
    return float(threshold_otsu(crop))


def _signal_polygons_in_window(
    img, img_pixel_size: float, threshold: float, xmin, ymin, xmax, ymax,
    downsample_factor: int | None = None,
):
    """Binary-threshold `img` in the given real-world window and vectorize it.

    Returns a list of separate Shapely polygons -- one per connected signal region, kept
    unmerged so the caller can filter by distance to a reference geometry before unioning
    -- in real-world (um) coordinates, or ``[]`` if the window has no signal >= `threshold`.
    """
    from rasterio.features import shapes as rasterio_shapes
    from shapely.geometry import shape as shapely_shape

    crop, transform = _crop_signal_image(
        img, img_pixel_size, xmin, ymin, xmax, ymax, downsample_factor=downsample_factor
    )
    if crop is None:
        return []
    bool_mask = crop >= threshold
    if not bool_mask.any():
        return []
    return [
        shapely_shape(geom)
        for geom, _ in rasterio_shapes(bool_mask.astype(np.uint8), mask=bool_mask, transform=transform)
    ]


def spatial_clustering_into_polygons(
    data: InSituData,
    cell_layer: str = "proseg",
    column_name: str = "vessel_id",
    margin: float = 100.0,
    cells_compartment: str = "cells",
    annotation_key: str = "vessel",
    object_name: str = "vessel",
    sample_id: str | None = None,
    signal_image: str | None = None,
    signal_threshold: float | Literal["otsu"] = "otsu",
    signal_vicinity: float = 0.0,
    signal_mode: Literal["union", "replace"] = "union",
):
    """
    Build object contours from the cell segmentation and store them as an annotation.

    Uses the object membership written to ``obs[column_name]`` by
    `spatial_clustering` to build each object's actual contour from the
    cell segmentation mask (rather than e.g. a circle around a centroid) --
    directly from ``.cells[cell_layer].boundaries``. The segmentation mask
    is cropped to a window around the involved cells' centroids (+
    `margin`), reduced to the matching `seg_mask_value`s, and vectorized
    with ``rasterio.features.shapes``.

    The polygons are stored as an annotation in
    ``.annotations[annotation_key]`` (class = `object_name`, id = the
    ``obs[column_name]`` value) so they are available directly on the
    InSituData object. Each call fully replaces this `object_name`'s
    existing rows under `annotation_key` (other classes stored under the
    same key, if any, are left untouched) -- this avoids stale polygons
    from an earlier call (e.g. before re-running `spatial_clustering` with
    different parameters) lingering alongside the current ones.

    `margin` is a heuristic: it must exceed the largest centroid-to-edge
    distance of the involved cells, otherwise the contour gets truncated at
    the crop window. Two distinct warnings distinguish whether a larger
    `margin` would help ("mask touches crop edge") or not, because the
    window is already bounded by the image edge ("mask touches the actual
    tissue/image edge" -- the object genuinely sits at the section
    boundary, or the DBSCAN cluster became unusually large/elongated
    through chaining, e.g. from a large `cluster_eps` or additional cell
    types spanning a long structure).

    Args:
        data (InSituData): Sample-level data object containing cells, with
            ``obs[column_name]`` already populated by `spatial_clustering`.
        cell_layer (str, optional): Name of the CellData layer. Defaults
            to "proseg".
        column_name (str, optional): obs column holding object membership,
            as written by `spatial_clustering`. Defaults to "vessel_id".
        margin (float, optional): Buffer in µm around cell centroids when
            cropping the segmentation mask for polygon generation. Defaults
            to 100.0.
        cells_compartment (str, optional): "cells" or "nuclei" -- which
            segmentation mask to use. Defaults to "cells".
        annotation_key (str, optional): Key under which object polygons are
            stored in ``.annotations``. Freely choosable; required by
            `pseudobulk_annotation`. Defaults to "vessel".
        object_name (str, optional): Label for the objects -- used in the
            annotation class and log messages (e.g. "vessel", "niche",
            "gland"). Defaults to "vessel".
        sample_id (str, optional): Override for the sample label used in
            log messages and the object GeoDataFrame's "name" column,
            instead of ``data.sample_id``. Should match the `sample_id`
            used in the preceding `spatial_clustering` call. Defaults to
            None (use ``data.sample_id``).
        signal_image (str, optional): Key into ``data.images`` of a
            fluorescence/protein channel (e.g. ``"CD31"`` for a CODEX/
            multiplexed sample) whose thresholded footprint extends (or,
            with ``signal_mode="replace"``, replaces) the cell-segmentation
            contour for each object -- useful when the staining resolves
            the structure (e.g. a vessel wall/lumen) more precisely than
            the cell outlines do. Defaults to None (no change from the
            cell-mask-only contour; this is the default behavior).
        signal_threshold (float or "otsu", optional): Intensity cutoff
            used to binarize `signal_image`. ``"otsu"`` computes a single
            threshold once (via ``skimage.filters.threshold_otsu``) from
            the crop covering *all* `column_name`-labeled cells across the
            whole call -- not per object, which would be unstable on small,
            often non-bimodal per-object crops. Pass a numeric value
            instead to reuse the same absolute cutoff across multiple
            samples (auto-Otsu can drift with per-sample staining
            intensity). Ignored if `signal_image` is None. Defaults to
            "otsu".
        signal_vicinity (float, optional): Maximum distance in µm between
            a thresholded signal region and the object's cell-mask contour
            for that region to be kept -- discards signal from unrelated
            nearby structures that happen to fall inside the (generously
            margined) crop window. 0.0 means the signal region must touch
            or overlap the cell-mask contour. Ignored if `signal_image` is
            None. Defaults to 0.0.
        signal_mode ({"union", "replace"}, optional): How the thresholded
            signal is combined with the cell-mask contour. ``"union"``
            only extends it (the result is never smaller than the
            cell-mask-only contour -- safe default). ``"replace"`` uses
            the vicinity-filtered signal contour as the object's polygon,
            falling back to the cell-mask contour only when no signal
            survives the `signal_vicinity` filter -- for users who trust
            the staining more than the segmentation, at the risk of
            under-segmenting faint/patchy signal. Ignored if `signal_image`
            is None. Defaults to "union".

    Known limitation of `signal_image`: thresholded signal regions are not
    deduplicated across different objects in the same call -- if the channel
    has broad/connected bright regions spanning multiple nearby objects,
    their contours can end up overlapping or nested. For structures that
    should be defined primarily by the signal (not by a prior cell-type
    clustering step), use `signal_clustering_into_polygons` instead, whose
    connected-component construction guarantees disjoint output polygons.

    Returns:
        Tuple[InSituData, gpd.GeoDataFrame]: The same `data` object,
        annotated in place (``.annotations[annotation_key]`` if at least
        one valid object was found), and `object_gdf`: a GeoDataFrame with
        one row per object (`column_name`, "name" [sample_id], "geometry",
        "area_um2").
    """
    from affine import Affine
    from rasterio.features import shapes as rasterio_shapes
    from shapely.geometry import shape as shapely_shape

    if signal_image is not None:
        if signal_image not in data.images.keys():
            raise KeyError(
                f"`signal_image` {signal_image!r} not found in `data.images` "
                f"(available: {list(data.images.keys())})."
            )
        if signal_mode not in ("union", "replace"):
            raise ValueError(f"`signal_mode` must be 'union' or 'replace', got {signal_mode!r}.")
        if not (signal_threshold == "otsu" or isinstance(signal_threshold, (int, float))):
            raise ValueError(
                f"`signal_threshold` must be 'otsu' or a number, got {signal_threshold!r}."
            )

    xd = data
    current_sample_id = sample_id if sample_id is not None else xd.sample_id
    table = xd.cells[cell_layer].table

    empty_gdf = gpd.GeoDataFrame(
        {column_name: [], "name": [], "geometry": [], "area_um2": []}, geometry="geometry"
    )

    if column_name not in table.obs.columns:
        print(f"[{current_sample_id}] skipped: obs['{column_name}'] not found -- "
              "run `spatial_clustering` first")
        return data, empty_gdf

    coords = table.obsm["spatial"]

    # --- build object contours from the actual segmentation -------------
    boundaries = xd.cells[cell_layer].boundaries
    mask = boundaries[cells_compartment]
    if isinstance(mask, list):
        mask = mask[0]  # pyramid: use full resolution level
    pixel_size = boundaries.metadata[cells_compartment]["pixel_size"]

    value_by_name = dict(zip(
        boundaries.cell_names.compute(),
        boundaries.seg_mask_value.compute()
    ))

    vid = table.obs[column_name]
    obs_names = table.obs_names.to_numpy()

    # --- optional: pick the signal-image pyramid level and threshold once, up front ---
    # (not per object -- small per-object crops often have unstable, non-bimodal
    # histograms, and an Otsu run per object would give inconsistent cutoffs)
    signal_img = signal_img_pixel_size = signal_threshold_value = None
    if signal_image is not None:
        signal_img, signal_img_pixel_size = _select_image_pyramid_level(
            xd, signal_image, pixel_size
        )
        if signal_threshold == "otsu":
            labeled_coords = coords[~vid.isna().to_numpy()]
            signal_threshold_value = _compute_global_signal_threshold(
                signal_img, signal_img_pixel_size, labeled_coords, margin, column_name
            )
            print(f"[{current_sample_id}] signal_image '{signal_image}': "
                  f"global Otsu threshold = {signal_threshold_value:.4g}")
        else:
            signal_threshold_value = float(signal_threshold)

    gap = 20.0  # µm, bridges gaps up to ~2*gap
    rows = []

    for v in pd.unique(vid.dropna()):
        sel = (vid == v).to_numpy()
        xy = coords[sel]
        cell_ids = obs_names[sel]

        values = {value_by_name.get(cid) for cid in cell_ids}
        values.discard(None)
        if not values:
            print(f"[{current_sample_id}] {v}: no matching segmentation values found, skipped")
            continue

        xmin, ymin = xy.min(axis=0) - margin
        xmax, ymax = xy.max(axis=0) + margin
        col_min = max(int(xmin / pixel_size), 0)
        row_min = max(int(ymin / pixel_size), 0)
        col_max = min(int(np.ceil(xmax / pixel_size)), mask.shape[1])
        row_max = min(int(np.ceil(ymax / pixel_size)), mask.shape[0])
        if col_max <= col_min or row_max <= row_min:
            print(f"[{current_sample_id}] {v}: empty crop window, skipped")
            continue

        crop = mask[row_min:row_max, col_min:col_max].compute()
        bool_mask = np.isin(crop, list(values))
        if not bool_mask.any():
            print(f"[{current_sample_id}] {v}: empty mask after crop, skipped")
            continue

        touches_top = bool_mask[0, :].any()
        touches_bottom = bool_mask[-1, :].any()
        touches_left = bool_mask[:, 0].any()
        touches_right = bool_mask[:, -1].any()

        if touches_top or touches_bottom or touches_left or touches_right:
            # distinguish: window bounded by `margin` (a larger margin
            # would help) vs. window already bounded by the image edge
            # (a larger margin will NOT help)
            at_image_edge = (
                (touches_top and row_min == 0)
                or (touches_bottom and row_max == mask.shape[0])
                or (touches_left and col_min == 0)
                or (touches_right and col_max == mask.shape[1])
            )
            if at_image_edge:
                print(f"[{current_sample_id}] {v}: mask touches the actual tissue/image edge -- "
                      f"this {object_name} is genuinely cut off at the section boundary "
                      "(or the DBSCAN cluster is unusually large/elongated); "
                      "increasing `margin` will NOT help here")
            else:
                print(f"[{current_sample_id}] {v}: mask touches crop edge "
                      f"(window rows {row_min}:{row_max} of {mask.shape[0]}, "
                      f"cols {col_min}:{col_max} of {mask.shape[1]}), "
                      "consider increasing `margin`")

        transform = Affine(pixel_size, 0, col_min * pixel_size, 0, pixel_size, row_min * pixel_size)
        geoms = [
            shapely_shape(geom)
            for geom, _ in rasterio_shapes(bool_mask.astype(np.uint8), mask=bool_mask, transform=transform)
        ]
        closed_geom = unary_union(geoms).buffer(gap).buffer(-gap)

        final_geom = closed_geom
        if signal_image is not None:
            signal_geoms = _signal_polygons_in_window(
                signal_img, signal_img_pixel_size, signal_threshold_value, xmin, ymin, xmax, ymax
            )
            # keep only signal regions that actually touch/approach this object's
            # cell-mask contour -- discards signal from unrelated nearby structures
            # that happen to fall inside the (generously margined) crop window
            kept_signal_geoms = [
                g for g in signal_geoms if g.distance(closed_geom) <= signal_vicinity
            ]
            closed_geom_signal = unary_union(kept_signal_geoms) if kept_signal_geoms else None

            if signal_mode == "union":
                if closed_geom_signal is not None:
                    final_geom = unary_union([closed_geom, closed_geom_signal]).buffer(gap).buffer(-gap)
            else:  # "replace"
                if closed_geom_signal is not None:
                    final_geom = closed_geom_signal.buffer(gap).buffer(-gap)
                else:
                    print(f"[{current_sample_id}] {v}: no '{signal_image}' signal found near "
                          f"this {object_name} -- falling back to the cell-mask contour")

        rows.append({column_name: v, "name": current_sample_id, "geometry": final_geom})

    if len(rows) == 0:
        print(f"[{current_sample_id}] no {object_name} polygons could be built")
        return data, empty_gdf

    return _store_object_polygons_as_annotation(
        xd, rows, column_name, annotation_key, object_name, current_sample_id
    )


def _store_object_polygons_as_annotation(
    xd: InSituData, rows: list[dict], column_name: str, annotation_key: str,
    object_name: str, current_sample_id: str,
):
    """Store `rows` (one dict per object: `column_name`/"name"/"geometry") as an
    annotation, replacing any stale rows from a previous call, and return the same
    `(InSituData, gpd.GeoDataFrame)` shape both `spatial_clustering_into_polygons` and
    `signal_clustering_into_polygons` return.

    Shared tail of both functions -- extracted so the "drop stale rows, store, build the
    summary GeoDataFrame" logic isn't duplicated.
    """
    # --- drop stale polygons from a previous run ------------------------
    # `add_data` below only adds/updates rows by id -- it never deletes, so
    # ids that existed in an earlier call (e.g. before a re-run with different
    # parameters) but are absent from `rows` here would otherwise linger in
    # `.annotations[annotation_key]` forever, and can end up overlapping the current
    # polygons. Wipe this object_name's existing rows first so each call fully
    # replaces them.
    if annotation_key in xd.annotations.keys():
        xd.annotations.remove_key(annotation_key, classes_to_remove=object_name)

    # --- store the polygons as an annotation --------------------------------
    sample_gdf = gpd.GeoDataFrame(
        {
            column_name: [r[column_name] for r in rows],
            "class_label": [object_name] * len(rows),
            "geometry": [r["geometry"] for r in rows],
        },
        geometry="geometry",
    )
    xd.annotations.add_data(
        data=sample_gdf,
        key=annotation_key,
        scale_factor=1.0,
        uid_col=column_name,
        name_col="class_label",
    )
    print(f"[{current_sample_id}] saved {len(rows)} {object_name} polygon(s) to .annotations['{annotation_key}']")

    object_gdf = gpd.GeoDataFrame(
        {
            column_name: [r[column_name] for r in rows],
            "name": [r["name"] for r in rows],
            "geometry": [r["geometry"] for r in rows],
        },
        geometry="geometry",
    )
    object_gdf["area_um2"] = object_gdf.geometry.area
    return xd, object_gdf


def signal_clustering_into_polygons(
    data: InSituData,
    signal_image: str,
    cell_layer: str = "proseg",
    signal_threshold: float | Literal["otsu"] = "otsu",
    downsample_factor: int | None = None,
    fill_holes: bool = False,
    min_area: float = 0.0,
    celltype_col: str | None = "cell_type_final",
    celltype_labels: list | None = ["Endothelial"],
    min_cells: int = 1,
    assign_buffer: float = 0.0,
    roi: tuple[float, float, float, float] | None = None,
    roi_margin: float = 100.0,
    column_name: str = "vessel_id",
    annotation_key: str = "vessel",
    object_name: str = "vessel",
    sample_id: str | None = None,
):
    """
    Build object polygons primarily from a protein/fluorescence image channel.

    Unlike `spatial_clustering` (+ `spatial_clustering_with_bridges`) followed by
    `spatial_clustering_into_polygons` -- which cluster cells by *cell type* first and
    build each cluster's contour from the cell segmentation mask (optionally sharpened
    with `signal_image` on `spatial_clustering_into_polygons`) -- this function builds
    objects directly from a thresholded image channel (e.g. CD34 for a CODEX/multiplexed
    sample), independent of any prior cell-type clustering: threshold `signal_image` once,
    label connected components of the result, and use each disjoint component directly as
    one object's polygon.

    Because connected components of a single binary raster can never overlap, the
    resulting polygons are **guaranteed disjoint** -- unlike `signal_image` on
    `spatial_clustering_into_polygons`, where one broad/connected signal region spanning
    multiple nearby cell-type-based objects can be independently claimed by each of them,
    producing overlapping or nested polygons. Use this function instead whenever a
    structure should be defined *primarily* by the signal.

    Cell type is only used as an optional sanity filter (`celltype_col`/`celltype_labels`/
    `min_cells` -- "does this blob actually contain an endothelial cell?") and to write
    object membership back onto cells. Once a component is kept, **every** cell
    geometrically inside it is assigned that object's id in ``obs[column_name]``,
    regardless of that cell's own type -- object membership is geometric, not restricted
    to the cell types that justified keeping the object (the same philosophy as
    `spatial_clustering_with_bridges`'s `assign_bridge_cells`).

    For CODEX/protein-primary samples, this function is a standalone replacement for the
    whole `spatial_clustering(_with_bridges)` + `spatial_clustering_into_polygons`
    pipeline -- call it alone. For Xenium (no informative protein channel), the other
    three functions remain the only path.

    Args:
        data (InSituData): Sample-level data object containing cells and images.
        signal_image (str): Key into ``data.images`` of the channel to segment (e.g.
            ``"CD34"``). Required.
        cell_layer (str, optional): Name of the CellData layer -- used for the ROI
            (if `roi` is not given), the cell-type sanity filter, and the
            ``obs[column_name]`` write-back. Defaults to "proseg".
        signal_threshold (float or "otsu", optional): Intensity cutoff used to binarize
            `signal_image`. ``"otsu"`` computes a single threshold once (via
            ``skimage.filters.threshold_otsu``) over the ROI. Pass a numeric value to
            reuse the same absolute cutoff across multiple samples. Defaults to "otsu".
        downsample_factor (int, optional): Mean-coarsen the image by this factor before
            thresholding/labeling -- a speed/memory lever for ROIs much larger than a
            single object's crop (e.g. a whole tissue section). Defaults to None (no
            downsampling, full resolution).
        fill_holes (bool, optional): If True, fill interior holes in each component's
            polygon (e.g. an unstained vessel lumen inside a positively-stained wall,
            which otherwise produces a donut-shaped polygon with an interior ring).
            Filling a hole only removes a polygon's own interior ring -- it never
            changes its exterior footprint, so this cannot cause two different objects'
            polygons to overlap. Note: napari renders a donut-shaped polygon's exterior
            and interior rings as two separate shapes (same id), which can look like one
            polygon nested inside another -- that is a rendering detail, not an actual
            overlap in the stored geometry; `fill_holes` removes that rendering artifact
            rather than fixing a bug. Applied before `min_area` filtering, so the filter
            sees the (possibly larger) hole-filled area. Defaults to False.
        min_area (float, optional): Drop connected components smaller than this
            (um^2) before the cell-type gate. Defaults to 0.0 (no area filtering --
            the cell-type gate is the default noise filter). Raise this (or set
            `celltype_col` to None and rely on this alone) when cell-type calls aren't
            trustworthy.
        celltype_col (str, optional): obs column holding cell-type labels, used as a
            sanity filter -- a component is kept only if at least `min_cells` cells with
            `celltype_col` in `celltype_labels` are assigned to it. Set to None to disable
            this gate entirely (e.g. for a purely signal-driven structure with no
            informative cell-type calls) -- `min_area` then becomes the sole filter.
            Defaults to "cell_type_final".
        celltype_labels (list, optional): Cell types that satisfy the sanity filter (e.g.
            Endothelial for vessels). Ignored if `celltype_col` is None. Defaults to
            ``["Endothelial"]``.
        min_cells (int, optional): Minimum number of `celltype_labels` cells a component
            must have assigned to it to survive the cell-type gate. Ignored if
            `celltype_col` is None. Defaults to 1.
        assign_buffer (float, optional): Distance in um within which a cell is considered
            assigned to a component (used for both the cell-type gate and the final
            ``obs[column_name]`` write-back, so they never disagree). 0.0 means a cell's
            centroid must be inside or exactly touching the component. A cell within
            `assign_buffer` of two different (disjoint) components is assigned to the
            nearer one -- this resolves per-cell ambiguity only, it never merges or grows
            the stored polygons themselves, so it cannot reintroduce polygon overlap.
            Defaults to 0.0.
        roi (tuple, optional): Explicit ``(xmin, ymin, xmax, ymax)`` in um to restrict the
            search region -- an escape hatch for very large sections (to bound memory) or
            to target a known sub-region. Defaults to None (use the bounding box of all
            cells in `cell_layer`, padded by `roi_margin`).
        roi_margin (float, optional): Padding in um added around all cells' bounding box
            when `roi` is not given. Ignored if `roi` is given. Defaults to 100.0.
        column_name (str, optional): obs column to write object membership to. Defaults
            to "vessel_id".
        annotation_key (str, optional): Key under which object polygons are stored in
            ``.annotations``. Defaults to "vessel".
        object_name (str, optional): Label for the objects -- used in ID strings
            (``f"{sample_id}_{object_name}_{n}"``) and log messages. Defaults to "vessel".
        sample_id (str, optional): Override for the sample label used in ID strings and
            log messages, instead of ``data.sample_id``. Defaults to None.

    Returns:
        Tuple[InSituData, gpd.GeoDataFrame]: The same `data` object, annotated in place
        (``.annotations[annotation_key]`` and ``obs[column_name]`` if at least one valid
        object was found), and `object_gdf`: a GeoDataFrame with one row per object
        (`column_name`, "name" [sample_id], "geometry", "area_um2").
    """
    from shapely.geometry import Point
    from shapely.strtree import STRtree

    if signal_image not in data.images.keys():
        raise KeyError(
            f"`signal_image` {signal_image!r} not found in `data.images` "
            f"(available: {list(data.images.keys())})."
        )
    if not (signal_threshold == "otsu" or isinstance(signal_threshold, (int, float))):
        raise ValueError(f"`signal_threshold` must be 'otsu' or a number, got {signal_threshold!r}.")
    if min_area < 0:
        raise ValueError(f"`min_area` must be >= 0, got {min_area}.")
    if assign_buffer < 0:
        raise ValueError(f"`assign_buffer` must be >= 0, got {assign_buffer}.")
    if celltype_col is not None and not celltype_labels:
        raise ValueError("`celltype_labels` must be a non-empty list when `celltype_col` is set.")
    if roi is not None:
        roi_xmin, roi_ymin, roi_xmax, roi_ymax = roi
        if roi_xmax <= roi_xmin or roi_ymax <= roi_ymin:
            raise ValueError(f"`roi` must have xmax > xmin and ymax > ymin, got {roi!r}.")

    xd = data
    current_sample_id = sample_id if sample_id is not None else xd.sample_id
    table = xd.cells[cell_layer].table

    empty_gdf = gpd.GeoDataFrame(
        {column_name: [], "name": [], "geometry": [], "area_um2": []}, geometry="geometry"
    )

    # --- always create column_name, even if the sample gets skipped below --
    table.obs[column_name] = pd.array([np.nan] * table.n_obs, dtype="object")

    coords = table.obsm["spatial"]

    # --- 1. determine the region of interest -----------------------------
    if roi is not None:
        xmin, ymin, xmax, ymax = roi
    else:
        if coords.shape[0] == 0:
            print(f"[{current_sample_id}] skipped: no cells in cell_layer '{cell_layer}' "
                  "to derive a ROI -- pass `roi` explicitly")
            return data, empty_gdf
        xmin, ymin = coords.min(axis=0) - roi_margin
        xmax, ymax = coords.max(axis=0) + roi_margin

    # --- 2. load the signal image (full resolution -- no mask to match) --
    img_pyramid = xd.images[signal_image]
    img_pixel_size = xd.images.metadata[signal_image]["pixel_size"]
    img = img_pyramid[0] if isinstance(img_pyramid, list) else img_pyramid

    # --- 3. threshold once over the whole ROI -----------------------------
    if signal_threshold == "otsu":
        threshold_value = _compute_global_signal_threshold(
            img, img_pixel_size, np.array([[xmin, ymin], [xmax, ymax]]), margin=0.0,
            column_name=column_name, downsample_factor=downsample_factor,
        )
        print(f"[{current_sample_id}] signal_image '{signal_image}': "
              f"global Otsu threshold = {threshold_value:.4g}")
    else:
        threshold_value = float(signal_threshold)

    # --- 4. label connected components -- each is guaranteed disjoint ----
    # No `gap`-style closing is applied here (unlike `spatial_clustering_into_polygons`):
    # the raster is already continuous, so connectivity is already correct straight from
    # `rasterio.features.shapes`. Buffer-then-erode closing applied independently per
    # component would risk leaking one component's dilated footprint across a narrow gap
    # into a neighboring component's territory before eroding back -- silently
    # reintroducing the overlap/containment bug this function exists to avoid. Do not add
    # one here.
    signal_geoms = _signal_polygons_in_window(
        img, img_pixel_size, threshold_value, xmin, ymin, xmax, ymax,
        downsample_factor=downsample_factor,
    )
    if not signal_geoms:
        print(f"[{current_sample_id}] no {object_name} polygons could be built "
              "(no signal above threshold in the ROI)")
        return data, empty_gdf

    if fill_holes:
        # drop each polygon's interior rings (e.g. an unstained lumen) -- only removes
        # interior area, never touches the exterior boundary, so this cannot cause two
        # different components to overlap
        from shapely.geometry import Polygon

        signal_geoms = [Polygon(g.exterior) if g.interiors else g for g in signal_geoms]

    # --- 5. min_area filter (cheap, pure geometry -- apply before the cell lookup) ------
    candidates = [g for g in signal_geoms if g.area >= min_area]
    n_dropped_area = len(signal_geoms) - len(candidates)
    if n_dropped_area:
        print(f"[{current_sample_id}] dropped {n_dropped_area} component(s) below min_area={min_area}")
    if not candidates:
        print(f"[{current_sample_id}] no {object_name} polygons survived the min_area filter")
        return data, empty_gdf

    # --- 6. assign cells to candidate components (once, shared by the cell-type gate and
    # --- the final obs write-back, so they can never disagree) --------------------------
    cell_points = [Point(xy) for xy in coords]
    cell_tree = STRtree(cell_points)

    cell_to_components: dict[int, list[int]] = {}
    for ci, geom in enumerate(candidates):
        query_geom = geom.buffer(assign_buffer) if assign_buffer > 0 else geom
        for i in cell_tree.query(query_geom, predicate="intersects"):
            cell_to_components.setdefault(int(i), []).append(ci)

    # resolve cells ambiguous between >1 component (only possible when assign_buffer > 0
    # and two disjoint components are closer than 2 * assign_buffer) by nearest distance --
    # this is a per-cell assignment choice, it never touches the stored component
    # geometries, so it cannot reopen the polygon-overlap bug.
    component_cells: dict[int, list[int]] = {}
    for cell_idx, comp_list in cell_to_components.items():
        if len(comp_list) == 1:
            chosen = comp_list[0]
        else:
            distances = [candidates[ci].distance(cell_points[cell_idx]) for ci in comp_list]
            chosen = comp_list[int(np.argmin(distances))]
        component_cells.setdefault(chosen, []).append(cell_idx)

    # --- 7. cell-type sanity filter ------------------------------------------------------
    if celltype_col is not None:
        celltype_match = table.obs[celltype_col].isin(celltype_labels).to_numpy()
    else:
        celltype_match = None

    kept = []
    n_dropped_celltype = 0
    for ci in range(len(candidates)):
        if celltype_match is not None:
            cells_here = component_cells.get(ci, [])
            n_matching = sum(1 for idx in cells_here if celltype_match[idx])
            if n_matching < min_cells:
                n_dropped_celltype += 1
                continue
        kept.append(ci)

    if not kept:
        print(f"[{current_sample_id}] no {object_name} polygons survived the cell-type filter "
              f"(celltype_labels={celltype_labels}, min_cells={min_cells})")
        return data, empty_gdf

    # --- 8. diagnostic: a single component dominating the ROI likely means the threshold
    # --- is too permissive (not an error -- just flagged) -------------------------------
    roi_area = max((xmax - xmin) * (ymax - ymin), 1e-9)
    largest_area = max(candidates[ci].area for ci in kept)
    if largest_area > 0.5 * roi_area:
        print(f"[{current_sample_id}] warning: the largest {object_name} polygon covers "
              f"{100 * largest_area / roi_area:.0f}% of the ROI -- consider a stricter "
              "`signal_threshold`")

    # --- 9. build final objects and write obs[column_name] ------------------------------
    object_id_labels = np.full(table.n_obs, np.nan, dtype=object)
    rows = []
    for n, ci in enumerate(kept):
        obj_id = f"{current_sample_id}_{object_name}_{n}"
        rows.append({column_name: obj_id, "name": current_sample_id, "geometry": candidates[ci]})
        for cell_idx in component_cells.get(ci, []):
            object_id_labels[cell_idx] = obj_id
    table.obs[column_name] = pd.array(object_id_labels, dtype="object")

    print(f"[{current_sample_id}] signal_image '{signal_image}': {len(signal_geoms)} connected "
          f"region(s) -> {len(kept)} {object_name} object(s) "
          f"({n_dropped_area} dropped by min_area, {n_dropped_celltype} dropped by cell-type gate)")

    return _store_object_polygons_as_annotation(
        xd, rows, column_name, annotation_key, object_name, current_sample_id
    )
