import math

import geopandas as gpd
from shapely import MultiPolygon, Polygon
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

#: Overlaps within one region key at or below this area (µm²) are ignored
#: (e.g. slivers between hand-drawn neighbouring regions).
REGION_OVERLAP_TOLERANCE_UM2 = 1.0


def _region_overlaps(
        region_df: gpd.GeoDataFrame,
        names=None,
        name_col: str = "name",
        min_area: float = REGION_OVERLAP_TOLERANCE_UM2,
        ) -> list[tuple[str, str, float]]:
    """Find pairs of regions with an interior overlap larger than ``min_area``.

    Regions that only touch along an edge do not count; regions where one
    contains the other do. Geometries are repaired on a copy with
    ``shapely.make_valid``, the input is not modified.

    Args:
        region_df: GeoDataFrame with a geometry column and ``name_col``.
        names: Optional names to restrict the check to.
        name_col: Column holding the region names.
        min_area: Overlap areas at or below this value are ignored.

    Returns:
        List of ``(name_a, name_b, overlap_area)`` tuples.
    """
    import shapely

    df = region_df
    if names is not None:
        df = df.loc[df[name_col].isin(list(names))]
    if len(df) < 2:
        return []

    geoms = shapely.make_valid(df.geometry.values)
    region_names = df[name_col].tolist()
    tree = STRtree(geoms)
    left, right = tree.query(geoms, predicate="intersects")

    result = []
    for i, j in zip(left, right):
        if i >= j:
            continue
        area = geoms[i].intersection(geoms[j]).area
        if area > min_area:
            result.append((region_names[i], region_names[j], float(area)))
    return result


def _format_region_overlaps(overlaps, key: str | None = None) -> str:
    """Build the error/warning text for overlapping regions."""
    lines = [f'"{a}" and "{b}" overlap ({area:,.1f} µm²)' for a, b, area in overlaps]
    where = f" in key '{key}'" if key is not None else ""
    return (
        f"Regions{where} must not overlap (a region key partitions the "
        "tissue: each cell gets at most one region label per key):\n  "
        + "\n  ".join(lines)
        + "\nEdit the regions so they do not overlap, or put nested/overlapping "
        "areas into a separate region key."
    )


def _create_strtree_from_polygon(polygon, max_grid_width):
    # Calculate the optimal grid size
    #grid_size = calculate_optimal_grid_size(polygon, num_points)

    # Create a GeoDataFrame from the polygon
    gdf = gpd.GeoDataFrame({'geometry': [polygon]})

    # Get the bounds of the polygon
    minx, miny, maxx, maxy = polygon.bounds

    if max_grid_width < max(maxx - minx, maxy - miny):
        # Create a grid of boxes
        rows = math.ceil((maxy - miny) / max_grid_width)
        cols = math.ceil((maxx - minx) / max_grid_width)
        boxes = []
        for i in range(rows):
            for j in range(cols):
                boxes.append(box(minx + j * max_grid_width,
                                miny + i * max_grid_width,
                                minx + (j + 1) * max_grid_width,
                                miny + (i + 1) * max_grid_width))

        # Create a GeoDataFrame from the boxes
        grid = gpd.GeoDataFrame({'geometry': boxes})

        # Overlay to split the original polygon
        split_gdf = gpd.overlay(gdf, grid, how='intersection')

        # Create an STRtree index
        strtree = STRtree(split_gdf.geometry)
    else:
        strtree = None

    return strtree

def _fast_query_points_within_polygon(polygon: Polygon, points: gpd.GeoSeries):
    # create STRtree
    #tree = _create_strtree_from_polygon(polygon=polygon, num_points=len(points))
    tree = _create_strtree_from_polygon(polygon=polygon, max_grid_width=150)
    #print(len(tree.geometries))

    if tree is None:
        mask = polygon.contains(points).values
    else:
        # query tree
        res = tree.query(points, predicate="within")
        point_ids = res[0]
        mask = points.index.isin(point_ids)
    return mask


def _parse_geometries(geometry):
    coords = geometry["coordinates"]
    if geometry['type'] == 'MultiPolygon':
        try:
            multipolygons = MultiPolygon(coords)
        except TypeError:
            multipolygons = MultiPolygon([coords])
        polygon = multipolygons.convex_hull
        parsed_type = "polygon"

    elif geometry['type'] == 'Polygon':
        if len(coords) > 2:

            merged_geometry = Polygon(geometry['coordinates'][0])
            parsed_type = "polygon"

        # # check if there are enough coordinates for a Polygon (some segmented cells are very small in Baysor)
        # if len(coords) > 2:
        #     p = shapely.Polygon(coords[0])
        #     results_dict["geometry"].append(p)
        #     results_dict["type"].append("polygon")

        # else:
        #     p = shapely.LineString(coords)
        #     results_dict["geometry"].append(p)
        #     results_dict["type"].append("line")
