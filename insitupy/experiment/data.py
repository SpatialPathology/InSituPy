import contextlib
import gc
import json
import logging
import os
import shutil
import warnings
from collections.abc import MutableMapping
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import anndata
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from matplotlib.colors import ListedColormap, to_hex
from matplotlib.figure import Figure
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from tqdm import tqdm

from insitupy._constants import (
    DEFAULT_CATEGORICAL_CMAP,
    MODALITIES,
    MODALITIES_ABBR,
    with_insitupy_style,
)
from insitupy._core._commit import resolve_committed_dir
from insitupy._core.data import InSituData
from insitupy._exceptions import ModalityNotFoundError, ProjectDivergedError
from insitupy._io.files import (
    atomic_replace_dir,
    check_overwrite_and_remove_if_true,
    read_json,
    write_dict_to_json,
)
from insitupy._logging import (
    WarningCollector,
    _StaleNucleusMapSummary,
    _tqdm_output_redirect,
    collect_warnings,
)
from insitupy._textformat import textformat as tf
from insitupy.containers._utils import _get_cell_layer
from insitupy.experiment._metadata_frame import _GuardedMetadataFrame
from insitupy.experiment.filters import CompositeFilterSpec, FilterManager, FilterSpec
from insitupy.palettes import map_to_colors
from insitupy.utils._adata import _select_anndata_elements
from insitupy.utils._colors import (
    _fallback_category_colors,
    _merge_available_stored_colors,
    _parse_unique_categories,
    _stored_color_dict,
)
from insitupy.utils.utils import (
    _crop_transcripts,
    convert_to_list,
    get_nrows_maxcols,
    remove_empty_subplots,
)

logger = logging.getLogger(__name__)

_FILTERS_SCHEMA_VERSION = 2
_SUPPORTED_FILTER_VERSIONS = {1, 2}
_METADATA_SCHEMA_VERSION = 1
_METADATA_SCHEMA_FILENAME = "metadata.schema.json"
_METADATA_PARQUET_FILENAME = "metadata.parquet"
_TABLE_FORMAT_VERSION = 2

# Suffixes of the staging / backup siblings that an interrupted atomic write leaves behind.
_STAGING_SUFFIXES = (".__ispy_tmp__", ".__ispy_bak__")

# Entries InSituPy itself writes into an experiment root besides its data-NNN dataset
# directories. ``tables`` holds derived data (the union table) and counts as InSituPy-owned.
_EXPECTED_ROOT_FILES = {
    "metadata.csv",
    _METADATA_PARQUET_FILENAME,
    _METADATA_SCHEMA_FILENAME,
    "colors.json",
    "filters.json",
    "tables",
}

# Datasets removed with ``remove(delete_from_disk=True)`` are moved here instead of being
# deleted. Deliberately not in _EXPECTED_ROOT_FILES: ``concat(mode="move")`` deletes the
# source root, so a non-empty trash must make it refuse unless ``force=True``.
_TRASH_DIRNAME = ".trash"
_TRASH_MANIFEST_FILENAME = "manifest.json"
_TRASH_MANIFEST_VERSION = 1

_ZIP_OUTPUT_UNSUPPORTED = (
    "zip_output is not supported for experiments: the resulting data-NNN.zip files cannot be "
    "read back by InSituExperiment.read(). Use InSituData.saveas(path, zip_output=True) on an "
    "individual dataset to export a zip archive."
)

# Sentinel value to detect when 'by' is not explicitly provided
_UNSET = object()


def _unexpected_root_items(obj) -> list[str]:
    """Names in an experiment root that InSituPy did not write, sorted.

    Used by ``concat(mode="move")``, which deletes the source root after moving its
    datasets out: whatever this returns would be deleted with it. The experiment's own
    dataset directories count as expected, since they are what gets moved. So does a
    ``*.__ispy_tmp__`` staging directory (always a partial write); a ``*.__ispy_bak__``
    does not, because it can be the only surviving copy of a dataset.
    """
    root = Path(obj._path).resolve()
    own = {
        Path(xd._path).name
        for xd in obj._data
        if xd._path is not None and Path(xd._path).resolve().parent == root
    }
    return sorted(
        p.name for p in root.iterdir()
        if p.name not in _EXPECTED_ROOT_FILES | own and not p.name.endswith(".__ispy_tmp__")
    )


def _list_dataset_dirs(root: Path) -> list[Path]:
    """Return the ``data-*`` dataset directories of an experiment root, sorted.

    Directories left behind by an interrupted atomic write are not datasets:
    ``*.__ispy_tmp__`` is a partial dataset and ``*.__ispy_bak__`` a superseded copy
    (which can be the only surviving one). They are excluded, with one warning.
    """
    found = sorted(p for p in Path(root).glob("data-*") if p.is_dir())
    leftovers = [p.name for p in found if p.name.endswith(_STAGING_SUFFIXES)]
    if leftovers:
        warnings.warn(
            f"Ignoring {len(leftovers)} director(ies) in '{root}' left over from an "
            f"interrupted save: {leftovers}. A '.__ispy_bak__' directory can be the only "
            "surviving copy of a dataset: make sure every dataset reads correctly before "
            "deleting them.",
            UserWarning,
            stacklevel=3,
        )
    return [p for p in found if not p.name.endswith(_STAGING_SUFFIXES)]


def _confirmed(answer: str) -> bool:
    """True only for an explicit yes at a ``[y/N]`` prompt."""
    return answer.strip().lower() in ("y", "yes")


def _path_size(path: Path) -> int:
    """Total size in bytes of a file or of all files below a directory."""
    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for name in filenames:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(dirpath, name))
    return total


def _format_size(n_bytes: int | None) -> str:
    """Human-readable size, e.g. ``'1.5 GB'``."""
    if n_bytes is None:
        return "unknown size"
    size = float(n_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _trash_entries(root: Path) -> list[dict]:
    """Return what lies in the trash of an experiment root, one dict per item.

    Manifest entries whose folder still exists come first, followed by items in
    ``.trash/`` that the manifest does not list (flagged ``"unlisted": True``, size
    computed on the fly). An unreadable manifest is reported with a warning and every
    item is then treated as unlisted.
    """
    trash = Path(root) / _TRASH_DIRNAME
    if not trash.is_dir():
        return []

    listed = []
    manifest_path = trash / _TRASH_MANIFEST_FILENAME
    if manifest_path.exists():
        try:
            listed = [
                e for e in read_json(manifest_path)["entries"]
                if isinstance(e, dict) and "folder" in e
            ]
        except Exception as err:
            warnings.warn(
                f"The trash manifest '{manifest_path}' is unreadable ({err}); falling back "
                "to the folder listing.",
                UserWarning,
                stacklevel=3,
            )

    on_disk = {p.name for p in trash.iterdir() if p.name != _TRASH_MANIFEST_FILENAME}
    entries = [e for e in listed if e["folder"] in on_disk]
    known = {e["folder"] for e in entries}
    for name in sorted(on_disk - known):
        entries.append({
            "folder": name,
            "uid": None,
            "sample_id": None,
            "removed_at": None,
            "size_bytes": _path_size(trash / name),
            "unlisted": True,
        })
    return entries


def _write_trash_manifest(root: Path, entries: list[dict]) -> None:
    """Write the manifest-listed *entries* to ``<root>/.trash/manifest.json`` (atomic)."""
    write_dict_to_json(
        {
            "version": _TRASH_MANIFEST_VERSION,
            "entries": [e for e in entries if not e.get("unlisted")],
        },
        Path(root) / _TRASH_DIRNAME / _TRASH_MANIFEST_FILENAME,
    )


def _warn_if_trash(root: Path, stacklevel: int = 3) -> None:
    """Warn when an experiment root holds removed datasets in its trash. Never raises."""
    try:
        entries = _trash_entries(root)
        if not entries:
            return
        total = sum(e.get("size_bytes") or 0 for e in entries)
        names = [e.get("sample_id") or e["folder"] for e in entries]
        message = (
            f"{len(entries)} removed dataset(s) in '{Path(root) / _TRASH_DIRNAME}' "
            f"({_format_size(total)}): {names}. Call exp.empty_trash() to free the space."
        )
    except Exception as err:
        message = f"Could not inspect the trash of '{root}': {err}"
    warnings.warn(message, UserWarning, stacklevel=stacklevel)


class TableAccessor:
    """Dict-like accessor for per-cells-layer concatenated tables.

    Returned by :attr:`InSituExperiment.table`. Use bracket notation to load
    the AnnData for a specific layer::

        exp.table["main"]    # AnnData for the "main" segmentation
        exp.table["proseg"]  # AnnData for the "proseg" segmentation
        exp.table.keys()     # list available layer names

    .. note::
        This feature is experimental and may change in future versions.
    """

    def __init__(self, experiment: "InSituExperiment") -> None:
        self._exp = experiment

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def keys(self) -> list[str]:
        """Return the layer names for which a table has been built."""
        if self._exp.path is None:
            return []
        tables_dir = Path(self._exp.path) / "tables"
        if not tables_dir.exists():
            return []
        return sorted(
            p.stem for p in tables_dir.iterdir()
            if p.suffix == ".zarr" and p.is_dir() and p.name != "concat.zarr"
        )

    def __getitem__(self, cells_layer: str | None) -> AnnData | None:
        if cells_layer is None:
            available = self.keys()
            hint = (
                f"Available layers: {available}."
                if available
                else "No tables have been built yet — call build_table() first."
            )
            raise KeyError(
                "table[None] is no longer supported; pass an explicit layer name "
                f"(e.g. table['main']). {hint}"
            )
        return self._load(cells_layer)

    def __repr__(self) -> str:
        keys = self.keys()
        if not keys:
            return "TableAccessor(no tables built yet)"
        return f"TableAccessor(layers={keys})"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _read_raw(self, cells_layer: str | None) -> AnnData | None:
        """Return the stored union table verbatim, or None with a warning."""
        try:
            table_path = self._exp._get_table_path(cells_layer)
        except ValueError as exc:
            warnings.warn(str(exc), UserWarning, stacklevel=4)
            return None
        if table_path is None or not table_path.exists():
            warnings.warn(
                "No concatenated table found. Call `build_table()` to create one.",
                UserWarning,
                stacklevel=4,
            )
            return None
        try:
            return anndata.experimental.read_lazy(table_path)
        except ImportError:
            return anndata.read_zarr(table_path)

    def _read_presence_meta(
        self, cells_layer: str | None
    ) -> "tuple[int, np.ndarray, np.ndarray] | None":
        """Read the format-version, presence_labels, and gene_presence from the zarr uns.

        Returns None for legacy stores that lack the format-version marker. If the
        marker *is* present, the store is treated as presence-aware and any
        failure to read the presence record is raised as a ``RuntimeError`` rather
        than silently degrading: falling back to the legacy path would return the
        raw union table, which holds fill values for unmeasured genes.
        """
        try:
            table_path = self._exp._get_table_path(cells_layer)
        except ValueError:
            return None
        if table_path is None or not table_path.exists():
            return None

        import zarr as _zarr
        # Detection phase: is this a presence-aware (versioned) store? If we cannot
        # even inspect it, treat it as legacy — _read_raw has already opened the
        # store successfully, so this rarely fails in practice.
        try:
            z = _zarr.open_group(str(table_path), mode="r")
            uns = z.get("uns")
            has_marker = uns is not None and "_insitupy_table_format_version" in uns
        except Exception:
            return None
        if not has_marker:
            return None

        # The store is versioned. From here a read failure is corruption or a
        # version incompatibility — surface it loudly instead of returning the
        # union table (with fill values) through the legacy path.
        if "_insitupy_presence_labels" not in uns or "_insitupy_gene_presence" not in uns:
            raise RuntimeError(
                f"Table at '{table_path}' has a format-version marker but is missing "
                "presence arrays. The store may be corrupted — rebuild with build_table()."
            )
        try:
            version = int(uns["_insitupy_table_format_version"][()])
            # List comprehension handles zarr 3.x StringDType arrays
            # (np.asarray(..., dtype=str) fails on StringDType in numpy >= 2).
            labels = np.array([str(l) for l in uns["_insitupy_presence_labels"][:]])
            presence = np.asarray(uns["_insitupy_gene_presence"][:], dtype=bool)
        except Exception as exc:
            raise RuntimeError(
                f"Table at '{table_path}' has a gene-presence format marker but its "
                "presence record could not be read (corrupted or written by an "
                "incompatible version). Rebuild it with build_table()."
            ) from exc
        return version, labels, presence

    @staticmethod
    def _reconstruct(
        full: AnnData,
        *,
        covered_labels: "list | np.ndarray",
        labels: np.ndarray,
        presence: np.ndarray,
        label_col: str,
        row_filter: bool,
    ) -> AnnData:
        """Return the inner-over-covered subset of *full*.

        Keeps only genes present in ALL covered datasets and (when row_filter=True)
        only rows whose label_col value is in covered_labels.
        """
        covered_set = set(str(l) for l in covered_labels)
        labels_str = np.asarray(labels, dtype=str)
        idx_rows = np.where(np.isin(labels_str, list(covered_set)))[0]
        sub = presence[idx_rows]
        var_mask = sub.all(axis=0)

        if row_filter:
            if label_col in full.obs.columns:
                obs_vals = np.asarray(full.obs[label_col], dtype=str)
                row_mask = np.isin(obs_vals, list(covered_set))
                return full[row_mask][:, var_mask]
            else:
                warnings.warn(
                    f"Column '{label_col}' not found in concatenated table obs. "
                    "Returning full table with var-axis reconstruction only.",
                    UserWarning,
                    stacklevel=4,
                )
                return full[:, var_mask]
        return full[:, var_mask]

    def _load(self, cells_layer: str | None) -> AnnData | None:
        full = self._read_raw(cells_layer)
        if full is None:
            return None
        meta = self._read_presence_meta(cells_layer)
        if meta is None:
            return full
        version, labels, presence = meta
        covered = list(labels)
        label_col = self._exp._read_build_params(cells_layer).get("label_col", "uid")
        return self._reconstruct(
            full,
            covered_labels=covered,
            labels=labels,
            presence=presence,
            label_col=label_col,
            row_filter=False,
        )


class ViewTableAccessor(TableAccessor):
    """Table accessor for :class:`InSituExperimentView`.

    Behaves identically to :class:`TableAccessor` but reconstructs the correct
    gene set for the view's datasets (inner join over the view's samples) and
    row-filters to only those samples.
    """

    def _load(self, cells_layer: str | None) -> AnnData | None:
        full = self._read_raw(cells_layer)
        if full is None:
            return None

        label_col = self._exp._read_build_params(cells_layer).get("label_col", "uid")
        meta = self._read_presence_meta(cells_layer)

        if meta is None:
            # Legacy inner table: row-filter only, no var reconstruction
            if label_col not in self._exp._metadata.columns:
                warnings.warn(
                    f"Column '{label_col}' not found in view metadata. "
                    "Cannot filter table by view samples.",
                    UserWarning,
                    stacklevel=3,
                )
                return full
            view_sample_ids = set(str(v) for v in self._exp._metadata[label_col].values)
            if label_col not in full.obs.columns:
                warnings.warn(
                    f"Column '{label_col}' not found in concatenated table obs. "
                    "Cannot filter by view samples.",
                    UserWarning,
                    stacklevel=3,
                )
                return full
            obs_values = np.asarray(full.obs[label_col], dtype=str)
            mask = np.isin(obs_values, list(view_sample_ids))
            return full[mask]

        version, labels, presence = meta

        if label_col not in self._exp._metadata.columns:
            warnings.warn(
                f"Column '{label_col}' not found in view metadata. "
                "Cannot filter table by view samples.",
                UserWarning,
                stacklevel=3,
            )
            return full

        labels_str = set(str(l) for l in labels)
        view_labels = [
            str(v) for v in self._exp._metadata[label_col].values
            if str(v) in labels_str
        ]
        if not view_labels and len(self._exp._metadata) > 0:
            # The view selects one or more samples, but none are present in the
            # built table (table likely predates these samples). Warn but still
            # fall through to _reconstruct, which returns a 0-row result.
            warnings.warn(
                "No view samples found in the built table. "
                "Rebuild the table to include these samples.",
                UserWarning,
                stacklevel=3,
            )

        # An empty view (0 samples) reaches here with view_labels == [] and no
        # warning; _reconstruct returns a 0-row AnnData over the union var axis.
        return self._reconstruct(
            full,
            covered_labels=view_labels,
            labels=labels,
            presence=presence,
            label_col=label_col,
            row_filter=True,
        )


class ExperimentColors(MutableMapping):
    """Layer-aware, write-through view over ``InSituExperiment._colors``.

    Bare-key ops target the experiment's default (main) cells layer::

        exp.colors["celltype"]              # read the main-layer dict
        exp.colors["celltype"] = {...}      # store + write-through to every sample's .uns
        "celltype" in exp.colors
        list(exp.colors)                    # iterate main-layer keys

    Explicit-layer ops::

        exp.colors.get("celltype", cells_layer="baysor")
        exp.colors.set("celltype", {...}, cells_layer="baysor")
        exp.colors.delete("celltype", cells_layer="baysor")
        exp.colors.layer("baysor")          # read-only dict snapshot of one layer
        exp.colors.layers                   # list of layer names present
    """

    def __init__(self, experiment: "InSituExperiment"):
        self._exp = experiment

    # --- bare-key (default/main layer) ---
    def __getitem__(self, key):
        return self._exp._colors.get(self._exp._default_color_layer(), {})[key]

    def __setitem__(self, key, color_dict):
        self._exp._apply_colors(key, color_dict, cells_layer=None)

    def __delitem__(self, key):
        self._exp._remove_colors(key, cells_layer=None)

    def __contains__(self, key):
        return key in self._exp._colors.get(self._exp._default_color_layer(), {})

    def __iter__(self):
        return iter(self._exp._colors.get(self._exp._default_color_layer(), {}))

    def __len__(self):
        return len(self._exp._colors.get(self._exp._default_color_layer(), {}))

    # --- explicit-layer ---
    def set(self, key, color_dict, cells_layer: str | None = None):
        """Store a color dict for *key* on *cells_layer* (default: main layer) and write through to ``.uns``."""
        self._exp._apply_colors(key, color_dict, cells_layer=cells_layer)

    def get(self, key, default=None, cells_layer: str | None = None):
        """Return the color dict for *key* on *cells_layer* (default: main layer), or *default*."""
        layer = self._exp._resolve_color_layer(cells_layer)
        return self._exp._colors.get(layer, {}).get(key, default)

    def delete(self, key, cells_layer: str | None = None):
        """Remove the color dict for *key* on *cells_layer* (default: main layer) and clear
        ``.uns[f"{key}_colors"]`` on every sample."""
        self._exp._remove_colors(key, cells_layer=cells_layer)

    def layer(self, cells_layer: str | None = None) -> dict:
        """Return a read-only snapshot dict of all color entries for *cells_layer*."""
        layer = self._exp._resolve_color_layer(cells_layer)
        return dict(self._exp._colors.get(layer, {}))

    @property
    def layers(self) -> list[str]:
        """List the cells-layer names currently present in the color store."""
        return list(self._exp._colors)


class InSituExperiment:
    """
    A class to manage and analyze multiple spatially resolved single-cell transcriptomics experiments.

    .. figure:: ../../_static/img/insituexperiment_overview.svg
       :width: 400px
       :align: right
       :class: dark-light

    This class provides functionality for managing datasets, performing differential gene expression analysis,
    querying metadata, visualizing data, and saving/loading experiments. It operates on multiple datasets, each
    represented as an :class:`~insitupy._core.data.InSituData` object, and maintains associated metadata in a
    `pandas.DataFrame`.

    Examples:
        >>> # Create an InSituExperiment object
        >>> experiment = InSituExperiment()

        >>> # Add a dataset
        >>> experiment.add(data="path/to/dataset", mode="insitupy", metadata={"experiment": "test"})

        >>> # Read from SpatialData
        >>> from insitupy.spatialdata import read_spatialdata
        >>> exp = read_spatialdata("path/to/data.zarr")

        >>> # Perform differential gene expression analysis
        >>> experiment.dge(target_id=0, ref_id=1, target_annotation_tuple=("cell_type", "neuron"))

        >>> # Save the experiment
        >>> experiment.saveas("path/to/save", overwrite=True)

        >>> # Query the experiment
        >>> subset = experiment.query({"experiment": ["test"]})

        >>> # Plot UMAPs
        >>> experiment.plot_umaps(color="cell_type", title_column="experiment")
    """

    from ._deprecated import collect_anndatas, import_obs, plot_overview

    def __init__(self):
        """Initialize an InSituExperiment object."""
        self._metadata = pd.DataFrame(columns=['uid'])
        self._data = []
        self._path = None
        self._colors: dict[str, dict[str, dict[str, str]]] = {}  # {cells_layer: {obs_col: {category: hex}}}
        self._filters = {}
        self._composites: dict = {}
        self._applied_filters: list[str] = []
        self._parent_indices: list[int] | None = None

    def _modality_counts(self):
        """Return (n_total, [(name, count), ...]) for modalities present in at least one dataset."""
        n = len(self._data)
        checks = {
            "cells":       lambda xd: not xd._cells.is_empty,
            "images":      lambda xd: not xd._images.is_empty,
            "transcripts": lambda xd: xd._transcripts is not None,
            "annotations": lambda xd: not xd._annotations.is_empty,
            "regions":     lambda xd: not xd._regions.is_empty,
            "units":       lambda xd: not xd._units.is_empty,
        }
        result = []
        for name, check in checks.items():
            count = sum(1 for xd in self._data if check(xd))
            if count > 0:
                result.append((name, count))
        return n, result

    def __repr__(self):
        n_samples = len(self._metadata)
        object_name = "InSituExperimentView" if self.is_view else "InSituExperiment"

        header = f"{tf.Bold}{object_name}{tf.ResetAll}\n"
        header += f"{tf.Bold}Path:{tf.ResetAll}\t\t{self._path}"
        if self.applied_filters:
            header += f"\n{tf.Bold}Applied filters:{tf.ResetAll} {' -> '.join(self.applied_filters)}"

        arrow = f"\n{tf.SPACER}{tf.RARROWHEAD}{tf.Bold}"
        indent = f"\n{tf.SPACER}{tf.SPACER}"  # two SPACERs: one for arrow level, one for content
        sub_indent = indent + tf.SPACER       # three SPACERs: one extra for sub-items

        # data section — sample count + wrapped quoted column names
        cols = list(self._metadata.columns)
        cols_quoted = [f'"{c}"' for c in cols]
        col_lines, current = [], ""
        max_col_width = 80 - 2 * len(tf.SPACER)
        for q in cols_quoted:
            candidate = current + (", " if current else "") + q
            if len(candidate) > max_col_width and current:
                col_lines.append(current)
                current = q
            else:
                current = candidate
        col_lines.append(current)
        col_display = indent.join(col_lines)

        n_total, modality_counts = self._modality_counts()
        modality_label = indent + f"{tf.Bold}Loaded modalities{tf.ResetAll}"
        if modality_counts:
            modality_block = modality_label + sub_indent.join(
                [""] + [f"{name}: {count}/{n_total}" for name, count in modality_counts]
            )
        else:
            modality_block = modality_label + sub_indent + "None."

        data_section = (
            f"{arrow} data{tf.ResetAll}"
            + indent + f"{n_samples} samples"
            + indent + f"{len(cols)} metadata columns:"
            + indent + col_display
            + modality_block
        )

        # filters section
        filters_repr = self.filters.__repr__()
        filters_section = (
            f"{arrow} filters{tf.ResetAll}"
            + indent + filters_repr.replace("\n", indent)
        )

        # table section
        table_keys = self.table.keys()
        n_layers = len(table_keys)
        if n_layers == 0:
            table_str = "no tables built"
        elif n_layers == 1:
            status = self._table_status(table_keys[0])
            table_str = f"1 layer: {table_keys[0]} ({status})"
        else:
            layer_parts = [f"{k} ({self._table_status(k)})" for k in table_keys]
            table_str = f"{n_layers} layers: {', '.join(layer_parts)}"
        table_section = f"{arrow} table{tf.ResetAll}" + indent + table_str

        return header + data_section + filters_section + table_section

    def _repr_html_(self):
        n_samples = len(self._metadata)
        object_name = "InSituExperimentView" if self.is_view else "InSituExperiment"

        parts = [
            f"<b>{object_name}</b><br>",
            f"<b>Path:</b> {self._path}<br>",
        ]
        if self.applied_filters:
            parts.append(f"<b>Applied filters:</b> {' → '.join(self.applied_filters)}<br>")

        # data section — metadata column summary with quoted names
        cols = list(self._metadata.columns)
        cols_str = ", ".join(f'"{c}"' for c in cols)

        n_total, modality_counts = self._modality_counts()
        if modality_counts:
            mod_lines = "<br>".join(f"{name}: {count}/{n_total}" for name, count in modality_counts)
        else:
            mod_lines = "None."
        modality_html = f"<b>Loaded modalities</b><br><div style='padding-left:1em'>{mod_lines}</div>"

        parts.append(
            f"<b>▶ data</b><br>"
            f"<div style='padding-left:1em'>{n_samples} samples<br>"
            f"{len(cols)} metadata columns:<br>"
            f"{cols_str}<br>"
            f"{modality_html}</div>"
        )

        # filters section
        parts.append(
            f"<b>▶ filters</b><br>"
            f"<div style='padding-left:1em'>"
            + self.filters._repr_html_()
            + "</div>"
        )

        # table section
        table_keys = self.table.keys()
        n_layers = len(table_keys)
        if n_layers == 0:
            table_content = "no tables built"
        elif n_layers == 1:
            status = self._table_status(table_keys[0])
            table_content = f"1 layer: {table_keys[0]} ({status})"
        else:
            layer_parts = [f"{k} ({self._table_status(k)})" for k in table_keys]
            table_content = f"{n_layers} layers: {', '.join(layer_parts)}"
        parts.append(f"<b>▶ table</b><br><div style='padding-left:1em'>{table_content}</div>")

        return "".join(parts)

    @property
    def is_view(self) -> bool:
        """Return False; this is the base experiment, not a view."""
        return False

    @property
    def applied_filters(self) -> list[str]:
        """Return the list of filter labels that have been applied to this experiment."""
        return list(self._applied_filters)

    def _subset(
        self,
        key,
        as_view: bool = False,
        added_filter: str | None = None,
    ):
        """
        Internal helper to subset experiment data and metadata.

        Args:
            key: Subsetting key (same accepted types as ``__getitem__``).
            as_view: If True, keep path linkage and return an InSituExperimentView whose
                datasets are shared with the parent (no copy). If False, the selected
                datasets are deep-copied so the result is fully independent of the parent.
            added_filter: Optional filter key to append to applied filter history.
        """
        if isinstance(key, int):
            n = len(self)
            if key < -n or key >= n:
                raise IndexError(f"Index ({key}) is out of range {n}.")
            if key < 0:
                key += n
            key = slice(key, key + 1)

        elif isinstance(key, list):
            if all(isinstance(i, bool) for i in key):
                key = pd.Series(key)

        elif isinstance(key, pd.Series):
            if key.dtype != bool:
                key = key.tolist()

        subset_cls = InSituExperimentView if as_view else InSituExperiment
        # Views share dataset references with the parent (lazy, no copy); a regular
        # subset must be fully independent, so its datasets are deep-copied.
        select_data = (lambda d: d) if as_view else deepcopy

        # Handle boolean mask
        if isinstance(key, pd.Series) and key.dtype == bool:
            if not key.index.equals(self._metadata.index):
                key = key.reset_index(drop=True)
            selected_indices = list(self._metadata.index[key])
            new_experiment = subset_cls()
            new_experiment._data = [select_data(d) for d, k in zip(self._data, key) if k]
            new_experiment._metadata = self._metadata[key].reset_index(drop=True)

        # Handle slices, list of ints, ndarray, or Series of ints
        else:
            selected_indices = list(self._metadata.iloc[key].index)
            new_experiment = subset_cls()
            new_experiment._data = [select_data(self._data[i]) for i in self._metadata.iloc[key].index]
            new_experiment._metadata = self._metadata.iloc[key].reset_index(drop=True)

        # Carry over colors and filters, and subset filters to the new metadata
        new_experiment._colors = deepcopy(self._colors)
        new_experiment._filters = {}
        if self._filters:
            for name, entry in self._filters.items():
                spec = FilterSpec.from_entry(name, entry)
                mask = spec.mask
                note = spec.note
                mask_arr = np.asarray(mask, dtype=bool)
                if len(mask_arr) != len(self._metadata):
                    warnings.warn(
                        f"Filter '{name}' length ({len(mask_arr)}) does not match metadata length "
                        f"({len(self._metadata)}). Skipping filter in subset.",
                        UserWarning,
                        stacklevel=2
                    )
                    continue
                new_experiment._filters[name] = {
                    "mask": mask_arr[selected_indices].tolist(),
                    "note": note,
                }

        new_experiment._composites = deepcopy(self._composites) if self._composites else {}

        # Keep linkage only for view objects
        if as_view:
            new_experiment._path = self._path
            if getattr(self, "_parent_indices", None) is not None:
                new_experiment._parent_indices = [self._parent_indices[i] for i in selected_indices]
            else:
                new_experiment._parent_indices = list(selected_indices)
        else:
            new_experiment._path = None

        if as_view:
            new_experiment._applied_filters = list(self._applied_filters)
            if added_filter is not None:
                new_experiment._applied_filters.append(added_filter)
        else:
            new_experiment._applied_filters = []

        return new_experiment

    def __getitem__(self, key):
        """
        Retrieve a lazy, linked view of a subset of the experiment.

        Always returns an InSituExperimentView: its datasets are shared with this
        experiment (no copy), so mutating them mutates the parent too. Use this for
        inspection or chaining further subsetting. Call ``.copy()`` on the result (or
        use ``.filters.apply(key)`` for filter-based subsets) to obtain a fully
        independent, deep-copied ``InSituExperiment``.

        Args:
            key (int, slice, list, np.ndarray, pd.Series): The index, slice, list of indices, boolean mask,
                or Series to retrieve.

        Returns:
            InSituExperimentView: A linked view containing the selected subset.

        Raises:
            IndexError: If the index is out of range.
            ValueError: If the key is invalid.
        """
        return self._subset(key, as_view=True)

    def __len__(self):
        """Returns the number of datasets in the experiment.

        Returns:
            int: The number of datasets.
        """
        return len(self._data)

    @property
    def cells(self):
        """
        Displays a summary of :attr:`~insitupy._core.data.InSituData.cells` for all datasets.
        """
        self.show_modality("cells")

    @property
    def images(self):
        """
        Displays a summary of the 'images' modality for all datasets.
        """
        self.show_modality("images")

    @property
    def transcripts(self):
        """
        Displays a summary of the 'transcripts' modality for all datasets.
        """
        self.show_modality("transcripts")

    @property
    def annotations(self):
        """
        Displays a summary of the 'annotations' modality for all datasets.
        """
        self.show_modality("annotations")

    @property
    def regions(self):
        """
        Displays a summary of the 'regions' modality for all datasets.
        """
        self.show_modality("regions")

    @property
    def colors(self):
        """
        Layer-aware, write-through view over the experiment's color assignments.

        Bare-key access (read and write) targets the experiment's default (main)
        cells layer, e.g. ``exp.colors["celltype"] = {...}``. Assignment
        immediately writes an aligned hex list into every sample's
        ``.uns[f"{key}_colors"]`` so the colors are picked up by ``pl.spatial``,
        ``pl.cellular_composition``, ``pl.embedding``/``pl.umap``, and napari
        without any further call. Deletion also clears ``.uns``. Keys enter the store
        by assignment, ``sync_colors``, or the automatic pre-sync in ``pl.spatial`` /
        ``show``, which adopts complete, consistent colors already stored in ``uns``. Use
        ``exp.colors.set(...)``/``.get(...)``/``.delete(...)`` with
        ``cells_layer=`` for non-main layers.

        Returns:
            ExperimentColors: A layer-aware ``MutableMapping`` over the color store.
        """
        return ExperimentColors(self)

    @property
    def filters(self):
        """
        Filter manager exposing filter operations (create, remove, clear, apply, view, rename).

        Returns:
            FilterManager: Manager object for filter operations and summaries.
        """
        return FilterManager(self)

    @property
    def filter_masks(self):
        """
        Raw filter dictionary mapping keys to boolean masks.

        Returns:
            dict: A dictionary mapping filter keys to boolean-mask lists.
        """
        return self.filters.masks()

    @property
    def data(self):
        """
        List of datasets as :class:`~insitupy._core.data.InSituData` objects.

        Returns:
            list: A list of data objects.
        """
        return self._data

    @property
    def metadata(self):
        """
        Returns the experiment-level metadata as a pandas DataFrame.

        Reads are free and unrestricted. The returned frame is read-only: common
        mutation paths (column/attribute assignment, `.loc`/`.iloc`/`.at`/`.iat`
        writes, `inplace=True` methods, `pop`, `del`, `insert`, `update`) raise
        `InSituPyError`. The guard is not exhaustive (e.g. chained assignment or
        writes through `.values` are not caught), and such writes never reach the
        experiment. To modify metadata, use `add_metadata_column()`,
        `append_metadata()`, or `set_metadata_values()`. Call `.copy()` on the
        returned frame for an editable copy.

        Returns:
            pandas.DataFrame: A read-only view of the metadata DataFrame.
        """
        return _GuardedMetadataFrame(self._metadata.copy())

    # @property
    def imetadata(self, fixed=None):
        """
        Displays the experiment-level metadata as an interactive table using itables.

        This method provides an interactive view of the metadata with search and filter capabilities.
        Requires the `itables` package to be installed.

        Parameters:
            fixed: str, list of str, or None
                Column name(s) to fix/freeze on the left side when scrolling horizontally.
                These columns will be reordered to the left of the table.
                The index column is always included as the first fixed column.
                If None, no columns are fixed.

        Returns:
            None: Displays the interactive table in the output.

        Raises:
            ImportError: If the `itables` package is not installed.
            ValueError: If any specified fixed column is not found in the metadata.
        """
        try:
            from itables import show

            df = self._metadata.reset_index()
            index_col = df.columns[0]  # Get the name of the index column

            # Determine columns to fix and reorder
            if fixed is not None:
                if isinstance(fixed, str):
                    fixed = [fixed]

                # Validate that all fixed columns exist
                missing = [col for col in fixed if col not in df.columns]
                if missing:
                    raise ValueError(f"Fixed column(s) not found in metadata: {missing}")

                # Ensure index column is first, then other fixed columns (avoid duplicates)
                fixed = [index_col] + [col for col in fixed if col != index_col]

                # Reorder columns: fixed columns first, then the rest
                other_cols = [col for col in df.columns if col not in fixed]
                df = df[fixed + other_cols]

                fixed_columns = {"start": len(fixed)}
            else:
                fixed_columns = None

            show_kwargs = {
                "layout": {"bottom1": "searchBuilder"},
                "column_filters": "footer",
            }

            if fixed_columns:
                show_kwargs["scrollX"] = True
                show_kwargs["fixedColumns"] = fixed_columns

            show(df, **show_kwargs)
            return None

        except ImportError:
            logger.warning(
                f"Package `itables` not installed. Install with `pip install itables` for interactive display. "
                f"Falling back to static display.{tf.ResetAll}"
            )
            return _GuardedMetadataFrame(self._metadata.copy())

    @property
    def path(self):
        """
        Save path of the InSituExperiment object.

        Returns:
            str or None: The save path of the object, or None if not set.
        """
        return self._path

    def add(self,
            data: str | os.PathLike | Path | InSituData,
            mode: Literal["auto", "insitupy", "xenium", "atera", "visium", "visium_hd"] = "insitupy",
            metadata: dict = {},
            **reader_kwargs
            ):
        """
        Add a dataset to the experiment and update metadata.

        If a dataset with the same uid is already present in this experiment,
        this only refreshes the in-memory reference to it (a UserWarning is
        emitted) instead of adding a new sample. Passing ``metadata`` that
        conflicts with the existing values raises ``ValueError``; passing
        matching ``metadata`` still just warns.

        Args:
            data (Union[str, os.PathLike, Path, InSituData]): The dataset to add. Can be a path or an InSituData object.
            mode (Literal["auto", "insitupy", "xenium", "atera", "visium", "visium_hd"], optional): The reader
                used when ``data`` is a path: a saved InSituPy project (``"insitupy"``) or one of the readers
                :func:`~insitupy.io.read_xenium`, :func:`~insitupy.io.read_atera`,
                :func:`~insitupy.io.read_visium`, :func:`~insitupy.io.read_visium_hd`. ``"auto"`` detects the
                format from marker files (see :meth:`from_config`). Defaults to "insitupy".
            metadata (dict, optional): Additional metadata to associate with the dataset. Defaults to an empty dictionary.
            **reader_kwargs: Arguments forwarded to the reader (not allowed with ``mode="insitupy"`` or when
                ``data`` is an ``InSituData`` object).

        Note:
            Samples without cell layers (e.g. from ``read_visium``) can be added, but ``build_table`` /
            ``table`` / DGE across samples use cell layers only.

        Raises:
            ValueError: If the mode is invalid, if reader arguments are given but not applicable, or if
                the dataset is already present in this experiment and `metadata` conflicts with its
                existing values.
            AssertionError: If the loaded dataset is not an InSituData object.
        """
        from insitupy._io._dispatch import READER_NAMES, _detect_reader, _read_dataset

        if mode != "auto" and mode not in READER_NAMES:
            raise ValueError(f"Invalid mode '{mode}'. Valid values are: {['auto', *READER_NAMES]}.")

        # Check if the dataset is of the correct type
        try:
            data = Path(data)
        except TypeError:
            if reader_kwargs:
                raise ValueError(
                    f"Reader arguments only apply when `data` is a path, got: {sorted(reader_kwargs)}."
                ) from None
            dataset = data
        else:
            reader = _detect_reader(data) if mode == "auto" else mode
            dataset = _read_dataset(data, reader, reader_kwargs)

        # checks whether dataset is an instance of InSituData or any subclass of it, and avoids issues with direct object identity comparison
        if dataset.__class__ is not InSituData:
            raise TypeError(f"Loaded dataset is not an InSituData object. Instead: '{dataset.__class__}'")

        # Resolve the UID for this slot
        existing_uids = list(self._metadata["uid"]) if "uid" in self._metadata.columns else []
        if dataset.uid is not None and dataset.uid in existing_uids:
            # idempotent re-add: dataset already belongs to this experiment slot
            slot_uid = dataset.uid
            idx = existing_uids.index(slot_uid)

            if metadata:
                existing_row = self._metadata.iloc[idx]
                conflicting = [
                    k for k, v in metadata.items()
                    if k in existing_row.index and existing_row[k] != v
                ]
                if conflicting:
                    raise ValueError(
                        f"Cannot re-add dataset with uid '{slot_uid}': the provided "
                        f"`metadata` conflicts with existing values for key(s): "
                        f"{conflicting}. Use `set_metadata_values()` or "
                        f"`add_metadata_column()` to update existing metadata."
                    )
                warnings.warn(
                    f"Dataset with uid '{slot_uid}' is already present in this "
                    f"experiment; `add()` only refreshed the in-memory reference and "
                    f"did not apply `metadata`.",
                    UserWarning, stacklevel=2
                )
            else:
                warnings.warn(
                    f"Dataset with uid '{slot_uid}' is already present in this "
                    f"experiment; `add()` only refreshed the in-memory reference.",
                    UserWarning, stacklevel=2
                )

            self._data[idx] = dataset
            return
        else:
            # assign a fresh UID for this experiment context
            slot_uid = str(uuid4()).split("-")[0]

        dataset._uid = slot_uid

        # Add the dataset to the data collection
        self._data.append(dataset)

        # Create a new DataFrame for the new metadata
        new_metadata = {
            'uid': slot_uid,
        }

        # add information from metadata argument
        new_metadata.update(metadata)

        # convert to dataframe
        new_metadata = pd.DataFrame([new_metadata])

        # Concatenate the new metadata with the existing metadata
        self._metadata = pd.concat([self._metadata, new_metadata], axis=0, ignore_index=True)

        for entry in self._filters.values():
            entry["mask"].append(False)


    def add_metadata_column(
        self,
        column_name: str,
        values: list | str | pd.Series | np.ndarray,
        overwrite: bool = False
        ):
        """
        Add a metadata column to the experiment.

        Args:
            column_name (str): Name of the column to add.
            values (Union[List, str, pd.Series, np.ndarray]): Values for the new column.
            overwrite (bool, optional): Whether to overwrite the column if it already exists.
                Defaults to False.

        Warns:
            UserWarning: If the column already exists and overwrite is False.
        """
        if column_name in ("slide_id", "sample_id"):
            warnings.warn(
                f'"{column_name}" is also an intrinsic attribute of InSituData objects. '
                f"This column is independent — changes to InSituData.{column_name} will not be reflected here automatically.",
                UserWarning,
                stacklevel=2,
            )

        if column_name in self._metadata.columns and not overwrite:
            warnings.warn(
                f"Column '{column_name}' already exists in metadata. "
                f"Set overwrite=True to replace it.",
                UserWarning,
                stacklevel=2
            )
            return

        self._metadata[column_name] = values

    def append_metadata(self,
                        new_metadata: pd.DataFrame | dict | str | os.PathLike | Path,
                        by: str | None = _UNSET,
                        overwrite: bool = False
                        ):
        """
        Append metadata to the existing InSituExperiment object.

        Args:
            new_metadata (Union[pd.DataFrame, dict, str, os.PathLike, Path]): The new metadata to be added.
                Can be a DataFrame, a dictionary, or a path to a CSV/Excel file.
            by (str, optional): The column name to use for pairing metadata. If not provided, a warning is
                raised prompting the user to specify a column. Set `by=None` explicitly to pair by row order.
            overwrite (bool, optional): Whether to overwrite existing columns in the metadata. Defaults to False.

        Raises:
            TypeError: If new_metadata is not a supported type.
            ValueError: If the 'by' column is not unique or missing in either the existing or new metadata.
        """
        # If 'by' was not explicitly provided, warn and default to None (order-based)
        if by is _UNSET:
            warnings.warn(
                "'by' was not specified. Metadata will be paired by row order, which may lead to "
                "incorrect alignment if the rows are not in the same order. Pass `by='column_name'` "
                "to merge on a key column, or `by=None` to explicitly confirm order-based pairing.",
                UserWarning,
                stacklevel=2
            )
            by = None
        # Convert new_metadata to a DataFrame if it is not already one
        if isinstance(new_metadata, pd.DataFrame):
            pass  # already a DataFrame
        elif isinstance(new_metadata, dict):
            new_metadata = pd.DataFrame(new_metadata)
        elif isinstance(new_metadata, (str, os.PathLike, Path)):
            new_metadata = Path(new_metadata)
            if new_metadata.suffix == '.csv':
                new_metadata = pd.read_csv(new_metadata)
            elif new_metadata.suffix in ['.xlsx', '.xls']:
                new_metadata = pd.read_excel(new_metadata)
            else:
                raise ValueError("Unsupported file format. Please provide a path to a CSV or Excel file.")
        else:
            raise TypeError(
                f"new_metadata must be a DataFrame, dict, or file path, got {type(new_metadata).__name__}."
            )

        # Create a copy of the existing metadata
        old_metadata = self._metadata.copy()

        if by is not None:
            if by not in new_metadata.columns or by not in old_metadata.columns:
                raise ValueError(
                    f"Column '{by}' must be present in both existing and new metadata. "
                    f"If you want to append metadata by order, set `by=None`."
                )

            # Validate that the 'by' column has no NaN values
            if new_metadata[by].isna().any():
                raise ValueError(f"Column '{by}' in new_metadata contains NaN values.")
            if old_metadata[by].isna().any():
                raise ValueError(f"Column '{by}' in existing metadata contains NaN values.")

            # Validate uniqueness of the 'by' column
            if not old_metadata[by].is_unique or not new_metadata[by].is_unique:
                raise ValueError(f"Column '{by}' must be unique in both existing and new metadata.")

        if overwrite:
            # preserve only the columns of the old metadata that are not in the new metadata
            cols_to_use = list(old_metadata.columns.difference(new_metadata.columns))

            if by is not None:
                cols_to_use = [by] + cols_to_use

                # sort them by the original order
                cols_to_use = [elem for elem in old_metadata.columns if elem in cols_to_use]

            # Warn if new_metadata has no overlapping columns to overwrite
            overlapping = list(set(old_metadata.columns) & set(new_metadata.columns) - ({by} if by is not None else set()))
            if len(overlapping) == 0:
                warnings.warn(
                    "No overlapping columns found to overwrite. No changes will be made.",
                    UserWarning,
                    stacklevel=2
                )
                return

            old_metadata = old_metadata[cols_to_use]
        else:
            # preserve only such columns of the new metadata that are not yet in the old metadata
            cols_to_use = list(new_metadata.columns.difference(old_metadata.columns))

            # Warn if new_metadata has no new columns to add
            if len(cols_to_use) == 0:
                warnings.warn(
                    "All columns in new_metadata already exist in the current metadata. "
                    "No new columns to add. Set `overwrite=True` to replace existing columns.",
                    UserWarning,
                    stacklevel=2
                )
                return

            if by is not None:
                cols_to_use = [by] + cols_to_use

            new_metadata = new_metadata[cols_to_use]

        if by is None:
            if len(new_metadata) != len(old_metadata):
                raise ValueError("Length of new metadata does not match the existing metadata.")
            warnings.warn(
                "No 'by' column provided. Metadata will be paired by order.",
                UserWarning,
                stacklevel=2
            )
            updated_metadata = pd.merge(left=old_metadata, right=new_metadata,
                                        left_index=True, right_index=True, how="left")
        else:
            # Warn about unmatched rows in new_metadata
            unmatched = set(new_metadata[by]) - set(old_metadata[by])
            if unmatched:
                warnings.warn(
                    f"{len(unmatched)} entries in new_metadata['{by}'] have no match in existing metadata "
                    f"and will be ignored.",
                    UserWarning,
                    stacklevel=2
                )

            updated_metadata = pd.merge(left=old_metadata, right=new_metadata,
                                        on=by, how="left")

        # Ensure the metadata row count is preserved
        if len(updated_metadata) != len(self._metadata):
            raise ValueError(
                f"Merge changed the number of metadata rows from {len(self._metadata)} to "
                f"{len(updated_metadata)}. This indicates a problem with the merge key."
            )

        # Update the object's metadata only if the check passes
        self._metadata = updated_metadata

    def set_metadata_values(
        self,
        index: int | list[int] | list[bool] | slice | range | np.ndarray | pd.Series,
        column_name: str,
        values: Any | list | pd.Series | np.ndarray
    ):
        """
        Set metadata values for one or more indices.

        Args:
            index: Row index/indices to update. Can be:
                - int: Single row index (e.g., 0)
                - List[int]: Multiple specific indices (e.g., [0, 2, 5])
                - List[bool]: Boolean mask (e.g., [True, False, True])
                - slice: Range of indices (e.g., slice(0, 5))
                - range: Range object (e.g., range(0, 5))
                - np.ndarray: Array of indices or boolean mask
                - pd.Series: Boolean Series for filtering
            column_name: Name of the metadata column to update
            values: Value(s) to set. Can be:
                - Single value: Applied to all specified indices (broadcast)
                - List/Series/array: Must have same length as number of indices

        Raises:
            ValueError: If values is a sequence with mismatched length to indices,
                or if boolean mask length doesn't match metadata length
            KeyError: If column_name doesn't exist in metadata
            IndexError: If any index is out of bounds

        Examples:
            >>> # Single value at single index
            >>> exp.set_metadata_values(0, "type", "tumor")

            >>> # Same value for multiple indices (broadcast)
            >>> exp.set_metadata_values([0, 1, 2], "type", "tumor")

            >>> # Different values for multiple indices
            >>> exp.set_metadata_values([0, 1, 2], "type", ["tumor", "normal", "tumor"])

            >>> # Using slice notation
            >>> exp.set_metadata_values(slice(0, 5), "Localisation", "head")

            >>> # Using range
            >>> exp.set_metadata_values(range(0, 3), "type", ["tumor", "normal", "tumor"])

            >>> # Using boolean mask
            >>> exp.set_metadata_values(exp.metadata["type"] == "normal", "Localisation", "body")

            >>> # Using boolean list
            >>> exp.set_metadata_values([True, False, True, False], "type", "tumor")
        """
        # Normalize index to list
        if isinstance(index, int):
            indices = [index]
        elif isinstance(index, pd.Series):
            # Handle pandas Series (typically boolean masks)
            if index.dtype == bool:
                if len(index) != len(self._metadata):
                    raise ValueError(
                        f"Boolean mask length ({len(index)}) must match metadata length ({len(self._metadata)})"
                    )
                indices = list(self._metadata.index[index])
            else:
                indices = index.tolist()
        elif isinstance(index, slice):
            indices = list(range(*index.indices(len(self._metadata))))
        elif isinstance(index, range):
            indices = list(index)
        elif isinstance(index, np.ndarray):
            # Handle numpy arrays (could be indices or boolean masks)
            if index.dtype == bool:
                if len(index) != len(self._metadata):
                    raise ValueError(
                        f"Boolean mask length ({len(index)}) must match metadata length ({len(self._metadata)})"
                    )
                indices = list(np.where(index)[0])
            else:
                indices = index.tolist()
        elif isinstance(index, list):
            # Check if it's a boolean list
            if index and isinstance(index[0], (bool, np.bool_)):
                if len(index) != len(self._metadata):
                    raise ValueError(
                        f"Boolean mask length ({len(index)}) must match metadata length ({len(self._metadata)})"
                    )
                indices = [i for i, mask in enumerate(index) if mask]
            else:
                indices = list(index)
        else:
            indices = list(index)

        # Validate column exists
        if column_name not in self._metadata.columns:
            raise KeyError(f"Column '{column_name}' does not exist in metadata")

        # Validate indices are in bounds
        max_idx = len(self._metadata) - 1
        out_of_bounds = [i for i in indices if i > max_idx or i < -len(self._metadata)]
        if out_of_bounds:
            raise IndexError(
                f"Indices out of bounds: {out_of_bounds}. "
                f"Valid range: 0 to {max_idx}"
            )

        # Handle values: check if sequence and validate length
        is_sequence = isinstance(values, (list, pd.Series, np.ndarray, tuple))

        if is_sequence:
            values_list = list(values) if not isinstance(values, list) else values
            if len(values_list) != len(indices):
                raise ValueError(
                    f"Length mismatch: {len(indices)} index/indices specified but "
                    f"{len(values_list)} value(s) provided. They must match."
                )
            self._metadata.loc[indices, column_name] = values_list
        else:
            # Single value - broadcast to all indices
            self._metadata.loc[indices, column_name] = values

    def update_metadata(self):
        """Sync ``slide_id`` and ``sample_id`` from child datasets into the experiment metadata.

        .. deprecated::
            ``slide_id`` and ``sample_id`` are no longer stored in the experiment metadata.
            This method is a no-op and will be removed in a future release.
            Access these values directly via ``exp.data[i].slide_id`` and ``exp.data[i].sample_id``.
        """
        warnings.warn(
            "update_metadata() is deprecated and has no effect. "
            "slide_id and sample_id are no longer stored in InSituExperiment metadata. "
            "Access them directly via exp.data[i].slide_id and exp.data[i].sample_id.",
            FutureWarning,
            stacklevel=2,
        )

    def rename_metadata_column(self, old_name: str, new_name: str):
        """Rename a column in the experiment metadata.

        Args:
            old_name (str): Current column name.
            new_name (str): New column name.

        Raises:
            KeyError: If ``old_name`` does not exist in the metadata.
            ValueError: If ``new_name`` already exists in the metadata.

        Examples:
            >>> exp.rename_metadata_column("old_col", "new_col")
        """
        if old_name not in self._metadata.columns:
            raise KeyError(f"Column '{old_name}' not found in metadata.")
        if new_name in self._metadata.columns:
            raise ValueError(f"Column '{new_name}' already exists in metadata.")
        self._metadata.rename(columns={old_name: new_name}, inplace=True)

    def remove_metadata_columns(self, columns):
        """
        Remove specified columns from the internal metadata.

        Args:
            columns (list or str): The column(s) to remove from the metadata.
        """
        self._metadata.drop(columns=columns, inplace=True, errors='ignore')

    def copy(self):
        """
        Create a deep copy of the InSituExperiment object.

        Returns:
            InSituExperiment: A new InSituExperiment object that is a deep copy of the current object.
        """
        return deepcopy(self)

    def dge(
        self,
        target_id: int,
        ref_id: int | list[int] | Literal["rest"] | None = None,
        target_annotation_tuple: tuple[str, str] | None = None,
        target_cell_type_tuple: tuple[str, str] | None = None,
        target_region_tuple: tuple[str, str] | None = None,
        ref_annotation_tuple: Literal["rest", "same"] | tuple[str, str] | None = "same",
        ref_cell_type_tuple: Literal["rest", "same"] | tuple[str, str] | None = "same",
        ref_region_tuple: Literal["rest", "same"] | tuple[str, str] | None = "same",
        method: Literal['logreg', 't-test', 'wilcoxon', 't-test_overestim_var'] | None = 't-test',
        exclude_ambiguous_assignments: bool = False,
        force_assignment: bool = False,
        assert_log1p: bool = True,
        name_col: str | None = "uid",
        ):
        """
        Wrapper function for performing differential gene expression analysis within an `InSituExperiment` object.

        This function serves as a wrapper around the `differential_gene_expression` function,
        facilitating the retrieval of data and metadata, and the generation of a plot title
        if not provided. It compares gene expression between specified annotations within
        a single InSituData object or between two InSituData objects.

        Args:
            target_id (int): Index for the target dataset in the `InSituExperiment` object.
            ref_id (Optional[Union[int, List[int], Literal["rest"]]]): Index or list of indices for the reference dataset.
            target_annotation_tuple (Optional[Tuple[str, str]]): Tuple containing the annotation key and name for the primary data.
            target_cell_type_tuple (Optional[Tuple[str, str]]): Tuple specifying an observation key and value to filter the primary data.
            target_region_tuple (Optional[Tuple[str, str]]): Tuple specifying a region key and name to restrict the analysis.
            ref_annotation_tuple (Optional[Union[Literal["rest", "same"], Tuple[str, str]]]): Reference annotation. Defaults to "same".
            ref_cell_type_tuple (Optional[Union[Literal["rest", "same"], Tuple[str, str]]]): Reference cell type. Defaults to "same".
            ref_region_tuple (Optional[Union[Literal["rest", "same"], Tuple[str, str]]]): Reference region. Defaults to "same".
            method (Optional[Literal['logreg', 't-test', 'wilcoxon', 't-test_overestim_var']], optional): Statistical method. Defaults to 't-test'.
            exclude_ambiguous_assignments (bool, optional): Whether to exclude ambiguous assignments. Defaults to False.
            force_assignment (bool, optional): Whether to force assignment of annotations and regions. Defaults to False.
            assert_log1p (bool, optional): If True, verify that the expression matrix (`.X`) of
                both target and reference selections is log1p-normalized before running
                differential expression, raising a `ValueError` on data known to be wrong.
                Defaults to True.
            name_col (str, optional): Column name in metadata to use for naming samples. Defaults to "uid".

        Returns:
            DGE results object
        """
        from insitupy.tools.dge import dge

        # get data and extract information about experiment
        target = self.data[target_id]
        target_name = self._metadata.loc[target_id, name_col]
        target_metadata = self._metadata.loc[target_id].to_dict()

        if ref_id is not None:
            if ref_id == "rest":
                ref = [d for i, (m, d) in enumerate(self.iterdata()) if i != target_id]
                ref_name = "rest"
                ref_metadata = self._metadata.loc[[i for i in self._metadata.index if i != target_id]].to_dict(orient="list")

            elif isinstance(ref_id, int):
                ref = self.data[ref_id]
                ref_name = self._metadata.loc[ref_id, name_col]
                ref_metadata = self._metadata.loc[ref_id].to_dict()
            elif isinstance(ref_id, list):
                ref = [self.data[i] for i in ref_id]
                ref_name = [self._metadata.iloc[i][name_col] for i in ref_id]
                ref_name = ", ".join(ref_name)
                ref_metadata = self._metadata.loc[ref_id].to_dict(orient="list")
            else:
                raise ValueError(f"Argument `ref_id` has to be either int, list of int or 'rest'. Instead: {ref_id}")

        else:
            ref = None
            ref_name = target_name
            ref_metadata = None

        dge_res = dge(
            target=target,
            ref=ref,
            target_annotation_tuple=target_annotation_tuple,
            target_cell_type_tuple=target_cell_type_tuple,
            target_region_tuple=target_region_tuple,
            target_name=target_name,
            target_metadata=target_metadata,
            ref_annotation_tuple=ref_annotation_tuple,
            ref_cell_type_tuple=ref_cell_type_tuple,
            ref_region_tuple=ref_region_tuple,
            ref_name=ref_name,
            ref_metadata=ref_metadata,
            method=method,
            exclude_ambiguous_assignments=exclude_ambiguous_assignments,
            force_assignment=force_assignment,
            assert_log1p=assert_log1p,
        )

        return dge_res

    def get_n_cells(
        self,
        cells_layer: str | None = None
        ):
        """
        Get the total number of cells across all datasets.

        Args:
            cells_layer (Optional[str], optional): The layer to access. Defaults to None.

        Returns:
            int: The total number of cells.
        """

        n_cells = 0
        for _, d in self.iterdata():
            if not d.cells.is_empty:
                celldata = _get_cell_layer(cells=d.cells, cells_layer=cells_layer)
                n_cells += len(celldata.table)

        return n_cells


    def _transfer_to_samples(
        self,
        adata: AnnData,
        uid_column: str,
        uid_column_adata: str | None,
        obs_columns_to_transfer: list[str] | None = None,
        obsm_keys_to_transfer: list[str] | None = None,
        cells_layer: str | None = None,
        overwrite: bool = False,
        autodetect_obs_names: bool = True,
        fill_missing: bool = True,
    ) -> "InSituExperiment":
        """Transfer obs columns and obsm keys from an AnnData to per-sample AnnData objects.

        Datasets are matched using unique identifiers in the metadata and
        ``adata.obs``. Both ``.obs`` annotations and ``.obsm`` embeddings can
        be transferred.

        Args:
            adata: Source AnnData object.
            uid_column: Column in the InSituExperiment metadata that identifies
                each sample.
            uid_column_adata: Column in ``adata.obs`` that identifies each
                sample. Pass ``None`` to skip this and instead derive each
                row's sample membership directly from the uid embedded in
                ``adata.obs_names`` (a leading ``"{uid}-"`` prefix or trailing
                ``"-{uid}"`` suffix, as produced by this experiment's own
                ``build_table()``/``to_anndata()``) -- requires
                ``autodetect_obs_names=True``, since there is then no
                ``adata.obs`` column left to partition by.
            obs_columns_to_transfer: ``adata.obs`` columns to copy into each
                per-sample AnnData.
            obsm_keys_to_transfer: ``adata.obsm`` keys to copy.
            cells_layer: Cell layer to receive the transferred data.
            overwrite: If True, overwrite existing columns/keys.
            autodetect_obs_names: If True, try to recover this sample's own cell
                names from ``adata.obs_names`` by testing known conventions and
                keeping whichever recovers the most matches against this
                sample's own obs_names: no prefix/suffix; this sample's uid as a
                trailing ``"-{uid}"`` suffix (what ``build_table()``/
                ``to_anndata()`` produce via ``anndata``'s ``index_unique``); a
                leading ``"{token}-"`` prefix stripped at the first ``"-"`` (a
                legacy/external convention); or this sample's uid as a leading
                ``"{uid}-"`` prefix.
            fill_missing: If True, allow partial matches (missing cells filled
                with NaN).

        Returns:
            Self, for method chaining.
        """
        if uid_column_adata is None and not autodetect_obs_names:
            raise ValueError(
                "`uid_column_adata=None` requires `autodetect_obs_names=True`: sample "
                "membership has to be derived from the uid embedded in "
                "`adata.obs_names`, since there is no `adata.obs` column left "
                "to partition by."
            )

        # When uid_column_adata is None, recover which sample each row of
        # `adata` belongs to directly from `adata.obs_names`, once for the
        # whole table -- rather than re-testing every uid against every
        # obs_name inside the per-sample loop below, which would cost
        # O(n_samples * n_cells) instead of O(n_cells). A row matches a sample
        # if the substring immediately before or after one of its "-"
        # characters exactly equals that sample's own uid; every dash
        # position is tried (not just the first/last) since a uid may itself
        # contain internal dashes, exactly like the uid_prefix/uid_suffix
        # candidates below handle for the per-cell stripping step.
        uid_positions: dict[str, list[int]] | None = None
        if uid_column_adata is None:
            # Coerce uids to str so matching still works when the metadata uid
            # column is non-string-typed (e.g. integer sample labels); the
            # candidate substrings of obs_names below are always str.
            all_uids = {str(u) for u in self._metadata[uid_column]}
            uid_positions = {}
            for idx, name in enumerate(adata.obs_names):
                name = str(name)
                dash_positions = [i for i, c in enumerate(name) if c == '-']
                # A uid may appear as a leading "{uid}-" prefix or a trailing
                # "-{uid}" suffix, and may itself contain dashes, so every dash
                # position is tried for both. When more than one uid matches
                # (e.g. a short trailing token like "1" from a Xenium barcode
                # colliding with a sample literally named "1"), prefer the
                # longest match -- a longer uid is far less likely to be a
                # coincidental substring, which resolves the prefix/suffix
                # ambiguity toward the intended sample.
                found_uid = None
                for pos in dash_positions:
                    for candidate in (name[pos + 1:], name[:pos]):
                        if candidate in all_uids and (
                            found_uid is None or len(candidate) > len(found_uid)
                        ):
                            found_uid = candidate
                if found_uid is not None:
                    uid_positions.setdefault(found_uid, []).append(idx)
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Recovered sample membership for %d/%d cells from obs_names "
                    "(uid_column_adata=None).",
                    sum(len(v) for v in uid_positions.values()), len(adata),
                )

        for meta, xd in self.iterdata():
            celldata = _get_cell_layer(cells=xd.cells, cells_layer=cells_layer)
            current_uid = meta[uid_column]
            if uid_column_adata is None:
                subset = adata[uid_positions.get(str(current_uid), [])].copy()
            else:
                mask = adata.obs[uid_column_adata] == current_uid
                subset = adata[mask].copy()

            if len(subset) == 0:
                warnings.warn(
                    f"No matching data found in `adata` for ID '{current_uid}'. "
                    f"Skipping this dataset.",
                    UserWarning,
                    stacklevel=3,
                )
                continue

            # Handle cell name matching. `adata` may come from this experiment's own
            # build_table()/to_anndata() -- which suffix obs_names with the sample's
            # real UID via anndata's index_unique mechanism ("{cellname}-{uid}") -- from
            # an external pipeline with its own convention, or with no prefix/suffix at
            # all. Rather than guessing the convention from the shape of the first cell
            # name (which breaks on Xenium barcodes -- they contain "-" themselves), try
            # each known convention and keep whichever recovers the most matches against
            # this sample's own obs_names.
            #
            # `none` (leave names untouched) is the safety baseline: a rewriting strategy
            # is only ever applied when it *strictly* beats leaving names alone, so
            # already-correct names are never mutated. The rewriting strategies are tried
            # in order of how likely they are for InSituPy's own workflow -- `uid_suffix`
            # first, since that is exactly what build_table()/to_anndata() produce -- so
            # the common case exits after building a single candidate. A strategy that
            # matches every matchable cell (`min(n_subset, n_target)` -- the source may be
            # a QC-filtered subset of the sample, or vice versa) cannot be beaten, so the
            # search stops there. The match count is taken target-side
            # (`target_names.isin(candidate)`) so a strategy that collapses distinct cells
            # onto duplicate names cannot inflate its own score.
            if autodetect_obs_names and len(subset.obs_names) > 0:
                target_names = celldata.table.obs_names
                n_target = len(target_names)
                ceiling = min(len(subset), n_target)
                n_none = int(target_names.isin(subset.obs_names).sum())
                if n_none < ceiling:
                    uid_prefix = f"{current_uid}-"
                    uid_suffix = f"-{current_uid}"
                    # uid_prefix/uid_suffix are bound as default args (not captured)
                    # so each strategy is self-contained and lint-clean (ruff B023).
                    rewriting_strategies = [
                        ("uid_suffix", lambda n, s=uid_suffix: n.removesuffix(s)),
                        ("first_dash_split",
                         lambda n: n.split('-', 1)[1] if '-' in n else n),
                        ("uid_prefix", lambda n, p=uid_prefix: n.removeprefix(p)),
                    ]
                    best_count = n_none
                    best_index: pd.Index | None = None  # None -> keep original names
                    best_key = "none"
                    for key, rewrite in rewriting_strategies:
                        candidate = pd.Index(
                            [rewrite(str(name)) for name in subset.obs_names]
                        )
                        count = int(target_names.isin(candidate).sum())
                        if count == ceiling:  # matched everything matchable -> unbeatable
                            best_count, best_index, best_key = count, candidate, key
                            break
                        if count > best_count:  # strict > -> "none" wins ties
                            best_count, best_index, best_key = count, candidate, key
                    if best_index is not None:
                        if logger.isEnabledFor(logging.DEBUG):
                            logger.debug(
                                "Dataset '%s': recovered obs_names using '%s' strategy "
                                "(%d/%d cells matched).",
                                current_uid, best_key, best_count, n_target,
                            )
                        subset.obs_names = best_index

            # Duplicate source names: the obs assignment aligns on the index and
            # fails on duplicate labels, while the obsm path would keep the last
            # one. Keep the first occurrence so both agree.
            if not subset.obs_names.is_unique:
                dup = subset.obs_names[subset.obs_names.duplicated()].unique()
                warnings.warn(
                    f"Dataset '{current_uid}': {len(dup)} duplicate cell name(s) in the "
                    f"source table (e.g. {list(dup[:3])}); keeping the first occurrence.",
                    UserWarning,
                    stacklevel=3,
                )
                subset = subset[~subset.obs_names.duplicated(keep="first")].copy()

            # Check for cell name matches
            matching_cells = celldata.table.obs_names.isin(subset.obs_names)
            n_matching = matching_cells.sum()
            n_total = len(celldata.table)

            if n_matching == 0:
                raise ValueError(
                    f"No matching cell names found for dataset '{current_uid}'. "
                    f"Ensure cell names match between adata and InSituData."
                )

            if n_matching < n_total:
                if not fill_missing:
                    raise ValueError(
                        f"Cell name mismatch for dataset '{current_uid}': "
                        f"Only {n_matching}/{n_total} cells found. "
                        f"Set `fill_missing=True` to allow partial matches."
                    )
                else:
                    warnings.warn(
                        f"Partial match for dataset '{current_uid}': "
                        f"Only {n_matching}/{n_total} cells found. "
                        f"Missing cells will be filled with NaN.",
                        UserWarning,
                        stacklevel=3,
                    )

            # Transfer obs columns
            if obs_columns_to_transfer:
                for col in obs_columns_to_transfer:
                    if col in celldata.table.obs.columns and not overwrite:
                        raise ValueError(
                            f"Column '{col}' already exists for dataset '{current_uid}'. "
                            f"Set `overwrite=True` to overwrite."
                        )
                    celldata.table.obs[col] = subset.obs[col]

            # Transfer obsm keys
            if obsm_keys_to_transfer:
                for key in obsm_keys_to_transfer:
                    if key in celldata.table.obsm.keys() and not overwrite:
                        raise ValueError(
                            f"Key '{key}' already exists for dataset '{current_uid}'. "
                            f"Set `overwrite=True` to overwrite."
                        )

                    # Create empty array with NaN
                    n_cells_target = len(celldata.table)
                    n_features = subset.obsm[key].shape[1]
                    target_array = np.full((n_cells_target, n_features), np.nan)

                    # Fill with matching values
                    subset_index_map = {name: idx for idx, name in enumerate(subset.obs_names)}
                    for target_idx, cell_name in enumerate(celldata.table.obs_names):
                        if cell_name in subset_index_map:
                            subset_idx = subset_index_map[cell_name]
                            target_array[target_idx, :] = subset.obsm[key][subset_idx, :]

                    if np.isnan(target_array).any() and not fill_missing:
                        raise ValueError(
                            f"Cannot transfer obsm key '{key}' for dataset '{current_uid}': "
                            f"Missing values. Set `fill_missing=True`."
                        )

                    celldata.table.obsm[key] = target_array

        return self

    def import_from_anndata(
        self,
        adata: AnnData,
        uid_column: str,
        uid_column_adata: str | None,
        obs_columns_to_transfer: list[str] | None = None,
        obsm_keys_to_transfer: list[str] | None = None,
        cells_layer: str | None = None,
        overwrite: bool = False,
        autodetect_obs_names: bool = True,
        fill_missing: bool = True
    ) -> "InSituExperiment":
        """
        Import observation and observation matrix data from an AnnData object into the experiment.

        This function transfers data from an AnnData object to the InSituExperiment's
        InSituData objects. Datasets are matched using unique identifiers specified
        in the metadata and AnnData.obs. Data can be transferred from both `.obs`
        (cell-level annotations) and `.obsm` (dimensionality reductions, embeddings).

        Args:
            adata: The AnnData object from which to transfer data.
            uid_column: Column name in the InSituExperiment metadata containing
                unique identifiers for matching datasets.
            uid_column_adata: Column name in `adata.obs` containing unique
                identifiers for matching datasets. Pass `None` to skip this and
                instead derive each row's sample membership directly from the
                uid embedded in `adata.obs_names` (a leading `"{uid}-"` prefix
                or trailing `"-{uid}"` suffix, as produced by this
                experiment's own `build_table()`/`to_anndata()`) -- requires
                `autodetect_obs_names=True`, since there is then no `adata.obs`
                column left to partition by.
            obs_columns_to_transfer: List of column names in `adata.obs` to transfer.
            obsm_keys_to_transfer: List of keys in `adata.obsm` to transfer.
            cells_layer: The layer in `InSituData.cells` to which data should be added.
            overwrite: If True, overwrites existing columns/keys. Defaults to False.
            autodetect_obs_names: If True, try to recover this sample's own cell names from
                adata.obs_names by testing known conventions and keeping whichever recovers
                the most matches against this sample's own obs_names: no prefix/suffix; this
                sample's uid as a trailing "-{uid}" suffix (what build_table()/to_anndata()
                produce via anndata's index_unique); a leading "{token}-" prefix stripped at
                the first "-" (a legacy/external convention); or this sample's uid as a
                leading "{uid}-" prefix. Defaults to True.
            fill_missing: If True, allows partial matches with NaN filling. Defaults to True.

        Returns:
            InSituExperiment: Returns self to allow method chaining.
        """

        # Validate inputs
        if obs_columns_to_transfer is None and obsm_keys_to_transfer is None:
            raise ValueError(
                "Both `obs_columns_to_transfer` and `obsm_keys_to_transfer` are None. "
                "At least one must be provided."
            )

        # Validate uid_column exists in metadata
        if uid_column not in self._metadata.columns:
            raise ValueError(
                f"Column '{uid_column}' not found in metadata. "
                f"Available columns: {list(self._metadata.columns)}"
            )

        # Validate uid_column_adata exists in adata.obs (skipped when None --
        # sample membership is then derived from adata.obs_names instead)
        if uid_column_adata is not None and uid_column_adata not in adata.obs.columns:
            raise ValueError(
                f"Column '{uid_column_adata}' not found in adata.obs. "
                f"Available columns: {list(adata.obs.columns)}"
            )

        return self._transfer_to_samples(
            adata=adata,
            uid_column=uid_column,
            uid_column_adata=uid_column_adata,
            obs_columns_to_transfer=obs_columns_to_transfer,
            obsm_keys_to_transfer=obsm_keys_to_transfer,
            cells_layer=cells_layer,
            overwrite=overwrite,
            autodetect_obs_names=autodetect_obs_names,
            fill_missing=fill_missing,
        )

    def import_from_table(
        self,
        obs_columns: list[str] | None = None,
        obsm_keys: list[str] | None = None,
        cells_layer: str | None = None,
        overwrite: bool = False,
    ) -> "InSituExperiment":
        """Import data from the concatenated table back into per-sample AnnData objects.

        Transfers selected obs columns and obsm keys from :attr:`table` back to
        the individual per-sample AnnData objects. This is the reverse operation
        of :meth:`build_table`.

        .. note::
            This feature is experimental and may change in future versions.

        Args:
            obs_columns: Column names in ``table.obs`` to transfer.
            obsm_keys: Keys in ``table.obsm`` to transfer.
            cells_layer: Cell layer to read the table from and transfer data
                into. If None, the table is auto-resolved and data is written
                into the layer that table was built from.
            overwrite: If True, overwrite existing columns/keys.

        Returns:
            Self, for method chaining.

        Raises:
            ValueError: If no table has been built yet, or if both ``obs_columns``
                and ``obsm_keys`` are None.
        """

        if obs_columns is None and obsm_keys is None:
            raise ValueError(
                "Both `obs_columns` and `obsm_keys` are None. "
                "At least one must be provided."
            )

        try:
            table_path = self._get_table_path(cells_layer)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        if table_path is None or not table_path.exists():
            raise ValueError(
                "No concatenated table found. Call `build_table()` first."
            )

        # Load the full table into memory for cell matching
        table_adata = anndata.read_zarr(table_path)

        # Retrieve the build parameters (embedded in the zarr, sidecar JSON as legacy fallback)
        params = self._read_build_params(cells_layer)
        label_col = params.get("label_col", "uid")

        # With cells_layer=None the table was auto-resolved above; write back into
        # the layer it was built from, not into the main layer.
        if cells_layer is None:
            cells_layer = params.get("cells_layer")
            if not cells_layer:
                if table_path.stem == "concat":
                    # Legacy single table: keep writing into the main layer.
                    logger.debug(
                        "Legacy table 'concat.zarr' has no recorded cells_layer; "
                        "importing into the main layer."
                    )
                    cells_layer = None
                else:
                    cells_layer = table_path.stem

        if label_col not in table_adata.obs.columns:
            raise ValueError(
                f"Label column '{label_col}' not found in table.obs. "
                "The table may have been built with a different label_col."
            )

        return self._transfer_to_samples(
            adata=table_adata,
            uid_column=label_col,
            uid_column_adata=label_col,
            obs_columns_to_transfer=obs_columns,
            obsm_keys_to_transfer=obsm_keys,
            cells_layer=cells_layer,
            overwrite=overwrite,
            autodetect_obs_names=True,
            fill_missing=True,
        )

    def iterdata(self, progress: bool = False, desc: str = "Samples"):
        """
        Iterate over the metadata rows and corresponding data.

        Args:
            progress: If True, display a tqdm progress bar. Logging messages and
                Python warnings are routed through :func:`tqdm.write` so they do
                not corrupt the bar.
            desc: Label shown on the progress bar. Defaults to ``"Samples"``.

        Yields:
            tuple: A tuple containing the metadata row as a Series and the corresponding data.
        """
        it = self._metadata.iterrows()
        if not progress:
            for idx, row in it:
                yield row, self._data[idx]
            return

        bar = tqdm(it, total=len(self._metadata), desc=desc, dynamic_ncols=True)

        # Warnings and log output go via tqdm.write() instead of straight to stderr, which
        # would corrupt the bar. The redirect is reference-counted so that interleaved or
        # abandoned generators cannot leave it installed.
        with _tqdm_output_redirect():
            for idx, row in bar:
                yield row, self._data[idx]


    def _concatenate_samples(
        self,
        cells_layer: str | None = None,
        label_col: str = "uid",
        obs_keys: list[str] | str | Literal["all"] | None = "all",
        var_keys: list[str] | str | Literal["all"] | None = "all",
        obsm_keys: list[str] | str | Literal["all"] | None = "spatial",
        varm_keys: list[str] | str | Literal["all"] | None = None,
        uns_keys: list[str] | str | Literal["all"] | None = None,
        layer_keys: list[str] | str | Literal["all"] | None = None,
        metadata_keys: list[str] | str | Literal["all"] | None = "all",
        make_obs_names_unique: bool = True,
        join: Literal["inner", "outer"] = "inner",
        fill_value: float | None = None,
    ) -> anndata.AnnData:
        """Concatenate all sample AnnData objects into a single AnnData.

        Args:
            cells_layer: The layer name to extract cell data from.
            label_col: Column name in metadata to use as labels. Defaults to "uid".
            obs_keys: Keys to select from obs dataframe. ``"all"`` (default)
                keeps every column, ``None`` drops all, or pass a list/name.
            var_keys: Keys to select from var dataframe. Defaults to ``"all"``.
            obsm_keys: Keys to select from obsm dictionary. Defaults to
                ``"spatial"``.
            varm_keys: Keys to select from varm dictionary.
            uns_keys: Keys to select from uns dictionary.
            layer_keys: Keys to select from layers dictionary.
            metadata_keys: Experiment metadata columns to add to obs. ``"all"``
                (default) adds every metadata column. ``label_col`` is always
                written by the concat and is never duplicated here. A metadata
                key that collides with a retained obs column is stored under a
                ``_meta`` suffix instead of overwriting the per-cell data.
            make_obs_names_unique: If True, appends ``"-{label_col value}"`` (the
                sample's real uid, or whatever ``label_col`` resolves to) to each
                obs name via ``anndata.concat``'s own ``index_unique`` mechanism,
                matching the shape produced by ``method="concat_on_disk"``.
            join: How to join variables. ``"inner"`` keeps only shared genes;
                ``"outer"`` keeps all genes with fill values.
            fill_value: Fill value for missing genes when ``join="outer"``.
                ``None`` uses anndata's default (typically NaN). Pass ``0`` for
                sparse-friendly storage in the union table.

        Returns:
            AnnData: A concatenated AnnData object.
        """
        # Validate label_col exists in metadata and is unique across samples
        self._assert_label_col_unique(label_col)

        self._assert_cells_loaded(cells_layer)

        # Resolve and validate the metadata columns to add once, up front, so the
        # collision rename below is decided consistently across all samples.
        # ``label_col`` is always written by ``anndata.concat(label=...)`` below, so
        # it is dropped here to avoid a redundant — and potentially colliding —
        # duplicate column.
        metadata_keys_to_add: list = []
        if metadata_keys is not None:
            if metadata_keys == "all":
                metadata_keys_to_add = list(self._metadata.columns)
            else:
                metadata_keys_to_add = convert_to_list(metadata_keys)
                missing = [
                    key for key in metadata_keys_to_add
                    if key not in self._metadata.columns
                ]
                if missing:
                    raise ValueError(
                        f"Column(s) {missing} not found in metadata. "
                        f"Available columns: {list(self._metadata.columns)}"
                    )
            metadata_keys_to_add = [
                key for key in metadata_keys_to_add if key != label_col
            ]

        adatas: dict[Any, anndata.AnnData] = {}
        metas_by_label: dict[Any, Any] = {}

        for meta, xd in self.iterdata():
            celldata = _get_cell_layer(cells=xd.cells, cells_layer=cells_layer)
            adata = celldata.table

            # Filter adata
            adata = _select_anndata_elements(
                adata=adata,
                obs_keys=obs_keys,
                var_keys=var_keys,
                obsm_keys=obsm_keys,
                varm_keys=varm_keys,
                uns_keys=uns_keys,
                layer_keys=layer_keys
            )

            label = meta[label_col]
            adatas[label] = adata
            metas_by_label[label] = meta

        # Refuse selected obsm/layers/varm keys that exist in only some samples
        # (they would otherwise be silently zero-filled or dropped).
        self._assert_consistent_element_keys(
            {
                label: {
                    "obsm": list(adata.obsm.keys()),
                    "layers": list(adata.layers.keys()),
                    "varm": list(adata.varm.keys()),
                }
                for label, adata in adatas.items()
            }
        )

        # Add experiment metadata as obs columns *after* obs selection, so a
        # metadata key that collides with a retained per-cell obs column is stored
        # under a ``_meta`` suffix instead of overwriting the per-cell data. The
        # rename is decided against the union of retained obs columns (and the
        # already-assigned targets) so the column naming stays consistent across
        # all samples and the concatenation.
        if metadata_keys_to_add:
            taken: set = set().union(
                *(adata.obs.columns for adata in adatas.values())
            ) if adatas else set()
            rename_map: dict[str, str] = {}
            for key in metadata_keys_to_add:
                target = key
                if target in taken:
                    target = f"{key}_meta"
                    while target in taken:
                        target = f"{target}_meta"
                    logger.warning(
                        "Metadata column '%s' collides with an existing obs "
                        "column; storing it as '%s' to avoid overwriting "
                        "per-cell data.",
                        key, target,
                    )
                rename_map[key] = target
                taken.add(target)
            for label, adata in adatas.items():
                meta = metas_by_label[label]
                for key, target in rename_map.items():
                    adata.obs[target] = meta[key]

        concat_kwargs: dict = dict(
            axis='obs',
            join=join,
            label=label_col,
            merge="unique",
            index_unique="-" if make_obs_names_unique else None,
        )
        if fill_value is not None:
            concat_kwargs["fill_value"] = fill_value
        adata_concat = anndata.concat(adatas, **concat_kwargs)

        # Move label_col to first position in obs columns
        if label_col in adata_concat.obs.columns:
            cols = [label_col] + [col for col in adata_concat.obs.columns if col != label_col]
            adata_concat.obs = adata_concat.obs[cols]

        return adata_concat

    def _collect_gene_presence(
        self,
        cells_layer: str | None,
        label_col: str,
        union_vars: "list | np.ndarray",
    ) -> "tuple[np.ndarray, np.ndarray]":
        """Return (labels_array, presence_matrix) for the union var axis.

        Columns of the presence matrix are aligned to *union_vars*.
        Reads only var_names from each sample — does not copy X.
        """
        union_vars_str = [str(g) for g in union_vars]
        labels = []
        rows = []
        for meta, xd in self.iterdata():
            label = str(meta[label_col])
            celldata = _get_cell_layer(cells=xd.cells, cells_layer=cells_layer)
            sample_vars = set(str(v) for v in celldata.table.var_names)
            row = np.array([g in sample_vars for g in union_vars_str], dtype=bool)
            labels.append(label)
            rows.append(row)
        return np.array(labels, dtype=str), np.vstack(rows)

    def _collect_gene_presence_from_h5ads(
        self,
        cells_layer: str | None,
        label_col: str,
        union_vars: "list | np.ndarray",
    ) -> "tuple[np.ndarray, np.ndarray]":
        """Return (labels_array, presence_matrix) for the union var axis (concat_on_disk).

        Reads var_names from each per-sample h5ad using h5py — does not load X.
        """
        import h5py
        sample_paths = self._resolve_per_sample_h5ad_paths(cells_layer, label_col)
        union_vars_str = [str(g) for g in union_vars]
        labels = []
        rows = []
        for label, h5ad_path in sample_paths:
            with h5py.File(str(h5ad_path), "r") as f:
                raw = f["var"]["_index"][:]
                sample_vars = set(
                    v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in raw
                )
            row = np.array([g in sample_vars for g in union_vars_str], dtype=bool)
            labels.append(str(label))
            rows.append(row)
        return np.array(labels, dtype=str), np.vstack(rows)

    def to_anndata(
        self,
        cells_layer: str | None = None,
        label_col: str = "uid",
        obs_keys: list[str] | str | Literal["all"] | None = "all",
        var_keys: list[str] | str | Literal["all"] | None = "all",
        obsm_keys: list[str] | str | Literal["all"] | None = "spatial",
        varm_keys: list[str] | str | Literal["all"] | None = None,
        uns_keys: list[str] | str | Literal["all"] | None = None,
        layer_keys: list[str] | str | Literal["all"] | None = None,
        metadata_keys: list[str] | str | Literal["all"] | None = "all",
        make_obs_names_unique: bool = True,
    ) -> anndata.AnnData:
        """
        Concatenate all datasets into a single AnnData object.

        Args:
            cells_layer: The layer name to extract cell data from.
            label_col: Column name in metadata to use as labels. Defaults to "uid".
            obs_keys: Keys to select from obs dataframe. ``"all"`` (default)
                keeps every column, ``None`` drops all, or pass a list/name.
            var_keys: Keys to select from var dataframe. Defaults to ``"all"``.
            obsm_keys: Keys to select from obsm dictionary. Defaults to
                ``"spatial"``.
            varm_keys: Keys to select from varm dictionary.
            uns_keys: Keys to select from uns dictionary.
            layer_keys: Keys to select from layers dictionary.
            metadata_keys: Experiment metadata columns to add to obs. Can be a
                list of column names, a single column name, or ``"all"`` (default)
                for all columns. A metadata key that collides with a retained obs
                column is stored under a ``_meta`` suffix instead of overwriting it.
            make_obs_names_unique: If True, appends ``"-{label_col value}"`` (the
                sample's real uid) to each obs name. Defaults to True.

        Returns:
            AnnData: A concatenated AnnData object.

        Raises:
            ValueError: If a selected ``obsm``/``layers``/``varm`` key exists
                in only some samples. Compute it for every sample or leave it
                out of the selection.
        """
        return self._concatenate_samples(
            cells_layer=cells_layer,
            label_col=label_col,
            obs_keys=obs_keys,
            var_keys=var_keys,
            obsm_keys=obsm_keys,
            varm_keys=varm_keys,
            uns_keys=uns_keys,
            layer_keys=layer_keys,
            metadata_keys=metadata_keys,
            make_obs_names_unique=make_obs_names_unique,
            join="inner",
        )

    # ── Table (cross-sample concatenated AnnData) ─────────────────────────────

    def _get_table_path(self, cells_layer: str | None = None) -> Path | None:
        """Return the path to the per-layer zarr table, or None if no experiment path is set.

        When *cells_layer* is given, returns ``tables/{cells_layer}.zarr``.
        When *cells_layer* is ``None``, scans ``tables/`` for ``*.zarr`` directories:

        - Exactly one found → returns it (auto-resolve).
        - Zero found → falls back to the legacy ``concat.zarr`` if present, otherwise
          returns a ``tables/main.zarr`` placeholder so callers can check existence.
        - More than one found → raises :exc:`ValueError` asking for an explicit layer.
        """
        if self.path is None:
            return None
        if cells_layer is not None:
            return Path(self.path) / "tables" / f"{cells_layer}.zarr"
        # Auto-resolve when cells_layer is None
        tables_dir = Path(self.path) / "tables"
        if not tables_dir.exists():
            return tables_dir / "main.zarr"
        candidates = [
            p for p in tables_dir.iterdir()
            if p.suffix == ".zarr" and p.is_dir() and p.name != "concat.zarr"
        ]
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) == 0:
            legacy = tables_dir / "concat.zarr"
            return legacy if legacy.exists() else tables_dir / "main.zarr"
        raise ValueError(
            f"Multiple tables found in '{tables_dir}': "
            f"{sorted(p.name for p in candidates)}. "
            "Pass cells_layer= explicitly to select one."
        )

    def _get_build_params_path(self, cells_layer: str | None = None) -> Path | None:
        """Return the path to the per-layer sidecar JSON, or None if no experiment path.

        Mirrors :meth:`_get_table_path`: when *cells_layer* is given returns
        ``tables/{cells_layer}.json``; otherwise derives the stem from the resolved
        table path.
        """
        if self.path is None:
            return None
        if cells_layer is not None:
            return Path(self.path) / "tables" / f"{cells_layer}.json"
        table_path = self._get_table_path()
        if table_path is not None:
            return table_path.with_suffix(".json")
        return Path(self.path) / "tables" / "build_params.json"

    def _read_build_params_from_zarr(self, cells_layer: str | None) -> dict | None:
        """Return the build_params dict embedded in the table's zarr uns, or None.

        Returns None for legacy stores that predate embedded build params, or if the
        entry cannot be read — callers then fall back to the legacy sidecar JSON.
        """
        try:
            table_path = self._get_table_path(cells_layer)
        except ValueError:
            return None
        if table_path is None or not table_path.exists():
            return None
        try:
            import zarr as _zarr
            from anndata.io import read_elem
            z = _zarr.open_group(str(table_path), mode="r")
            uns = z.get("uns")
            if uns is None or "_insitupy_build_params" not in uns:
                return None
            params = read_elem(uns["_insitupy_build_params"])
            return {str(k): v for k, v in dict(params).items()}
        except Exception:
            return None

    def _read_build_params(self, cells_layer: str | None = None) -> dict:
        """Read build parameters embedded in the table's zarr uns, with sensible defaults.

        Build params are stored inside the table's zarr store under
        ``uns["_insitupy_build_params"]`` (written by :meth:`build_table`). Falls back to
        the legacy per-layer sidecar ``tables/{cells_layer}.json`` and the older shared
        ``tables/build_params.json`` for tables built before params were embedded.

        Returns:
            dict with at least a ``label_col`` key.
        """
        # Primary: read from the zarr uns (single source of truth).
        params = self._read_build_params_from_zarr(cells_layer)
        if params is not None:
            return params
        # Legacy fallback: per-layer sidecar JSON written by older versions.
        params_path = self._get_build_params_path(cells_layer)
        if params_path is not None and params_path.exists():
            return read_json(params_path)
        # Legacy fallback: shared build_params.json from even earlier versions.
        if self.path is not None:
            legacy = Path(self.path) / "tables" / "build_params.json"
            if legacy.exists():
                return read_json(legacy)
        return {"label_col": "uid"}

    def _table_status(self, cells_layer: str | None) -> str:
        """Return a membership-freshness string for the built table.

        Returns one of: 'matches current samples', 'samples changed — rebuild',
        or 'unknown' (for legacy tables or on any read error).
        """
        try:
            accessor = TableAccessor(self)
            meta = accessor._read_presence_meta(cells_layer)
            if meta is None:
                return "unknown"
            _version, labels, _presence = meta
            label_col = self._read_build_params(cells_layer).get("label_col", "uid")
            if label_col not in self._metadata.columns:
                return "unknown"
            built = set(str(l) for l in labels)
            current = set(str(v) for v in self._metadata[label_col].values)
            if self.is_view:
                return "matches current samples" if current <= built else "samples changed — rebuild"
            return "matches current samples" if built == current else "samples changed — rebuild"
        except Exception:
            return "unknown"

    def _latest_cells_save_dir(self, xd: "InSituData", *, label: str | None = None) -> Path:
        """Return the committed cells save directory for *xd*.

        Locates ``<xd path>/cells`` and returns the directory the project's
        ``.ispy`` pointer names (newest-by-name only for stores without a
        pointer).  Shared by :meth:`_resolve_cell_layer_from_disk` and
        :meth:`_resolve_per_sample_h5ad_paths`; callers read the
        ``.multicelldata`` sidecar inside the returned directory as needed.

        Args:
            xd: Dataset whose saved cells directory should be located.
            label: Optional dataset identifier (e.g. a uid) interpolated into
                error messages to keep them actionable.

        Returns:
            Path: The committed timestamped directory under ``cells/``.

        Raises:
            ValueError: If *xd* has no save path, no ``cells`` directory, or no
                saved cells timestamp directory.
        """
        desc = f" for dataset '{label}'" if label is not None else ""
        if xd._path is None:
            raise ValueError(
                f"Cannot locate saved cells{desc}: dataset has no save path. "
                "Save the dataset(s) to disk (e.g. via saveas()) first."
            )
        cells_dir = xd._path / "cells"
        if not cells_dir.exists():
            raise ValueError(
                f"No cells directory found{desc} at '{cells_dir}'. "
                "Ensure the dataset has been saved with cell data."
            )
        committed = resolve_committed_dir(xd._path, "cells")
        if committed is None:
            raise ValueError(f"No saved cells found{desc} in '{cells_dir}'.")
        return committed

    def _resolve_per_sample_h5ad_paths(
        self,
        cells_layer: str | None = None,
        label_col: str = "uid",
    ) -> list[tuple]:
        """Resolve on-disk h5ad paths for each sample.

        Args:
            cells_layer: Cell layer key. ``None`` uses the main layer.
            label_col: Metadata column whose value is used as the sample label.

        Returns:
            List of ``(label_value, h5ad_path)`` pairs, one per sample.

        Raises:
            ValueError: If any dataset has no save path, has no saved cells
                directory, or if the h5ad file cannot be located.
        """
        results = []
        for meta, xd in self.iterdata():
            uid = meta["uid"]
            label_value = meta[label_col]

            most_recent = self._latest_cells_save_dir(xd, label=uid)

            # Determine the layer directory name
            if cells_layer is None:
                mc_meta = read_json(most_recent / ".multicelldata")
                layer_key = mc_meta["key_main"]
            else:
                layer_key = cells_layer

            h5ad_path = most_recent / layer_key / "table.h5ad"
            if not h5ad_path.exists():
                raise ValueError(
                    f"h5ad file not found for dataset '{uid}': '{h5ad_path}'. "
                    "Ensure the dataset has been saved."
                )

            results.append((label_value, h5ad_path))

        return results

    def _concat_samples_on_disk(
        self,
        output_path: Path,
        cells_layer: str | None = None,
        label_col: str = "uid",
        join: Literal["inner", "outer"] = "outer",
        make_obs_names_unique: bool = True,
    ) -> None:
        """Concatenate per-sample h5ad files on disk without loading all into RAM.

        Uses :func:`anndata.experimental.concat_on_disk` to stream each
        sample's h5ad directly to the output zarr store.

        .. note::
            Requires all datasets to have been saved to disk (i.e. each
            :class:`~insitupy._core.data.InSituData` must have a ``_path``).
            Obs/var key filtering and experiment-metadata columns are not
            supported in this mode.

        Args:
            output_path: Destination zarr path.
            cells_layer: Cell layer to use. ``None`` selects the main layer.
            label_col: Metadata column used as sample identifier label.
            join: Variable join strategy. Defaults to ``"outer"`` (union) for
                the internal union store written by :meth:`build_table`.
            make_obs_names_unique: If True, append label value to obs names
                using a ``"-"`` separator (``anndata``'s ``index_unique`` is
                hardcoded to append, not prepend).

        Raises:
            ValueError: If *label_col* is missing/non-unique, or any dataset
                cannot be located on disk.
        """
        self._assert_label_col_unique(label_col)

        from anndata.experimental import concat_on_disk

        sample_paths = self._resolve_per_sample_h5ad_paths(
            cells_layer=cells_layer,
            label_col=label_col,
        )

        # Build ordered mapping: {label_value → h5ad_path}
        in_files: dict[str, Path] = {label: path for label, path in sample_paths}

        index_unique = "-" if make_obs_names_unique else None

        # Refuse obsm/layers/varm keys present in only some samples. Only key
        # names are read from the h5ad files, no X.
        import h5py
        keys_by_label: dict = {}
        for label, path in in_files.items():
            with h5py.File(str(path), "r") as f:
                keys_by_label[label] = {
                    element: list(f[element].keys()) if element in f else []
                    for element in ("obsm", "layers", "varm")
                }
        self._assert_consistent_element_keys(keys_by_label, on_disk=True)

        # When in_files is a Mapping, the dict keys serve as the label values;
        # passing keys= separately would be redundant and raises TypeError.
        # fill_value=0 so genes a sample did not measure are 0 (like in_memory)
        # instead of NaN; the gene-presence record says what was measured.
        concat_on_disk(
            in_files=in_files,
            out_file=output_path,
            join=join,
            label=label_col,
            index_unique=index_unique,
            merge="unique",
            fill_value=0,
        )

        logger.info(
            "Built concatenated table (concat_on_disk) at '%s'.", output_path
        )

    @property
    def table(self) -> "TableAccessor":
        """Dict-like accessor for per-cells-layer concatenated tables.

        Use bracket notation to load the AnnData for a specific layer::

            exp.table["main"]    # AnnData for the "main" segmentation
            exp.table["proseg"]  # AnnData for the "proseg" segmentation
            exp.table.keys()     # list available layer names

        Call :meth:`build_table` first to create a table.

        .. note::
            This feature is experimental and may change in future versions.
        """
        return TableAccessor(self)

    def _resolve_cell_layer_from_disk(self, xd: "InSituData") -> str:
        """Return the main cell layer name for *xd* by reading .multicelldata from disk.

        Used by ``build_table(method='concat_on_disk')`` to resolve
        ``cells_layer=None`` without requiring cells to be in memory.

        Raises:
            ValueError: If *xd* has no save path or no saved cells directory.
        """
        most_recent = self._latest_cells_save_dir(xd)
        mc_meta = read_json(most_recent / ".multicelldata")
        return mc_meta["key_main"]

    def _assert_label_col_unique(self, label_col: str) -> None:
        """Validate that *label_col* exists and is unique across all samples.

        Both ``_concatenate_samples`` and ``_concat_samples_on_disk`` key their
        per-sample lookup (``dict[label_value] = ...``) by this column's value —
        it is also what ``anndata.concat``'s/``concat_on_disk``'s own
        ``index_unique`` mechanism appends to disambiguate obs_names. A
        duplicate value causes one sample to silently overwrite another's dict
        entry, dropping it from the concatenated result with no error.

        Raises:
            ValueError: If *label_col* is missing, or has duplicate values.
        """
        if label_col not in self._metadata.columns:
            raise ValueError(
                f"Column '{label_col}' not found in metadata. "
                f"Available columns: {list(self._metadata.columns)}"
            )
        labels = self._metadata[label_col]
        if not labels.is_unique:
            dup_values = sorted(labels[labels.duplicated(keep=False)].unique().tolist())
            raise ValueError(
                f"label_col='{label_col}' has duplicate value(s) across samples: "
                f"{dup_values}. Concatenation keys each sample by this value, so a "
                f"duplicate silently drops all but one same-labeled sample from the "
                f"result instead of raising. Pass a label_col that is unique per "
                f"sample (the default, 'uid', always is unless samples were merged "
                f"without re-keying)."
            )

    @staticmethod
    def _assert_consistent_element_keys(keys_by_label: dict, on_disk: bool = False) -> None:
        """Raise if an obsm/layers/varm key is present in only some samples.

        Args:
            keys_by_label: ``{sample_label: {"obsm": [keys], "layers": [keys],
                "varm": [keys]}}``.
            on_disk: True for ``concat_on_disk``, which cannot select keys; the
                error then suggests removing the key or using ``in_memory``.

        Raises:
            ValueError: If any key is missing from at least one sample.
        """
        problems = []
        for element in ("obsm", "layers", "varm"):
            union: set = set()
            for per_element in keys_by_label.values():
                union |= set(per_element.get(element, ()))
            for key in sorted(union):
                missing = [
                    str(label)
                    for label, per_element in keys_by_label.items()
                    if key not in per_element.get(element, ())
                ]
                if missing:
                    problems.append(
                        f"{element}['{key}'] is missing in sample(s) {missing}"
                    )
        if problems:
            if on_disk:
                hint = (
                    "Compute it for every sample, delete it from the samples that "
                    "have it, or use method='in_memory' and leave it out of "
                    "obsm_keys/layer_keys/varm_keys (concat_on_disk cannot select keys)."
                )
            else:
                hint = (
                    "Compute it for every sample or leave it out of "
                    "obsm_keys/layer_keys/varm_keys."
                )
            raise ValueError(
                "Cannot concatenate samples: "
                + "; ".join(problems)
                + ". A key present in only some samples cannot be concatenated "
                "(it would be silently zero-filled or dropped). " + hint
            )

    def _assert_cells_loaded(self, cells_layer: str | None) -> None:
        """Raise a clear ValueError if any dataset is missing *cells_layer*.

        Args:
            cells_layer: Layer name to check, or None to check for any loaded layer.
        """
        missing = []
        for i, (meta, xd) in enumerate(self.iterdata()):
            keys = xd.cells.keys()
            if cells_layer is None:
                if xd.cells.main_key is None:
                    missing.append((i, meta.get("uid", i)))
            else:
                if cells_layer not in keys:
                    missing.append((i, meta.get("uid", i)))
        if missing:
            if cells_layer is None:
                hint = "Call load_cells() on the experiment to load cells into memory first."
            else:
                hint = (
                    f"Layer '{cells_layer}' is missing for the listed dataset(s). "
                    f"If this segmentation has not been imported yet, use "
                    f"xd.cells.add_celldata() for each affected sample. "
                    f"If it exists on disk but is not loaded, call "
                    f"load_cells(cells_layer='{cells_layer}') first."
                )
            raise ValueError(
                f"Cells layer '{cells_layer}' not found for {len(missing)} dataset(s) "
                f"(index/uid: {missing}). {hint}"
            )

    @staticmethod
    def _atomic_replace_dir(staging: Path, destination: Path, *, what: str = "write") -> None:
        """Atomically replace directory *destination* with *staging*.

        Thin delegate to :func:`insitupy._io.files.atomic_replace_dir`, kept so the
        table build can call it through the class.
        """
        atomic_replace_dir(staging, destination, what=what)

    def build_table(
        self,
        cells_layer: str | None = None,
        label_col: str = "uid",
        obs_keys: list[str] | str | Literal["all"] | None = "all",
        var_keys: list[str] | str | Literal["all"] | None = "all",
        obsm_keys: list[str] | str | Literal["all"] | None = "spatial",
        varm_keys: list[str] | str | Literal["all"] | None = None,
        uns_keys: list[str] | str | Literal["all"] | None = None,
        layer_keys: list[str] | str | Literal["all"] | None = None,
        metadata_keys: list[str] | str | Literal["all"] | None = "all",
        make_obs_names_unique: bool = True,
        min_shared_genes: int | None = None,
        overwrite: bool = False,
        method: Literal["in_memory", "concat_on_disk"] = "in_memory",
    ) -> None:
        """Build a zarr-backed concatenated AnnData across all samples.

        Concatenates all per-sample AnnData objects and writes the result to
        ``{experiment_path}/tables/{cells_layer}.zarr``. After building, access
        the result via :attr:`table`.

        The on-disk store always holds the **union** (outer) gene axis with
        ``fill_value=0``. A gene-presence record (``uns["_insitupy_gene_presence"]``)
        is written alongside the data so that accessors can reconstruct the correct
        **inner** gene set per request:

        - ``exp.table[layer]`` returns the inner join over **all** built datasets.
        - ``view.table[layer]`` returns the inner join over only the **view's**
          datasets — correctly recovering genes shared by the subset but absent
          from the full experiment.

        Because all returned values come from the inner-over-covered set, no
        fill values are ever surfaced through ``.table``.

        .. note::
            The zeros stored for genes a sample did not measure are storage
            placeholders, not measurements. The presence record, not the value,
            says whether a gene was measured. Always read the table through
            :attr:`table` and not from the raw zarr store.

        .. note::
            This feature is experimental and may change in future versions.
            The ``join`` parameter has been removed; storage is always the union
            (inner) result follows from the presence record.

        .. note::
            Storing the union grows the zarr when per-sample gene panels differ.
            For identical panels, union == inner (no extra storage).

        Args:
            cells_layer: Cell layer to extract from each sample.
            label_col: Metadata column used as the sample identifier label.
                Defaults to ``"uid"``.
            obs_keys: Obs columns to retain (``in_memory`` only). Defaults to
                ``"all"`` (keep every column); ``None`` drops all.
            var_keys: Var columns to retain (``in_memory`` only). Defaults to
                ``"all"``.
            obsm_keys: Obsm keys to retain (``in_memory`` only). Defaults to
                ``"spatial"``.
            varm_keys: Varm keys to retain (``in_memory`` only).
            uns_keys: Uns keys to retain (``in_memory`` only).
            layer_keys: Layer keys to retain (``in_memory`` only).
            metadata_keys: Experiment metadata columns to add to obs
                (``in_memory`` only). Defaults to ``"all"``. A metadata key that
                collides with a retained obs column is stored under a ``_meta``
                suffix instead of overwriting the per-cell data.
            make_obs_names_unique: Append the sample's ``label_col`` value
                (e.g. its uid) to obs names to guarantee uniqueness across
                samples. Both ``method`` values now produce the same
                ``"{cellname}-{label_col value}"`` shape.
            min_shared_genes: Warn when fewer than this many genes are shared
                by all datasets (inner join over all).
            overwrite: If True, overwrite an existing table.
            method: Concatenation strategy. ``"in_memory"`` (default) or
                ``"concat_on_disk"`` for memory-efficient on-disk streaming.

        Raises:
            ValueError: If the experiment has no save path, or if
                ``method="concat_on_disk"`` is used with unsupported filter
                arguments.
            FileExistsError: If a table already exists and ``overwrite=False``.
            ValueError: Also raised if a selected ``obsm``/``layers``/``varm``
                key exists in only some samples (``concat_on_disk`` checks all
                keys). Compute it for every sample or leave it out of the
                selection.
        """

        if self.path is None:
            raise ValueError(
                "Cannot build table: experiment has no save path. "
                "Call `saveas()` first to give the experiment a path."
            )

        # concat_on_disk never touches in-memory cells; in_memory does.
        if method != "concat_on_disk":
            self._assert_cells_loaded(cells_layer)

        # Validate concat_on_disk restrictions. This streaming path keeps every
        # element verbatim, so the per-element defaults ("all" / "spatial") are
        # consistent with what it produces and are treated as "no filter
        # requested". Only an explicit non-default filter — which the path cannot
        # honor — is rejected.
        if method == "concat_on_disk":
            unsupported = {
                "obs_keys": obs_keys if obs_keys != "all" else None,
                "var_keys": var_keys if var_keys != "all" else None,
                "obsm_keys": obsm_keys if obsm_keys != "spatial" else None,
                "varm_keys": varm_keys,
                "uns_keys": uns_keys,
                "layer_keys": layer_keys,
                "metadata_keys": metadata_keys if metadata_keys != "all" else None,
            }
            active = [k for k, v in unsupported.items() if v is not None]
            if active:
                raise ValueError(
                    f"method='concat_on_disk' does not support these arguments: "
                    f"{active}. Use method='in_memory' to apply filtering."
                )

        # Resolve cells_layer=None to the actual layer key so the output filename
        # is always explicit (e.g. "main" rather than the ambiguous None).
        # concat_on_disk reads from .multicelldata on disk; in_memory reads cells in memory.
        if cells_layer is None:
            if method == "concat_on_disk":
                cells_layer = self._resolve_cell_layer_from_disk(
                    next(self.iterdata())[1]
                )
            else:
                _, cells_layer = _get_cell_layer(
                    next(self.iterdata())[1].cells, cells_layer=None, return_layer_name=True
                )

        output_path = self._get_table_path(cells_layer)
        # Defer deleting any existing table to the atomic swap below, so an
        # interrupted or failing build never destroys the previous table; here we
        # only enforce the overwrite flag.
        if output_path.exists() and not overwrite:
            raise FileExistsError(
                f"The output file already exists at {output_path}. To overwrite "
                "it, please set the `overwrite` parameter to True."
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Build into a staging directory and atomically swap it into place once
        # complete, so the previous table survives a failed or partial build.
        staging_path = output_path.parent / (output_path.name + ".__ispy_tmp__")
        check_overwrite_and_remove_if_true(staging_path, overwrite=True)

        build_params = {
            "label_col": label_col,
            "method": method,
            "cells_layer": cells_layer,
            "make_obs_names_unique": make_obs_names_unique,
        }

        if method == "in_memory":
            # Always store the union (outer) so views can recover subset-shared genes.
            # X holds fill_value=0 for genes a dataset did not measure;
            # only .table[...] (inner-over-covered) returns analysis-safe values.
            adata = self._concatenate_samples(
                cells_layer=cells_layer,
                label_col=label_col,
                obs_keys=obs_keys,
                var_keys=var_keys,
                obsm_keys=obsm_keys,
                varm_keys=varm_keys,
                uns_keys=uns_keys,
                layer_keys=layer_keys,
                metadata_keys=metadata_keys,
                make_obs_names_unique=make_obs_names_unique,
                join="outer",
                fill_value=0,
            )
            union_vars = list(adata.var_names)
            presence_labels, presence_matrix = self._collect_gene_presence(
                cells_layer, label_col, union_vars
            )
            adata.uns["_insitupy_table_format_version"] = _TABLE_FORMAT_VERSION
            adata.uns["_insitupy_gene_presence"] = presence_matrix
            adata.uns["_insitupy_presence_labels"] = presence_labels
            adata.uns["_insitupy_build_params"] = build_params
            try:
                adata.write_zarr(staging_path)
            except Exception:
                shutil.rmtree(staging_path, ignore_errors=True)
                raise
            self._atomic_replace_dir(staging_path, output_path, what="build_table")
            logger.info(
                "Built concatenated table at '%s' (%d cells, %d genes in union).",
                output_path,
                adata.n_obs,
                adata.n_vars,
            )

        elif method == "concat_on_disk":
            import zarr as _zarr
            from anndata.io import write_elem as _write_elem
            # Stream-concat into the staging store, then stamp the presence uns
            # before the atomic swap. A crash leaves only the staging dir, which
            # keys()/auto-resolve ignore (its suffix is not ".zarr").
            try:
                self._concat_samples_on_disk(
                    output_path=staging_path,
                    cells_layer=cells_layer,
                    label_col=label_col,
                    join="outer",
                    make_obs_names_unique=make_obs_names_unique,
                )
                # Read union var names from the staging store (no X loaded).
                z_tmp = _zarr.open_group(str(staging_path), mode="r")
                union_vars = [str(g) for g in z_tmp["var"]["_index"][:]]
                del z_tmp  # release the read handle before mutating the store

                presence_labels, presence_matrix = self._collect_gene_presence_from_h5ads(
                    cells_layer, label_col, union_vars
                )
                # Remove consolidated metadata so we can write new uns entries
                zmeta = staging_path / ".zmetadata"
                if zmeta.exists():
                    zmeta.unlink()
                z_write = _zarr.open_group(str(staging_path), mode="a")
                uns_grp = z_write.require_group("uns")
                _write_elem(uns_grp, "_insitupy_table_format_version", np.int32(_TABLE_FORMAT_VERSION))
                _write_elem(uns_grp, "_insitupy_gene_presence", presence_matrix)
                _write_elem(uns_grp, "_insitupy_presence_labels", presence_labels)
                _write_elem(uns_grp, "_insitupy_build_params", build_params)
                _zarr.consolidate_metadata(str(staging_path))
                del uns_grp, z_write  # release write handles before the swap
            except Exception:
                shutil.rmtree(staging_path, ignore_errors=True)
                raise

            self._atomic_replace_dir(staging_path, output_path, what="build_table")

            logger.info(
                "Built concatenated table (concat_on_disk) at '%s' (%d genes in union).",
                output_path,
                len(union_vars),
            )

        else:
            raise ValueError(
                f"Unknown method '{method}'. Choose 'in_memory' or 'concat_on_disk'."
            )

        # Warn if fewer than min_shared_genes genes are shared by all datasets
        if min_shared_genes is not None:
            n_inner = int(presence_matrix.all(axis=0).sum())
            if n_inner < min_shared_genes:
                warnings.warn(
                    f"Only {n_inner} genes shared by all datasets "
                    f"(threshold: {min_shared_genes}).",
                    UserWarning,
                    stacklevel=2,
                )

    def load_all(self,
                 skip: str | None = None,
                 ):
        """
        Load all data modalities for all datasets.

        Args:
            skip (Optional[str], optional): A modality to skip during loading. Defaults to None.
        """

        summary = _StaleNucleusMapSummary()
        for xd in tqdm(self._data):
            with summary.watch():
                # InSituData.load_all keeps missing modalities quiet
                try:
                    xd.load_all(skip=skip)
                except ModalityNotFoundError as err:
                    logger.warning(str(err))
        summary.emit()

    def load_annotations(self):
        """Load annotations for all datasets (samples without annotations are skipped quietly)."""
        for xd in tqdm(self._data):
            xd.load_annotations(_quiet_missing=True)

    def load_cells(self,
                   keys: str | list[str] | None = None,
                   boundaries: bool = True):
        """Load cells for all datasets.

        A selective load (``keys`` or ``boundaries=False``) is much cheaper but is marked as
        partial: ``save()``, ``saveas()`` and ``save_cells()`` of the experiment then raise
        ``ValueError`` until ``load_cells()`` is called again without arguments. To load
        everything else but cells selectively, call ``load_all(skip="cells")`` followed by
        ``load_cells(keys=..., boundaries=False)``.

        Args:
            keys: Cell layer key(s) to load in every dataset. ``None`` loads all layers.
                Must include each dataset's saved main layer.
            boundaries: If ``False``, skip the segmentation boundaries (and the nucleus-map
                check). Defaults to ``True``.
        """
        summary = _StaleNucleusMapSummary()
        for xd in tqdm(self._data):
            with summary.watch():
                xd.load_cells(keys=keys, boundaries=boundaries, _quiet_missing=True)
        summary.emit()

    def _raise_if_cells_partial(self, method: str) -> None:
        """Refuse to write when any dataset holds selectively loaded cells.

        Checked for the whole experiment up front, so that no dataset is written (and no
        path assigned) before the refusal.

        Raises:
            ValueError: Naming the affected datasets.
        """
        partial = [
            (i, xd) for i, xd in enumerate(self._data)
            if getattr(getattr(xd, "_cells", None), "is_partial", False)
        ]
        if partial:
            names = ", ".join(f"{i} ({xd.uid})" for i, xd in partial[:5])
            more = f" and {len(partial) - 5} more" if len(partial) > 5 else ""
            raise ValueError(
                f"Cannot {method}: cells of {len(partial)} dataset(s) were loaded partially "
                f"(load_cells(keys=..., boundaries=False)): {names}{more}. Saving would drop the "
                "rest of their cell data on disk. Call load_cells() without arguments to load "
                "everything first."
            )

    def load_images(self,
                    names: Literal["all", "nuclei"] | str = "all",
                    overwrite: bool = False,
                    verbose: bool = False
                    ):
        """Load images for all datasets."""

        for xd in tqdm(self._data):
            xd.load_images(
                names=names,
                overwrite=overwrite,
                verbose=verbose,
                _quiet_missing=True,
                )

    def load_regions(self):
        """Load regions for all datasets (samples without regions are skipped quietly)."""
        for xd in tqdm(self._data):
            xd.load_regions(_quiet_missing=True)

    def load_units(self):
        """Load spatial units (e.g. Visium HD bins) for all datasets (samples without units are skipped quietly)."""
        for xd in tqdm(self._data):
            xd.load_units(_quiet_missing=True)

    def load_transcripts(self):
        """Load transcripts for all datasets."""
        for xd in tqdm(self._data):
            xd.load_transcripts(_quiet_missing=True)

    @with_insitupy_style
    def plot_embedding(
        self,
        basis: str,
        cells_layer: str | None = None,
        color: str | None = None,
        title_column: str | None = None,
        title_size: int = 24,
        max_cols: int = 4,
        figsize: tuple[int, int] = (8,6),
        savepath: str | os.PathLike | Path | None = None,
        save_only: bool = False,
        show: bool = True,
        fig: Figure | None = None,
        dpi_save: int = 300,
        **kwargs
        ):
        """Create a plot with embeddings of all datasets as subplots."""

        from insitupy.plotting.save import save_and_show_figure

        num_datasets = len(self._data)
        n_plots, n_rows, max_cols = get_nrows_maxcols(len(self._data), max_cols)
        fig, axes = plt.subplots(n_rows, max_cols, figsize=(figsize[0]*max_cols, figsize[1]*n_rows))
        if n_plots > 1:
            axes = axes.ravel()

        # make sure title_columns is a list
        if title_column is not None:
            title_columns = self._metadata[title_column].tolist()
        else:
            title_columns = [f"Sample {idx + 1}" for idx in range(len(self))]

        for idx, (metadata_row, dataset) in enumerate(self.iterdata()):
            ax = axes[idx] if num_datasets > 1 else axes

            # Get data from MultiCellData
            celldata = _get_cell_layer(cells=dataset.cells, cells_layer=cells_layer)
            adata = celldata.table

            # plot UMAP and add to axis
            sc.pl.embedding(
                adata=adata,
                basis=basis,
                color=color,
                ax=ax,
                show=False,
                **kwargs
            )

            ax.set_title(title_columns[idx],
                         fontdict={"fontsize": title_size},
                         pad=10
                         )

        remove_empty_subplots(axes, n_plots, n_rows, max_cols)
        if show:
            save_and_show_figure(savepath=savepath, fig=fig, save_only=save_only, dpi_save=dpi_save, tight=True)
        else:
            return fig, axes


    @with_insitupy_style
    def plot_umaps(
        self,
        cells_layer: str | None = None,
        color: str | None = None,
        title_column: str | None = None,
        title_size: int = 20,
        max_cols: int = 4,
        figsize: tuple[int, int] = (8, 6),
        savepath: str | os.PathLike | Path | None = None,
        save_only: bool = False,
        show: bool = True,
        fig: Figure | None = None,
        dpi_save: int = 300,
        **kwargs
    ):
        """Create a plot with UMAPs of all datasets as subplots."""
        return self.plot_embedding(
            basis='X_umap',
            cells_layer=cells_layer,
            color=color,
            title_column=title_column,
            title_size=title_size,
            max_cols=max_cols,
            figsize=figsize,
            savepath=savepath,
            save_only=save_only,
            show=show,
            fig=fig,
            dpi_save=dpi_save,
            **kwargs
        )

    def query(self, criteria):
        """Query the experiment based on metadata criteria.

        Args:
            criteria (dict or str):
                - A dictionary where keys are column names and values are lists of categories to select.
                - A string expression to evaluate using pandas.DataFrame.query().

        Returns:
            InSituExperimentView: A linked view containing the selected subset (see
            :meth:`__getitem__`). Call ``.copy()`` on the result for an independent copy.
        """
        if isinstance(criteria, dict):
            mask = pd.Series([True] * len(self._metadata), index=self._metadata.index)
            for column, values in criteria.items():
                values = convert_to_list(values)
                if column in self._metadata.columns:
                    mask &= self._metadata[column].isin(values)
                else:
                    raise KeyError(f"Column '{column}' not found in metadata.")
            return self[mask]

        elif isinstance(criteria, str):
            try:
                result_df = self._metadata.query(criteria)
                return self[result_df.index]
            except Exception as e:
                raise ValueError(f"Failed to evaluate query expression: {e}")

        else:
            raise TypeError("Criteria must be either a dictionary or a string.")



    def remove_history(self):
        """Remove history from all datasets."""
        for xd in tqdm(self._data):
            xd.remove_history(verbose=False)

    def reload(
        self,
        skip: list | None = None,
        verbose: bool = True,
    ):
        """Reload all datasets and experiment-level files from disk.

        Calls :meth:`~insitupy._core.data.InSituData.reload` on every child
        dataset, then re-reads ``metadata.csv``, ``colors.json``, and
        ``filters.json`` from the experiment's save path.  Useful after a
        :meth:`save` call to replace in-memory data with fresh on-disk state.

        Args:
            skip: Modality name(s) forwarded to each dataset's
                :meth:`~insitupy._core.data.InSituData.reload` (e.g.
                ``["images"]``).  Defaults to ``None``.
            verbose: If ``True``, log progress.  Defaults to ``True``.

        Raises:
            ValueError: If no experiment save path is set.
        """

        if self.path is None:
            raise ValueError(
                "No save path available. Cannot reload without a save path. "
                "Save the experiment with `saveas()` first."
            )

        path = Path(self.path)

        # Collect the union of loaded modalities across all datasets for the summary log
        if verbose:
            all_modalities: set = set()
            for xd in self._data:
                all_modalities.update(xd.get_loaded_modalities())
            skip_set = set(skip) if skip else set()
            active_modalities = [m for m in all_modalities if m not in skip_set]
            logger.info(
                "Reloading %d dataset(s) [modalities: %s]...",
                len(self._data),
                ", ".join(active_modalities) if active_modalities else "none",
            )

        # Reload each child dataset (suppress per-dataset messages to keep progress bar clean)
        for xd in tqdm(self._data):
            xd.reload(skip=skip, verbose=False)

        # Reload experiment metadata (Parquet canonical or legacy CSV).
        if (path / _METADATA_PARQUET_FILENAME).exists() or (path / "metadata.csv").exists():
            self._metadata = self._read_metadata_with_schema(path)
            if verbose:
                logger.info("Reloaded metadata, colors, and filters from disk.")

        # Reload colors
        colors_path = path / "colors.json"
        if colors_path.exists():
            with open(colors_path) as f:
                raw_colors = json.load(f)
            self._colors = self._normalize_colors_store(raw_colors, self._default_color_layer())
        else:
            self._colors = {}

        # Reload filters
        self._filters = {}
        self._composites = {}
        self._applied_filters = []
        filters_path = path / "filters.json"
        if filters_path.exists():
            try:
                with open(filters_path) as f:
                    filters_payload = json.load(f)
                version = filters_payload.get("version", None)
                filters = filters_payload.get("filters", None)
                if version not in _SUPPORTED_FILTER_VERSIONS:
                    raise ValueError(
                        f"Unsupported filters schema version: {version}. "
                        f"Supported versions: {sorted(_SUPPORTED_FILTER_VERSIONS)}."
                    )
                if isinstance(filters, dict):
                    for name, entry in filters.items():
                        spec = FilterSpec.from_entry(name, entry)
                        mask_arr = np.asarray(spec.mask, dtype=bool)
                        if len(mask_arr) != len(self._metadata):
                            warnings.warn(
                                f"Filter '{name}' length ({len(mask_arr)}) does not match "
                                f"metadata length ({len(self._metadata)}). Skipping.",
                                UserWarning,
                                stacklevel=2,
                            )
                            continue
                        self._filters[name] = {"mask": mask_arr.tolist(), "note": spec.note}
                if version == 2:
                    composites = filters_payload.get("composites", {})
                    if isinstance(composites, dict):
                        for name, entry in composites.items():
                            try:
                                comp = CompositeFilterSpec.from_entry(name, entry)
                                self._composites[name] = comp.to_dict()
                            except (ValueError, KeyError) as err:
                                warnings.warn(
                                    f"Could not load composite filter '{name}': {err}. Skipping.",
                                    UserWarning,
                                    stacklevel=2,
                                )
            except Exception as err:
                warnings.warn(f"Could not reload filters.json: {err}", UserWarning, stacklevel=2)

    def unload(self, modalities: list | None = None):
        """Unload modality data from memory for every dataset in this experiment.

        Calls :meth:`~insitupy._core.data.InSituData.unload` on every child
        dataset.  The experiment object itself (metadata, colors, filters) is
        unaffected.  Call the corresponding ``load_*()`` methods to bring
        modalities back into memory.

        Args:
            modalities: Modality name(s) to unload (e.g. ``["cells", "images"]``).
                Defaults to ``None``, which unloads all modalities.

        Raises:
            ValueError: If any dataset is not backed by a saved project (i.e.
                ``from_insitudata`` is ``False``) and has loaded modalities,
                because unloading would make that data unrecoverable.
        """

        target = set(convert_to_list(modalities)) if modalities is not None else set(MODALITIES)
        missing = [
            i for i, xd in enumerate(self._data)
            if not xd.from_insitudata and bool(set(xd.get_loaded_modalities()) & target)
        ]
        if missing:
            raise ValueError(
                f"Cannot unload: dataset(s) at index {missing} are not backed "
                f"by a saved project. Call saveas() first to avoid permanent "
                f"data loss."
            )

        all_modalities = list(MODALITIES)
        active = modalities if modalities is not None else all_modalities
        logger.info(
            "Unloading %d dataset(s) [modalities: %s]...",
            len(self._data),
            ", ".join(active) if active else "none",
        )
        for xd in tqdm(self._data):
            xd.unload(modalities=modalities, verbose=False)

    def replace(self, idx: int | str, new_data: "InSituData", *, confirm: bool = True) -> None:
        """Replace a dataset in this experiment with *new_data*.

        The slot's UID and on-disk path are inherited by *new_data* so the experiment
        metadata row remains consistent.  The dataset is swapped in memory and its
        directory on disk is overwritten.  Declining the confirmation prompt cancels
        both: the experiment then still holds the old dataset.

        A slot that was never saved has no directory to overwrite: the dataset is then
        only swapped in memory, without a prompt, and is written by the next ``save()``
        or ``saveas()`` of the experiment.

        Args:
            idx: Integer position or UID string of the slot to replace.
            new_data: The replacement :class:`~insitupy._core.data.InSituData` object.
            confirm: If ``True`` (default), prompt before overwriting the directory on disk.
                The prompt defaults to no: only ``y`` / ``yes`` proceeds.
                Set to ``False`` for scripted use.

        Raises:
            IndexError: If *idx* is an integer outside the valid range.
            KeyError: If *idx* is a UID string not present in the experiment.
            ValueError: If called on an :class:`InSituExperimentView`.

        Warning:
            **For AI agents:** ``replace()`` permanently overwrites the user's data on
            disk. Before running it, tell the user exactly what will be overwritten
            (experiment path, sample name, uid) and ask for explicit confirmation. Only
            after the user confirms may you pass ``confirm=False``. Never set
            ``confirm=False`` on your own initiative, e.g. to avoid a blocking prompt.
        """
        if self.is_view:
            raise ValueError(
                "replace() is not supported on an InSituExperimentView. "
                "Call replace() on the parent experiment and re-create the view."
            )
        # Resolve idx to an integer position
        if isinstance(idx, str):
            uid_series = self._metadata["uid"]
            matches = uid_series[uid_series == idx].index.tolist()
            if not matches:
                raise KeyError(f"No dataset with UID '{idx}' found in this experiment.")
            pos = matches[0]
        else:
            pos = idx
            if pos < 0 or pos >= len(self._data):
                raise IndexError(
                    f"Index {pos} out of range. Valid range: 0 to {len(self._data) - 1}."
                )

        bad_path = self._data[pos].path
        slot_uid = self._metadata.loc[pos, "uid"]

        # Asked before anything changes. A swap that stayed active after a "no" would be written
        # into the slot's directory by the next save(), without a prompt.
        if confirm and bad_path is not None:
            print(f"The following directory will be permanently overwritten: {bad_path}")
            if not _confirmed(input("Proceed? [y/N]: ")):
                print("Replace cancelled. Nothing was changed, in memory or on disk.")
                return

        # re-writing a slot's own dataset (e.g. after crop(inplace=True)) keeps its uid: no warning
        if new_data.uid is not None and new_data.uid != slot_uid:
            warnings.warn(
                f"new_data already has uid='{new_data.uid}'. "
                f"It will be overwritten with the slot uid='{slot_uid}'.",
                UserWarning,
                stacklevel=2,
            )

        # Memory swap
        new_data._uid = slot_uid
        new_data._path = bad_path
        self._data[pos] = new_data

        # No directory to overwrite, hence no prompt above: the memory swap is the whole job.
        if bad_path is None:
            print(
                "Dataset replaced in memory. The slot has no directory on disk yet; call "
                ".save() or .saveas() on the experiment to write it."
            )
            return

        # new_data's _path was relabeled to the slot above for in-memory consistency. Clear the
        # label across the write only so InSituData.saveas's self-overwrite guard - which treats
        # _path as the live backing store - does not misfire on this legitimate replace.
        # new_data may still read lazily from bad_path (e.g. new_data = exp.data[i].copy(), whose
        # dask graphs point into the slot): that is safe, because saveas writes into a staging
        # directory first (bad_path stays readable until the swap) and re-opens lazily backed
        # modalities from the new files afterwards. saveas restores _path to bad_path when done.
        new_data._path = None
        new_data.saveas(bad_path, overwrite=True)

    def remove(self, idx: int | str, *, confirm: bool = True, delete_from_disk: bool = False) -> None:
        """Remove a dataset from this experiment.

        Drops the dataset at the given position from the in-memory list and
        experiment metadata.  Filter masks are truncated to match the new
        dataset count.  The on-disk directory is left untouched unless
        ``delete_from_disk=True``.

        Args:
            idx: Integer position or UID string of the dataset to remove.
                With ``delete_from_disk=True`` and ``confirm=False`` it must be
                the UID string: positions shift after every removal, so a loop
                over positions would hit the wrong datasets.
            confirm: If ``True`` (default), print a summary and prompt for
                confirmation before proceeding.  Set to ``False`` for scripted use.
            delete_from_disk: If ``True``, also take the dataset off the disk:
                its row is dropped from the on-disk ``metadata.parquet`` /
                ``metadata.csv`` and its entry from every mask in
                ``filters.json`` right away, and its directory is moved to
                ``<experiment>/.trash/``.  Nothing is deleted permanently until
                :meth:`empty_trash` is called.  Skipped when the dataset has no
                path set.  Only datasets stored directly inside this
                experiment's directory can be deleted; a dataset stored
                elsewhere is not owned by the experiment and is refused.
                Default ``False``.

        Raises:
            IndexError: If *idx* is an integer outside the valid range.
            KeyError: If *idx* is a UID string not present in the experiment.
            TypeError: If ``delete_from_disk=True`` and ``confirm=False`` are
                combined with an integer position instead of a UID string.
            ValueError: If ``delete_from_disk=True`` and the dataset lies
                outside this experiment's directory (or the experiment has no
                directory), or the experiment on disk was saved before
                per-dataset uids existed.  Nothing is removed in that case.
            RuntimeError: If the dataset was removed from the experiment and
                from the on-disk metadata and filters, but its directory could
                not be moved to the trash (e.g. a file in it is still open).
                The directory then stays as an orphan that is skipped on read.

        Note:
            ``delete_from_disk=False`` (default) changes memory only: call
            ``self.save()`` afterwards to make the removal durable.  The dataset
            directory stays on disk as an orphan that is skipped on read.

            ``delete_from_disk=True`` updates the experiment on disk by itself,
            but only for the removed dataset.  Other unsaved changes (added
            datasets, edited metadata, new filters) are not written and still
            need ``self.save()``.  The removed :class:`~insitupy._core.data.InSituData`
            object is detached from its directory (``path`` is ``None``).  The
            trash size is reported here and on every ``read()`` and ``save()``.

            When called on an :class:`InSituExperimentView` with
            ``delete_from_disk=False``, only the view's ``_data`` and
            ``_metadata`` are updated; the parent experiment is unaffected.
            Use ``delete_from_disk=True`` on the parent experiment to
            delete a dataset from disk.

        Warning:
            **For AI agents:** ``remove(..., delete_from_disk=True)`` changes the
            user's data on disk. Before running it, tell the user exactly what
            will be removed (experiment path, sample name, uid) and ask for
            explicit confirmation. Only after the user confirms may you pass
            ``confirm=False``. Never set ``confirm=False`` on your own
            initiative, e.g. to avoid a blocking prompt.
        """
        if self.is_view and delete_from_disk:
            raise ValueError(
                "delete_from_disk=True is not allowed on an InSituExperimentView "
                "because the parent experiment still references this dataset. "
                "Call remove() on the parent experiment instead."
            )
        if delete_from_disk and not confirm and not isinstance(idx, str):
            raise TypeError(
                "remove(..., delete_from_disk=True, confirm=False) needs the dataset's uid "
                "(a string), not a position: positions shift after every removal. Look the "
                "uid up in exp.metadata['uid']."
            )
        # Resolve idx to an integer position
        if isinstance(idx, str):
            uid_series = self._metadata["uid"]
            matches = uid_series[uid_series == idx].index.tolist()
            if not matches:
                raise KeyError(f"No dataset with UID '{idx}' found in this experiment.")
            pos = matches[0]
        else:
            pos = idx
            if pos < 0 or pos >= len(self._data):
                raise IndexError(
                    f"Index {pos} out of range. Valid range: 0 to {len(self._data) - 1}."
                )

        removed = self._data[pos]
        path = removed.path
        uid = self._metadata.loc[pos, "uid"]
        to_trash = delete_from_disk and path is not None

        # Refuse before the prompt and before touching memory: the experiment only owns the
        # datasets stored directly inside its own directory (mirrors save()'s external check).
        if to_trash:
            if self.path is None or Path(path).resolve().parent != Path(self.path).resolve():
                raise ValueError(
                    f"Refusing to delete '{path}' from disk: it lies outside this experiment's "
                    f"directory ({self.path}), so the experiment does not own it. Nothing was "
                    "removed; delete it manually if intended."
                )

        # Also before the prompt: without uids on disk the removed row cannot be identified.
        on_disk = None
        if to_trash:
            root = Path(self.path)
            if (root / _METADATA_PARQUET_FILENAME).exists() or (root / "metadata.csv").exists():
                on_disk = self._read_metadata_with_schema(root)
                if "uid" not in on_disk.columns:
                    raise ValueError(
                        f"Cannot delete from disk: the experiment at '{root}' was saved before "
                        "per-dataset uids, so the dataset's row in the on-disk metadata cannot "
                        "be identified. Nothing was removed; call save() first, then remove again."
                    )

        if confirm:
            print(f"Experiment: {self.path}")
            print(
                f"Dataset at position {pos}: uid='{uid}', sample_id='{removed.sample_id}', "
                f"slide_id='{removed.slide_id}'"
            )
            print(f"Path: {path}")
            print("It will be removed from this experiment.")
            if to_trash:
                print(
                    f"Its directory will be moved to {Path(self.path) / _TRASH_DIRNAME} "
                    "(use exp.empty_trash() to delete it permanently)."
                )
            if not _confirmed(input("Proceed? [y/N]: ")):
                print("Removal cancelled.")
                return

        # What the trash manifest records, so the removal can be undone by hand.
        metadata_row = self._metadata.loc[pos].to_dict()
        filter_membership = {
            name: bool(entry["mask"][pos]) for name, entry in self._filters.items()
        }

        # Disk first, so a failing write leaves memory and disk untouched and in agreement.
        if to_trash:
            disk_row, disk_filters = self._drop_uid_from_disk_state(uid, on_disk)
            if disk_row is not None:
                metadata_row, filter_membership = disk_row, disk_filters

        # Memory removal
        del self._data[pos]
        self._metadata = self._metadata.drop(index=pos).reset_index(drop=True)
        for entry in self._filters.values():
            entry["mask"].pop(pos)

        if to_trash:
            # Open cell stores would make the move fail on Windows.
            with contextlib.suppress(Exception):
                if removed.cells is not None:
                    removed.cells.close()
            trash_path, size = self._move_to_trash(
                Path(path), uid, removed, metadata_row, filter_membership
            )
            # A held reference must not write a new data-* directory from lazy arrays that
            # still point into the moved folder.
            removed._path = None
            print(
                f"Dataset '{removed.sample_id}' (uid '{uid}') removed. Its directory was moved "
                f"to {trash_path} ({_format_size(size)}). The on-disk metadata and filters were "
                "updated. Call exp.empty_trash() to free the space. Other unsaved changes "
                "still need .save()."
            )
        elif self.is_view:
            print("Dataset removed from this view only. The parent experiment is unchanged.")
        elif delete_from_disk:
            print(
                "Dataset removed. It was never saved, so nothing was deleted from disk. "
                "Call .save() to persist the removal."
            )
        else:
            orphan = (
                f"; its directory {path} stays on disk as an orphan (skipped on read)"
                if path is not None else ""
            )
            print(
                f"Dataset removed in memory only. Call .save() to persist the removal{orphan}."
            )

    def _drop_uid_from_disk_state(
        self, uid: str, on_disk: pd.DataFrame | None = None
    ) -> tuple[dict | None, dict]:
        """Drop one dataset from the on-disk ``metadata`` and ``filters.json``.

        Only the row and mask entries of *uid* are taken out. The in-memory metadata and
        filters are never written here: they can hold datasets from ``add()`` that are not
        on disk yet, and writing their uids without a ``data-*`` directory would make the
        experiment unreadable.

        Args:
            uid: UID of the dataset to drop.
            on_disk: The on-disk metadata if the caller already read it.

        Returns:
            The dropped metadata row and its ``{filter name: bool}`` membership, or
            ``(None, {})`` when the uid is not in the on-disk metadata (never saved).
        """
        root = Path(self.path)
        if on_disk is None:
            if not ((root / _METADATA_PARQUET_FILENAME).exists() or (root / "metadata.csv").exists()):
                return None, {}
            on_disk = self._read_metadata_with_schema(root)
        if "uid" not in on_disk.columns:
            raise ValueError(
                f"The on-disk metadata of '{root}' has no 'uid' column; call save() first."
            )

        on_disk_uids = list(on_disk["uid"])
        if uid not in on_disk_uids:
            return None, {}
        pos_on_disk = on_disk_uids.index(uid)
        row = on_disk.iloc[pos_on_disk].to_dict()
        new_metadata = on_disk.drop(index=on_disk.index[pos_on_disk]).reset_index(drop=True)

        membership = {}
        payload = None
        filters_path = root / "filters.json"
        if filters_path.exists():
            payload = read_json(filters_path)
            filters = payload.get("filters") if isinstance(payload, dict) else None
            for name, entry in (filters or {}).items():
                mask = entry.get("mask") if isinstance(entry, dict) else None
                # a mask that already mismatches is skipped by read() anyway: leave it alone
                if isinstance(mask, list) and len(mask) == len(on_disk):
                    membership[name] = bool(mask.pop(pos_on_disk))

        # The two writes are not one transaction. Filters go first: dying in between leaves
        # masks one shorter than the metadata, which read() skips with a warning (the filters
        # are lost, the experiment stays readable).
        if payload is not None:
            write_dict_to_json(payload, filters_path)
        self._write_metadata_files(new_metadata, root)
        return row, membership

    def _move_to_trash(
        self,
        path: Path,
        uid: str,
        removed: "InSituData",
        metadata_row: dict,
        filter_membership: dict,
    ) -> tuple[Path, int]:
        """Move a dataset directory into ``<experiment>/.trash/`` and list it in the manifest.

        The move is a rename inside the experiment root, so the directory is either fully
        moved or untouched.

        Returns:
            The new location and the directory size in bytes.

        Raises:
            RuntimeError: If the directory could not be moved.
        """
        root = Path(self.path)
        trash = root / _TRASH_DIRNAME
        now = datetime.now()
        # slot names are reused by save(), so the folder name carries uid and time
        # (a uid is normally 8 hex characters; anything else is made safe for a folder name)
        safe_uid = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(uid))
        target = trash / f"{path.name}__{safe_uid}__{now.strftime('%y%m%d-%H%M%S')}"
        size = _path_size(path)
        try:
            trash.mkdir(exist_ok=True)
            os.rename(path, target)
        except OSError as err:
            raise RuntimeError(
                f"Dataset (uid '{uid}') was removed from the experiment and from the on-disk "
                f"metadata/filters, but the directory {path} could not be moved to the trash; "
                "it stays as an orphan (skipped on read). Close anything using it and delete "
                "or move it manually."
            ) from err

        entry = {
            "folder": target.name,
            "uid": uid,
            "sample_id": removed.sample_id,
            "slide_id": removed.slide_id,
            "original_dir": path.name,
            "removed_at": now.isoformat(timespec="seconds"),
            "size_bytes": size,
            "metadata_row": json.loads(
                pd.Series(metadata_row, dtype=object).to_json(date_format="iso", default_handler=str)
            ),
            "filters": filter_membership,
        }
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # an unreadable manifest is rewritten below
                entries = [e for e in _trash_entries(root) if e["folder"] != target.name]
            _write_trash_manifest(root, [*entries, entry])
        except Exception as err:
            warnings.warn(
                f"The dataset directory was moved to '{target}', but the trash manifest could "
                f"not be updated ({err}). empty_trash() still finds the folder.",
                UserWarning,
                stacklevel=3,
            )
        return target, size

    def empty_trash(self, *, confirm: bool = True) -> None:
        """Permanently delete the datasets in this experiment's trash.

        ``remove(..., delete_from_disk=True)`` moves dataset directories to
        ``<experiment>/.trash/``. This method deletes everything in that folder,
        including items that the trash manifest does not list (the prompt marks
        them). **This cannot be undone.**

        Args:
            confirm: If ``True`` (default), list the trash content and prompt for
                confirmation before deleting.  Set to ``False`` for scripted use.

        Raises:
            ValueError: If called on an :class:`InSituExperimentView`, or if the
                experiment has no path.
            RuntimeError: If one or more items could not be deleted. The others
                are deleted and the manifest lists what is left.

        Warning:
            **For AI agents:** ``empty_trash()`` permanently deletes the user's data
            from disk. Before running it, tell the user exactly what will be deleted
            (experiment path, sample names, uids, size) and ask for explicit
            confirmation. Only after the user confirms may you pass ``confirm=False``.
            Never set ``confirm=False`` on your own initiative, e.g. to avoid a
            blocking prompt.
        """
        if self.is_view:
            raise ValueError(
                "empty_trash() is not allowed on an InSituExperimentView. "
                "Call it on the parent experiment instead."
            )
        if self.path is None:
            raise ValueError("This experiment has no path on disk, so it has no trash.")

        root = Path(self.path)
        trash = root / _TRASH_DIRNAME
        entries = _trash_entries(root)
        if not entries:
            with contextlib.suppress(OSError):
                (trash / _TRASH_MANIFEST_FILENAME).unlink(missing_ok=True)
                trash.rmdir()
            print("Trash is empty.")
            return

        if confirm:
            print(f"Experiment: {root}")
            print(f"The following {len(entries)} item(s) in {trash} will be permanently deleted:")
            for e in entries:
                size = _format_size(e.get("size_bytes"))
                if e.get("unlisted"):
                    # not put there by remove(), or the manifest lost track of it
                    print(f"  - '{e['folder']}', {size} (not listed in the trash manifest)")
                else:
                    print(
                        f"  - sample_id='{e.get('sample_id')}', uid='{e.get('uid')}', removed "
                        f"at {e.get('removed_at')}, {size} ({e['folder']})"
                    )
            total = sum(e.get("size_bytes") or 0 for e in entries)
            print(f"Total: {_format_size(total)}")
            if not _confirmed(input("Proceed? [y/N]: ")):
                print("Nothing was deleted.")
                return

        freed = 0
        failures = []
        remaining = list(entries)
        for e in entries:
            target = trash / e["folder"]
            try:
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            except OSError as err:
                failures.append(f"{target}: {err}")
                continue
            freed += e.get("size_bytes") or 0
            remaining.remove(e)
            # rewritten after every deletion, so an interrupted run leaves a correct manifest
            with contextlib.suppress(Exception):
                _write_trash_manifest(root, remaining)

        if not remaining:
            with contextlib.suppress(OSError):
                (trash / _TRASH_MANIFEST_FILENAME).unlink(missing_ok=True)
                trash.rmdir()

        print(f"Freed {_format_size(freed)}.")
        if failures:
            raise RuntimeError(
                f"{len(failures)} item(s) in the trash could not be deleted:\n  - "
                + "\n  - ".join(failures)
            )

    def save(self,
             verbose: bool = False,
             collect_warnings_mode: bool = True,
             **kwargs
             ):
        """Save the full experiment to its existing project path.

        This method has a single responsibility: perform a full project save
        (datasets + metadata + colors + filters).

        For partial save workflows, use dedicated methods:
        ``save_metadata()``, ``save_colors()``, ``save_images()``, and ``save_filters()``.

        When called on an :class:`InSituExperimentView`, ``save()`` only writes
        each dataset's per-dataset state. It deliberately does **not** write
        experiment-level files (``metadata.parquet``, ``colors.json``,
        ``filters.json``) — those would otherwise corrupt the parent. To export
        a subset as a standalone experiment, call ``view.saveas(path)``. To
        update individual columns of the parent's metadata from a view, call
        ``view.save_metadata()``.

        Args:
            verbose: If True, print verbose output for dataset-level save operations.
            collect_warnings_mode: If True, collect warnings and print a summary at end
                instead of displaying them inline (prevents progress bar disruption).
            **kwargs: Additional keyword arguments passed to ``InSituData.save()``.

        Raises:
            ValueError: If no experiment save path is available or dataset paths are inconsistent.
            RuntimeError: If one or more datasets fail to save. All datasets are attempted
                regardless of individual failures; experiment-level files (metadata, colors,
                filters) are written only when all datasets succeed.
            ValueError: If ``zip_output=True`` is passed (not supported for experiments).
        """
        if kwargs.get("zip_output"):
            raise ValueError(_ZIP_OUTPUT_UNSUPPORTED)

        # selectively loaded cells would overwrite the complete cells on disk (images_only skips cells)
        if not kwargs.get("images_only"):
            self._raise_if_cells_partial("save()")

        if self.is_view:
            if collect_warnings_mode:
                with collect_warnings() as collector:
                    for xd in tqdm(self._data):
                        xd.save(verbose=verbose, **kwargs)
                collector.print_summary()
            else:
                for xd in tqdm(self._data):
                    xd.save(verbose=verbose, **kwargs)
            return

        if self.path is None:
            raise ValueError(
                "No save path available. First save the InSituExperiment using `saveas()` "
                "or set `self.path` by reading an existing experiment."
            )

        # Pre-pass 1: validate ALL dataset paths BEFORE mutating any _path.
        # Validating up front (rather than interleaving validation with slot
        # assignment) means a later invalid dataset can no longer leave an earlier
        # path-less dataset with a dangling _path that breaks the documented retry.
        for i, d in enumerate(self._data):
            if d.path is not None and Path(d.path).parent != Path(self.path):
                uid = self._metadata.iloc[i]["uid"]
                raise ValueError(
                    f"Saving failed: dataset with uid '{uid}' has a path outside the "
                    "InSituExperiment directory. External datasets must be moved inside "
                    "the experiment directory before calling save(). "
                    f"Affected path: {d.path}"
                )

        # Pre-pass 2: assign free slots to path-less datasets.
        # _newly_assigned tracks resolved paths assigned in this pass so that two
        # no-path datasets don't receive the same free slot before either is written,
        # so the save loop can route them to saveas(), and so a failed write can be
        # rolled back (partial dir removed, _path reset) for a clean retry.
        _newly_assigned: set[Path] = set()
        for d in self._data:
            if d.path is None:
                j = 0
                while True:
                    candidate = (Path(self.path) / f"data-{str(j).zfill(3)}").resolve()
                    if not candidate.exists() and candidate not in _newly_assigned:
                        break
                    j += 1
                d._path = candidate
                _newly_assigned.add(candidate)

        failures = []

        def _save_one(xd, **kwargs):
            if Path(xd._path) not in _newly_assigned:
                xd.save(verbose=verbose, **kwargs)
            else:
                saveas_keys = {"images_as_zarr",
                               "images_max_resolution", "debug"}
                saveas_kwargs = {k: v for k, v in kwargs.items() if k in saveas_keys}
                xd.saveas(xd._path, verbose=False, **saveas_kwargs)

        def _rollback_assigned_slot(xd):
            slot = Path(xd._path) if xd._path is not None else None
            if slot is not None and slot in _newly_assigned:
                if slot.exists():
                    shutil.rmtree(slot, ignore_errors=True)
                _newly_assigned.discard(slot)
                xd._path = None

        if collect_warnings_mode:
            with collect_warnings() as collector:
                for i, xd in enumerate(tqdm(self._data)):
                    try:
                        _save_one(xd, **kwargs)
                    except Exception as exc:
                        _rollback_assigned_slot(xd)
                        failures.append((i, xd.uid, exc))
            collector.print_summary()
        else:
            for i, xd in enumerate(tqdm(self._data)):
                try:
                    _save_one(xd, **kwargs)
                except Exception as exc:
                    _rollback_assigned_slot(xd)
                    failures.append((i, xd.uid, exc))

        if failures:
            summary = "\n".join(
                f"  - {uid}: {type(exc).__name__}: {exc}"
                for _, uid, exc in failures
            )
            diverged = [i for i, _, exc in failures if isinstance(exc, ProjectDivergedError)]
            hint = (
                f"\nDataset(s) at position(s) {diverged} were cropped in place. Write them "
                "back with exp.replace(i, exp.data[i]), or save the experiment to a new "
                "location with exp.saveas(path)."
                if diverged else ""
            )
            raise RuntimeError(
                f"save() failed for {len(failures)}/{len(self._data)} dataset(s):\n{summary}\n"
                "Experiment-level files (metadata, colors, filters) were NOT updated. "
                f"Fix the failing datasets and call save() again.{hint}"
            )

        # Warn about orphan data-* directories that are not part of this experiment
        # (e.g. left behind by remove() without delete_from_disk). They are not pruned
        # automatically because a stray directory could be a deliberate manual copy;
        # the reader skips them by uid, but list them so the user can clean up.
        used_dirs = {Path(d.path).resolve() for d in self._data if d.path is not None}
        orphan_dirs = sorted(
            p.resolve()
            for p in _list_dataset_dirs(Path(self.path))
            if p.resolve() not in used_dirs
        )
        if orphan_dirs:
            warnings.warn(
                f"{len(orphan_dirs)} orphan 'data-*' director(ies) remain in "
                f"'{self.path}' and are not part of this experiment: "
                f"{[str(p) for p in orphan_dirs]}. They are ignored on read (datasets "
                "are paired by uid); delete them manually if unwanted.",
                UserWarning,
                stacklevel=2,
            )

        self.save_metadata(overwrite=True)
        self.save_colors(overwrite=True)
        self.save_filters(path=self.path)

        _warn_if_trash(Path(self.path))

    def save_metadata(
        self,
        path: str | os.PathLike | Path | None = None,
        overwrite: bool = True,
    ):
        """Save experiment metadata to ``metadata.parquet`` (canonical) and ``metadata.csv`` (export).

        The Parquet file is the authoritative store; ``metadata.csv`` is regenerated on every save
        as a human-readable reference and should not be edited directly.

        Args:
            path: Directory where metadata files should be written.
                If None, uses ``self.path``.
            overwrite: If True, overwrite existing metadata files.

        Raises:
            ValueError: If neither ``path`` nor ``self.path`` is set.
            FileExistsError: If metadata files exist and ``overwrite`` is False.
        """
        if path is None:
            if self.path is None:
                raise ValueError(
                    "No save path available. Provide `path` or set `self.path` first (e.g. via `saveas`)."
                )
            path = self.path

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        parquet_path = path / _METADATA_PARQUET_FILENAME
        csv_path = path / "metadata.csv"

        if (parquet_path.exists() or csv_path.exists()) and not overwrite:
            raise FileExistsError(
                "Metadata file(s) already exist. "
                f"Found: {parquet_path} and/or {csv_path}. "
                "Set `overwrite=True` to replace them."
            )

        self._write_metadata_files(self._metadata, path)

    @classmethod
    def _write_metadata_files(cls, metadata: pd.DataFrame, path: Path) -> None:
        """Write *metadata* to ``metadata.parquet`` and ``metadata.csv`` in directory *path*."""
        parquet_path = path / _METADATA_PARQUET_FILENAME
        csv_path = path / "metadata.csv"

        # Atomic Parquet write: write to a temp file first, then replace.
        # Path.replace() uses os.replace(), which overwrites the target atomically on all platforms.
        tmp_path = path / "metadata.parquet.tmp"
        metadata.to_parquet(tmp_path, index=False)
        tmp_path.replace(parquet_path)

        # Regenerate CSV as a human-readable export (not the canonical source).
        # Write to a tmp file first, then replace atomically.
        tmp_csv_path = path / "metadata.csv.tmp"
        with open(tmp_csv_path, "w", newline="") as f:
            f.write("# AUTO-GENERATED — human-readable export only; edits are ignored (canonical data is in metadata.parquet)\n")
            metadata.to_csv(f, index=True)
        tmp_csv_path.replace(csv_path)

        # Remove stale schema sidecar written by older versions.
        stale_schema = cls._metadata_schema_path(path)
        if stale_schema.exists():
            stale_schema.unlink()

    @staticmethod
    def _metadata_schema_path(path: Path) -> Path:
        """Return the path to metadata schema sidecar file."""
        return path / _METADATA_SCHEMA_FILENAME

    @staticmethod
    def _metadata_dtype_map(metadata: pd.DataFrame) -> dict[str, str]:
        """Serialize DataFrame dtypes to JSON-compatible strings."""
        return {str(column): str(dtype) for column, dtype in metadata.dtypes.items()}

    @classmethod
    def _save_metadata_schema(cls, path: Path, metadata: pd.DataFrame) -> None:
        """Write metadata dtype schema used for safe round-trip casting on reload."""
        schema_path = cls._metadata_schema_path(path)
        schema_payload = {
            "version": _METADATA_SCHEMA_VERSION,
            "column_dtypes": cls._metadata_dtype_map(metadata),
        }
        with open(schema_path, 'w') as f:
            json.dump(schema_payload, f, indent=2, sort_keys=True)

    @classmethod
    def _load_metadata_dtype_map(cls, path: Path) -> dict[str, str] | None:
        """Load metadata dtype map if available and valid, else return None."""
        schema_path = cls._metadata_schema_path(path)
        if not schema_path.exists():
            return None

        try:
            with open(schema_path) as f:
                schema_payload = json.load(f)
        except Exception as err:
            logger.warning(
                "Could not parse metadata schema at '%s': %s. Falling back to CSV dtype inference.",
                schema_path,
                err,
            )
            return None

        if not isinstance(schema_payload, dict):
            logger.warning(
                "Invalid metadata schema at '%s': expected a JSON object. Falling back to CSV dtype inference.",
                schema_path,
            )
            return None

        version = schema_payload.get("version", None)
        if version != _METADATA_SCHEMA_VERSION:
            logger.warning(
                "Unsupported metadata schema version at '%s': %s (expected %s). "
                "Falling back to CSV dtype inference.",
                schema_path,
                version,
                _METADATA_SCHEMA_VERSION,
            )
            return None

        column_dtypes = schema_payload.get("column_dtypes", None)
        if not isinstance(column_dtypes, dict):
            logger.warning(
                "Invalid metadata schema at '%s': 'column_dtypes' must be a dictionary. "
                "Falling back to CSV dtype inference.",
                schema_path,
            )
            return None

        return {
            str(column): str(dtype)
            for column, dtype in column_dtypes.items()
        }

    @classmethod
    def _read_metadata_with_schema(cls, path: Path) -> pd.DataFrame:
        """Read experiment metadata, preferring the Parquet canonical store.

        Falls back to ``metadata.csv`` + optional schema sidecar for legacy directories
        that predate the Parquet format. The legacy ``slide_id``/``sample_id`` column
        drop (see ``_migrate_legacy_metadata``) applies only to the CSV fallback; the
        Parquet store is never subject to it, since no released version ever wrote
        those columns to Parquet automatically.
        """
        parquet_path = path / _METADATA_PARQUET_FILENAME
        if parquet_path.exists():
            return pd.read_parquet(parquet_path)

        # Legacy path: CSV + optional dtype schema sidecar.
        metadata_path = path / "metadata.csv"
        dtype_map = cls._load_metadata_dtype_map(path)

        # Force string-like columns at CSV parse time to preserve values such as
        # leading-zero IDs before post-load casting is applied.
        # Only the auto-generated header line is skipped (not every "#"), so values
        # such as "Patient #3" survive. Read as UTF-8, falling back to the platform
        # default for older files written with it.
        csv_dtypes: dict[str, str] = {}
        if dtype_map:
            string_like_dtypes = {"str", "string", "object", "category"}
            csv_dtypes = {
                column: "string"
                for column, dtype in dtype_map.items()
                if dtype.lower() in string_like_dtypes
            }

        def _read_csv(encoding: str) -> pd.DataFrame:
            kwargs: dict[str, Any] = {"index_col": 0, "encoding": encoding}
            with open(metadata_path, encoding=encoding) as fh:
                if fh.readline().startswith("# AUTO-GENERATED"):
                    kwargs["skiprows"] = 1
            dtypes = dict(csv_dtypes)
            # uid values such as "00123" must stay text even without a sidecar.
            header = pd.read_csv(metadata_path, nrows=0, **kwargs)
            if "uid" in header.columns or header.index.name == "uid":
                dtypes["uid"] = "string"
            if dtypes:
                kwargs["dtype"] = dtypes
            return pd.read_csv(metadata_path, **kwargs)

        try:
            metadata = _read_csv("utf-8")
        except UnicodeDecodeError:
            # pandas treats encoding=None as UTF-8, so name the platform default.
            import locale
            metadata = _read_csv(locale.getpreferredencoding(False))

        if not dtype_map:
            return cls._migrate_legacy_metadata(metadata)

        for column, dtype in dtype_map.items():
            if column not in metadata.columns:
                continue
            try:
                metadata[column] = metadata[column].astype(dtype)
            except Exception as err:
                logger.warning(
                    "Could not cast metadata column '%s' to dtype '%s': %s. Keeping inferred dtype.",
                    column,
                    dtype,
                    err,
                )

        return cls._migrate_legacy_metadata(metadata)

    @staticmethod
    def _migrate_legacy_metadata(df: pd.DataFrame) -> pd.DataFrame:
        """Discard legacy slide_id/sample_id columns from a loaded ``metadata.csv``.

        This runs only for pre-Parquet ``metadata.csv`` directories, where these
        columns were generated automatically. User-added ``slide_id``/``sample_id``
        columns in the Parquet store are never passed to this method.
        """
        legacy_cols = [c for c in ("slide_id", "sample_id") if c in df.columns]
        if legacy_cols:
            df = df.drop(columns=legacy_cols)
        return df

    def save_colors(
        self,
        path: str | os.PathLike | Path | None = None,
        overwrite: bool = True,
    ):
        """Save only experiment colors to ``colors.json``.

        Args:
            path: Directory where ``colors.json`` should be written.
                If None, uses ``self.path``.
            overwrite: If True, overwrite an existing ``colors.json``.

        Raises:
            ValueError: If neither ``path`` nor ``self.path`` is set.
            FileExistsError: If ``colors.json`` exists and ``overwrite`` is False.
        """
        if path is None:
            if self.path is None:
                raise ValueError(
                    "No save path available. Provide `path` or set `self.path` first (e.g. via `saveas`)."
                )
            path = self.path

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        colors_path = path / "colors.json"

        if colors_path.exists() and not overwrite:
            raise FileExistsError(
                f"File already exists: {colors_path}. Set `overwrite=True` to replace it."
            )

        write_dict_to_json(self._colors, colors_path)

    def save_images(
        self,
        overwrite: bool = False,
        collect_warnings_mode: bool = True,
        **kwargs,
    ):
        """Save only image data for datasets in the experiment.

        This method syncs images only by forwarding ``sync_images=True`` and
        ``images_only=True`` to each dataset save call.

        Args:
            overwrite: If True, overwrite existing images on disk.
                Default is False (skip images that already exist).
            collect_warnings_mode: If True, collect warnings and print summary at end
                instead of displaying them inline (prevents progress bar disruption).
            **kwargs: Additional keyword arguments passed to ``InSituData.save()``.

        Raises:
            ValueError: If no experiment save path is available or dataset paths are inconsistent.
        """

        dataset_verbose = kwargs.pop("verbose", False)

        if not self.is_view:
            if self.path is None:
                raise ValueError(
                    "No save path available. First save the InSituExperiment using `saveas()` "
                    "or set `self.path` by reading an existing experiment."
                )

            parent_path_identical = [
                (d.path is not None) and (Path(d.path).parent == self.path)
                for d in self.data
            ]
            if not np.all(parent_path_identical):
                invalid_uids = self._metadata.loc[~np.array(parent_path_identical), "uid"].tolist()
                raise ValueError(
                    "Saving images failed: save path of some InSituData objects does not lie inside "
                    f"the InSituExperiment save path. Affected uids: {invalid_uids}"
                )

        if collect_warnings_mode:
            with collect_warnings() as collector:
                for xd in tqdm(self._data):
                    xd.save_images(overwrite=overwrite, verbose=dataset_verbose, **kwargs)
            collector.print_summary()
        else:
            for xd in tqdm(self._data):
                xd.save_images(overwrite=overwrite, verbose=dataset_verbose, **kwargs)

    def save_geometries(
        self,
        collect_warnings_mode: bool = True,
        verbose: bool = False,
    ) -> None:
        """Save only annotation and region geometries for all datasets.

        Iterates all datasets and calls
        :meth:`~insitupy.InSituData.save_geometries` on each.  All other
        modalities are left untouched on disk.

        Args:
            collect_warnings_mode: If ``True``, collect warnings and print a
                summary at the end instead of displaying them inline.
            verbose: If ``True``, log per-dataset progress messages.

        Raises:
            ValueError: If no experiment save path is available or dataset
                paths are inconsistent.
        """

        dataset_verbose = verbose

        if not self.is_view:
            if self.path is None:
                raise ValueError(
                    "No save path available. First save the InSituExperiment using `saveas()` "
                    "or set `self.path` by reading an existing experiment."
                )

            parent_path_identical = [
                (d.path is not None) and (Path(d.path).parent == self.path)
                for d in self.data
            ]
            if not np.all(parent_path_identical):
                invalid_uids = self._metadata.loc[~np.array(parent_path_identical), "uid"].tolist()
                raise ValueError(
                    "Saving geometries failed: save path of some InSituData objects does not lie "
                    f"inside the InSituExperiment save path. Affected uids: {invalid_uids}"
                )

        if collect_warnings_mode:
            with collect_warnings() as collector:
                for xd in tqdm(self._data):
                    xd.save_geometries(verbose=dataset_verbose)
            collector.print_summary()
        else:
            for xd in tqdm(self._data):
                xd.save_geometries(verbose=dataset_verbose)

    def save_cells(
        self,
        collect_warnings_mode: bool = True,
        verbose: bool = False,
    ) -> None:
        """Save only cell data (expression table and boundaries) for all datasets.

        Iterates all datasets and calls
        :meth:`~insitupy.InSituData.save_cells` on each.  All other
        modalities are left untouched on disk.

        Args:
            collect_warnings_mode: If ``True``, collect warnings and print a
                summary at the end instead of displaying them inline.
            verbose: If ``True``, log per-dataset progress messages.

        Raises:
            ValueError: If no experiment save path is available or dataset
                paths are inconsistent, or if any dataset's cells were loaded
                partially (see :meth:`load_cells`).
        """

        dataset_verbose = verbose

        self._raise_if_cells_partial("save_cells()")

        if not self.is_view:
            if self.path is None:
                raise ValueError(
                    "No save path available. First save the InSituExperiment using `saveas()` "
                    "or set `self.path` by reading an existing experiment."
                )

            parent_path_identical = [
                (d.path is not None) and (Path(d.path).parent == self.path)
                for d in self.data
            ]
            if not np.all(parent_path_identical):
                invalid_uids = self._metadata.loc[~np.array(parent_path_identical), "uid"].tolist()
                raise ValueError(
                    "Saving cells failed: save path of some InSituData objects does not lie "
                    f"inside the InSituExperiment save path. Affected uids: {invalid_uids}"
                )

        if collect_warnings_mode:
            with collect_warnings() as collector:
                for xd in tqdm(self._data):
                    xd.save_cells(verbose=dataset_verbose)
            collector.print_summary()
        else:
            for xd in tqdm(self._data):
                xd.save_cells(verbose=dataset_verbose)

    def saveas(
        self,
        path: str | os.PathLike | Path,
        overwrite: bool = False,
        verbose: bool = False,
        collect_warnings_mode: bool = True,
        free_after_save: bool = False,
        **kwargs):
        """Save experiment to a new location (initial full write).

        This method writes all datasets to ``path`` and then saves metadata,
        colors, and filters using dedicated helper methods.

        Args:
            path: Path to save the InSituExperiment.
            overwrite: If True, overwrite existing files.
            verbose: If True, print verbose output.
            collect_warnings_mode: If True, collect warnings and print summary at end
                instead of displaying them inline (prevents progress bar disruption).
            free_after_save: If True, every dataset's in-memory modality data is
                released **after the full save completes** (all datasets written
                and the destination swapped into place).  This frees RAM once the
                experiment is safely on disk; it does **not** reduce peak RAM
                *during* the write, since all datasets remain in memory until the
                save finishes.  Afterwards the ``InSituExperiment`` object has
                empty data containers and should be reloaded from disk for further
                use.  Defaults to False.
            **kwargs: Additional keyword arguments passed to dataset.saveas().
                ``zip_output=True`` is not supported and raises ``ValueError``.
        """
        if kwargs.get("zip_output"):
            raise ValueError(_ZIP_OUTPUT_UNSUPPORTED)

        # refuse before the stale staging dir is cleaned or the target is touched
        self._raise_if_cells_partial("saveas()")

        path = Path(path)
        staging = path.parent / (path.name + ".__ispy_tmp__")

        # clean any stale staging dir left by a previous failed write
        check_overwrite_and_remove_if_true(staging, overwrite=True)
        # check overwrite flag on the final target (delete deferred to inside try)
        if path.exists() and not overwrite:
            raise FileExistsError(
                f"The output file already exists at {path}. "
                "To overwrite it, please set the `overwrite` parameter to True."
            )

        backup = path.parent / (path.name + ".__ispy_bak__")
        # Handle a backup left behind by a previously interrupted save.
        if backup.exists():
            if path.exists():
                # Destination is intact, so the backup is redundant - except for a trash that
                # an earlier save could not carry over (or was interrupted before doing so).
                # Bring it back before the backup is dropped.
                stranded_trash = backup / _TRASH_DIRNAME
                if stranded_trash.exists():
                    try:
                        if (path / _TRASH_DIRNAME).exists():
                            raise FileExistsError(f"'{path / _TRASH_DIRNAME}' already exists")
                        os.rename(stranded_trash, path / _TRASH_DIRNAME)
                    except OSError as err:
                        raise RuntimeError(
                            f"'{backup}' is left over from an earlier save and still holds the "
                            f"trash of removed datasets ('{stranded_trash}'), which could not be "
                            f"moved back into '{path}': {err}. Nothing was saved. Move that "
                            "folder's content into the experiment's trash or delete it, then "
                            "save again."
                        ) from err
                check_overwrite_and_remove_if_true(backup, overwrite=True)
            else:
                # Interrupted swap: `backup` is the ONLY surviving complete copy and
                # `path` is missing. Promote it back to `path` instead of deleting it.
                os.rename(backup, path)
                logger.warning(
                    "Recovered the previous experiment from an interrupted save: "
                    "restored '%s' from backup '%s'.", path, backup,
                )
                if not overwrite:
                    raise FileExistsError(
                        f"Recovered an interrupted previous save at {path}. "
                        "To overwrite the recovered experiment, set overwrite=True."
                    )

        # The swap below replaces the whole root, its trash included. Overwriting the
        # experiment's own directory carries the trash over; the trash of a different
        # experiment is part of what the caller chose to overwrite.
        own_path = self._path is not None and path.resolve() == Path(self._path).resolve()
        if path.exists() and not own_path:
            with contextlib.suppress(Exception):
                foreign_trash = _trash_entries(path)
                if foreign_trash:
                    warnings.warn(
                        f"Overwriting '{path}' also deletes the {len(foreign_trash)} removed "
                        f"dataset(s) in its trash "
                        f"({_format_size(sum(e.get('size_bytes') or 0 for e in foreign_trash))}).",
                        UserWarning,
                        stacklevel=2,
                    )

        logger.info(f"Saving InSituExperiment to {str(path)}") if verbose else None

        destination_backed_up = False
        keep_backup = False
        try:
            if collect_warnings_mode:
                with collect_warnings() as collector:
                    for index, dataset in enumerate(tqdm(self._data)):
                        subfolder_path = staging / f"data-{str(index).zfill(3)}"
                        dataset.saveas(subfolder_path, verbose=False, **kwargs)
                collector.print_summary()
            else:
                for index, dataset in enumerate(tqdm(self._data)):
                    subfolder_path = staging / f"data-{str(index).zfill(3)}"
                    dataset.saveas(subfolder_path, verbose=False, **kwargs)

            self.save_metadata(path=staging, overwrite=True)
            self.save_colors(path=staging, overwrite=True)
            self.save_filters(path=staging)

            # Atomic swap: move the old destination aside so it can be restored if
            # the final rename fails, then move staging into place.
            if path.exists():
                os.rename(path, backup)
                destination_backed_up = True
            os.rename(staging, path)

            old_trash = backup / _TRASH_DIRNAME
            if own_path and destination_backed_up and old_trash.exists():
                try:
                    os.rename(old_trash, path / _TRASH_DIRNAME)
                except OSError as err:
                    keep_backup = True
                    logger.error(
                        "The experiment was saved, but its trash could not be carried over "
                        "(%s). The previous experiment directory, including the trash, is kept "
                        "at '%s'. The next saveas() to this path moves the trash back; or move "
                        "its '%s' folder into '%s' manually.",
                        err, backup, _TRASH_DIRNAME, path,
                    )
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            if destination_backed_up and not path.exists() and backup.exists():
                try:
                    os.rename(backup, path)
                except Exception:
                    logger.error(
                        "saveas failed AND the previous experiment could not be restored "
                        "automatically. Your original data is preserved at '%s' — rename it "
                        "back to '%s' manually.", backup, path,
                    )
            raise
        finally:
            # Remove the backup only once the destination is confirmed in place.
            # If neither swap nor restore succeeded, keep it — it is the only surviving copy.
            if backup.exists() and path.exists() and not keep_backup:
                shutil.rmtree(backup, ignore_errors=True)

        self._path = path.resolve()

        for index, dataset in enumerate(self._data):
            dataset._path = (path / f"data-{str(index).zfill(3)}").resolve()

        if free_after_save:
            for dataset in self._data:
                dataset._release_data()
            gc.collect()

        logger.info("Saved.") if verbose else None

    def save_filters(
        self,
        path: str | os.PathLike | Path | None = None,
        overwrite: bool = True,
    ):
        """
        Save only experiment filters to ``filters.json``.

        Args:
            path: Directory where ``filters.json`` should be written.
                If None, uses ``self.path``.
            overwrite: If True, overwrite an existing ``filters.json``.

        Raises:
            ValueError: If neither ``path`` nor ``self.path`` is set.
            FileExistsError: If ``filters.json`` exists and ``overwrite`` is False.
        """
        if path is None:
            if self.path is None:
                raise ValueError(
                    "No save path available. Provide `path` or set `self.path` first (e.g. via `saveas`)."
                )
            path = self.path

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        filters_path = path / "filters.json"
        if filters_path.exists() and not overwrite:
            raise FileExistsError(
                f"File already exists: {filters_path}. Set `overwrite=True` to replace it."
            )

        filters_payload = self._build_filters_payload()
        write_dict_to_json(filters_payload, filters_path)

    def show(
        self,
        index: int,
        cells_layer: str | None = None,
        auto_sync_colors: bool = True,
        verbose: bool = False,
        return_viewer: bool = False,
        ):
        """
        Displays the dataset at the specified index.

        Args:
            index (int): The index of the dataset to display.
            cells_layer: Name of the cell layer to display (defaults to the main layer).
            auto_sync_colors: If True (default), harmonize categorical colors that are not
                yet in ``exp.colors`` across all samples before opening the viewer, so
                the same category gets the same color in every sample. Complete colors
                already stored in the samples' ``uns['{key}_colors']`` are adopted if
                they agree across samples and are never overwritten; keys whose stored
                colors disagree are left as they are. Keys already assigned via
                ``exp.colors[...] = {...}`` or a prior ``sync_colors`` call are already
                write-through and are left untouched.
                Set False to skip (e.g. for speed or to preserve per-sample colors).
            verbose (bool, optional): If True, show verbose output. Defaults to False.
            return_viewer: Whether to return the napari viewer instance.

        Returns:
            The napari Viewer instance if ``return_viewer`` is ``True``,
            otherwise ``None``.
        """
        dataset = self.data[index]

        # Pre-flight: harmonize categorical colors the user never touched, across all
        # samples, so the viewer shows consistent colors without a manual sync_colors()
        # call. Never let a color-sync problem prevent the viewer from opening.
        if auto_sync_colors:
            try:
                celldata = _get_cell_layer(cells=dataset.cells, cells_layer=cells_layer)
                cat_keys = list(celldata.table.obs.select_dtypes("category").columns)
                if cat_keys:
                    self._sync_colors(
                        cat_keys, cells_layer=cells_layer,
                        overwrite=False, verbose=verbose, implicit=True,
                    )
            except Exception as exc:
                logger.warning(f"Automatic color synchronization skipped: {exc}")

        return dataset.show(cells_layer=cells_layer, verbose=verbose, return_viewer=return_viewer)

    def show_modality(self, modality, uid_column: str = "uid"):
        """Show a modality for all datasets."""
        repr_string = ""
        for meta, data in self.iterdata():
            repr_string += f"{meta.name}: {tf.Bold+tf.Red}{meta[uid_column]}{tf.ResetAll}\n"

            repr_string += f"{tf.SPACER}   " + data.get_modality(modality).__repr__().replace("\n", f"\n{tf.SPACER}   ") + "\n"

        logger.info(repr_string)

    def sync_colors(
        self,
        keys: str | list[str],
        cells_layer: str | None = None,
        palette: ListedColormap | None = None,
        overwrite: bool = False,
        verbose: bool = False
    ):
        """
        Synchronize color dictionaries for categorical metadata across datasets.

        Args:
            keys (Union[str, List[str]]): The metadata keys to synchronize colors for.
            cells_layer (Optional[str], optional): The layer to access. Defaults to None.
            palette (ListedColormap, optional): The color palette to use. ``None``
                (default): for a key not yet in ``exp.colors``, use the complete colors
                stored in the samples' ``uns['{key}_colors']`` if they agree across
                samples, filling categories without stored colors from the default
                palette; otherwise the default palette. An explicit palette always wins
                and is written to every sample's ``uns``. If stored colors disagree
                across samples, the default palette is used and a warning is logged.
            overwrite (bool, optional): Whether to overwrite existing color
                dictionaries. Defaults to False. With ``overwrite=True`` and no
                palette, the default palette is used (stored ``uns`` colors are not
                re-read).
            verbose (bool, optional): Whether to print status messages. Defaults to True.

        Note:
            Keys that are numeric obs columns, genes (found in ``var_names``, including
            keys that are also an obs column, because plotting draws those as gene
            expression), or missing entirely are skipped with a warning.

            See `InSituExperimentView`'s class docstring for a caveat about calling
            this on a view: colors sync correctly for that call, but the assignment
            does not persist to the parent experiment.
        """
        self._sync_colors(
            keys, cells_layer=cells_layer, palette=palette,
            overwrite=overwrite, verbose=verbose, implicit=False,
        )

    def _sync_colors(
        self,
        keys: str | list[str],
        cells_layer: str | None = None,
        palette: ListedColormap | None = None,
        overwrite: bool = False,
        verbose: bool = False,
        implicit: bool = False,
    ):
        """Implementation of :meth:`sync_colors`.

        ``implicit=True`` is for internal, opportunistic pre-syncs (``pl.spatial``,
        ``show``, ``pl.cellular_composition``) that pass keys the user never asked to
        sync: every "nothing to do" case (gene, numeric, missing, already colored) is
        logged at debug level instead of as a warning, **and** a key whose stored
        ``uns`` colors disagree across samples is skipped without writing anything
        (the public call harmonizes it with a warning instead). Keys found in
        ``var_names`` are skipped even if an obs column of the same name exists,
        because plotting resolves genes first.
        """
        # log level for "nothing to do" diagnostics
        _skip_log = logger.debug if implicit else logger.warning

        # Make sure obs_cols is a list
        keys = convert_to_list(keys)

        for obs_col in keys:
            # Classify the key across datasets: obs column (numeric or not) and/or gene
            in_obs = False
            is_numeric = False
            in_var = False
            for _, xd in self.iterdata():
                celldata = _get_cell_layer(cells=xd.cells, cells_layer=cells_layer)
                table = celldata.table
                if obs_col in table.obs.columns:
                    in_obs = True
                    series = table.obs[obs_col]
                    if is_numeric_dtype(series) and not is_bool_dtype(series):
                        is_numeric = True
                if obs_col in table.var_names or (
                    table.raw is not None and obs_col in table.raw.var_names
                ):
                    in_var = True

            if in_var and in_obs:
                # plotting resolves var_names before obs, so this key is drawn as expression
                _skip_log(
                    f"Skipping '{obs_col}': key is both an obs column and a gene (found in "
                    f"var_names). Plotting draws this key as gene expression, so a categorical "
                    f"color dict would never be used."
                )
                continue

            if is_numeric:
                # Skip numeric columns to avoid treating continuous values as categorical
                _skip_log(
                    f"Skipping '{obs_col}': column is numeric. "
                    f"Only categorical columns are supported by `sync_colors`."
                )
                continue

            if in_var and not in_obs:
                _skip_log(
                    f"Skipping '{obs_col}': key is a gene/feature (found in var_names), "
                    f"not an obs column. Colors are only synced for categorical obs columns."
                )
                continue

            if obs_col not in self.colors.layer(cells_layer) or overwrite:
                # create a color dictionary with all categories
                base = palette if palette is not None else DEFAULT_CATEGORICAL_CMAP
                color_dict = self._create_categorical_color_dict(
                    obs_col=obs_col,
                    cells_layer=cells_layer,
                    palette=base
                )

                used_stored = False
                if (
                    color_dict is not None
                    and palette is None
                    and obs_col not in self.colors.layer(cells_layer)
                ):
                    # first time this key enters exp.colors and no palette was given:
                    # adopt complete colors already stored in the samples' uns
                    stored, conflict = self._stored_uns_colors(obs_col, cells_layer)
                    if conflict and implicit:
                        logger.debug(
                            f"Stored uns colors for '{obs_col}' disagree across samples; "
                            f"leaving them unchanged."
                        )
                        continue
                    if conflict:
                        logger.warning(
                            f"Stored uns colors for '{obs_col}' disagree across samples; "
                            f"using the default palette for all samples. Pass `palette=` "
                            f"or assign `exp.colors['{obs_col}']` to choose."
                        )
                    else:
                        color_dict.update({c: v for c, v in stored.items() if c in color_dict})
                        used_stored = bool(stored)

                if color_dict is not None:
                    self._apply_colors(obs_col, color_dict, cells_layer=cells_layer, palette=base)

                    if verbose:
                        source = "stored uns colors" if used_stored else f"palette '{base.name}'"
                        logger.info(f"Synchronized colors for key '{obs_col}' from {source}.")
                else:
                    searched_layer = cells_layer
                    available_layers = []
                    for _, xd in self.iterdata():
                        searched_layer = cells_layer or xd.cells.main_key
                        available_layers = list(xd.cells.keys())
                        break
                    _skip_log(
                        f"Key '{obs_col}' not found in obs of any dataset "
                        f"(searched cells_layer='{searched_layer}', "
                        f"available layers: {available_layers}). "
                        f"Did you pass the correct `cells_layer`?"
                    )
            else:
                _skip_log(
                    f"Key '{obs_col}' already exists in `exp.colors` for cells_layer="
                    f"'{self._resolve_color_layer(cells_layer)}' and was not changed. "
                    f"Pass `overwrite=True` to `sync_colors` to replace it."
                )


    @classmethod
    def concat(
        cls,
        objs,
        new_col_name=None,
        path: str | os.PathLike | Path | None = None,
        mode: Literal["copy", "move"] = "copy",
        force: bool = False,
    ):
        """Concatenate multiple InSituExperiment objects.

        Args:
            objs (Union[List[InSituExperiment], Dict[str, InSituExperiment]]):
                A list of InSituExperiment objects or a dictionary where keys
                are added as a new column.
            new_col_name (str, optional):
                The name of the new column to add when objs is a dictionary.
                Defaults to None.
            path (Union[str, os.PathLike, Path], optional):
                Destination directory for the concatenated experiment.
                Required when ``mode="move"``, where it must be absent or an
                empty directory outside the source experiments.
            mode (str):
                ``"copy"`` (default) — datasets remain at their original paths
                and the new experiment object is in-memory only (no save path
                is set unless you call :meth:`saveas` afterwards).

                ``"move"`` — each dataset directory is moved (not copied) to
                ``path``, the experiment-level files (``metadata.parquet``,
                ``metadata.csv``, ``colors.json``, ``filters.json``) are written
                there, and the
                original experiment root directories are removed.  This is
                disk-efficient because no data is duplicated.

                .. warning::
                    ``mode="move"`` is **destructive and irreversible**.
                    All source experiments must reside on the same filesystem
                    as ``path``.  Subsetted experiments (created via ``[]``
                    indexing) are supported: their datasets are moved normally,
                    but the original experiment root directory is **not** removed
                    automatically — a :class:`UserWarning` is emitted and the
                    caller is responsible for cleaning up the remainder.

                    The removal of a source experiment root deletes everything
                    in it. If a root contains anything InSituPy did not write
                    (besides its datasets and experiment-level files), the call
                    is refused before anything is moved, unless ``force=True``.
                    The derived union table (``tables/``) is not carried over:
                    call :meth:`build_table` on the result.
            force (bool):
                Only used with ``mode="move"``. Allow deleting content InSituPy
                did not write when a source experiment root is removed.
                Defaults to ``False``.

        Returns:
            InSituExperiment: A new InSituExperiment object.

        Raises:
            ValueError: For invalid arguments or precondition violations in
                ``mode="move"``: ``path`` exists and is not empty (never
                overridable), ``path`` lies inside a source experiment, or a
                source root holds unexpected content and ``force`` is not set.
                Raised before anything is moved or deleted.

        Notes:
            Existing filter masks are **always dropped** after concatenation
            because their lengths no longer match the merged metadata.
            Colors from all source experiments are merged with a first-wins
            strategy: the first experiment whose color dict contains a given
            key takes precedence.
        """
        if isinstance(objs, dict):
            if new_col_name is None:
                raise ValueError("new_col_name must be provided when objs is a dictionary.")
            keys, objs = zip(*objs.items())
        else:
            keys = [None] * len(objs)

        objs = list(objs)

        # Validate mode
        if mode not in ("copy", "move"):
            raise ValueError(f"mode must be 'copy' or 'move', got '{mode}'.")

        if mode == "move" and path is None:
            raise ValueError("path must be provided when mode='move'.")

        # --- mode="move" precondition checks ---
        if mode == "move":
            for obj in objs:
                if getattr(obj, "is_view", False):
                    raise ValueError(
                        "concat(..., mode='move') cannot operate on an InSituExperimentView. "
                        "A view shares its datasets with the parent experiment; moving them would "
                        "relocate the parent's data and then delete the parent directory. "
                        "Materialise the view first (view.saveas(path); "
                        "InSituExperiment.read(path)) or use mode='copy'."
                    )
            for i, obj in enumerate(objs):
                if not isinstance(obj, InSituExperiment):
                    raise TypeError("All objects must be instances of InSituExperiment.")
                for xd in obj._data:
                    if xd._path is None:
                        raise ValueError(
                            f"mode='move' requires all datasets to have a save path set, "
                            f"but dataset '{xd.slide_id}' in experiment at index {i} has no path. "
                            f"Call saveas() on the experiment first."
                        )

            path = Path(path)

            # The source roots are deleted after the move: a destination inside one would be
            # deleted with it (and one equal to it is non-empty, so refused just below anyway).
            dst_resolved = path.resolve()
            for i, obj in enumerate(objs):
                if obj._path is None:
                    continue
                src_root = Path(obj._path).resolve()
                if dst_resolved == src_root or src_root in dst_resolved.parents:
                    raise ValueError(
                        f"mode='move' cannot write into a source experiment: '{path}' lies "
                        f"inside the experiment at index {i} ('{obj._path}'), which is deleted "
                        "after its datasets are moved. Choose a path outside all sources."
                    )

            # Nesting data-000/data-000 and overwriting the target's experiment files is never
            # correct, so a non-empty destination is refused outright (no force override).
            if path.exists() and (not path.is_dir() or any(path.iterdir())):
                raise ValueError(
                    f"mode='move' requires path to be absent or an empty directory, but "
                    f"'{path}' exists and is not empty."
                )

            # Refuse before anything moves if a source root holds content InSituPy did not
            # write: removing the root afterwards would delete it irreversibly.
            if not force:
                for i, obj in enumerate(objs):
                    if obj._path is None:
                        continue
                    unexpected = _unexpected_root_items(obj)
                    if unexpected:
                        raise ValueError(
                            f"mode='move' would delete content InSituPy did not write from the "
                            f"source experiment at index {i} ('{obj._path}'): {unexpected}. "
                            "Nothing was moved. Move or back up these items, or pass "
                            "force=True to delete them."
                            + (
                                f" '{_TRASH_DIRNAME}' holds datasets removed with "
                                "remove(delete_from_disk=True): call empty_trash() on that "
                                "experiment first."
                                if _TRASH_DIRNAME in unexpected else ""
                            )
                        )

            # Verify same filesystem per dataset (covers subset experiments whose
            # obj._path is None): compare device of destination against each source.
            path.mkdir(parents=True, exist_ok=True)
            dst_dev = os.stat(path).st_dev
            for obj in objs:
                for xd in obj._data:
                    src_dev = os.stat(xd._path).st_dev
                    if src_dev != dst_dev:
                        raise ValueError(
                            f"mode='move' requires source and destination to be on the "
                            f"same filesystem. Source '{xd._path}' and destination '{path}' "
                            f"are on different devices. Use mode='copy' + saveas() instead."
                        )

            return cls._concat_move(
                objs=objs,
                keys=list(keys),
                new_col_name=new_col_name,
                path=path,
                force=force,
            )

        # --- mode="copy" (original behaviour + colors merge) ---
        new_experiment = cls()

        new_data = []
        new_metadata = []
        merged_colors: dict = {}

        for key, obj in zip(keys, objs):
            if not isinstance(obj, InSituExperiment):
                raise TypeError("All objects must be instances of InSituExperiment.")
            new_data.extend(obj._data)
            metadata = obj._metadata.copy()
            if key is not None:
                metadata[new_col_name] = key
            new_metadata.append(metadata)
            # Merge colors: first-wins per key, per layer
            for layer, keydict in obj._colors.items():
                dst = merged_colors.setdefault(layer, {})
                for k, v in keydict.items():
                    if k not in dst:
                        dst[k] = v

        new_experiment._data = new_data
        new_experiment._metadata = pd.concat(new_metadata, ignore_index=True)
        new_experiment._colors = merged_colors
        # Filters are intentionally dropped: masks are sized to individual
        # experiment metadata and cannot be meaningfully merged.
        new_experiment._path = None
        new_experiment._check_obs_uniqueness()

        return new_experiment

    @classmethod
    def _concat_move(
        cls,
        objs: list,
        keys: list,
        new_col_name,
        path: Path,
        force: bool = False,
    ) -> "InSituExperiment":
        """Back-end for ``concat(..., mode='move')``.

        Moves each source dataset directory to ``path/data-NNN``, updates
        ``InSituData._path``, detaches in-memory data, writes experiment-level
        files to ``path``, and removes the now-empty source experiment roots.
        Subset experiments (``obj._path is None``) are supported: their datasets
        are moved normally but the original experiment root is not removed.

        A root that still holds content InSituPy did not write is kept (with a
        warning) unless ``force=True``; :meth:`concat` normally refuses that case
        up front, so this only guards against content that appeared during the move.
        """
        new_experiment = cls()
        new_metadata: list = []
        merged_colors: dict = {}
        global_idx = 0

        # Warn upfront about subset experiments whose roots will not be cleaned up.
        for i, obj in enumerate(objs):
            if getattr(obj, "is_view", False):
                continue
            if obj._path is None and obj._data:
                inferred_root = obj._data[0]._path.parent
                warnings.warn(
                    f"Experiment at index {i} is a subset (no experiment root path set). "
                    f"{len(obj._data)} dataset(s) will be moved out of '{inferred_root}', "
                    f"but that directory will NOT be removed automatically — any remaining "
                    f"datasets and experiment-level files there must be cleaned up manually.",
                    UserWarning,
                    stacklevel=3,
                )

        for key, obj in zip(keys, objs):
            # Release in-memory data before moving so the move loop stays clean
            obj.unload()

            desc = f"Moving datasets from {obj._path.name}" if obj._path else "Moving datasets"
            for xd in tqdm(obj._data, desc=desc):
                dst = path / f"data-{str(global_idx).zfill(3)}"
                shutil.move(str(xd._path), str(dst))
                xd._path = dst
                new_experiment._data.append(xd)
                global_idx += 1

            metadata = obj._metadata.copy()
            if key is not None:
                metadata[new_col_name] = key
            new_metadata.append(metadata)

            # Merge colors first-wins, per layer
            for layer, keydict in obj._colors.items():
                dst = merged_colors.setdefault(layer, {})
                for k, v in keydict.items():
                    if k not in dst:
                        dst[k] = v

        new_experiment._metadata = pd.concat(new_metadata, ignore_index=True)
        new_experiment._colors = merged_colors
        new_experiment._path = path

        # Write experiment-level files
        new_experiment.save_metadata(path=path, overwrite=True)
        new_experiment.save_colors(path=path, overwrite=True)
        new_experiment.save_filters(path=path)

        # Remove source experiment roots (datasets have already been moved out).
        # Subset experiments have no root path and are skipped.
        for obj in objs:
            if getattr(obj, "is_view", False):
                continue
            if obj._path is None:
                continue
            if (obj._path / "tables").exists():
                logger.info(
                    "The union table of '%s' is not carried over; call build_table() on the "
                    "new experiment.", obj._path,
                )
            # Recomputed here (concat() already checked before the move) in case content
            # appeared in the root during the move.
            unexpected = _unexpected_root_items(obj)
            if unexpected and not force:
                # The datasets are already moved, so raising would leave a half-finished
                # result: keep the root and say what is left in it instead of deleting it.
                warnings.warn(
                    f"Kept source experiment root '{obj._path}' because it still contains "
                    f"{len(unexpected)} item(s) InSituPy did not write: {unexpected}. Its "
                    "datasets were moved; delete the folder manually if it is no longer needed.",
                    UserWarning,
                    stacklevel=3,
                )
                obj._path = None
                continue
            if unexpected:
                warnings.warn(
                    f"Removing source experiment root '{obj._path}' which still contains "
                    f"{len(unexpected)} unexpected item(s): {unexpected}. "
                    f"These will be permanently deleted (force=True).",
                    UserWarning,
                    stacklevel=3,
                )
            shutil.rmtree(str(obj._path))
            obj._path = None

        new_experiment._check_obs_uniqueness()

        return new_experiment

    @classmethod
    def from_config(cls,
                    config: str | os.PathLike | Path | pd.DataFrame,
                    mode: Literal["auto", "insitupy", "xenium", "atera", "visium", "visium_hd"] = "auto",
                    collect_warnings_mode: bool = True,
                    reader_kwargs: dict[str, dict] | None = None,
                    **kwargs
                    ):
        """Create an InSituExperiment object from a configuration file or DataFrame.

        Args:
            config (Union[str, os.PathLike, Path, pd.DataFrame]): Configuration specifying the
                datasets to load. Either a path to a CSV or Excel file, or a :class:`pandas.DataFrame`
                directly. Must contain a ``'directory'`` column with the path to each dataset.
                An optional ``'reader'`` column overrides ``mode`` per row (empty cells fall back
                to ``mode``). The ``'directory'`` and ``'reader'`` columns are used up; all other
                columns are kept as sample metadata. When passing a DataFrame the index is ignored.
            mode (Literal["auto", "insitupy", "xenium", "atera", "visium", "visium_hd"]): The default
                reader for the datasets.

                - "auto": Detect the format of each directory from marker files, in this order:
                  ``.ispy`` -> insitupy; ``experiment.spatial`` or ``morphology_2d/`` -> atera;
                  ``experiment.xenium`` -> xenium; ``binned_outputs/`` or ``segmented_outputs/`` ->
                  visium_hd; ``spatial/scalefactors_json.json`` -> visium. A ``ValueError`` is raised
                  if no marker or markers of several formats are found. Preproduction Atera data
                  (Xenium-formatted) is detected as xenium; set ``mode`` or the ``reader`` column to
                  ``"atera"`` to read it with :func:`~insitupy.io.read_atera` and get the Atera label.
                  Defaults to ``"auto"``.
                - "insitupy": Load saved InSituPy projects using :meth:`~insitupy._core.data.InSituData.read`.
                - "xenium": :func:`~insitupy.io.read_xenium`.
                - "atera": :func:`~insitupy.io.read_atera`.
                - "visium": :func:`~insitupy.io.read_visium`.
                - "visium_hd": :func:`~insitupy.io.read_visium_hd`.

            collect_warnings_mode (bool): If True, collect warnings during loading and print a summary at the end.
                This keeps the progress bar clean while still showing important warnings. Defaults to True.
            reader_kwargs (dict[str, dict], optional): Arguments for the readers, keyed by reader name
                (``"xenium"``, ``"atera"``, ``"visium"``, ``"visium_hd"``). Each reader receives only its
                own entry, e.g. ``{"visium": {"fullres_pixel_size": 0.2737}, "visium_hd": {"bin_size": [8, 16]}}``.
                ``verbose=False`` is passed by default and can be overridden here. The arguments apply to
                all samples read with that reader; samples that need different arguments (e.g. Visium
                samples with different ``fullres_pixel_size``) have to be added one by one with :meth:`add`.
            **kwargs: Deprecated. Plain keyword arguments are forwarded to ``read_xenium``; use
                ``reader_kwargs={"xenium": {...}}`` instead.

        Note:
            Samples without cell layers (e.g. from ``read_visium``) load fine, but ``build_table`` /
            ``table`` / DGE across samples use cell layers only.

        Raises:
            ValueError: If ``mode``, ``reader_kwargs`` or a ``reader`` value is invalid, or if any row
                has a missing directory, an unknown reader or an undetectable format. All bad rows
                are reported in one error before anything is read.
        """
        from insitupy._io._dispatch import READER_NAMES, _detect_reader, _read_dataset

        # validate mode and reader_kwargs
        if mode != "auto" and mode not in READER_NAMES:
            raise ValueError(f"Invalid mode '{mode}'. Valid values are: {['auto', *READER_NAMES]}.")

        valid_kwargs_keys = [r for r in READER_NAMES if r != "insitupy"]
        reader_kwargs = {} if reader_kwargs is None else reader_kwargs
        if not isinstance(reader_kwargs, dict):
            raise ValueError(f"`reader_kwargs` must be a dict keyed by reader name {valid_kwargs_keys}.")
        for key, value in reader_kwargs.items():
            if key not in valid_kwargs_keys:
                raise ValueError(
                    f"Invalid key '{key}' in `reader_kwargs`. Valid keys are: {valid_kwargs_keys}."
                )
            if not isinstance(value, dict):
                raise ValueError(f"`reader_kwargs['{key}']` must be a dict.")
        reader_kwargs = dict(reader_kwargs)

        if kwargs:
            warnings.warn(
                "Plain keyword arguments of `from_config` are deprecated and will be removed; "
                "pass reader_kwargs={'xenium': {...}} instead.",
                FutureWarning, stacklevel=2
            )
            if "xenium" in reader_kwargs:
                raise ValueError(
                    "Reader arguments were given both as plain keyword arguments and in "
                    "`reader_kwargs['xenium']`. Use only `reader_kwargs`."
                )
            reader_kwargs["xenium"] = dict(kwargs)

        if isinstance(config, pd.DataFrame):
            config = config.reset_index(drop=True)
        else:
            config_path = Path(config)
            if config_path.suffix == '.csv':
                config = pd.read_csv(config_path, dtype=str)
            elif config_path.suffix in ('.xlsx', '.xls'):
                config = pd.read_excel(config_path, dtype=str)
            else:
                raise ValueError("Unsupported file type. Please provide a CSV or Excel file.")

        # Ensure the 'directory' column exists
        if 'directory' not in config.columns:
            raise ValueError("The configuration file must contain a 'directory' column.")

        # Get the current working directory
        current_path = Path.cwd()

        # Initialize a new InSituExperiment object
        experiment = cls()

        # Create a warning collector if collect_warnings_mode is enabled
        warning_collector = WarningCollector() if collect_warnings_mode else None

        # Pass 1: validate every row before anything is read
        has_reader_col = 'reader' in config.columns
        plan: list[tuple[Path, str]] = []
        problems: list[str] = []
        for i in range(len(config)):
            row = config.iloc[i, :]
            directory = row['directory']
            dataset_path = Path(str(directory))
            if not dataset_path.is_absolute():
                dataset_path = current_path / dataset_path

            row_reader = mode
            if has_reader_col:
                value = row['reader']
                if not pd.isna(value) and str(value).strip() != "":
                    row_reader = str(value).strip().lower()

            try:
                if not dataset_path.exists():
                    raise ValueError(f"No such directory found: {str(dataset_path)}")
                if row_reader != "auto" and row_reader not in READER_NAMES:
                    raise ValueError(
                        f"Invalid reader '{row_reader}'. Valid values are: {['auto', *READER_NAMES]}."
                    )
                if row_reader == "auto":
                    row_reader = _detect_reader(dataset_path)
            except ValueError as e:
                problems.append(f"row {i} ({directory}): {e}")
                continue
            plan.append((dataset_path, row_reader))

        if problems:
            raise ValueError(
                "Cannot create experiment, the following rows of the configuration are invalid:\n"
                + "\n".join(problems)
            )

        if kwargs and not any(r == "xenium" for _, r in plan):
            warnings.warn(
                "Plain keyword arguments were ignored because no sample is read with the 'xenium' reader.",
                UserWarning, stacklevel=2
            )

        drop_labels = ['directory'] + (['reader'] if has_reader_col else [])

        # Pass 2: read
        for i in tqdm(range(len(config))):
            row = config.iloc[i, :]
            dataset_path, resolved_reader = plan[i]

            if resolved_reader == "insitupy":
                read_kwargs = None
            else:
                read_kwargs = {"verbose": False, **reader_kwargs.get(resolved_reader, {})}

            ctx = collect_warnings(warning_collector) if collect_warnings_mode else contextlib.nullcontext()
            with ctx:
                dataset = _read_dataset(dataset_path, resolved_reader, read_kwargs)

            experiment._data.append(dataset)

            # Extract metadata from the row, excluding the 'directory' (and 'reader') column
            metadata = row.drop(labels=drop_labels).to_dict()
            slot_uid = str(uuid4()).split("-")[0]
            metadata['uid'] = slot_uid
            dataset._uid = slot_uid

            # Append the metadata to the experiment's metadata DataFrame
            experiment._metadata = pd.concat([experiment._metadata, pd.DataFrame([metadata])], ignore_index=True)

        # Print collected warnings summary at the end
        if warning_collector and len(warning_collector) > 0:
            warning_collector.print_summary()

        return experiment

    @classmethod
    def from_regions(cls,
                    data: InSituData,
                    region_key: str,
                    region_names: list[str] | str | None = None,
                    lazy: bool = False,
                    detach_transcripts: bool = True,
                    on_overlap: Literal["error", "warn", "ignore"] = "error",
                    ):
        """Creates an `InSituExperiment` object from specified regions in the given `InSituData`.

        A region key partitions the tissue, so every cell should end up in at most one
        sample. Regions that overlap within the key (by more than 1 µm²) would put the
        cells in the overlap into several samples; this is checked before cropping.

        Args:
            data (InSituData): The input data containing regions to extract.
            region_key (str): The key identifying the region of interest in `data.regions`.
            region_names (Optional[Union[List[str], str]]): Region names to include.
            lazy (bool): If ``False`` (default), transcript data is loaded into memory
                once before cropping, making per-region crops fast (pandas boolean mask
                instead of repeated Dask task-graph traversal). If ``True``, transcripts
                remain lazy; each crop reads from disk. Slower but uses less peak RAM.
            detach_transcripts (bool): If ``True`` (default), transcripts are detached
                from ``data`` before the loop so that ``deepcopy()`` inside ``crop()``
                does not copy the full transcript array on every iteration. Cropping is
                then applied directly on the shared pandas DataFrame. Set to ``False``
                to let ``crop()`` handle transcripts normally (useful for benchmarking
                or if detaching causes unexpected side-effects).
            on_overlap (Literal["error", "warn", "ignore"]): What to do if the selected
                regions overlap within ``region_key``. ``"error"`` (default) raises a
                ``ValueError``, ``"warn"`` warns and puts cells in the overlap into
                several samples, ``"ignore"`` proceeds silently.

        Returns:
            InSituExperiment: An instance containing the cropped data and metadata for the specified regions.

        Raises:
            ValueError: If ``on_overlap="error"`` and selected regions overlap, or if
                ``on_overlap`` is not one of the allowed values.
        """
        if on_overlap not in ("error", "warn", "ignore"):
            raise ValueError(f"`on_overlap` must be 'error', 'warn' or 'ignore', got {on_overlap!r}.")

        # Retrieve the regions dataframe
        region_df = data.regions[region_key]

        # check which region names are allowed
        if region_names is None:
            region_names = region_df["name"].tolist()
        else:
            # make sure region_names is a list
            region_names = convert_to_list(region_names)

        # a region key is a partition: overlapping regions would duplicate cells across samples
        if on_overlap != "ignore":
            from insitupy.utils.geo import _format_region_overlaps, _region_overlaps
            overlaps = _region_overlaps(region_df, names=region_names)
            if overlaps:
                msg = _format_region_overlaps(overlaps, key=region_key)
                if on_overlap == "error":
                    raise ValueError(msg + " Or pass on_overlap='warn' to put the cells in the overlap into several samples.")
                warnings.warn(msg, UserWarning, stacklevel=2)

        # When lazy=False, load transcripts into memory.
        # When detach_transcripts=True: compute directly to pandas and detach from
        # data so deepcopy() inside crop() does not copy the array each iteration.
        # Transcripts are restored to their original state in the finally-block.
        # When detach_transcripts=False: materialize into an in-memory Dask DF so
        # deepcopy is cheaper; data._transcripts is mutated (in-memory after return).
        transcripts_pdf = None
        original_transcripts = None
        if not lazy and data.transcripts is not None:
            warnings.warn(
                "Transcript data will be loaded into memory to speed up region cropping. "
                "This may require substantial RAM for large datasets.",
                stacklevel=2
            )
            if detach_transcripts:
                logger.info("Loading transcripts into memory...")
                transcripts_pdf = data._transcripts.compute()
                logger.info(f"Transcripts loaded: {len(transcripts_pdf):,} rows.")
                original_transcripts = data._transcripts
                data._transcripts = None                     # detach — crop() skips it
            else:
                data.materialize(layers=["transcripts"], verbose=True)

        # Initialize a new InSituExperiment object
        experiment = cls()

        try:
            for n in tqdm(sorted(region_df["name"].tolist()), desc="Iterating regions"):
                if n in region_names:
                    cropped_data = data.crop(
                        region_tuple=(region_key, n),
                        materialize_transcripts=not detach_transcripts
                    )

                    # when detached, apply transcript crop separately on the shared pandas DF
                    if detach_transcripts and transcripts_pdf is not None:
                        shape = region_df[region_df["name"] == n]["geometry"].item()
                        cropped_data.transcripts = _crop_transcripts(
                            transcript_df=transcripts_pdf,
                            shape=shape,
                        )

                    # skip regions with no cells
                    if not cropped_data.cells.is_empty and cropped_data.cells.table.n_obs == 0:
                        logger.warning(f"Region '{n}' contains no cells and will be skipped.")
                        continue

                    # create metadata
                    metadata = {"region_key": region_key, "region_name": n}

                    # add to InSituExperiment
                    experiment.add(data=cropped_data, metadata=metadata)
        finally:
            # Restore detached transcripts so the caller's object is unchanged.
            if original_transcripts is not None:
                data._transcripts = original_transcripts

        return experiment

    @classmethod
    def read(cls,
             path: str | os.PathLike | Path,
             filter_key: str | None = None) -> "InSituExperiment":
        """
        Read an InSituExperiment object from a specified folder.

        To read an InSituPy-dialect SpatialData zarr store instead, use
        :func:`insitupy.spatialdata.read_spatialdata`.

        Args:
            path: Path to the experiment directory.
            filter_key: Optional filter to apply after loading.

        Returns:
            InSituExperiment object.
        """
        return cls._read_insitupy(path, filter_key=filter_key)

    @classmethod
    def _read_insitupy(cls, path: str | os.PathLike | Path,
                       filter_key: str | None = None) -> "InSituExperiment":
        """
        Read an InSituExperiment in InSituPy format (original implementation).

        Args:
            path: Path to the InSituExperiment directory

        Returns:
            InSituExperiment in insitupy mode
        """
        path = Path(path)

        # Load metadata
        metadata = cls._read_metadata_with_schema(path)

        try:
            # load colors
            with open(path / "colors.json") as f:
                colors = json.load(f)
        except FileNotFoundError:
            colors = {}

        # Load filters (optional)
        filters = {}
        raw_composites: dict = {}
        filters_path = path / "filters.json"
        if filters_path.exists():
            try:
                with open(filters_path) as f:
                    filters_payload = json.load(f)
            except Exception as err:
                raise ValueError(
                    f"Could not load filters.json at '{filters_path}': {err}"
                ) from err

            if not isinstance(filters_payload, dict):
                raise ValueError(
                    "Invalid filters schema: expected a JSON object with keys 'version' and 'filters'."
                )

            version = filters_payload.get("version", None)
            filters = filters_payload.get("filters", None)

            if version not in _SUPPORTED_FILTER_VERSIONS:
                raise ValueError(
                    f"Unsupported filters schema version: {version}. "
                    f"Supported versions: {sorted(_SUPPORTED_FILTER_VERSIONS)}."
                )

            if not isinstance(filters, dict):
                raise ValueError(
                    "Invalid filters schema: 'filters' must be a dictionary mapping filter keys to filter entries."
                )

            if version == 2:
                raw_composites = filters_payload.get("composites", {}) or {}

        # Load each dataset (order on disk is not authoritative)
        loaded = []
        dataset_paths = _list_dataset_dirs(path)
        for dataset_path in tqdm(dataset_paths):
            dataset = InSituData.read(dataset_path, load_all=False)
            loaded.append(dataset)

        # Pair datasets to metadata rows by uid (see _pair_loaded_datasets); orphan
        # data-* dirs (e.g. from remove() without delete_from_disk) are skipped with a
        # warning, a metadata uid with no dir raises, pre-uid stores fall back to
        # positional pairing with an equal-count check.
        data = cls._pair_loaded_datasets(loaded, metadata, path)

        # Create a new InSituExperiment object
        experiment = cls()
        experiment._metadata = metadata
        experiment._data = data
        experiment._path = path
        experiment._colors = experiment._normalize_colors_store(colors, experiment._default_color_layer())
        experiment._filters = {}
        experiment._composites = {}

        # Backfill _uid from experiment metadata for legacy datasets (saved before uid feature)
        if "uid" in metadata.columns:
            backfilled = []
            for i, dataset in enumerate(data):
                if dataset._uid is None and i < len(metadata):
                    uid_val = metadata.iloc[i]["uid"]
                    if pd.notna(uid_val):
                        dataset._uid = uid_val
                        backfilled.append(i)
            if backfilled:
                warnings.warn(
                    f"{len(backfilled)} dataset(s) had no uid stored on disk and were "
                    f"backfilled from the experiment metadata. Call exp.save() to persist the uids to each dataset's .ispy file.",
                    UserWarning,
                    stacklevel=2,
                )

        # Validate and store filters
        if filters:
            for name, entry in filters.items():
                spec = FilterSpec.from_entry(name, entry)
                mask = spec.mask
                note = spec.note
                mask_arr = np.asarray(mask, dtype=bool)
                if len(mask_arr) != len(metadata):
                    warnings.warn(
                        f"Filter '{name}' length ({len(mask_arr)}) does not match metadata length "
                        f"({len(metadata)}). Skipping this filter.",
                        UserWarning,
                        stacklevel=2
                    )
                    continue
                experiment._filters[name] = {
                    "mask": mask_arr.tolist(),
                    "note": note,
                }

        for name, entry in raw_composites.items():
            try:
                comp = CompositeFilterSpec.from_entry(name, entry)
                experiment._composites[name] = comp.to_dict()
            except (ValueError, KeyError) as err:
                warnings.warn(
                    f"Could not load composite filter '{name}': {err}. Skipping.",
                    UserWarning,
                    stacklevel=2,
                )

        _warn_if_trash(path, stacklevel=4)

        if filter_key is not None:
            if filter_key not in experiment._filters and filter_key not in experiment._composites:
                raise KeyError(
                    f"Filter '{filter_key}' not found. "
                    f"Available filters: {list(experiment.filters.keys())}"
                )
            experiment = experiment.filters.apply(filter_key)

        return experiment

    @staticmethod
    def _pair_loaded_datasets(loaded, metadata, path):
        """Order loaded datasets to match metadata rows by uid.

        Modern stores persist a uid in each ``data-*/.ispy`` file and in the
        metadata ``uid`` column. Pairing by uid means a stray ``data-*``
        directory (e.g. left behind by ``remove(delete_from_disk=False)`` or a
        manual copy) can never be silently mispaired with a metadata row.
        Positional pairing is used only for genuine pre-uid stores (no
        per-dataset uid persisted), and then only when the counts match.

        Returns the datasets ordered to the metadata rows.
        """
        if not loaded:
            # No 'data-*' directories on disk at all (e.g. a metadata-only
            # legacy migration fixture). Nothing to pair; preserve the
            # pre-existing behaviour of returning an empty list rather than
            # raising a count-mismatch error that only makes sense when at
            # least one dataset was actually loaded.
            return loaded

        has_meta_uid = "uid" in metadata.columns
        disk_uids = [d._uid for d in loaded]
        all_have_uid = len(loaded) > 0 and all(u is not None for u in disk_uids)
        none_have_uid = all(u is None for u in disk_uids)

        # Pre-uid store: positional fallback, equal counts required.
        if not has_meta_uid or none_have_uid:
            if len(loaded) != len(metadata):
                raise ValueError(
                    f"Cannot read experiment at '{path}': found {len(loaded)} "
                    f"'data-*' director(ies) but {len(metadata)} metadata row(s). "
                    "This store predates per-dataset uids, so datasets cannot be "
                    "paired by uid, and the counts do not match. A 'data-*' "
                    "directory was most likely left behind (e.g. by remove() "
                    "without delete_from_disk). Remove the stray directory or "
                    "re-save the experiment, then read again."
                )
            return loaded  # positional; legacy backfill fills _uid from metadata

        # Mixed store: some directories predate uids, some do not -> unsafe to pair.
        if not all_have_uid:
            raise ValueError(
                f"Cannot read experiment at '{path}': some 'data-*' directories "
                "carry a per-dataset uid and some do not, so datasets cannot be "
                "reliably paired with metadata rows. Re-save the experiment "
                "(exp.save()) so every dataset persists its uid, then read again."
            )

        # Modern store: pair by uid.
        by_uid = {}
        for d in loaded:
            if d._uid in by_uid:
                raise ValueError(
                    f"Cannot read experiment at '{path}': two 'data-*' directories "
                    f"share the uid '{d._uid}', so pairing with metadata is "
                    "ambiguous. Remove or re-key the duplicate directory."
                )
            by_uid[d._uid] = d

        ordered, missing = [], []
        for u in list(metadata["uid"]):
            if u in by_uid:
                ordered.append(by_uid.pop(u))
            else:
                missing.append(u)

        if missing:
            raise ValueError(
                f"Cannot read experiment at '{path}': metadata references uid(s) "
                f"{missing} with no matching 'data-*' directory on disk. The "
                "dataset directory is missing or was deleted. Restore it or drop "
                "the metadata row(s) and re-save."
            )

        # Any leftover on-disk uids are orphan directories -> warn and skip.
        if by_uid:
            orphan_uids = list(by_uid)
            warnings.warn(
                f"Skipping {len(orphan_uids)} 'data-*' director(ies) whose uid is "
                f"not in the experiment metadata (orphans, e.g. from remove() "
                f"without delete_from_disk): {orphan_uids}. Delete them manually if "
                "unwanted.",
                UserWarning,
                stacklevel=2,
            )

        return ordered

    def _build_filters_payload(self) -> dict[str, Any]:
        """Build versioned JSON payload for ``filters.json``."""
        payload: dict[str, Any] = {
            "version": _FILTERS_SCHEMA_VERSION,
            "filters": {},
            "composites": {},
        }

        for key, entry in self._filters.items():
            spec = FilterSpec.from_entry(key, entry)
            payload["filters"][key] = spec.to_dict()

        for key, entry in self._composites.items():
            comp = CompositeFilterSpec.from_entry(key, entry)
            payload["composites"][key] = comp.to_dict()

        return payload

    def _resolve_color_layer(self, cells_layer: str | None) -> str:
        """Return the concrete layer-name string used as a colors-store key.

        ``None`` resolves to the first dataset's main cells layer (datasets are
        expected to share layer naming in practice). An explicit ``cells_layer``
        is returned unchanged.
        """
        if cells_layer is not None:
            return cells_layer
        # Iterate self._data directly (not self.iterdata()): this is called from
        # load sites where metadata rows may outnumber loaded datasets (e.g. a
        # metadata-only reload with no on-disk data-* directories yet).
        for xd in self._data:
            if xd.cells.is_empty:
                continue
            _, name = _get_cell_layer(cells=xd.cells, cells_layer=None, return_layer_name=True)
            return name
        return "main"

    def _default_color_layer(self) -> str:
        """Return the concrete layer-name string for the experiment's default (main) layer."""
        return self._resolve_color_layer(None)

    def _apply_colors(
        self,
        obs_col: str,
        color_dict: dict,
        cells_layer: str | None = None,
        palette: ListedColormap = DEFAULT_CATEGORICAL_CMAP,
    ):
        """Store an intent color dict and write an aligned hex list into every sample's ``.uns``.

        Categories present in ``color_dict`` keep the user's exact color; any
        category absent from it gets a deterministic palette color in ``.uns``
        only - the stored intent (``self._colors``) keeps just what was assigned.
        Missing categories get a palette color by their position in the sorted
        union of categories across all samples in the experiment (or view), so
        a label gets the same fallback color on every sample.
        """
        layer_name = self._resolve_color_layer(cells_layer)
        color_dict = dict(color_dict)
        self._colors.setdefault(layer_name, {})[obs_col] = color_dict

        # Pre-pass: build one experiment-wide fallback map so a category missing
        # from color_dict gets the same color regardless of which sample it is
        # looked up on (a sample-local index would give it a different color if
        # samples have different category sets).
        collected = []
        for _, xd in self.iterdata():
            celldata = _get_cell_layer(cells=xd.cells, cells_layer=cells_layer)
            if obs_col not in celldata.table.obs.columns:
                continue
            collected.append(celldata.table.obs[obs_col])
        fallback = _fallback_category_colors(collected, palette)

        uns_key = f"{obs_col}_colors"
        for _, xd in self.iterdata():
            celldata = _get_cell_layer(cells=xd.cells, cells_layer=cells_layer)
            if obs_col not in celldata.table.obs.columns:
                continue
            col = celldata.table.obs[obs_col]
            if not hasattr(col, "cat"):
                celldata.table.obs[obs_col] = col.astype("category")
            cats = celldata.table.obs[obs_col].cat.categories.values
            celldata.table.uns[uns_key] = [
                to_hex(color_dict[c], keep_alpha=False) if c in color_dict
                else fallback[c]
                for c in cats
            ]

    def _remove_colors(self, obs_col: str, cells_layer: str | None = None):
        """Remove the stored color dict for *obs_col* on *cells_layer* and clear
        ``.uns[f"{obs_col}_colors"]`` on every sample.

        Raises ``KeyError`` if *obs_col* is not present in the color store for
        that layer, before touching any sample's ``.uns``.
        """
        layer_name = self._resolve_color_layer(cells_layer)
        if obs_col not in self._colors.get(layer_name, {}):
            raise KeyError(obs_col)
        del self._colors[layer_name][obs_col]
        if not self._colors[layer_name]:
            del self._colors[layer_name]

        uns_key = f"{obs_col}_colors"
        for _, xd in self.iterdata():
            if xd.cells.is_empty:
                continue
            if cells_layer is not None and cells_layer not in xd.cells.keys():
                continue
            celldata = _get_cell_layer(cells=xd.cells, cells_layer=cells_layer)
            celldata.table.uns.pop(uns_key, None)

    def _check_obs_uniqueness(
        self,
        cells_layer: str | None = None
        ):
        """
        Check if the observation names are unique across all datasets.

        Args:
            cells_layer (Optional[str]): The layer in `xd.cells` to access. Defaults to None.

        Raises:
            Warning: If observation names are not unique across all datasets.
        """
        # get obs dataframes
        obs_list = []
        for _, d in self.iterdata():
            if not d.cells.is_empty:
                celldata = _get_cell_layer(cells=d.cells, cells_layer=cells_layer)
                obs_list.append(celldata.table.obs)

        # concatenate the obs dataframes
        if not obs_list:
            return
        all_obs = pd.concat(obs_list, axis=0, ignore_index=False)
        if not all_obs.index.is_unique:
            logger.warning("Observation names are not unique across all datasets.")

    def _create_categorical_color_dict(
        self,
        obs_col: str,
        cells_layer: str | None = None,
        palette: ListedColormap = DEFAULT_CATEGORICAL_CMAP
        ) -> dict:
        """Create a color dictionary for categorical data."""
        cols = []
        for _, xd in self.iterdata():
            celldata = _get_cell_layer(cells=xd.cells, cells_layer=cells_layer)
            if obs_col in celldata.table.obs.columns:
                if celldata.table.obs[obs_col].isna().all():
                    raise ValueError(f"Column '{obs_col}' in obs contains only NaNs. Cannot create color dictionary.")
                cols.append(np.asarray(_parse_unique_categories(celldata.table.obs[obs_col])))

        if len(cols) > 0:
            all_cats = np.sort(np.unique(np.concatenate(cols)))

            # create color dict
            color_dict = map_to_colors(all_cats, palette=palette)
            return color_dict
        else:
            return None

    def _stored_uns_colors(
        self,
        obs_col: str,
        cells_layer: str | None = None,
    ) -> tuple[dict, bool]:
        """Collect complete colors stored in the samples' ``uns['{obs_col}_colors']``.

        Returns ``(merged, conflict)``; samples without usable stored colors (missing,
        shorter than the categories, or a non-categorical column) are ignored.
        """
        collected = []
        for _, xd in self.iterdata():
            table = _get_cell_layer(cells=xd.cells, cells_layer=cells_layer).table
            if obs_col in table.obs.columns:
                collected.append(_stored_color_dict(table, obs_col, table.obs[obs_col]))
        return _merge_available_stored_colors(collected)

    @staticmethod
    def _normalize_colors_store(raw: dict, default_layer: str) -> dict:
        """Return colors in nested ``{layer: {key: {cat: hex}}}`` form, migrating legacy flat files.

        Detection keys on value *shape* (nested = value-of-value is a dict), not on
        names, so an old flat ``{obs_col: {category: hex}}`` file is distinguished
        from an already-nested ``{cells_layer: {obs_col: {category: hex}}}`` file
        regardless of what the obs columns/layers happen to be named.
        """
        if not raw:
            return {}
        for top_v in raw.values():
            if isinstance(top_v, dict) and top_v:
                inner = next(iter(top_v.values()))
                if isinstance(inner, dict):
                    return raw  # already nested
            break
        logger.info(
            "Migrating legacy flat colors.json to layer-nested format under "
            f"cells_layer='{default_layer}'."
        )
        return {default_layer: raw}

    def calculate_qc_metrics(
        self,
        cells_layer: str | None = None,
        layer: str = None,
        force_layer: bool = False,
        add_to_metadata: bool = True,
        return_metrics: bool = False,
    ) -> dict | None:
        """
        Calculate quality control metrics for the InSituExperiment.

        Args:
            cells_layer: The layer of cells to use. Defaults to None.
            layer: The layer of the AnnData object to use for calculations.
                If None, uses adata.X or 'counts' layer if X is not integer counts.
            force_layer: Whether to use specified layer even if not integer counts.
            add_to_metadata: Whether to add metrics to exp._metadata. Default True.
            return_metrics: Whether to return metrics as dict. Default False.

        Returns:
            If return_metrics is True, returns dict with 'median_genes_per_cell'
            and 'median_transcripts_per_cell' lists. Otherwise returns None.
        """
        warnings.warn(
            "InSituExperiment.calculate_qc_metrics is deprecated and will be removed in "
            "a future release. Compute per-cell QC with "
            "pp.calculate_qc_metrics(exp, cells_layer=...) and aggregate per dataset with "
            "exp.qc_summary(cells_layer=...).",
            DeprecationWarning,
            stacklevel=2,
        )
        from insitupy.utils._checks import _calculate_single_metrics

        median_genes = []
        median_transcripts = []
        num_cells = []

        stale_summary = _StaleNucleusMapSummary()
        for _, dataset in self.iterdata():
            if dataset.cells.is_empty:
                logger.warning("Cells were not loaded. Loading cells.")
                with stale_summary.watch():
                    dataset.load_cells()

            celldata = _get_cell_layer(cells=dataset.cells, cells_layer=cells_layer)
            m_genes, m_transcripts = _calculate_single_metrics(
                celldata.table, layer=layer, force_layer=force_layer
            )
            median_genes.append(m_genes)
            median_transcripts.append(m_transcripts)
            num_cells.append(celldata.table.n_obs)
        stale_summary.emit()

        # Create column names with optional cells_layer suffix
        suffix = f" ('{cells_layer}')" if cells_layer else ""
        genes_col = f"median_genes_per_cell{suffix}"
        transcripts_col = f"median_transcripts_per_cell{suffix}"
        cells_col = f"num_cells{suffix}"

        if add_to_metadata:
            self._metadata[genes_col] = median_genes
            self._metadata[transcripts_col] = median_transcripts
            self._metadata[cells_col] = num_cells

        if return_metrics:
            return {
                genes_col: median_genes,
                transcripts_col: median_transcripts,
                cells_col: num_cells,
            }

    def qc_summary(
        self,
        cells_layer: str | None = None,
        add_to_metadata: bool = False,
    ) -> pd.DataFrame:
        """
        Summarize per-cell QC metrics into a per-dataset table.

        Reads the QC columns produced by :func:`insitupy.pp.calculate_qc_metrics`
        from each sample's cell table ``obs`` and aggregates them per dataset.
        This does **not** recompute the metrics — run
        ``pp.calculate_qc_metrics(exp, cells_layer=...)`` first.

        Args:
            cells_layer: Cell segmentation layer to summarize. Defaults to None
                (the main layer). QC metrics are stored per layer, so this must
                match the layer passed to ``pp.calculate_qc_metrics``.
            add_to_metadata: If True, also write the summary columns into
                ``exp.metadata`` (default False). For a non-main layer the columns
                are suffixed with `` (<layer>)`` so layers do not overwrite each
                other. On an ``InSituExperimentView`` this writes to the view's
                own (in-memory, subset) metadata and does **not** propagate to the
                parent experiment; persist with ``view.save_metadata()``.

        Returns:
            pandas.DataFrame: One row per dataset, indexed by ``uid``, with columns
            ``cells_layer``, ``n_cells``, ``median_total_counts``,
            ``mean_total_counts``, ``median_n_genes_by_counts``,
            ``mean_n_genes_by_counts``. ``df.attrs["cells_layer"]`` records the
            resolved layer.

        Raises:
            ValueError: If the required QC columns are not present in the selected
                layer's ``obs`` (i.e. ``pp.calculate_qc_metrics`` was not run for
                that layer).
        """
        required = ["total_counts", "n_genes_by_counts"]
        uids, layer_names = [], []
        n_cells, med_counts, mean_counts, med_genes, mean_genes = [], [], [], [], []

        stale_summary = _StaleNucleusMapSummary()
        for row, dataset in self.iterdata():
            if dataset.cells.is_empty:
                logger.warning("Cells were not loaded. Loading cells.")
                with stale_summary.watch():
                    dataset.load_cells()

            celldata, resolved_layer = _get_cell_layer(
                cells=dataset.cells, cells_layer=cells_layer, return_layer_name=True
            )
            obs = celldata.table.obs
            missing = [c for c in required if c not in obs]
            if missing:
                raise ValueError(
                    f"QC columns {missing} not found in obs of cells layer "
                    f"'{resolved_layer}'. Run "
                    f"pp.calculate_qc_metrics(exp, cells_layer={cells_layer!r}) first."
                )

            uids.append(row["uid"])
            layer_names.append(resolved_layer)
            n_cells.append(celldata.table.n_obs)
            med_counts.append(obs["total_counts"].median())
            mean_counts.append(obs["total_counts"].mean())
            med_genes.append(obs["n_genes_by_counts"].median())
            mean_genes.append(obs["n_genes_by_counts"].mean())
        stale_summary.emit()

        summary = pd.DataFrame(
            {
                "cells_layer": layer_names,
                "n_cells": n_cells,
                "median_total_counts": med_counts,
                "mean_total_counts": mean_counts,
                "median_n_genes_by_counts": med_genes,
                "mean_n_genes_by_counts": mean_genes,
            },
            index=pd.Index(uids, name="uid"),
        )
        summary.attrs["cells_layer"] = cells_layer if cells_layer is not None else (
            layer_names[0] if layer_names else None
        )

        if add_to_metadata:
            suffix = "" if cells_layer is None else f" ({cells_layer})"
            metric_cols = [
                "n_cells", "median_total_counts", "mean_total_counts",
                "median_n_genes_by_counts", "mean_n_genes_by_counts",
            ]
            for col in metric_cols:
                self._metadata[f"{col}{suffix}"] = summary[col].to_numpy()

        return summary


class InSituExperimentView(InSituExperiment):
    """Lightweight linked view of an InSituExperiment subset.

    Dataset references are shared with the parent experiment. Mutating
    ``view._data[i]`` (or any attribute reached through it, such as
    ``view.cells[...]``, ``xd.cells.table``, or annotation/region containers)
    mutates the parent's state in place. Methods that mutate dataset internals
    on a view — for example ``sync_colors``, ``import_from_anndata``,
    ``import_from_table``, ``calculate_metrics``, ``save_cells`` — propagate to
    the parent. This is deliberate (a view is a lightweight filter, not a copy);
    use ``view.saveas(path)`` to materialise an independent copy.

    Note on ``sync_colors`` specifically: the per-sample ``.uns[f"{key}_colors"]``
    write-through described above does propagate to the parent (samples are shared).
    The experiment-level "intent" record - ``self._colors``, exposed via ``.colors`` -
    is deep-copied at view-creation time and is not shared afterward. Colors synced
    through a view remain visible on that same view instance (so a single
    ``pl.spatial(view, ...)`` or ``pl.cellular_composition(view, ...)`` call is
    self-consistent), but they are not written back to the parent's ``._colors`` and
    are lost once the view is discarded. Re-syncing the same key later - on the parent,
    or on a different view with a different sample subset - can pick a different
    automatic color assignment if the set of categories present differs between
    subsets. Call ``sync_colors()`` on the parent experiment first, before creating
    views, if consistent colors across multiple views/plots matter.
    """

    @property
    def is_view(self) -> bool:
        """Return True; this object is a linked view of a parent experiment."""
        return True

    def build_table(self, *args, **kwargs):
        """Raise NotImplementedError — views cannot build their own table.

        ``build_table`` writes to the experiment's save directory. A view
        shares its save path with the parent, so writing would corrupt the
        parent's table. Build the table on the parent experiment and access
        the view's correct gene set automatically via ``view.table[<layer>]``
        — which returns the inner join over only the view's datasets.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "build_table() is not supported on an InSituExperimentView. "
            "Call build_table() on the parent experiment; view.table[<layer>] "
            "then automatically returns the correct gene set for this view's datasets."
        )

    def add(self, *args, **kwargs):
        """Raise NotImplementedError — datasets cannot be added to a view.

        A view is a linked subset of the parent experiment.  Adding a dataset
        would extend the parent's ``_data`` without updating the parent's
        ``_metadata`` and ``_filters`` in a consistent way.  Call ``add()``
        on the parent experiment directly.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "add() is not supported on an InSituExperimentView. "
            "Call add() on the parent experiment instead."
        )

    def reload(self, skip=None, verbose=True):
        """Reload only the datasets included in this view from disk.

        Unlike the base ``reload``, this override does **not** re-read the
        experiment-level metadata, colors, or filters from the parent path.
        Those files describe the full experiment; overwriting the view's
        in-memory slices with the full-experiment data would desync the view.

        Args:
            skip: Modality name(s) forwarded to each dataset's reload.
            verbose: If True, log progress.
        """
        if verbose:
            logger.info(
                "Reloading %d dataset(s) in view (skipping experiment-level files).",
                len(self._data),
            )
        for xd in self._data:
            xd.reload(skip=skip, verbose=False)

    def copy(self):
        """Return a standalone deep copy of this view as a plain InSituExperiment.

        Unlike the base ``copy`` (which returns another view), this override
        returns an independent ``InSituExperiment`` with deep-copied datasets,
        metadata, colors, and filters.  Mutating the returned object does not
        affect the parent experiment.

        Returns:
            InSituExperiment: A deep copy of this view's content.
        """
        new = InSituExperiment()
        new._data = [deepcopy(d) for d in self._data]
        new._metadata = self._metadata.reset_index(drop=True).copy()
        new._colors = deepcopy(self._colors)
        new._filters = deepcopy(self._filters)
        new._composites = deepcopy(self._composites)
        new._applied_filters = []
        new._parent_indices = None
        new._path = None
        return new

    def save_metadata(
        self,
        path: str | os.PathLike | Path | None = None,
        overwrite: bool = True,
    ):
        """Save view metadata by merging changes back into the full on-disk metadata.

        Rather than writing only the view's subset rows (which would silently drop all
        non-selected datasets from the file), this method:

        1. Loads the full metadata from the parent experiment path (``self.path``).
        2. Updates matching rows using the ``uid`` column.
        3. Adds any new columns that exist in the view but not on disk, filling
           non-view rows with ``pd.NA``.
        4. Writes the complete merged metadata to ``path`` (or ``self.path`` if
           ``path`` is None).

        Args:
            path: Directory where metadata files should be written.
                If None, uses ``self.path`` (the parent experiment path).
            overwrite: If True, overwrite existing metadata files.

        Raises:
            ValueError: If neither ``path`` nor ``self.path`` is set, or if the
                on-disk metadata has no ``uid`` column (legacy format).
            FileExistsError: If metadata files exist and ``overwrite`` is False.
        """
        if self.path is None:
            raise ValueError(
                "Cannot save view metadata: the parent experiment path is not set. "
                "Load the experiment from disk before calling save_metadata() on a view."
            )

        # Load the authoritative full metadata from the parent path.
        on_disk = self._read_metadata_with_schema(self.path)

        if "uid" not in on_disk.columns:
            raise ValueError(
                "The on-disk metadata has no 'uid' column. "
                "This experiment was saved with an older version of InSituPy that did not "
                "assign UIDs. Re-add all datasets and save the full experiment first."
            )
        if "uid" not in self._metadata.columns:
            raise ValueError(
                "The view metadata has no 'uid' column and cannot be safely merged."
            )

        # Merge: update only the rows present in this view, keyed by uid.
        on_disk_idx = on_disk.set_index("uid")
        view_idx = self._metadata.set_index("uid")

        # Add columns that are new in the view (e.g., from add_metadata_column).
        for col in view_idx.columns:
            if col not in on_disk_idx.columns:
                on_disk_idx[col] = pd.NA

        on_disk_idx.update(view_idx)
        merged = on_disk_idx.reset_index()

        # Resolve write path.
        write_path = Path(path) if path is not None else self.path
        write_path.mkdir(parents=True, exist_ok=True)

        parquet_path = write_path / _METADATA_PARQUET_FILENAME
        csv_path = write_path / "metadata.csv"

        if (parquet_path.exists() or csv_path.exists()) and not overwrite:
            raise FileExistsError(
                "Metadata file(s) already exist. "
                f"Found: {parquet_path} and/or {csv_path}. "
                "Set `overwrite=True` to replace them."
            )

        tmp_path = write_path / "metadata.parquet.tmp"
        merged.to_parquet(tmp_path, index=False)
        tmp_path.replace(parquet_path)

        tmp_csv_path = write_path / "metadata.csv.tmp"
        with open(tmp_csv_path, "w", newline="") as f:
            f.write("# AUTO-GENERATED — human-readable export only; edits are ignored (canonical data is in metadata.parquet)\n")
            merged.to_csv(f, index=True)
        tmp_csv_path.replace(csv_path)

        stale_schema = self._metadata_schema_path(write_path)
        if stale_schema.exists():
            stale_schema.unlink()

    def save_colors(
        self,
        path: str | os.PathLike | Path | None = None,
        overwrite: bool = True,
    ):
        """Save view colors by merging with the parent's on-disk ``colors.json``.

        Loads the parent's existing color dict from ``self.path``, merges the
        view's colors on top (view wins on shared keys), and writes the result.
        This prevents view-only ``sync_colors`` calls from silently deleting
        color entries for datasets not included in the view.

        Args:
            path: Directory where ``colors.json`` should be written.
                If None, uses ``self.path``.
            overwrite: If True, overwrite an existing ``colors.json``.

        Raises:
            ValueError: If ``self.path`` is not set.
            FileExistsError: If ``colors.json`` exists and ``overwrite`` is False.
        """
        if self.path is None:
            raise ValueError(
                "Cannot save view colors: parent experiment path is not set."
            )

        on_disk_path = self.path / "colors.json"
        if on_disk_path.exists():
            on_disk = read_json(on_disk_path)
        else:
            on_disk = {}

        merged = deepcopy(on_disk)
        for layer, keydict in self._colors.items():
            merged.setdefault(layer, {}).update(keydict)

        write_path = Path(path) if path is not None else self.path
        write_path.mkdir(parents=True, exist_ok=True)
        colors_path = write_path / "colors.json"

        if colors_path.exists() and not overwrite:
            raise FileExistsError(
                f"File already exists: {colors_path}. Set `overwrite=True` to replace it."
            )

        with open(colors_path, "w") as f:
            json.dump(merged, f)

    def save_filters(
        self,
        path: str | os.PathLike | Path | None = None,
        overwrite: bool = True,
    ):
        """Save view filters by merging masks back into the parent's ``filters.json``.

        Loads the full filter payload from the parent path (``self.path``),
        splices the view's per-filter masks into the full-length parent masks
        keyed by ``uid``, and writes the merged result. This mirrors the
        behaviour of :meth:`save_metadata` and prevents view-sliced (shorter)
        masks from being written back to the parent file.

        New filters created on the view are added with ``False`` for all rows
        outside the view. Composite filters are merged by key.

        Args:
            path: Directory where ``filters.json`` should be written.
                If None, uses ``self.path``.
            overwrite: If True, overwrite an existing ``filters.json``.

        Raises:
            ValueError: If ``self.path`` is not set, or if the on-disk or view
                metadata lacks a ``uid`` column (legacy format).
            FileExistsError: If ``filters.json`` exists and ``overwrite`` is False.
        """
        if self.path is None:
            raise ValueError(
                "Cannot save view filters: parent experiment path is not set."
            )

        on_disk_meta = self._read_metadata_with_schema(self.path)
        if "uid" not in on_disk_meta.columns:
            raise ValueError(
                "Cannot save view filters: the on-disk metadata has no 'uid' column. "
                "This experiment was saved with an older version of InSituPy that did not "
                "assign UIDs. Re-save the full experiment first."
            )
        if "uid" not in self._metadata.columns:
            raise ValueError(
                "Cannot save view filters: the view metadata has no 'uid' column and "
                "cannot be safely merged back into the parent."
            )

        write_path = Path(path) if path is not None else self.path
        write_path.mkdir(parents=True, exist_ok=True)

        filters_json_path = write_path / "filters.json"
        if filters_json_path.exists() and not overwrite:
            raise FileExistsError(
                f"File already exists: {filters_json_path}. Set `overwrite=True` to replace it."
            )

        # Load on-disk filter payload from parent path.
        on_disk_path = self.path / "filters.json"
        if on_disk_path.exists():
            payload = read_json(on_disk_path)
        else:
            payload = {
                "version": _FILTERS_SCHEMA_VERSION,
                "filters": {},
                "composites": {},
            }

        if "filters" not in payload:
            payload["filters"] = {}
        if "composites" not in payload:
            payload["composites"] = {}
        payload["version"] = _FILTERS_SCHEMA_VERSION

        n_parent = len(on_disk_meta)

        on_disk_uids = on_disk_meta["uid"].tolist()
        if len(set(on_disk_uids)) != len(on_disk_uids):
            raise ValueError(
                "Cannot save view filters: the on-disk metadata has duplicate 'uid' values, "
                "so filter masks cannot be unambiguously merged back."
            )
        uid_to_pos = {uid: pos for pos, uid in enumerate(on_disk_uids)}

        view_uids = self._metadata["uid"].tolist()
        keep = np.array([uid in uid_to_pos for uid in view_uids], dtype=bool)
        positions = np.array(
            [uid_to_pos[uid] for uid in view_uids if uid in uid_to_pos], dtype=int
        )

        for key, entry in self._filters.items():
            view_mask = np.asarray(FilterSpec.from_entry(key, entry).mask, dtype=bool)
            existing = payload["filters"].get(key)
            if existing is not None:
                existing_arr = np.asarray(existing["mask"], dtype=bool)
                full = existing_arr.copy() if len(existing_arr) == n_parent else np.zeros(n_parent, dtype=bool)
            else:
                full = np.zeros(n_parent, dtype=bool)
            full[positions] = view_mask[keep]
            payload["filters"][key] = {
                "mask": full.tolist(),
                "note": entry.get("note"),
            }
            # A key lives in exactly one store; drop a stale on-disk composite that the
            # view replaced with a base filter (overwrite=True).
            payload["composites"].pop(key, None)

        for key, entry in self._composites.items():
            payload["composites"][key] = CompositeFilterSpec.from_entry(key, entry).to_dict()
            payload["filters"].pop(key, None)

        with open(filters_json_path, "w") as f:
            json.dump(payload, f)

    def saveas(
        self,
        path: str | os.PathLike | Path,
        overwrite: bool = False,
        verbose: bool = False,
        collect_warnings_mode: bool = True,
        free_after_save: bool = False,
        **kwargs,
    ):
        """Export this view to a standalone InSituExperiment at *path*.

        Materialises the view into a plain :class:`InSituExperiment` (copying
        the view's datasets, metadata, colors, and filters) and delegates to the
        base :meth:`~InSituExperiment.saveas`. The resulting directory is a
        self-contained experiment with ``len(view)`` datasets and
        correctly-sized filter masks.

        ``self._path`` is **not** mutated. To work with the exported experiment,
        re-read it from *path*::

            view.saveas("/path/to/export")
            exported = InSituExperiment.read("/path/to/export")

        Args:
            path: Destination directory.
            overwrite: If True, overwrite an existing directory at *path*.
            verbose: If True, print verbose output.
            collect_warnings_mode: Collect and print warnings after save.
            free_after_save: **Not supported on a view** — must be False. A view
                shares its datasets with the parent experiment, so releasing
                their in-memory data would also empty the parent. Passing True
                raises ``ValueError``; materialise first
                (``view.copy().saveas(path, free_after_save=True)``) instead.
            **kwargs: Forwarded to :meth:`InSituData.saveas` for each dataset.

        Raises:
            ValueError: If ``free_after_save=True`` (unsupported on a view).
        """
        if free_after_save:
            raise ValueError(
                "free_after_save=True is not supported on an InSituExperimentView. "
                "A view shares its datasets with the parent experiment, so releasing "
                "their in-memory data would also empty the parent. To export with "
                "memory release, materialise the view first: "
                "view.copy().saveas(path, free_after_save=True)."
            )

        materialised = InSituExperiment()
        materialised._data = list(self._data)
        materialised._metadata = self._metadata.reset_index(drop=True).copy()
        materialised._colors = deepcopy(self._colors)
        materialised._filters = deepcopy(self._filters)
        materialised._composites = deepcopy(self._composites)
        materialised._applied_filters = []
        materialised._parent_indices = None

        # Snapshot child _paths: the base saveas (with R8) repaths each dataset
        # object's _path to the export location. Because materialised shares
        # those objects with the parent, we must restore the originals so the
        # parent's save()/path guard keeps working.
        original_child_paths = [xd._path for xd in self._data]
        try:
            materialised.saveas(
                path,
                overwrite=overwrite,
                verbose=verbose,
                collect_warnings_mode=collect_warnings_mode,
                free_after_save=free_after_save,
                **kwargs,
            )
        finally:
            for xd, original in zip(self._data, original_child_paths):
                xd._path = original

    @property
    def table(self) -> "ViewTableAccessor":
        """Dict-like accessor for per-cells-layer concatenated tables (view-filtered).

        Returns an accessor that loads the AnnData for a specific layer and
        row-filters it to only the samples present in this view::

            view.table["main"]   # AnnData filtered to this view's samples
            view.table.keys()    # available layer names (from parent path)

        Requires the parent experiment to have called :meth:`build_table` first.

        .. note::
            This feature is experimental and may change in future versions.
        """
        return ViewTableAccessor(self)
