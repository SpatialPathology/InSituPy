
import functools as ft
import logging
import os
import re
import shutil
import zipfile
from copy import deepcopy
from datetime import datetime
from numbers import Number
from os.path import abspath, relpath
from pathlib import Path
from typing import Literal
from uuid import uuid4
from warnings import warn

logger = logging.getLogger(__name__)

import dask.dataframe as dd
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pyarrow import ArrowInvalid
from tqdm import tqdm

from insitupy._constants import (
    CACHE,
    ISPY_METADATA_FILE,
    LOAD_FUNCS,
    MODALITIES,
    MODALITIES_COLOR_DICT,
    with_insitupy_style,
)
from insitupy._core._commit import (
    discard_new_saves,
    on_disk_latest_uid,
    prune_uncommitted,
    resolve_committed_dir,
)
from insitupy._exceptions import (
    InSituDataConstructorPathError,
    ModalityNotFoundError,
    ModalityNotFoundWarning,
    NoImageOverlapError,
    ProjectDivergedError,
)
from insitupy._io.files import (
    atomic_replace_dir,
    check_overwrite_and_remove_if_true,
    read_json,
    write_dict_to_json,
)
from insitupy._textformat import textformat as tf
from insitupy._version import __version__
from insitupy._warnings import NoProjectLoadWarning
from insitupy.containers import (
    AnnotationsData,
    ImageData,
    MultiCellData,
    MultiSpatialUnitsData,
    RegionsData,
    SpatialUnitsData,
)
from insitupy.containers._utils import _get_cell_layer, _get_table_layer
from insitupy.containers.io import (
    _read_multicelldata,
    _read_multispatialunitsdata,
    _read_shapesdata,
    _save_annotations,
    _save_cells,
    _save_images,
    _save_regions,
    _save_transcripts,
    _save_units,
)
from insitupy.utils.geo import _fast_query_points_within_polygon
from insitupy.utils.utils import _crop_transcripts, convert_to_list

# Cache directory for annotation snapshots written by InSituData.quicksave().
_QUICKSAVE_DIR = CACHE / "quicksaves"
# name parts written by quicksave(): savetime "%y%m%d_%H-%M-%S", uid = first 8 hex chars of a uuid4
_QUICKSAVE_SAVETIME = re.compile(r"\d{6}_\d{2}-\d{2}-\d{2}")
_QUICKSAVE_UID = re.compile(r"[0-9a-f]{8}")

# Maps modality name → (factory_callable_or_None, private_attr_name).
# Used by _clear_modality and unload as the single source of truth for
# how each modality is reset to its empty sentinel.
_RESET_MAP: dict = {
    "cells":       (MultiCellData,       "_cells"),
    "units":       (MultiSpatialUnitsData, "_units"),
    "images":      (ImageData,           "_images"),
    "transcripts": (None,                "_transcripts"),
    "annotations": (AnnotationsData,     "_annotations"),
    "regions":     (RegionsData,         "_regions"),
}


class InSituData:
    """
    InSituData class for managing and analyzing spatially resolved transcriptomics data.

    .. figure:: ../../_static/img/insitudata_overview.svg
       :width: 500px
       :align: right
       :class: dark-light

    It provides methods for loading, saving, visualizing, and manipulating various modalities
    of data, such as images, cells, annotations, regions, and transcripts.

    Attributes:
        images (ImageData): Image data associated with the object.
        cells (MultiCellData): Cell data associated with the object.
        annotations (AnnotationsData): Annotation data associated with the object.
        regions (RegionsData): Region data associated with the object.
        transcripts (pd.DataFrame): Transcript data associated with the object.

        path (Union[str, os.PathLike, Path]): Path to the data directory.
        metadata (dict): Metadata associated with the InSituData object.
        slide_id (str): Identifier for the slide.
        sample_id (str): Identifier for the sample.
        from_insitudata (bool): Indicates whether the object is backed by a saved InSituPy project (its path contains ``.ispy``).

        viewer (napari.Viewer): Napari viewer for visualizing the data.

    Methods:
        assign_geometries(geometry_type, keys, add_masks, add_to_obs, overwrite, cells_layer):
            Assigns geometries (annotations or regions) to the cell data.
        assign_annotations(keys, add_masks, overwrite):
            Assigns annotations to the cell data.
        assign_regions(keys, add_masks, overwrite):
            Assigns regions to the cell data.
        copy(keep_path):
            Creates a deep copy of the InSituData object.
        crop(region_tuple, xlim, ylim, inplace, verbose):
            Crops the data based on the provided parameters.
        plot_dimred(save):
            Plots dimensionality reduction results.
        load_all(skip, verbose):
            Loads all available modalities.
        load_annotations(verbose):
            Loads annotation data.
        import_annotations(files, keys, scale_factor, verbose):
            Imports annotation data from external files.
        load_regions(verbose):
            Loads region data.
        import_regions(files, keys, scale_factor, verbose):
            Imports region data from external files.
        load_cells(verbose):
            Loads cell data.
        load_images(names, overwrite, verbose):
            Loads image data.
        load_transcripts(verbose, mode):
            Loads transcript data.
        read(path):
            Reads an InSituData object from a specified folder.
        saveas(path, overwrite, zip_output, images_as_zarr, images_max_resolution, verbose):
            Saves the InSituData object to a specified path.
        save(path, verbose, keep_history):
            Saves the InSituData object to its current path or a specified path.
        save_colorlegends(savepath, from_canvas, max_per_col):
            Saves color legends from the viewer.
        quicksave(note):
            *Experimental feature!* Saves a quick snapshot of the annotations.
        list_quicksaves():
            *Experimental feature!* Lists all available quicksaves.
        load_quicksave(uid):
            *Experimental feature!* Loads a quicksave by its unique identifier.
        show(keys, cells_layer, point_size, scalebar, unit, grayscale_colormap, return_viewer, widgets_max_width):
            Visualizes the data using a napari viewer.
        store_geometries(name_pattern, uid_col):
            Extracts geometric layers from the viewer and stores them as annotations or regions.
        reload(skip, verbose):
            Reloads the loaded modalities.
        get_loaded_modalities():
            Returns a list of currently loaded modalities.
        remove_history(verbose):
            Removes the history of saved modalities.
        remove_modality(modality):
            Removes a specific modality from the object.

    """

    # import deprecated functions
    from ._deprecated import (
        add_alt,
        normalize_and_transform,
        read_all,
        read_annotations,
        read_cells,
        read_images,
        read_regions,
        read_transcripts,
        reduce_dimensions,
        save_colorlegends,
        save_current_colorlegend,
        store_geometries,
        sync_geometries,
    )

    def __init__(self,
                 path: str | os.PathLike | Path | None = None,
                 metadata: dict | None = None,
                 slide_id: str | None = None,
                 sample_id: str | None = None,
                 method_name: str = "not specified",
                 method_params: dict = dict(),
                 pixel_size: Number = 1
                 ):
        """
        """
        # Guard: a saved InSituPy project must be loaded via read(), not the constructor.
        # (read() itself passes `metadata`, so it is exempt; raw vendor folders used by
        #  read_xenium have no `.ispy`, so they are exempt too.)
        if path is not None and metadata is None and (Path(path) / ISPY_METADATA_FILE).exists():
            raise InSituDataConstructorPathError(path)

        # metadata
        if path is not None:
            self._path = Path(path)
        else:
            self._path = None
        self._slide_id = slide_id
        self._sample_id = sample_id
        self._uid: str | None = None
        # modalities loaded when crop(inplace=True) first detached the object from its project
        self._loaded_at_crop: set[str] = set()

        # Always build the skeleton first, then overlay any caller-provided metadata, so
        # required keys survive even when a partial dict is passed (e.g. from-scratch
        # construction). read() passes a complete on-disk metadata dict, so for a valid
        # saved project the overlay reproduces today's behavior exactly.
        self._metadata = {}
        self._metadata["data"] = {}
        self._metadata["history"] = {}
        self._metadata["history"]["cells"] = []
        self._metadata["history"]["annotations"] = []
        self._metadata["history"]["regions"] = []
        self._metadata["uids"] = [str(uuid4())] # initialize the uid section
        self._metadata["method"] = method_name

        if metadata is not None:
            self._metadata.update(metadata)  # caller values win
            history = self._metadata.get("history")
            if isinstance(history, dict):
                for _hk in ("cells", "annotations", "regions"):
                    history.setdefault(_hk, [])
            self._metadata.setdefault("uids", [str(uuid4())])

        # add method parameters
        if not isinstance(method_params, dict):
            raise TypeError("`method_params` must be a dictionary.")
        self._metadata["method_params"] = method_params

        # modalities
        self._images = ImageData()
        self._cells = MultiCellData()
        self._units = MultiSpatialUnitsData()
        self._annotations = AnnotationsData()
        self._regions = RegionsData()
        self._transcripts = None
        # genes if ``_transcripts`` holds only a gene subset (read_atera(transcript_genes=...));
        # saveas() then skips the transcripts. Not stored on disk.
        self._transcript_subset_genes: list[str] | None = None

        # other
        #self._viewer = None

    def __repr__(self):
        # if len(self._metadata) == 0:
        #     method = "unknown"
        # else:
        try:
            method = self._metadata["method"]
        except KeyError:
            method = "unknown"

        if self._path is not None:
            self._path = self._path.resolve()

        # check if all modalities are empty
        empty_checks = [elem.is_empty for elem in [
            self._images, self._cells, self._annotations, self._regions, self._units
            ]] + [self._transcripts is None] # transcripts does not have is_empty property since it is a dataframe
        all_empty = np.all(empty_checks)

        repr = (
            f"{tf.Bold+tf.Red}InSituData{tf.ResetAll}\n"
            f"{tf.Bold}Method:{tf.ResetAll}\t\t{method}\n"
            f"{tf.Bold}Slide ID:{tf.ResetAll}\t{self._slide_id}\n"
            f"{tf.Bold}Sample ID:{tf.ResetAll}\t{self._sample_id}\n"
            f"{tf.Bold}UID:{tf.ResetAll}\t\t{self._uid}\n"
            f"{tf.Bold}Path:{tf.ResetAll}\t\t{self._path}\n"
        )

        # #if self._metadata is not None:
        # if "metadata_file" in self._metadata:
        #     mfile = self._metadata["metadata_file"]
        # else:
        #     mfile = None
        # # else:
        # #     mfile = None

        # repr += f"{tf.Bold}Metadata file:{tf.ResetAll}\t{mfile}"

        if all_empty:
            repr += "\n\nNo modalities loaded."
        else:
            if not self._images.is_empty:
                images_repr = self._images.__repr__()
                repr = (
                    repr + f"\n{tf.SPACER+tf.RARROWHEAD+MODALITIES_COLOR_DICT['images']+tf.Bold} images{tf.ResetAll}\n{tf.SPACER}   " + images_repr.replace("\n", f"\n{tf.SPACER}   ")
                )

            if not self._cells.is_empty:
                cells_repr = self._cells.__repr__()
                repr = (
                    repr + f"\n{tf.SPACER+tf.RARROWHEAD+MODALITIES_COLOR_DICT['cells']+tf.Bold} cells{tf.ResetAll}\n{tf.SPACER}   " + cells_repr.replace("\n", f"\n{tf.SPACER}   ")
                )

            if not self._units.is_empty:
                units_repr = self._units.__repr__()
                repr = (
                    repr + f"\n{tf.SPACER+tf.RARROWHEAD+MODALITIES_COLOR_DICT['units']+tf.Bold} units{tf.ResetAll}\n{tf.SPACER}   " + units_repr.replace("\n", f"\n{tf.SPACER}   ")
                )

            if not self._annotations.is_empty:
                annot_repr = self._annotations.__repr__()
                repr = (
                    repr + f"\n{tf.SPACER+tf.RARROWHEAD+MODALITIES_COLOR_DICT['annotations']+tf.Bold} annotations{tf.ResetAll}\n{tf.SPACER}   " + annot_repr.replace("\n", f"\n{tf.SPACER}   ")
                )

            if not self._regions.is_empty:
                region_repr = self._regions.__repr__()
                repr = (
                    repr + f"\n{tf.SPACER+tf.RARROWHEAD+MODALITIES_COLOR_DICT['regions']+tf.Bold} regions{tf.ResetAll}\n{tf.SPACER}   " + region_repr.replace("\n", f"\n{tf.SPACER}   ")
                )

            if self._transcripts is not None:
                trans_repr = f"DataFrame with shape {self._transcripts.shape[0]} x {self._transcripts.shape[1]}"

                repr = (
                    repr + f"\n{tf.SPACER+tf.RARROWHEAD+MODALITIES_COLOR_DICT['transcripts']+tf.Bold} transcripts{tf.ResetAll}\n{tf.SPACER}   " + trans_repr
                )
        return repr


    @property
    def path(self):
        """Return save path of the InSituData object.
        Returns:
            str: Save path.
        """
        return self._path

    @property
    def metadata(self):
        """Return metadata of the InSituData object.
        Returns:
            dict: Metadata.
        """
        return self._metadata

    @metadata.setter
    def metadata(self, value):
        """Read-only; raises :exc:`AttributeError`."""
        raise AttributeError("Cannot modify 'metadata' attribute after initialization.")

    @property
    def slide_id(self):
        """Return slide id of the InSituData object.
        Returns:
            str: Slide id.
        """
        return self._slide_id

    @slide_id.setter
    def slide_id(self, value):
        """Set the slide id.

        Args:
            value (str or None): New slide id.
        """
        if value is not None and not isinstance(value, str):
            raise TypeError(f"slide_id must be a str or None, got {type(value).__name__!r}")
        self._slide_id = value

    @property
    def sample_id(self):
        """Return sample id of the InSituData object.
        Returns:
            str: Sample id.
        """
        return self._sample_id

    @sample_id.setter
    def sample_id(self, value):
        """Set the sample id.

        Args:
            value (str or None): New sample id.
        """
        if value is not None and not isinstance(value, str):
            raise TypeError(f"sample_id must be a str or None, got {type(value).__name__!r}")
        self._sample_id = value

    @property
    def uid(self) -> str | None:
        """Return the experiment-assigned UID of this dataset, or None if not yet added to an experiment."""
        return self._uid

    @property
    def from_insitudata(self):
        """Return whether this object is backed by a saved InSituPy project.

        ``True`` only when :attr:`path` points at a directory that contains the
        InSituPy project marker (``.ispy``).  ``False`` for in-memory objects,
        including those produced by :func:`~insitupy.io.read_xenium` /
        :func:`~insitupy.io.read_visium` before they have been written to disk.
        """
        if self._path is None:
            return False
        p = Path(self._path)
        if (p / ISPY_METADATA_FILE).exists():
            return True
        if not p.exists():
            logger.warning("Path %s does not exist.", p)
        return False

    def _diverged_from_project(self) -> bool:
        """Return whether the object no longer matches the project it points at.

        True after ``crop(inplace=True)`` (which appends a uid) until the object is
        written with ``saveas()``: the latest uid in memory then differs from the
        latest uid in the project's ``.ispy``. False when there is no project, or
        when the ``.ispy`` carries no uids (older stores), since nothing can be told.
        """
        if self._path is None:
            return False
        disk_uid = on_disk_latest_uid(self._path)
        if disk_uid is None:
            return False
        uids = self._metadata.get("uids")
        if not isinstance(uids, list) or len(uids) == 0:
            return False
        return uids[-1] != disk_uid

    def _raise_if_diverged(self, action: str) -> None:
        """Raise :class:`ProjectDivergedError` for *action* if the object diverged."""
        if self._diverged_from_project():
            raise ProjectDivergedError(path=self._path, action=action)

    def _modalities_on_disk(self) -> list[str]:
        """Return the modalities that have data in the linked project directory.

        A modality counts when its sub-folder holds any non-hidden entry, which
        errs on the side of reporting too much.
        """
        if self._path is None:
            return []
        root = Path(self._path)
        return [
            m for m in MODALITIES
            if (root / m).is_dir() and any(not c.name.startswith(".") for c in (root / m).iterdir())
        ]

    @property
    def images(self):
        """Return images of the InSituData object.
        Returns:
            insitupy._core.dataclasses.ImageData: Images.
        """
        return self._images

    @images.setter
    def images(self, value):
        """Read-only; raises :exc:`AttributeError`."""
        raise AttributeError("Cannot modify 'images' attribute after initialization.")

    @images.deleter
    def images(self):
        """Clear all image data from this object."""
        self._clear_modality("images", verbose=True)
        import gc; gc.collect()

    @property
    def cells(self):
        """Return cell data of the InSituData object.
        Returns:
            insitupy._core.dataclasses.MultiCellData: Cell data.
        """
        return self._cells

    @cells.setter
    def cells(self, value):
        """Read-only; raises :exc:`AttributeError`."""
        raise AttributeError("Cannot modify 'cells' attribute after initialization.")

    @cells.deleter
    def cells(self):
        """Clear all cell data from this object."""
        self._clear_modality("cells", verbose=True)
        import gc; gc.collect()

    @property
    def units(self):
        """Return spatial units data of the InSituData object.
        Returns:
            insitupy.containers.MultiSpatialUnitsData: Spatial units data.
        """
        return self._units

    @units.setter
    def units(self, value):
        """Read-only; raises :exc:`AttributeError`."""
        raise AttributeError("Cannot modify 'units' attribute after initialization.")

    @units.deleter
    def units(self):
        """Clear all spatial units data from this object."""
        self._clear_modality("units", verbose=True)
        import gc; gc.collect()

    def add_units(self, data: SpatialUnitsData, key: str | None = None,
                  is_main: bool | None = None, overwrite: bool = False):
        """
        Add spatial units data to the InSituData object.

        Args:
            data (SpatialUnitsData): The spatial units data to add.
            key: String key under which the layer is stored. Defaults to
                ``data.unit_type`` if not provided.
            is_main: If True, set this layer as the main (active) layer.
                Defaults to ``True`` if this is the first layer added, else
                ``False``.
            overwrite: If True, allow replacing an existing layer with the
                same ``key``.  Raises ``KeyError`` when the key already
                exists and ``overwrite`` is False.

        Raises:
            TypeError: If data is not of type SpatialUnitsData.
            KeyError: If ``key`` already exists and ``overwrite`` is False.
        """
        if not isinstance(data, SpatialUnitsData):
            raise TypeError(f"Data must be of type SpatialUnitsData, but got {type(data).__name__} instead.")

        if key is None:
            key = data.unit_type
        if is_main is None:
            is_main = self._units.is_empty

        self._units.add_units(su=data, key=key, is_main=is_main, overwrite=overwrite)

    @property
    def annotations(self):
        """Return annotations of the InSituData object.
        Returns:
            insitupy._core.dataclasses.AnnotationsData: Annotations.
        """
        return self._annotations

    @annotations.setter
    def annotations(self, value):
        """Read-only; raises :exc:`AttributeError`."""
        raise AttributeError("Cannot modify 'annotations' attribute after initialization.")

    @annotations.deleter
    def annotations(self):
        """Clear all annotation data from this object."""
        self._clear_modality("annotations", verbose=True)
        import gc; gc.collect()

    @property
    def regions(self):
        """Return regions of the InSituData object.
        Returns:
            insitupy._core.dataclasses.RegionsData: Regions.
        """
        return self._regions

    @regions.setter
    def regions(self, value):
        """Read-only; raises :exc:`AttributeError`."""
        raise AttributeError("Cannot modify 'regions' attribute after initialization.")

    @regions.deleter
    def regions(self):
        """Clear all region data from this object."""
        self._clear_modality("regions", verbose=True)
        import gc; gc.collect()

    @property
    def transcripts(self):
        """Return transcripts of the InSituData object.
        Returns:
            pd.DataFrame: Transcripts.
        """
        return self._transcripts

    @transcripts.setter
    def transcripts(self, value: dd.DataFrame):
        """Set transcript data, converting a :class:`pandas.DataFrame` to Dask if needed."""
        if isinstance(value, dd.DataFrame):
            self._transcripts = value
        elif isinstance(value, pd.DataFrame):
            n_partitions = max(1, min(8, len(value) // 2_000_000))
            self._transcripts = dd.from_pandas(value, npartitions=n_partitions)
        else:
            raise ValueError(f"Value must be of type dask.dataframe.DataFrame, but got {type(value)} instead.")

    @transcripts.deleter
    def transcripts(self):
        """Clear all transcript data from this object."""
        self._clear_modality("transcripts", verbose=True)
        import gc; gc.collect()


    def assign_geometries(self,
                          geometry_type: Literal["annotations", "regions"],
                          keys: str | Literal["all"] = "all",
                          add_masks: bool = False,
                          add_to_obs: bool = False,
                          overwrite: bool = True,
                          cells_layer: str = None,
                          units_layer: str | None = None
                          ):
        '''
        Function to assign geometries (annotations or regions) to the anndata object in
        InSituData.cells[layer].table.

        By default (``add_to_obs=False``), results are written to
        ``.cells[layer].table.obsm[geometry_type][key]`` as a single categorical label
        column per key (``"unassigned"`` where no polygon contains the cell). Set
        ``add_to_obs=True`` to instead merge a ``"{geometry_type}-{key}"`` column (plus
        per-name masks if ``add_masks=True``) into ``.obs``. ``add_masks`` only applies
        when ``add_to_obs=True``.

        A cell is assigned to a geometry only if its centroid lies strictly inside a polygon;
        centroids exactly on a polygon boundary are treated as outside. A cell inside two or more
        overlapping geometries of the same key gets a `" & "`-joined label (for example
        ``"Region 2 & Region 3"``); downstream tools that filter by a single name split on `" & "`.

        With ``units_layer`` (mutually exclusive with ``cells_layer``), the geometries are
        assigned to the bins/spots of ``.units[units_layer].table`` instead.
        '''
        if add_masks and not add_to_obs:
            raise ValueError(
                "`add_masks=True` only applies when `add_to_obs=True`; the obsm path "
                "stores a single label column per key."
            )

        # assert that prerequisites are met
        try:
            geom_attr = getattr(self, geometry_type)
        except AttributeError:
            raise ModalityNotFoundError(modality=geometry_type)

        # get the right cells layer
        celldata, layer_name = _get_table_layer(
            self, cells_layer=cells_layer, units_layer=units_layer,
            verbose=True, return_layer_name=True
            )
        if units_layer is not None:
            name = f".units['{layer_name}']"
        else:
            name = f".cells['{layer_name}']"

        if keys == "all":
            keys = geom_attr.metadata.keys()

        # make sure annotation keys are a list
        keys = convert_to_list(keys)

        # convert coordinates into shapely Point objects
        x = celldata.table.obsm["spatial"][:, 0]
        y = celldata.table.obsm["spatial"][:, 1]
        cells = gpd.points_from_xy(x, y)
        cells = gpd.GeoSeries(cells)

        # iterate through annotation keys
        for key in keys:
            logger.info("Assigning key '%s'...", key)
            if key not in geom_attr.keys():
                raise KeyError(f"Key '{key}' not found in {geometry_type}.")

            # extract pandas dataframe of current key
            geom_df = geom_attr[key]

            # make sure the geom names do not contain any ampersand string (' % '),
            # since this would interfere with the downstream analysis
            if geom_df["name"].str.contains(' & ').any():
                raise ValueError(
                    f"The {geometry_type} with key '{key}' contains names with the ampersand string ' & '. "
                    f"This is not allowed as it would interfere with downstream analysis."
                    )

            # get unique list of annotation names
            geom_names = geom_df.name.unique()

            # initiate dataframe as dictionary
            data = {}

            # iterate through names
            for n in tqdm(geom_names):
                polygons = geom_df[geom_df["name"] == n]["geometry"].tolist()

                #in_poly = [poly.contains(cells) for poly in polygons]
                in_poly = [_fast_query_points_within_polygon(poly, cells) for poly in polygons]

                # check if points were in any of the polygons
                in_poly_res = np.array(in_poly).any(axis=0)

                # collect results
                data[n] = in_poly_res

            # convert into pandas dataframe
            data = pd.DataFrame(data)
            data.index = celldata.table.obs_names

            # transform data into one column
            # (vectorized over the boolean matrix; labels are joined in `geom_names` order)
            labels = np.full(len(data), "", dtype=object)
            for n in geom_names:
                m = data[n].to_numpy(dtype=bool)
                first = m & (labels == "")
                more = m & ~first
                labels[more] = labels[more] + " & " + n
                labels[first] = n
            labels[labels == ""] = "unassigned"
            column_to_add = labels.tolist()

            if all(label == "unassigned" for label in column_to_add):
                warn(
                    f"Key '{key}' assigned zero cells to any {geometry_type} name - every cell is "
                    f"'unassigned'. Check that the geometry and cell coordinates share the same units "
                    f"(a wrong scale_factor at import is the usual cause)."
                )

            if add_to_obs:
                # create annotation from annotation masks
                col_name = f"{geometry_type}-{key}"
                data[col_name] = column_to_add
                if col_name in celldata.table.obs:
                    if overwrite:
                        celldata.table.obs.drop(col_name, axis=1, inplace=True)
                        logger.warning('Existing column "%s" is overwritten.', col_name)
                        add = True
                    else:
                        warn(f'Column "{col_name}" exists already in `{name}.table.obs`. Assignment of key "{key}" was skipped. To force assignment, select `overwrite=True`.')
                        add = False
                else:
                    add = True

                if add:
                    if add_masks:
                        celldata.table.obs = pd.merge(left=celldata.table.obs, right=data, left_index=True, right_index=True)
                    else:
                        celldata.table.obs = pd.merge(left=celldata.table.obs, right=data.iloc[:, -1], left_index=True, right_index=True)

                    # save that the current key was analyzed
                    geom_attr.metadata[key]["analyzed"] = tf.TICK
            else:
                # add to obsm
                obsm_keys = celldata.table.obsm.keys()
                if geometry_type not in obsm_keys:
                    # add empty pandas dataframe with obs_names as index
                    celldata.table.obsm[geometry_type] = pd.DataFrame(index=celldata.table.obs_names)
                elif key in celldata.table.obsm[geometry_type].columns and not overwrite:
                    warn(f'Column "{key}" exists already in `{name}.table.obsm[\'{geometry_type}\']`. '
                         f'Assignment of key "{key}" was skipped. To force assignment, select `overwrite=True`.')
                    continue

                celldata.table.obsm[geometry_type][key] = column_to_add

                # save that the current key was analyzed
                geom_attr.metadata[key]["analyzed"] = tf.TICK

                logger.info("Added results to `%s.table.obsm['%s']`", name, geometry_type)


    def assign_annotations(
        self,
        keys: str | Literal["all"] = "all",
        cells_layers: list[str] | str | None = None,
        add_masks: bool = False,
        add_to_obs: bool = False,
        overwrite: bool = True,
        units_layers: list[str] | str | None = None
    ):
        """Assign annotation geometries to cell layers.

        For each cell layer, spatial point-in-polygon assignment is performed.
        By default (``add_to_obs=False``), the result is stored in
        ``.cells[layer].table.obsm["annotations"][key]`` as a single
        categorical label column per key (``"unassigned"`` where no polygon
        contains the cell). Wraps :meth:`assign_geometries` with
        ``geometry_type="annotations"``.

        Args:
            keys: Annotation key(s) to assign, or ``"all"`` to assign every
                available annotation. Defaults to ``"all"``.
            cells_layers: Cell layer name(s) to assign to. ``None`` assigns to
                all available layers. Defaults to ``None``.
            add_masks: If ``True``, also add per-name binary mask columns.
                Only applies when ``add_to_obs=True``; raises otherwise.
                Defaults to ``False``.
            add_to_obs: If ``True``, merge a ``"annotations-{key}"`` column
                into ``.cells[layer].table.obs`` instead of writing to
                ``obsm``. Defaults to ``False``.
            overwrite: If ``True``, overwrite an existing assignment column
                for the same key. Defaults to ``True``.
            units_layers: Units layer name(s) (e.g. Visium HD bins) to assign to.
                Units layers are assigned only when named - ``None`` never
                assigns to units. Pass ``cells_layers=[]`` to assign to units only.
                Defaults to ``None``.
        """
        if cells_layers is None:
            layers_list = list(self._cells.keys()) if self._cells is not None else []
        else:
            layers_list = convert_to_list(cells_layers)

        for l in layers_list:
            self.assign_geometries(
                geometry_type="annotations",
                keys=keys,
                add_masks=add_masks,
                add_to_obs=add_to_obs,
                overwrite=overwrite,
                cells_layer=l
            )

        for u in ([] if units_layers is None else convert_to_list(units_layers)):
            self.assign_geometries(
                geometry_type="annotations",
                keys=keys,
                add_masks=add_masks,
                add_to_obs=add_to_obs,
                overwrite=overwrite,
                units_layer=u
            )


    def assign_regions(
        self,
        keys: str | Literal["all"] = "all",
        cells_layers: list[str] | str | None = None,
        add_masks: bool = False,
        add_to_obs: bool = False,
        overwrite: bool = True,
        units_layers: list[str] | str | None = None
    ):
        """Assign region geometries to cell layers.

        Identical to :meth:`assign_annotations` but operates on
        ``geometry_type="regions"``. By default (``add_to_obs=False``),
        results are stored in ``.cells[layer].table.obsm["regions"][key]``.

        Args:
            keys: Region key(s) to assign, or ``"all"`` to assign every
                available region. Defaults to ``"all"``.
            cells_layers: Cell layer name(s) to assign to. ``None`` assigns to
                all available layers. Defaults to ``None``.
            add_masks: If ``True``, also add per-name binary mask columns.
                Only applies when ``add_to_obs=True``; raises otherwise.
                Defaults to ``False``.
            add_to_obs: If ``True``, merge a ``"regions-{key}"`` column into
                ``.cells[layer].table.obs`` instead of writing to ``obsm``.
                Defaults to ``False``.
            overwrite: If ``True``, overwrite an existing assignment column
                for the same key. Defaults to ``True``.
            units_layers: Units layer name(s) (e.g. Visium HD bins) to assign to.
                Units layers are assigned only when named - ``None`` never
                assigns to units. Pass ``cells_layers=[]`` to assign to units only.
                Defaults to ``None``.
        """
        if cells_layers is None:
            layers_list = list(self._cells.keys()) if self._cells is not None else []
        else:
            layers_list = convert_to_list(cells_layers)

        for l in layers_list:
            self.assign_geometries(
                geometry_type="regions",
                keys=keys,
                add_masks=add_masks,
                add_to_obs=add_to_obs,
                overwrite=overwrite,
                cells_layer=l
            )

        for u in ([] if units_layers is None else convert_to_list(units_layers)):
            self.assign_geometries(
                geometry_type="regions",
                keys=keys,
                add_masks=add_masks,
                add_to_obs=add_to_obs,
                overwrite=overwrite,
                units_layer=u
            )


    def copy(self, keep_path: bool = False):
        '''
        Function to generate a deep copy of the InSituData object.
        '''
        self_copy = deepcopy(self)

        if not keep_path:
            self_copy._path = None
            self_copy.metadata["path"] = None
        return self_copy

    def crop(self,
             region_tuple: tuple[str, str] | None = None,
             xlim: tuple[int, int] | None = None,
             ylim: tuple[int, int] | None = None,
             inplace: bool = False,
             verbose: bool = False,
             materialize_transcripts: bool = True
            ):
        """
        Crop the data based on the provided parameters.

        Args:
            region_tuple (Optional[Tuple[str, str]]): A tuple specifying the region to crop.
                If given, ``xlim``/``ylim`` are ignored (with a warning).
            xlim (Optional[Tuple[int, int]]): The x-axis limits for cropping.
            ylim (Optional[Tuple[int, int]]): The y-axis limits for cropping.
            inplace (bool): If True, modify the data in place (keeping the object's uid).
                If the crop raises, the object is left unchanged. The modality containers
                (``cells``, ``images``, ...) are replaced by cropped ones, so a reference
                taken before the crop (e.g. ``cells = data.cells``) still holds the uncropped
                data; access them through the object again after the crop. An object read
                from a saved project no longer matches that project after an in-place crop:
                ``load_*()``, ``save()``, ``save_cells()``, ``save_geometries()`` and
                ``unload()`` refuse with :class:`ProjectDivergedError` until it is written
                with ``saveas(<new path>)`` or ``saveas(<its path>, overwrite=True)``. Otherwise, return
                a new cropped dataset - a detached copy whose experiment uid is cleared to
                None; adding it to an InSituExperiment mints a fresh uid.
            materialize_transcripts (bool): If True (default), compute and re-wrap the transcript
                Dask DataFrame after cropping to avoid accumulating a deep lazy task graph.
                Set to False to defer computation (e.g., when chaining multiple crops). With
                False, the cropped transcripts are not counted, so a region that contains
                only transcripts is never reported as empty; a warning is issued if the
                region contains no cells and no image.

        Images that do not overlap the region are removed with a warning (see
        :meth:`~insitupy.containers.ImageData.crop`).

        Raises:
            ValueError: If neither region_tuple nor both xlim and ylim are provided, or
                if the region contains no image, cells or transcripts.
        """
        # check if the changes are supposed to be made in place or not
        if inplace:
            _self = self
        else:
            _self = self.copy()
            # A non-inplace crop yields a new, detached dataset that belongs to no
            # InSituExperiment, so clear the experiment-slot uid; add() then mints a
            # fresh one instead of colliding with the parent (see decisions.md
            # "Identity model"). This is separate from the versioning list
            # metadata["uids"], which crop still appends to below.
            _self._uid = None

        if region_tuple is None:
            if xlim is None or ylim is None:
                raise ValueError("If region_tuple is None, both xlim and ylim must be given.")

            # make sure there are no negative values in the limits
            xlim = tuple(np.clip(xlim, a_min=0, a_max=None))
            ylim = tuple(np.clip(ylim, a_min=0, a_max=None))
            shape = None
        else:
            if xlim is not None or ylim is not None:
                warn(
                    "Both `region_tuple` and `xlim`/`ylim` were passed to `crop`. The limits "
                    "are ignored; the crop window is taken from the bounds of the region.",
                    UserWarning,
                    stacklevel=2,
                )
            # extract regions dataframe
            region_key = region_tuple[0]
            region_name = region_tuple[1]
            region_df = self._regions[region_key]

            if region_name in region_df["name"].unique():
                # extract geometry
                shape = region_df[region_df["name"] == region_name]["geometry"].item()
                #use_shape = True
            else:
                raise ValueError(f"Region name '{region_name}' not found in regions with key '{region_key}'.")

            # extract x and y limits from the geometry
            minx, miny, maxx, maxy = shape.bounds # (minx, miny, maxx, maxy)
            # clip lower bounds to 0: physical coordinates are always non-negative,
            # and negative values cause index wrap-around in numpy/dask slicing
            xlim = (max(0.0, minx), maxx)
            ylim = (max(0.0, miny), maxy)

        # record which omic modalities were loaded before cropping so we can
        # later distinguish "not loaded" from "loaded but nothing in region"
        cells_were_loaded = not self.cells.is_empty
        transcripts_were_loaded = self._transcripts is not None

        # Crop every modality into staged results first and commit them to _self
        # only after the checks below pass, so a failing in-place crop leaves the
        # object unchanged. A non-inplace crop works on a throwaway copy, which
        # can be cropped in place directly without a second copy.
        def _staged_crop(container, **kwargs):
            if inplace:
                return container.crop(inplace=False, **kwargs)
            container.crop(inplace=True, **kwargs)
            return container

        cropped_cells = _self._cells
        if not _self._cells.is_empty:
            cropped_cells = _staged_crop(
                _self._cells, shape=shape, xlim=xlim, ylim=ylim, verbose=False
            )

        cropped_units = _self._units
        if not _self._units.is_empty:
            cropped_units = _staged_crop(
                _self._units, shape=shape, xlim=xlim, ylim=ylim, verbose=False
            )

        # _crop_transcripts never modifies its input
        cropped_transcripts = _self._transcripts
        if _self._transcripts is not None:
            cropped_transcripts = _crop_transcripts(
                transcript_df=_self._transcripts,
                shape=shape,
                xlim=xlim, ylim=ylim, verbose=False,
                materialize=materialize_transcripts
            )

        # images that do not overlap the region are dropped (with a warning) by
        # ImageData.crop; if none overlaps, it raises and all images are dropped
        cropped_images = _self._images
        missed_images = []
        if not _self._images.is_empty:
            try:
                cropped_images = _staged_crop(_self._images, xlim=xlim, ylim=ylim)
            except NoImageOverlapError:
                missed_images = list(_self._images.keys())
                cropped_images = ImageData()
        image_overlap = not cropped_images.is_empty

        # post-crop omic presence check; a layer can survive the crop with 0 cells
        has_cells = cells_were_loaded and any(
            cropped_cells[k].table.n_obs > 0 for k in cropped_cells.keys()
        )
        if cropped_transcripts is None:
            has_transcripts = False
        elif materialize_transcripts:
            # materialized transcripts are backed by in-memory pandas partitions,
            # so len() is cheap
            has_transcripts = len(cropped_transcripts) > 0
        else:
            # lazy transcripts are treated as present to avoid a costly compute
            has_transcripts = True
        has_omic_data = has_cells or has_transcripts

        if not image_overlap and not has_omic_data:
            if not cells_were_loaded and not transcripts_were_loaded:
                raise ValueError(
                    f"The crop region (xlim={xlim}, ylim={ylim}) is entirely outside the "
                    f"image extent and no omic data is loaded. Nothing to crop."
                )
            else:
                raise ValueError(
                    f"The crop region (xlim={xlim}, ylim={ylim}) does not contain any "
                    f"image data or omic data. No cells or transcripts were found within "
                    f"the region boundaries."
                )

        if not has_omic_data and (cells_were_loaded or transcripts_were_loaded):
            warn(
                f"No omic data (cells/transcripts) found within the crop region "
                f"(xlim={xlim}, ylim={ylim}). The returned object contains image data only.",
                UserWarning,
                stacklevel=2,
            )

        if missed_images:
            warn(
                f"The crop region (xlim={xlim}, ylim={ylim}) does not overlap with any "
                f"image ({missed_images}). They were removed from the cropped data.",
                UserWarning,
                stacklevel=2,
            )

        if cropped_transcripts is not None and not materialize_transcripts                 and not has_cells and not image_overlap:
            warn(
                f"The crop region (xlim={xlim}, ylim={ylim}) contains no cells or images, "
                f"and transcripts were not counted (materialize_transcripts=False). "
                f"The cropped data may be empty.",
                UserWarning,
                stacklevel=2,
            )

        cropped_annotations = _self._annotations
        if not _self._annotations.is_empty:
            cropped_annotations = _staged_crop(
                _self._annotations, shape=shape,
                xlim=tuple(xlim), ylim=tuple(ylim), verbose=False
            )

        cropped_regions = _self._regions
        if not _self._regions.is_empty:
            cropped_regions = _staged_crop(
                _self._regions, shape=shape,
                xlim=tuple(xlim), ylim=tuple(ylim), verbose=False
            )

        # Remember what was loaded when the object first diverged from its project, so that
        # saveas(<own path>, overwrite=True) can tell a modality that was never loaded (it
        # would be deleted from disk) from one the crop emptied. Later crops keep the first
        # record: loading is refused while diverged, so nothing can be added in between.
        if inplace and not self._diverged_from_project():
            self._loaded_at_crop = set(self.get_loaded_modalities())

        # commit: all checks passed, replace the modalities with their cropped versions
        _self._cells = cropped_cells
        _self._units = cropped_units
        _self._transcripts = cropped_transcripts
        _self._images = cropped_images
        _self._annotations = cropped_annotations
        _self._regions = cropped_regions

        #if _self.metadata is not None:
        # add information about cropping to metadata
        if "cropping_history" not in _self.metadata:
            _self.metadata["cropping_history"] = {}
            _self.metadata["cropping_history"]["xlim"] = []
            _self.metadata["cropping_history"]["ylim"] = []
        _self.metadata["cropping_history"]["xlim"].append(tuple([int(elem) for elem in xlim]))
        _self.metadata["cropping_history"]["ylim"].append(tuple([int(elem) for elem in ylim]))

        # add new uid to uid history
        _self.metadata["uids"].append(str(uuid4()))

        # empty current data and data history entry in metadata
        _self.metadata["data"] = {}
        for k in _self.metadata["history"].keys():
            _self.metadata["history"][k] = []

        if not inplace:
            return _self

    def transform(
        self,
        transformation_matrix: np.ndarray | str | os.PathLike | Path,
        source_pixel_size: Number | None = None,
        reference_pixel_size: Number | None = None,
        output_size: tuple[Number, Number] | None = None,
        inplace: bool = False,
        verbose: bool = False
    ):
        """
        Apply an affine transformation to the InSituData object (Images and Features).

        Args:
            transformation_matrix: Either a 2x3 or 3x3 numpy array representing
                the affine transformation matrix, or a path to a CSV/Excel file
                containing the matrix.
            source_pixel_size: Pixel size (in µm/pixel) of the source image from
                which the transformation matrix was derived.
            reference_pixel_size: Pixel size (in µm/pixel) of the reference image
                used during registration.
            output_size: Tuple of (height, width) in physical coordinates (µm)
                specifying the desired output canvas size.
            inplace: If True, modify the object in place. Otherwise, return a
                transformed copy. Defaults to False.
            verbose: If True, print status messages. Defaults to False.

        Returns:
            InSituData: Transformed InSituData object if inplace=False, else None.
        """
        if inplace:
            _self = self
        else:
            _self = self.copy()

        # Transform images
        if not _self.images.is_empty:
            if verbose:
                logger.info("Transforming images...")
            _self.images.transform(
                transformation_matrix=transformation_matrix,
                reference_pixel_size=reference_pixel_size,
                source_pixel_size=source_pixel_size,
                output_size=output_size,
                inplace=True,
                verbose=verbose
            )

        # Transform units
        if not _self.units.is_empty:
            if verbose:
                logger.info("Transforming units...")
            _self.units.transform(
                transformation_matrix=transformation_matrix,
                reference_pixel_size=reference_pixel_size,
                source_pixel_size=source_pixel_size,
                inplace=True,
                verbose=verbose
            )

        if not inplace:
            return _self

    def align_units(
        self,
        other: "InSituData",
        transformation_matrix: np.ndarray | str | os.PathLike | Path,
        source_image_name: str | None = None,
        reference_image_name: str | None = None,
        source_pixel_size: Number | None = None,
        reference_pixel_size: Number | None = None,
        transfer_images: bool = False,
        key: str | None = None,
        overwrite: bool = False,
        verbose: bool = False
    ):
        """
        Align units from another InSituData object to this one.

        This function takes units from another InSituData object, applies a
        transformation, and adds them to the current object. It is designed for
        integrating units (e.g., from Visium) onto a high-resolution dataset
        (e.g., Xenium) after registration.

        If `transfer_images` is True and the source object (other) contains images,
        they are also transformed and added to the current object.

        Args:
            other (InSituData): The InSituData object containing the units to align.
            transformation_matrix: Transformation matrix to align the units.
            source_image_name: Name of the source image in `other.images` to infer `source_pixel_size`.
            reference_image_name: Name of the reference image in `self.images` to infer `reference_pixel_size`.
            source_pixel_size: Pixel size (in µm/pixel) of the source image (origin of units).
            reference_pixel_size: Pixel size (in µm/pixel) of the reference image (target).
            transfer_images: If True, transfer images from `other` to `self`. Defaults to False.
            key: Key under which the aligned layer is stored in ``self.units``. Only valid
                when ``other.units`` has exactly one layer; defaults to that layer's own key.
            overwrite: If True, allow replacing an existing layer at the destination key.
            verbose: If True, print status messages.

        Raises:
            ValueError: If the configuration of self or other is invalid.
        """
        # Check configuration of self
        if self.cells.is_empty:
            warn("The target InSituData object (self) has no cells. "
                 "Alignment is typically done onto a dataset with cells.")

        # Check configuration of other
        if other.units.is_empty:
            raise ValueError("The source InSituData object (other) has no spatial units to align.")

        if not other.cells.is_empty:
            warn("The source InSituData object (other) has cells. "
                 "Typically, the source object should only contain spatial units to be aligned.")

        # Determine reference pixel size
        if reference_pixel_size is None and reference_image_name is not None:
            try:
                reference_pixel_size = self.images.metadata[reference_image_name]["pixel_size"]
            except KeyError:
                raise ValueError(f"Reference image '{reference_image_name}' not found in self.images.")

        # Determine source pixel size
        if source_pixel_size is None and source_image_name is not None:
            try:
                source_pixel_size = other.images.metadata[source_image_name]["pixel_size"]
            except KeyError:
                raise ValueError(f"Source image '{source_image_name}' not found in other.images.")

        # Determine which layer(s) of other.units to transfer, and under which key(s)
        keys_to_transfer = list(other.units.keys())
        if key is not None:
            if len(keys_to_transfer) != 1:
                raise ValueError(
                    "`key` override is only supported when `other` has exactly one "
                    "spatial units layer; `other.units` has "
                    f"{len(keys_to_transfer)}: {keys_to_transfer}."
                )
            rename_map = {keys_to_transfer[0]: key}
        else:
            rename_map = {k: k for k in keys_to_transfer}

        if verbose:
            logger.info("Transforming and aligning spatial units...")

        for src_key, dst_key in rename_map.items():
            su = other.units[src_key].copy()
            su.transform(
                transformation_matrix=transformation_matrix,
                reference_pixel_size=reference_pixel_size,
                source_pixel_size=source_pixel_size,
                inplace=True,
                verbose=verbose
            )
            self.add_units(su, key=dst_key, overwrite=overwrite)
            if verbose:
                logger.info("Spatial units aligned and added to InSituData object (key='%s').", dst_key)

        # Align images
        if transfer_images and not other.images.is_empty:
            if verbose:
                logger.info("Transforming and aligning images...")

            images_to_add = other.images.copy()
            images_to_add.transform(
                transformation_matrix=transformation_matrix,
                reference_pixel_size=reference_pixel_size,
                source_pixel_size=source_pixel_size,
                inplace=True,
                verbose=verbose
            )

            for name in images_to_add.names:
                img = images_to_add[name]
                if isinstance(img, list):
                    img = img[0]
                self.images.add_image(
                    image=img,
                    channel_names=name,
                    axes=images_to_add.metadata[name]["axes"],
                    pixel_size=images_to_add.metadata[name]["pixel_size"],
                    ome_meta=images_to_add.metadata[name].get("OME", {}),
                    is_rgb=images_to_add.metadata[name].get("rgb", None),
                    overwrite=True,
                    verbose=verbose
                )

            if verbose:
                logger.info("Images aligned and added to InSituData object.")

    @with_insitupy_style
    def plot_dimred(self, save: str | None = None):
        '''
        Read dimensionality reduction plots.
        '''
        # construct paths
        analysis_path = self._path / "analysis"
        umap_file = analysis_path / "umap" / "gene_expression_2_components" / "projection.csv"
        pca_file = analysis_path / "pca" / "gene_expression_10_components" / "projection.csv"
        cluster_file = analysis_path / "clustering" / "gene_expression_graphclust" / "clusters.csv"


        # read data
        umap_data = pd.read_csv(umap_file)
        pca_data = pd.read_csv(pca_file)
        cluster_data = pd.read_csv(cluster_file)

        # merge dimred data with clustering data
        data = ft.reduce(lambda left, right: pd.merge(left, right, on='Barcode'), [umap_data, pca_data.iloc[:, :3], cluster_data])
        data["Cluster"] = data["Cluster"].astype('category')

        # plot
        nrows = 1
        ncols = 2
        fig, axs = plt.subplots(nrows, ncols, figsize=(8*ncols, 6*nrows))
        sns.scatterplot(data=data, x="PC-1", y="PC-2", hue="Cluster", palette="tab20", ax=axs[0])
        sns.scatterplot(data=data, x="UMAP-1", y="UMAP-2", hue="Cluster", palette="tab20", ax=axs[1])
        if save is not None:
            plt.savefig(save)
        plt.show()

    def load_all(self,
                 skip: str | None = None,
                 verbose: bool = False
                 ):
        """Load all available modalities from the project directory.

        Calls every ``load_*`` method in sequence (cells, images, transcripts,
        annotations, regions, units).  Silently skips modalities that are not
        stored on disk (a missing modality is only reported with
        ``verbose=True``, unlike a direct ``load_*`` call).

        Args:
            skip: Optional modality name to skip (e.g. ``"images"``).
                Substring matching is used, so ``"image"`` also skips
                ``"images"``. Defaults to ``None``.
            verbose: If ``True``, log progress for each modality and warn
                about modalities that are not stored on disk.
                Defaults to ``False``.
        """
        if not self.from_insitudata:
            NoProjectLoadWarning()
            return

        # # extract read functions
        # read_funcs = [elem for elem in dir(self) if elem.startswith("load_")]
        # read_funcs = [elem for elem in read_funcs if elem not in ["load_all", "load_quicksave"]]
        for f in LOAD_FUNCS:
            if skip is None or skip not in f:
                func = getattr(self, f)
                # try:
                func(verbose=verbose, _quiet_missing=True)
                # except ModalityNotFoundError as err:
                #     if verbose:
                #         print(err)

    def load_annotations(self, verbose: bool = False, _quiet_missing: bool = False):
        """Load annotations from the project directory into :attr:`annotations`.

        Reads the committed annotations sub-folder (the one the project's
        ``.ispy`` file points to; the newest sub-folder by name only for
        stores without a pointer).  If no annotations are found on disk, a
        warning is issued and the attribute remains empty.

        Args:
            verbose: If ``True``, log progress. Defaults to ``False``.

        Raises:
            ProjectDivergedError: If the object was cropped in place after it was read.
        """
        self._raise_if_diverged("load_annotations()")
        if verbose:
            logger.info("Loading annotations...")

        if self.from_insitudata:
            path = resolve_committed_dir(self.path, "annotations")

            if path is None:
                if verbose or not _quiet_missing:
                    warn(ModalityNotFoundWarning("annotations"), stacklevel=2)
            else:
                self._annotations = _read_shapesdata(path=path, mode="annotations")
        else:
            NoProjectLoadWarning()


    def import_annotations(self,
                           files: str | os.PathLike | Path | None,
                           keys: str | None,
                           scale_factor: Number,
                           verbose: bool = False
                           ):
        """Import external annotation files into :attr:`annotations`.

        Use this to load annotation geometries from files that were not
        originally saved by InSituPy (e.g. GeoJSON or QuPath exports).

        Args:
            files: Path or list of paths to annotation files.
            keys: Key or list of keys to assign to each file.  Must have the
                same length as *files*.
            scale_factor: Conversion factor in µm/pixel used to transform
                pixel coordinates to µm coordinates.
            verbose: If ``True``, log progress. Defaults to ``False``.

        Raises:
            ValueError: If *files* and *keys* have different lengths.
        """
        if verbose:
            logger.info("Importing annotations...")

        # add annotations object
        files = convert_to_list(files)
        keys = convert_to_list(keys)

        if len(files) != len(keys):
            raise ValueError("Length of files and keys must be the same.")

        # if self._annotations is None:
        #     self._annotations = AnnotationsData()

        for key, file in zip(keys, files):
            # read annotation and store in dictionary
            self._annotations.add_data(
                data=file,
                key=key,
                scale_factor=scale_factor
                )

        #self._remove_empty_modalities()

    def load_regions(self, verbose: bool = False, _quiet_missing: bool = False):
        """Load regions from the project directory into :attr:`regions`.

        Reads the committed regions sub-folder (the one the project's
        ``.ispy`` file points to; the newest sub-folder by name only for
        stores without a pointer).  If no regions are found on disk, a
        warning is issued.

        Args:
            verbose: If ``True``, log progress. Defaults to ``False``.

        Raises:
            ProjectDivergedError: If the object was cropped in place after it was read.
        """
        self._raise_if_diverged("load_regions()")
        if verbose:
            logger.info("Loading regions...")

        if self.from_insitudata:
            path = resolve_committed_dir(self.path, "regions")

            if path is None:
                if verbose or not _quiet_missing:
                    warn(ModalityNotFoundWarning("regions"), stacklevel=2)
            else:
                self._regions = _read_shapesdata(path=path, mode="regions")
        else:
            NoProjectLoadWarning()

    def import_regions(self,
                    files: str | os.PathLike | Path | None,
                    keys: str | None,
                    scale_factor: Number,
                    verbose: bool = False
                    ):
        """Import external region files into :attr:`regions`.

        Use this to load region geometries from files not originally saved by
        InSituPy (e.g. GeoJSON exports).

        Args:
            files: Path or list of paths to region files.
            keys: Key or list of keys to assign to each file.  Must have the
                same length as *files*.
            scale_factor: Conversion factor in µm/pixel used to transform
                pixel coordinates to µm coordinates.
            verbose: If ``True``, log progress. Defaults to ``False``.

        Raises:
            ValueError: If *files* and *keys* have different lengths.
        """
        if verbose:
            logger.info("Importing regions...")

        # add regions object
        files = convert_to_list(files)
        keys = convert_to_list(keys)

        if len(files) != len(keys):
            raise ValueError("Length of files and keys must be the same.")


        # if self._regions is None:
        #     self._regions = RegionsData()

        for key, file in zip(keys, files):
            # read annotation and store in dictionary
            self._regions.add_data(data=file,
                                key=key,
                                scale_factor=scale_factor
                                )

        #self._remove_empty_modalities()

    def annotations_to_regions(
        self,
        key: str,
        region_key: str | None = None,
        name_filter: str | list[str] | None = None,
    ) -> None:
        """Convert an annotation key to a region on this object.

        Converts the annotation stored under ``key`` to a
        :class:`~insitupy.containers.RegionsData` entry and registers it on
        this object.  Only Polygon geometries are carried over; Points and
        Lines are silently dropped.  Names within the key must be unique after
        optional ``name_filter`` is applied, because
        :class:`~insitupy.containers.RegionsData` enforces uniqueness.

        Args:
            key: Key of the annotation to convert.
            region_key: Key under which the result is stored in
                :attr:`regions`.  Defaults to ``key`` when ``None``.
            name_filter: Keep only annotations whose name matches this value
                or list of values.  ``None`` keeps all names.

        Raises:
            KeyError: If ``key`` is not found in :attr:`annotations`.
            ValueError: If duplicate names remain after filtering.
        """
        if key not in self._annotations.keys():
            raise KeyError(f"Annotation key '{key}' not found.")
        target_key = region_key if region_key is not None else key
        new_regions = self._annotations.to_regions(keys=[key], name_filter=name_filter)
        if key in new_regions.keys():
            self._regions.add_data(data=new_regions[key], key=target_key, scale_factor=1.0)

    def regions_to_annotations(
        self,
        key: str,
        annotation_key: str | None = None,
        on_forbidden: Literal["error", "rename", "skip"] = "error",
    ) -> None:
        """Convert a region key to an annotation on this object.

        Converts the region stored under ``key`` to an
        :class:`~insitupy.containers.AnnotationsData` entry and registers it
        on this object.

        Args:
            key: Key of the region to convert.
            annotation_key: Key under which the result is stored in
                :attr:`annotations`.  Defaults to ``key`` when ``None``.
            on_forbidden: How to handle names that appear in
                ``FORBIDDEN_ANNOTATION_NAMES`` (currently ``["rest"]``).

                - ``"error"`` — raise :exc:`ValueError` (default).
                - ``"rename"`` — append ``"_region"`` suffix and warn.
                - ``"skip"`` — drop the offending rows and warn.

        Raises:
            KeyError: If ``key`` is not found in :attr:`regions`.
            ValueError: If ``on_forbidden="error"`` and a forbidden name is
                encountered.
        """
        if key not in self._regions.keys():
            raise KeyError(f"Region key '{key}' not found.")
        target_key = annotation_key if annotation_key is not None else key
        new_annotations = self._regions.to_annotations(keys=[key], on_forbidden=on_forbidden)
        if key in new_annotations.keys():
            self._annotations.add_data(data=new_annotations[key], key=target_key, scale_factor=1.0)


    def load_cells(
        self,
        verbose: bool = False,
        keys: str | list[str] | None = None,
        boundaries: bool = True,
        _quiet_missing: bool = False,
    ):
        """Load cell data from the project directory into :attr:`cells`.

        Reads the committed cells sub-folder (the one the project's ``.ispy``
        file points to; the newest sub-folder by name only for stores without
        a pointer), which contains the expression matrix and segmentation
        boundaries.  Requires the object to have been loaded from a saved
        project (:attr:`from_insitudata`).

        ``keys`` and ``boundaries`` allow a cheaper, selective load. A selective
        load is marked as partial and **cannot be saved**: :meth:`save`,
        :meth:`saveas` and :meth:`save_cells` raise ``ValueError`` until
        ``load_cells()`` is called again without arguments (which replaces the
        partial data and clears the mark). The mark is kept by ``copy()`` and
        ``crop()``. To load everything else but cells selectively, call
        ``load_all(skip="cells")`` followed by ``load_cells(keys=..., boundaries=False)``.

        Args:
            verbose: If ``True``, log progress. A warning is emitted when no
                cell data is found. Defaults to ``False``.
            keys: Cell layer key(s) to load. ``None`` loads all saved layers.
                Must include the saved main layer.
            boundaries: If ``False``, skip the segmentation boundaries (and the
                nucleus-map check) of every loaded layer. Defaults to ``True``.

        Raises:
            ProjectDivergedError: If the object was cropped in place after it was read.
            KeyError: If a key in ``keys`` is not a saved layer.
            ValueError: If ``keys`` does not include the saved main layer.
        """
        self._raise_if_diverged("load_cells()")
        if verbose:
            logger.info("Loading cells...")

        if self.from_insitudata:
            path = resolve_committed_dir(self.path, "cells")

            if path is None:
                if verbose or not _quiet_missing:
                    warn(ModalityNotFoundWarning("cells"), stacklevel=2)
            else:
                self._cells = _read_multicelldata(path=path, keys=keys, boundaries=boundaries)
        else:
            NoProjectLoadWarning()

    def load_images(
        self,
        names: Literal["all", "nuclei"] | str = "all",
        overwrite: bool = True,
        verbose: bool = False,
        _quiet_missing: bool = False,
    ):
        """Load image pyramids from the project directory into :attr:`images`.

        Discovers all ``.zarr`` files inside the ``images/`` sub-folder and
        loads them lazily as Dask arrays.  Requires the object to have been
        loaded from a saved project (:attr:`from_insitudata`).

        Args:
            names: Image name(s) to load, or ``"all"`` to load every available
                image. Common values: ``"morphology_focus"``, ``"nuclei"``.
                Defaults to ``"all"``.
            overwrite: If ``True``, replace any already-loaded image with the
                same name. Defaults to ``True``.
            verbose: If ``True``, log progress. A warning is emitted when no
                images are found. Defaults to ``False``.

        Raises:
            ValueError: If any name in *names* is not found in the project.
            ProjectDivergedError: If the object was cropped in place after it was read.
        """
        self._raise_if_diverged("load_images()")
        # load image into ImageData object
        if verbose:
            logger.info("Loading images...")

        if self.from_insitudata:
            # check if image data is stored in this InSituData
            # try:
            #     images_dict = self._metadata["data"]["images"]
            # except KeyError:
            #     if verbose:
            #         raise ModalityNotFoundError(modality="images")

            img_paths = list((self.path / "images").glob("[!.]*.zarr"))
            if len(img_paths) == 0:
                if verbose or not _quiet_missing:
                    warn(ModalityNotFoundWarning("images"), stacklevel=2)
            else:
                img_names = [p.stem for p in img_paths]

                if names != "all":
                    names = convert_to_list(names)
                    if not np.all([elem in img_names for elem in names]):
                        not_available = [elem for elem in names if elem not in img_names]
                        raise ValueError(f"Following 'names' are not available: {not_available}")
                    # filter paths to match the requested names
                    img_paths = [p for p in img_paths if p.stem in names]
                    img_names = names

                for im, n in zip(img_paths, img_names):
                    self._images.add_image(im, n, overwrite=overwrite, verbose=verbose)

        else:
            NoProjectLoadWarning()

    def load_transcripts(self,
                        verbose: bool = False,
                        mode: Literal["pandas", "dask"] = "dask",
                        _quiet_missing: bool = False,
                        ):
        """Load transcript data from the project directory into :attr:`transcripts`.

        Reads ``transcripts/transcripts.parquet`` from the project folder.
        Requires the object to have been loaded from a saved project
        (:attr:`from_insitudata`).

        Args:
            verbose: If ``True``, log progress. A warning is emitted when no
                transcript data is found. Defaults to ``False``.
            mode: Backend used to read the Parquet file.  ``"dask"`` (default)
                returns a lazy :class:`dask.dataframe.DataFrame`, which is
                recommended for large datasets.  ``"pandas"`` reads the entire
                file into memory as a :class:`pandas.DataFrame`.

        Raises:
            ValueError: If *mode* is not ``"pandas"`` or ``"dask"``.
            ProjectDivergedError: If the object was cropped in place after it was read.
        """
        self._raise_if_diverged("load_transcripts()")
        # read transcripts
        if verbose:
            logger.info("Loading transcripts...")

        if self.from_insitudata:
            # # check if transcript data is stored in this InSituData
            # try:
            #     transcripts_path = self._metadata["data"]["transcripts"]
            # except KeyError:
            #     if verbose:
            #         raise ModalityNotFoundError(modality="transcripts")

            # extract available paths
            transcripts_path = Path(self.path) / "transcripts/transcripts.parquet"

            if not transcripts_path.exists():
                if verbose or not _quiet_missing:
                    warn(ModalityNotFoundWarning("transcripts"), stacklevel=2)
            else:
                if mode == "pandas":
                    self._transcripts = pd.read_parquet(transcripts_path)
                elif mode == "dask":
                    # Load the transcript data using Dask
                    try:
                        self._transcripts = dd.read_parquet(transcripts_path)
                    except ArrowInvalid:
                        parquet_files = list(Path(transcripts_path).glob("part*.parquet"))
                        self._transcripts = dd.read_parquet(parquet_files)
                else:
                    raise ValueError(f"Invalid value for `mode`: {mode}")
        else:
            NoProjectLoadWarning()

    def _release_data(self) -> None:
        """Free all heavy modality data from memory.

        Resets every modality attribute to its empty default — the same state
        as a freshly constructed ``InSituData()``.  Lightweight attributes
        (``_path``, ``_metadata``, ``_slide_id``, ``_sample_id``) are
        preserved so the object remains usable as a metadata container.

        Intended for use inside ``InSituExperiment.saveas(free_after_save=True)``
        to reduce peak RAM when saving many regions: once a region has been
        written to disk its in-memory data is no longer needed.
        """
        try:
            self._cells = MultiCellData()
        except Exception:
            self._cells = None
        try:
            self._images = ImageData()
        except Exception:
            self._images = None
        try:
            self._annotations = AnnotationsData()
        except Exception:
            self._annotations = None
        try:
            self._regions = RegionsData()
        except Exception:
            self._regions = None
        self._transcripts = None
        try:
            self._units = MultiSpatialUnitsData()
        except Exception:
            self._units = None

    def materialize(self, layers=None, verbose: bool = True):
        """Compute lazy Dask DataFrames and replace with well-partitioned equivalents.

        This is useful after operations that accumulate deep task graphs
        (e.g., repeated cropping, manual filtering), which can cause
        performance bottlenecks in downstream operations.

        Args:
            layers: List of layer names to materialize (e.g., ``["transcripts"]``).
                If ``None``, materializes all supported lazy layers.
            verbose: If ``True``, log progress messages. Defaults to ``True``.
        """
        if layers is None or "transcripts" in layers:
            if self._transcripts is not None and isinstance(self._transcripts, dd.DataFrame):
                if verbose:
                    logger.info("Materializing transcripts...")
                pdf = self._transcripts.compute()
                n_partitions = max(1, min(8, len(pdf) // 2_000_000))
                self._transcripts = dd.from_pandas(pdf, npartitions=n_partitions)
                if verbose:
                    logger.info(f"Transcripts materialized: {len(pdf):,} rows, {n_partitions} partition(s).")

    def load_units(self,
                     verbose: bool = False,
                     _quiet_missing: bool = False,
                     ):
        """Load spatial units data from the project directory into :attr:`units`.

        Reads shapes (``units/shapes.parquet``), optional expression data
        (``units/data.h5ad``), and metadata (``units/metadata.json``) from the
        project folder.  Requires the object to have been loaded from a saved
        project (:attr:`from_insitudata`).

        Args:
            verbose: If ``True``, log progress. A warning is emitted when no
                units data is found. Defaults to ``False``.

        Raises:
            ProjectDivergedError: If the object was cropped in place after it was read.
        """
        self._raise_if_diverged("load_units()")
        # read units
        if verbose:
            logger.info("Loading spatial units...")

        if self.from_insitudata:
            # extract available paths
            units_path = Path(self.path) / "units"

            if not units_path.exists():
                if verbose or not _quiet_missing:
                    warn(ModalityNotFoundWarning("units"), stacklevel=2)
            else:
                self._units = _read_multispatialunitsdata(units_path)
        else:
            NoProjectLoadWarning()

    @classmethod
    def read(cls, path: str | os.PathLike | Path, load_all: bool = True):
        """Read an InSituData object from a specified folder.

        Args:
            path (Union[str, os.PathLike, Path]): The path to the folder where data is saved.
            load_all (bool): If ``True`` (default), automatically load all available
                modalities after reading.  Set to ``False`` to defer loading, e.g. when
                loading is controlled at the :class:`InSituExperiment` level.

        Returns:
            InSituData: A new InSituData object with the loaded data.
        """
        path = Path(path) # make sure the path is a pathlib path

        if not path.exists() or not path.is_dir():
            raise FileNotFoundError(f"Path does not exist or is not a directory: {str(path)}")

        if not (path / ISPY_METADATA_FILE).exists():
            raise FileNotFoundError(f"No InSituPy metadata file found in the specified directory: {str(path)}")

        # read InSituData metadata
        insitupy_metadata_file = path / ISPY_METADATA_FILE
        metadata = read_json(insitupy_metadata_file)

        # retrieve slide_id and sample_id
        slide_id = metadata["slide_id"]
        sample_id = metadata["sample_id"]

        # retrieve uid assigned by InSituExperiment.add() (absent in old files)
        dataset_uid = metadata.get("uid", None)

        # save paths of this project in metadata
        metadata["path"] = abspath(path).replace("\\", "/")
        metadata["metadata_file"] = ISPY_METADATA_FILE

        data = cls(path=path,
                   metadata=metadata,
                   slide_id=slide_id,
                   sample_id=sample_id
                   )
        data._uid = dataset_uid
        if load_all:
            data.load_all()
        return data


    def saveas(self,
            path: str | os.PathLike | Path,
            overwrite: bool = False,
            zip_output: bool = False,
            images_as_zarr: bool = True,
            images_max_resolution: Number | None = None, # in µm per pixel
            debug: bool = False,
            verbose: bool = True
            ):
        """Save the InSituData object to a new directory.

        Writes all modalities (images, cells, transcripts, spatial units,
        annotations, regions) and metadata to ``path``.  Use this method
        when you want to create a new, standalone copy of the dataset.

        The data is written to a staging directory next to ``path`` and only
        swapped into place once complete, so a failure never leaves ``path``
        half-written or deletes an existing project.

        The InSituPy version of the save is recorded in the ``version`` field
        of the ``.ispy`` metadata file.  It is the version of the *last*
        writer (any partial save also updates it); each cell layer records its
        own ``version``, other modalities do not.

        Args:
            path: Destination directory for the saved project.
            overwrite: If True, replace ``path`` if it already exists (with
                ``zip_output=True``: replace ``<path>.zip``).  The old data is
                only removed after the new data is complete, so overwriting
                temporarily needs disk space for both versions.  ``path`` may
                be the object's own project only after ``crop(inplace=True)``,
                to replace the original with the cropped dataset.
            zip_output: If True, write the project as ``<path>.zip`` instead
                of a directory.  This is an export: ``path`` itself is never
                created or deleted, and the object is not re-pointed to the
                archive (it stays backed by its current project, or in
                memory).
            images_as_zarr: If True, save images in zarr format.  If False,
                images are saved as TIFF files.
            images_max_resolution: Maximum spatial resolution for saved images,
                in micrometers per pixel.  Images with finer resolution are
                downsampled.  If None, images are saved at their original
                resolution.
            debug: If True, enable detailed debug logging for image metadata
                serialization during save.
            verbose: If True, log progress messages.
        """
        # a partial cell load would write an incomplete copy: refuse before touching anything
        self._raise_if_cells_partial("saveas()")

        # check if the path already exists
        path = Path(path)

        # Guard against destroying the project this object is still (lazily) reading from.
        # saveas() replaces the target; if the target is (or contains, or lies inside)
        # the current backing directory, lazy image/transcript reads would then read from a
        # deleted directory and lose data silently. Use .save() to update a project in place.
        # Exception: an object cropped in place may replace its own project (save() refuses
        # it). That is safe because everything is staged before the swap and lazy modalities
        # are re-opened from the new files afterwards (see the end of this method).
        if self._path is not None:
            src = Path(self._path).resolve()
            tgt = path.resolve()
            replaces_own_crop = tgt == src and not zip_output and self._diverged_from_project()
            if replaces_own_crop and not overwrite:
                raise ValueError(
                    f"Refusing to saveas() into {tgt}: this object was cropped in place after "
                    f"it was read from there. Pass overwrite=True to replace the original "
                    f"project with the cropped dataset, or choose a new path."
                )
            if replaces_own_crop:
                # Replacing the project deletes every modality the object does not hold. A
                # modality that was never loaded before the crop cannot be cropped any more,
                # so refuse rather than delete it for good.
                kept = set(self.get_loaded_modalities()) | getattr(self, "_loaded_at_crop", set())
                never_loaded = [m for m in self._modalities_on_disk() if m not in kept]
                if never_loaded:
                    raise ValueError(
                        f"Refusing to replace {tgt} with the cropped dataset: {never_loaded} "
                        f"exist in the project but were not loaded when the object was cropped, "
                        f"so replacing the project would delete them. Write the crop to a new "
                        f"path with saveas(<new path>) instead."
                    )
            if not replaces_own_crop and src.exists() and (
                tgt == src or tgt in src.parents or src in tgt.parents
            ):
                raise ValueError(
                    f"Refusing to saveas() into {tgt}: this overlaps the directory this "
                    f"InSituData is currently backed by ({src}) and would delete the data it "
                    f"reads from. To update the existing project in place, use .save(). "
                    f"To write a standalone copy, choose a path outside {src}."
                )

        # Check the overwrite flag against the file that is actually written. Non-destructive:
        # the target is only touched by the final swap, once the new data is complete.
        zip_path = path.with_name(path.name + ".zip")
        target = zip_path if zip_output else path
        if target.exists() and not overwrite:
            raise FileExistsError(
                f"The output file already exists at {target}. "
                "To overwrite it, please set the `overwrite` parameter to True."
            )

        if verbose:
            logger.info("Saving data to %s", target)

        # Everything is written to a sibling staging directory first.
        staging = path.with_name(path.name + ".__ispy_tmp__")
        tmp_zip_base = path.with_name(path.name + ".__ispy_tmp__zip")
        tmp_zip = Path(str(tmp_zip_base) + ".zip")  # what make_archive writes
        check_overwrite_and_remove_if_true(staging, overwrite=True)  # stale staging from a crash
        check_overwrite_and_remove_if_true(tmp_zip, overwrite=True)
        staging.mkdir(parents=True, exist_ok=True)

        # Snapshot metadata before mutations so we can restore on write failure
        _saved_meta = deepcopy(self._metadata)
        existed = path.exists()
        try:
            # store basic information about experiment
            self._metadata["uid"] = self._uid
            self._metadata["slide_id"] = self._slide_id
            self._metadata["sample_id"] = self._sample_id

            # clean old entries in data metadata
            self._metadata["data"] = {}

            # save images
            if not self._images.is_empty:
                images = self._images
                _save_images(
                    imagedata=images,
                    path=staging,
                    metadata=self._metadata,
                    images_as_zarr=images_as_zarr,
                    max_resolution=images_max_resolution,
                    debug=debug,
                    verbose=False
                    )

            # save cells
            if not self._cells.is_empty:
                cells = self._cells
                _save_cells(
                    cells=cells,
                    path=staging,
                    metadata=self._metadata,
                    max_resolution_boundaries=images_max_resolution
                )

            # save transcripts
            subset_genes = getattr(self, "_transcript_subset_genes", None)
            if self._transcripts is not None and subset_genes:
                warn(
                    f"The transcripts are a subset of {len(subset_genes)} gene(s) "
                    f"(read_atera(transcript_genes=...)) and are not saved, because the saved "
                    f"project would hold an incomplete transcripts modality. Everything else is "
                    f"saved. Read the bundle again with load_transcripts=True to save all transcripts.",
                    UserWarning,
                    stacklevel=2,
                )
            elif self._transcripts is not None:
                transcripts = self._transcripts
                _save_transcripts(
                    transcripts=transcripts,
                    path=staging,
                    metadata=self._metadata
                    )

            # save units
            if not self._units.is_empty:
                units = self._units
                _save_units(
                    units=units,
                    path=staging,
                    metadata=self._metadata
                    )

            # save annotations
            if not self._annotations.is_empty:
                annotations = self._annotations
                _save_annotations(
                    annotations=annotations,
                    path=staging,
                    metadata=self._metadata
                )

            # save regions
            if not self._regions.is_empty:
                regions = self._regions
                _save_regions(
                    regions=regions,
                    path=staging,
                    metadata=self._metadata
                )

            # save version of InSituPy
            self._metadata["version"] = __version__

            if "method_params" in self._metadata:
                # move method_param key to end of metadata
                self._metadata["method_params"] = self._metadata.pop("method_params")

            # write Xeniumdata metadata to json file
            xd_metadata_path = staging / ISPY_METADATA_FILE
            disk_metadata = self._metadata
            if subset_genes:
                # the transcripts were not written, so the subset marker has no meaning on disk
                disk_metadata = {**self._metadata, "method_params": {
                    k: v for k, v in self._metadata["method_params"].items() if k != "transcript_genes"
                }}
            write_dict_to_json(dictionary=disk_metadata, file=xd_metadata_path)

            if zip_output:
                # Build the archive next to the target and move it into place only once it
                # has been verified, so an existing archive is never replaced by a corrupt one.
                shutil.make_archive(str(tmp_zip_base), "zip", root_dir=staging)
                with zipfile.ZipFile(tmp_zip) as zf:
                    bad = zf.testzip()
                if bad is not None:
                    raise RuntimeError(
                        f"Zip archive appears corrupt (first bad entry: {bad!r}). "
                        f"Nothing was written to {zip_path}."
                    )
                os.replace(tmp_zip, zip_path)
            else:
                atomic_replace_dir(staging, path, what="saveas")
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            if tmp_zip.exists():
                tmp_zip.unlink()
            self._metadata = _saved_meta
            raise

        if zip_output:
            # The archive is an export: the staged directory is not kept and the object is
            # left exactly as it was (still backed by its previous project, or in memory).
            shutil.rmtree(staging, ignore_errors=True)
            self._metadata = _saved_meta
        else:
            # change path to the new one
            self._path = path.resolve()

            # If an existing directory was replaced, modalities that read lazily from it
            # (the replace() / copy() case) now point at deleted files: re-open them from
            # the new ones. Eager modalities already hold their data.
            if existed:
                skip = ["annotations", "regions", "units"]
                if not isinstance(self._transcripts, dd.DataFrame):
                    skip.append("transcripts")  # keep pandas transcripts pandas
                if any(m not in skip and m in self._metadata["data"] for m in self.get_loaded_modalities()):
                    self.reload(verbose=False, skip=skip)

        if verbose:
            logger.info("Saved.")

    def save(self,
             path: str | os.PathLike | Path | None = None,
             verbose: bool = True,
             keep_history: bool = False,
             sync_images: bool = False,
             images_only: bool = False,
             overwrite_images: bool = False
             ):
        """Save the InSituData object to an existing InSituPy project or a new path.

        If no ``path`` is given, the object is saved back to the project it was
        loaded from.  When a ``path`` is provided and does not yet exist, the
        data is written to a new directory via :meth:`saveas`.  When ``path``
        points to an existing InSituPy project whose UID matches, only the
        changed components are updated in place.

        The ``version`` field of the ``.ispy`` metadata file is set to the
        current InSituPy version on every save (the version of the *last*
        writer); each cell layer records its own ``version``, other modalities
        do not.

        Args:
            path: Destination directory.  If None, saves to the original project
                path. Raises ``RuntimeError`` when no project is linked and
                ``path`` is None.  An explicit ``path`` must be the project this
                object is linked to or a directory that does not exist yet
                (written via :meth:`saveas`); another existing copy of the
                dataset raises ``ValueError``.
            verbose: If True, log progress messages.
            keep_history: If True, keep the previous time-stamped save folders
                (annotations, cells, regions) on disk. By default they are
                removed after saving, as by :meth:`remove_history`.
            sync_images: If True, synchronize images on disk with the current
                in-memory state (e.g. after adding or removing image layers).
            images_only: If True, only synchronize images (implies
                ``sync_images=True``).  All other modalities are skipped.
            overwrite_images: If True, overwrite existing image files on disk
                when synchronizing images.

        Raises:
            ProjectDivergedError: If the object was cropped in place after it was
                read from the linked project (use :meth:`saveas` instead).
        """
        # a partial cell load would overwrite the complete cells on disk (images_only skips cells)
        if not images_only:
            self._raise_if_cells_partial("save()")

        # check path
        if path is not None:
            path = Path(path)
        else:
            if self.from_insitudata:
                #path = Path(self._metadata["path"])
                path = self.path
            else:
                raise RuntimeError(
                    "Cannot save: no project is linked. Use .saveas() to save to a new location."
                )

        # if images_only is True, sync_images must also be True
        if images_only:
            sync_images = True

        if path.exists():
            if verbose:
                logger.info("Saving to existing path: %s", path)

            # check if path is a valid directory
            if not path.is_dir():
                raise NotADirectoryError(f"Path is not a directory: {str(path)}")

            # check if the folder is a InSituPy project
            metadata_file = path / ISPY_METADATA_FILE

            if metadata_file.exists():
                # The linked project after crop(inplace=True): explain instead of reporting a
                # uid mismatch with "a different dataset".
                if self._path is not None and path.resolve() == Path(self._path).resolve():
                    self._raise_if_diverged("save()")

                # read metadata file and check uid
                project_meta = read_json(metadata_file)

                # check uid
                project_uid = project_meta["uids"][-1]  # [-1] to select latest uid
                current_uid = self._metadata["uids"][-1]
                if current_uid == project_uid:
                    # Another existing copy of this dataset: writing there while reloading from
                    # and pruning self._path would leave the object spanning two projects.
                    if self._path is None or path.resolve() != Path(self._path).resolve():
                        linked = self._path if self._path is not None else "no project"
                        raise ValueError(
                            f"save(path=...) only updates the project this object is linked to "
                            f"({linked}). {path} is another copy of the same dataset. Use "
                            f"saveas(path, overwrite=True) to replace it, or InSituData.read(path) "
                            f"to work on that copy."
                        )
                    self._update_to_existing_project(path=path,
                                                     verbose=verbose,
                                                     sync_images=sync_images,
                                                     images_only=images_only,
                                                     overwrite_images=overwrite_images
                                                     )

                    # reload the modalities
                    self.reload(verbose=False, skip=["transcripts", "images"])

                    if sync_images:
                        self.reload(verbose=False, skip=["transcripts"])

                    if not keep_history:
                        self.remove_history(verbose=False)
                else:
                    raise RuntimeError(
                        "Cannot save: dataset UID mismatch. The save target was created by a different dataset."
                    )
            else:
                raise RuntimeError(
                    f"Path {path} exists but is not a valid InSituPy dataset "
                    f"(no {ISPY_METADATA_FILE!r} found). "
                    "Use .saveas() to write to a new directory."
                )

        else:
            if verbose:
                logger.info("Saving to new path: %s", path)

            # save to the respective directory
            self.saveas(path=path, verbose=verbose)

    def save_images(
        self,
        path: str | os.PathLike | Path | None = None,
        overwrite: bool = False,
        verbose: bool = False,
    ) -> None:
        """Save only image data for this object.

        Delegates to :meth:`save` with ``sync_images=True`` and
        ``images_only=True``.  All other modalities are left untouched on disk.

        Args:
            path: Destination directory.  If ``None``, saves to the original
                project path.  Raises :exc:`RuntimeError` when no project is
                linked and ``path`` is ``None``.
            overwrite: If ``True``, overwrite existing image files on disk.
                Defaults to ``False`` (skip images that already exist).
            verbose: If ``True``, log progress messages.
        """
        self.save(
            path=path,
            sync_images=True,
            images_only=True,
            overwrite_images=overwrite,
            verbose=verbose,
        )

    def _raise_if_cells_partial(self, method: str) -> None:
        """Refuse to write cells that were loaded selectively (``load_cells(keys=..., boundaries=False)``).

        Raises:
            ValueError: If the cells are partial; nothing has been written at that point.
        """
        cells = getattr(self, "_cells", None)
        if cells is not None and getattr(cells, "is_partial", False):
            cells._raise_if_partial(method)

    def _check_linked_path(self, path: Path, method: str) -> None:
        """Refuse a partial save into a project other than the linked one.

        A partial save writes into *path* but an object linked to a project keeps
        reading from (and pruning) that project, so writing elsewhere would leave
        the object spanning two projects. Objects without a project may write
        into any *path*.

        Raises:
            ValueError: If this object is linked to a project other than *path*.
        """
        if self._path is not None and path.resolve() != Path(self._path).resolve():
            raise ValueError(
                f"{method}(path=...) only writes into the project this object is linked to "
                f"({self._path}), not {path}. Use saveas(path) to write a copy."
            )

    def save_geometries(
        self,
        path: str | os.PathLike | Path | None = None,
        verbose: bool = False,
    ) -> None:
        """Save only annotation and region geometries for this object.

        Writes annotations and regions to the project directory and updates
        the metadata JSON.  All other modalities (cells, images, transcripts)
        are left untouched on disk.

        Args:
            path: Destination directory.  If ``None``, saves to the original
                project path.  Raises :exc:`RuntimeError` when no project is
                linked and ``path`` is ``None``.  An object linked to a
                project only accepts that project's path.
            verbose: If ``True``, log progress messages.

        Raises:
            RuntimeError: If no project path is linked and ``path`` is ``None``.
            ValueError: If the object is linked to a project and ``path`` is a
                different directory.
            ProjectDivergedError: If the object was cropped in place after it was read.
        """
        if path is not None:
            path = Path(path)
            self._check_linked_path(path, "save_geometries")
        else:
            if self.from_insitudata:
                path = self.path
            else:
                raise RuntimeError(
                    "Cannot save: no project is linked. Use .saveas() to save to a new location."
                )
        self._raise_if_diverged("save_geometries()")

        # Snapshot so a failure before the .ispy commit leaves nothing behind.
        _saved_meta = deepcopy(self._metadata)
        try:
            self._metadata["uid"] = self._uid
            self._metadata["slide_id"] = self._slide_id
            self._metadata["sample_id"] = self._sample_id

            if not self._annotations.is_empty:
                if verbose:
                    logger.info("Updating annotations...")
                _save_annotations(
                    annotations=self._annotations,
                    path=path,
                    metadata=self._metadata,
                )

            if not self._regions.is_empty:
                if verbose:
                    logger.info("Updating regions...")
                _save_regions(
                    regions=self._regions,
                    path=path,
                    metadata=self._metadata,
                )

            self._metadata["version"] = __version__
            write_dict_to_json(dictionary=self._metadata, file=path / ISPY_METADATA_FILE)
        except Exception:
            discard_new_saves(path, before=_saved_meta, after=self._metadata)
            self._metadata = _saved_meta
            raise

        if verbose:
            logger.info("Geometries saved.")

    def save_cells(
        self,
        path: str | os.PathLike | Path | None = None,
        verbose: bool = False,
    ) -> None:
        """Save only cell data (expression table and boundaries) for this object.

        Writes the cell table and boundaries to the project directory and
        updates the metadata JSON.  All other modalities (images, geometries,
        transcripts) are left untouched on disk.

        Args:
            path: Destination directory.  If ``None``, saves to the original
                project path.  Raises :exc:`RuntimeError` when no project is
                linked and ``path`` is ``None``.  An object linked to a
                project only accepts that project's path.
            verbose: If ``True``, log progress messages.

        Raises:
            RuntimeError: If no project path is linked and ``path`` is ``None``.
            ValueError: If the object is linked to a project and ``path`` is a
                different directory.
            ProjectDivergedError: If the object was cropped in place after it was read.
        """
        self._raise_if_cells_partial("save_cells()")
        if path is not None:
            path = Path(path)
            self._check_linked_path(path, "save_cells")
        else:
            if self.from_insitudata:
                path = self.path
            else:
                raise RuntimeError(
                    "Cannot save: no project is linked. Use .saveas() to save to a new location."
                )
        self._raise_if_diverged("save_cells()")

        # Snapshot so a failure before the .ispy commit leaves nothing behind.
        _saved_meta = deepcopy(self._metadata)
        try:
            self._metadata["uid"] = self._uid
            self._metadata["slide_id"] = self._slide_id
            self._metadata["sample_id"] = self._sample_id

            if not self._cells.is_empty:
                if verbose:
                    logger.info("Updating cells...")
                _save_cells(
                    cells=self._cells,
                    path=path,
                    metadata=self._metadata,
                    overwrite=True,
                )

            self._metadata["version"] = __version__
            write_dict_to_json(dictionary=self._metadata, file=path / ISPY_METADATA_FILE)
        except Exception:
            discard_new_saves(path, before=_saved_meta, after=self._metadata)
            self._metadata = _saved_meta
            raise

        if verbose:
            logger.info("Cells saved.")

    def quantify_signal(
        self,
        image_name: str,
        cells_layer: str | None = None,
        cells_compartment: Literal["cells", "nuclei"] = "cells",
        method: Literal["mean", "median"] = "median",
        downsample_factor: int | None = None,
        tile_size: int | None = None,
        add_to_obs: bool = True
    ):
        """Quantify image fluorescence signal per cell using segmentation masks.

        Extracts per-cell signal intensities from a multiplexed image by
        applying cell or nucleus segmentation masks.  For large images a tiled
        approach can be used to limit memory usage.

        Args:
            image_name: Key of the image in :attr:`images` to quantify.
            cells_layer: Name of the cell layer whose masks to use.  ``None``
                uses the default (main) layer. Defaults to ``None``.
            cells_compartment: Whether to use whole-cell or nucleus masks for
                quantification. One of ``"cells"`` or ``"nuclei"``.
                Defaults to ``"cells"``. When a compartment has several instances
                per cell (e.g. a multinucleated cell), the statistic is computed over
                the union of that cell's instance pixels; a cell with no instance in
                that compartment gets ``NaN``.
            method: Aggregation method applied within each mask.
                One of ``"mean"`` or ``"median"``. Defaults to ``"median"``.
            downsample_factor: Optional integer factor by which to downsample
                the image before quantification, to reduce memory and compute.
                Defaults to ``None`` (no downsampling).
            tile_size: If set, process the image in square tiles of this pixel
                size with a 100 µm overlap to avoid edge artefacts.  Recommended
                for images that do not fit into RAM. Defaults to ``None``.
            add_to_obs: If ``True`` (default), add results directly to
                ``.cells[layer].table.obs`` under the key
                ``{image_name}_signal_{compartment}_{method}``.  If ``False``,
                return a :class:`pandas.Series` indexed by cell name.

        Returns:
            If *add_to_obs* is ``False``: a :class:`pandas.Series` of per-cell
            signal values indexed by cell name.  Otherwise ``None``.
        """
        import dask.array as da
        from scipy.ndimage import zoom as ndimage_zoom

        from insitupy.utils._calc import (
            create_tiles,
            quantify_fluorescence,
            summarize_tile_measurements,
        )

        # --- image: keep full pyramid to allow level selection ---
        img_pyramid = self.images[image_name]
        img_pixel_size = self.images.metadata[image_name]["pixel_size"]
        if not isinstance(img_pyramid, list):
            img_pyramid = [img_pyramid]

        # --- mask: level 0 (highest resolution) + pixel size ---
        cellsdata = _get_cell_layer(self.cells, cells_layer=cells_layer)
        mask_pyramid = cellsdata.boundaries[cells_compartment]
        mask_pixel_size = cellsdata.boundaries.metadata[cells_compartment]["pixel_size"]
        if not isinstance(mask_pyramid, list):
            mask_pyramid = [mask_pyramid]
        mask = mask_pyramid[0]

        # Nucleus (and any future compartment) rasters carry their own label space.
        # Translate to cell labels first so the seg_mask_value -> cell_names mapping
        # below is correct, and so several instances of one cell are quantified as one
        # region. A no-op for "cells" and for nuclei with no consistent nucleus map.
        mask = cellsdata.boundaries.as_cell_labeled_mask(cells_compartment, mask)

        # --- select the image pyramid level whose pixel size is closest to the mask ---
        level_pixel_sizes = [img_pixel_size * (2 ** i) for i in range(len(img_pyramid))]
        best_level = int(np.argmin([abs(ps - mask_pixel_size) for ps in level_pixel_sizes]))
        img = img_pyramid[best_level]
        pixel_size = level_pixel_sizes[best_level]

        if best_level > 0:
            print(
                f"Using image pyramid level {best_level} (pixel size {pixel_size:.4f} µm/px) "
                f"to match mask pixel size ({mask_pixel_size:.4f} µm/px).",
                flush=True
            )

        # --- resize mask to match selected image level using nearest-neighbour ---
        zoom_factor = mask_pixel_size / pixel_size
        if abs(zoom_factor - 1.0) > 1e-3:
            mask_dtype = mask.dtype
            mask_np = ndimage_zoom(mask.compute(), zoom=zoom_factor, order=0)
            mask = da.from_array(mask_np.astype(mask_dtype))

        if tile_size is None:
            measurements, cell_ids = quantify_fluorescence(
                image_dask=img,
                mask_dask=mask,
                method=method,
                downsample_factor=downsample_factor
            )
        else:

            # Tiled approach
            overlap = int(100 / pixel_size)
            logger.info("Quantification using tiled approach with overlap %d...", overlap)
            img_tiles = create_tiles(img, tile_size=tile_size, overlap=overlap)
            mask_tiles = create_tiles(mask, tile_size=tile_size, overlap=overlap)

            quant_results = []
            for i in tqdm(range(len(img_tiles)), desc="Processing tiles"):
                img_tile = img_tiles[i][0]
                mask_tile = mask_tiles[i][0]
                quant_results.append(quantify_fluorescence(
                    image_dask=img_tile,
                    mask_dask=mask_tile,
                    method=method,
                    return_area=True
                ))

            # extract measurements from tiled results
            logger.info("Collecting results...")
            measurements, cell_ids = summarize_tile_measurements(quant_results)

        name_mapping = dict(zip(
            cellsdata.boundaries.seg_mask_value.compute(),
            cellsdata.boundaries.cell_names.compute()))

        res_series = pd.Series(
            measurements,
            index=list(map(name_mapping.get, cell_ids))
        )

        if add_to_obs:
            obs_col = f"{image_name}_signal_{cells_compartment}_{method}"
            cellsdata.table.obs[obs_col] = res_series
            logger.info("Added quantification results to `.cells['%s'].table.obs['%s']`.", cells_layer, obs_col)
        else:
            return res_series



    def quicksave(self,
                  note: str | None = None
                  ):
        """Save the current annotations to a time-stamped cache directory.

        Creates a snapshot of :attr:`annotations` in a dedicated quicksave
        cache (``~/.cache/InSituPy/quicksaves/``).  Each snapshot is identified
        by a short UID and can be restored with :meth:`load_quicksave`.  Useful
        for preserving intermediate annotation states without triggering a full
        :meth:`save`.

        Args:
            note: Optional free-text note saved alongside the snapshot as
                ``note.txt``. Defaults to ``None``.
        """
        # save annotations
        if self._annotations is None or self._annotations.is_empty:
            logger.warning("No annotations found. Quicksave skipped.")
            return

        # create filename
        current_datetime = datetime.now().strftime("%y%m%d_%H-%M-%S")
        uid = str(uuid4())[:8]

        # create output directory
        outname = f"{self._slide_id}__{self._sample_id}__{current_datetime}__{uid}"
        outdir = _QUICKSAVE_DIR / outname
        outdir.mkdir(parents=True, exist_ok=True)

        try:
            _save_annotations(
                annotations=self._annotations,
                path=outdir,
                metadata=None
            )

            if note is not None:
                with open(outdir / "note.txt", "w", encoding="utf-8") as notefile:
                    notefile.write(note)
        except Exception:
            # do not leave a half-written snapshot that list_quicksaves() would show
            shutil.rmtree(outdir, ignore_errors=True)
            raise

        logger.info("Quicksave '%s' written to %s.", uid, outdir)

    def _quicksave_prefix(self) -> str:
        return f"{self._slide_id}__{self._sample_id}"

    @staticmethod
    def _iter_quicksaves():
        """Yield ``(directory, prefix, savetime, uid)`` for every readable quicksave.

        Names are ``<slide_id>__<sample_id>__<savetime>__<uid>``. They are split from the
        right, because the ids may themselves contain ``__``; ``prefix`` is
        ``<slide_id>__<sample_id>``.
        """
        if not _QUICKSAVE_DIR.is_dir():
            return
        for d in sorted(_QUICKSAVE_DIR.glob("[!.]*")):
            if not d.is_dir():
                continue
            parts = d.name.rsplit("__", 2)
            if len(parts) != 3 or not _QUICKSAVE_SAVETIME.fullmatch(parts[1]) \
                    or not _QUICKSAVE_UID.fullmatch(parts[2]):
                # not a quicksave directory (e.g. a user folder) - ignore it
                continue
            yield d, parts[0], parts[1], parts[2]

    def list_quicksaves(self):
        """List all available quicksaves for this object.

        Only snapshots written from an object with the same ``slide_id`` and
        ``sample_id`` are listed.

        Returns:
            A :class:`pandas.DataFrame` with columns ``slide_id``,
            ``sample_id``, ``savetime``, ``uid``, and ``note`` (empty if there
            are no quicksaves).
        """
        # collect results
        res = {
            "slide_id": [],
            "sample_id": [],
            "savetime": [],
            "uid": [],
            "note": []
        }
        own_prefix = self._quicksave_prefix()
        for d, prefix, savetime, uid in self._iter_quicksaves():
            if prefix != own_prefix:
                continue
            res["slide_id"].append(str(self._slide_id))
            res["sample_id"].append(str(self._sample_id))
            res["savetime"].append(savetime)
            res["uid"].append(uid)

            notepath = d / "note.txt"
            if notepath.exists():
                with open(notepath, encoding="utf-8") as notefile:
                    res["note"].append(notefile.read())
            else:
                res["note"].append("")

        # create and return dataframe
        return pd.DataFrame(res)

    def load_quicksave(self,
                       uid: str
                       ):
        """Restore annotations from a previously saved quicksave snapshot.

        Merges the annotation keys from the snapshot into the current
        :attr:`annotations`.  Use :meth:`list_quicksaves` to obtain available
        UIDs.

        Args:
            uid: The 8-character UID of the quicksave to restore.
        """
        # find quicksaves with the uid
        matches = [(d, prefix) for d, prefix, _, u in self._iter_quicksaves() if u == uid]

        if len(matches) == 0:
            logger.warning("No quicksave with uid '%s' found. Use `.list_quicksaves()` to list all available quicksaves.", uid)
            return
        if len(matches) > 1:
            raise ValueError(f"More than one quicksave with uid '{uid}' found.")
        match_dir, match_prefix = matches[0]
        if match_prefix != self._quicksave_prefix():
            logger.warning(
                "Quicksave '%s' was written from a different slide/sample ('%s'); restoring it anyway.",
                uid, match_prefix)

        # quicksave() writes the snapshot into annotations/<time-based uid>/;
        # take the newest one by name should there be several
        snapshot_dirs = sorted(
            (p for p in (match_dir / "annotations").glob("[!.]*") if p.is_dir()),
            key=lambda p: p.name
        )
        if not snapshot_dirs:
            logger.warning("Quicksave '%s' contains no annotations.", uid)
            return
        ad = _read_shapesdata(snapshot_dirs[-1], mode="annotations")

        # add annotations to existing annotations attribute or add a new one
        if self._annotations is None:
            self._annotations = AnnotationsData()
        for k in ad.metadata.keys():
            # geometries in a quicksave are stored in µm already
            self._annotations.add_data(ad[k], k, scale_factor=1, verbose=True)

    def show(self,
        keys: str | None = None,
        key_type: Literal["genes", "obs", "obsm"] = "genes",
        cells_layer: str | None = None,
        point_size: int = 8,
        scalebar: bool = True,
        unit: str = "µm",
        return_viewer: bool = False,
        widgets_max_width: int = 500,
        verbose: bool = False,
        show_transcripts: bool = True,
        transcript_lazy_loading: bool = True,
        transcript_config = None,
        transcript_background: Literal["dark", "light"] = "dark",
        ):
        """Visualize the data using a napari viewer.

        Args:
            keys: Gene or observation keys to display as point layers.
            key_type: Type of key ('genes', 'obs', or 'obsm').
            cells_layer: Name of the cell layer to use.
            point_size: Size of the cell points in pixels.
            scalebar: Whether to show the scale bar.
            unit: Unit for the scale bar.
            return_viewer: Whether to return the napari viewer instance.
            widgets_max_width: Maximum width of widgets in pixels.
            verbose: Whether to enable verbose output.
            show_transcripts: Whether to show the transcript viewer widget.
            transcript_lazy_loading: If True, use lazy loading for transcripts
                (recommended for datasets > 50M transcripts).
            transcript_config: TranscriptViewerConfig object for customizing
                the transcript viewer. Import from insitupy.interactive.
            transcript_background: Canvas background the transcript colors are
                chosen for: ``"dark"`` (bright colors, e.g. DAPI base image) or
                ``"light"`` (dark colors, e.g. H&E base image).

        Returns:
            The napari Viewer instance if ``return_viewer`` is ``True``,
            otherwise ``None``.
        """
        # check whether napari is installed
        from insitupy._constants import WITH_NAPARI

        if not WITH_NAPARI:
            raise ImportError(
                "The viewer needs napari. Install it with `pip install \"insitupy-spatial[viewer]\"`."
            )

        # an ImportError raised in here for another reason propagates unchanged
        from insitupy._core._napari import _show

        return _show(
            data=self,
            keys=keys,
            key_type=key_type,
            cells_layer=cells_layer,
            point_size=point_size,
            scalebar=scalebar,
            unit=unit,
            return_viewer=return_viewer,
            widgets_max_width=widgets_max_width,
            verbose=verbose,
            show_transcripts=show_transcripts,
            transcript_lazy_loading=transcript_lazy_loading,
            transcript_config=transcript_config,
            transcript_background=transcript_background,
        )

    def reload(
        self,
        skip: list | None = None,
        verbose: bool = True
        ):
        """Reload all currently loaded modalities from disk.

        Re-reads every modality that was previously loaded (i.e. is non-empty)
        by calling the corresponding ``load_*`` method.  Useful after an
        in-place operation such as :func:`~insitupy.tools.register_images`
        followed by :meth:`save`, to replace in-memory arrays with fresh lazy
        Dask arrays.  Triggers garbage collection afterwards to free memory.

        Args:
            skip: Modality name(s) to exclude from reloading (e.g.
                ``["images"]``). Defaults to ``None``.
            verbose: If ``True``, log which modalities are being reloaded, and
                warn when nothing is loaded. Defaults to ``True``.

        After ``crop(inplace=True)`` nothing is reloaded (a warning says so): the
        project on disk holds the uncropped data.
        """
        if self._diverged_from_project():
            logger.warning(
                "Not reloading: this object no longer matches the project at '%s' (it was "
                "cropped in place, or the project was replaced since it was read); "
                "reloading would mix in data that do not belong to it. Use saveas() to "
                "write the object's data.", self._path
            )
            return

        data_meta = self._metadata["data"]
        loaded_modalities = [elem for elem in self.get_loaded_modalities() if elem in data_meta]

        if skip is not None:
            # remove the modalities which are supposed to be skipped during reload
            skip = convert_to_list(skip)
            for s in skip:
                try:
                    loaded_modalities.remove(s)
                except ValueError:
                    pass

        if len(loaded_modalities) > 0:
            if verbose:
                logger.info("Reloading following modalities: %s", ', '.join(loaded_modalities))
            for cm in loaded_modalities:
                func = getattr(self, f"load_{cm}")
                # For images, pass overwrite=True so that in-memory arrays are
                # replaced with fresh lazy dask arrays from disk.  This prevents
                # memory accumulation when reload is called in a loop (e.g. after
                # register_images + save).
                if cm == "images":
                    func(verbose=verbose, overwrite=True)
                else:
                    func(verbose=verbose)

            # Force garbage collection to free memory from old modality data
            # that was replaced during reload.  Without this, large arrays
            # (e.g. boundary masks) may linger until the next automatic GC
            # cycle, causing memory to accumulate across loop iterations.
            import gc
            gc.collect()
        elif verbose:
            logger.warning(
                "Nothing currently loaded - nothing to refresh. "
                "Use load_cells(), load_images(), etc. to load modalities from disk."
            )

    def _clear_modality(self, modality: str, verbose: bool = True) -> bool:
        """Reset one modality to its empty sentinel.

        Args:
            modality: Name of the modality to clear (must be a key in
                :data:`_RESET_MAP`).
            verbose: If ``True``, emit a log line when the modality is
                cleared.  Defaults to ``True``.

        Returns:
            bool: ``True`` if the modality was cleared, ``False`` if it was
            already empty (no-op).
        """
        factory, attr = _RESET_MAP[modality]
        current = getattr(self, attr)
        try:
            if current.is_empty:
                return False
        except AttributeError:
            # transcripts and units use None as the empty sentinel
            if current is None:
                return False
        setattr(self, attr, factory() if factory is not None else None)
        if modality == "transcripts" and getattr(self, "_transcript_subset_genes", None):
            # the subset is gone, so is its marker
            self._transcript_subset_genes = None
            self._metadata.get("method_params", {}).pop("transcript_genes", None)
        if verbose:
            logger.info("Cleared modality '%s'.", modality)
        return True

    def unload(self, modalities: str | list | None = None, verbose: bool = True):
        """Unload modality data from memory, keeping only the path reference.

        Resets the specified modalities to their empty state without touching
        the on-disk data.  The object remains fully usable: call the
        corresponding ``load_*()`` method (e.g. :meth:`load_cells`) to bring
        a modality back into memory.

        Useful for freeing RAM after a :meth:`save` call, or as a preparatory
        step before moving data on disk.

        .. note::
            Use ``del xd.<modality>`` (e.g. ``del xd.images``) to clear a
            modality on an object that has not been saved to disk yet.

        Args:
            modalities: Modality name(s) to unload (e.g. ``["cells", "images"]``).
                Defaults to ``None``, which unloads all modalities.
            verbose: If ``True``, log which modalities were unloaded.
                Defaults to ``True``.

        Raises:
            ValueError: If the object is not backed by a saved project (i.e.
                ``from_insitudata`` is ``False``) and at least one target
                modality is loaded, because unloading would make the
                in-memory data unrecoverable.
            ProjectDivergedError: If the object was cropped in place after it was
                read and at least one target modality is loaded (the cropped data
                could not be loaded back from the project).
        """
        target_set = set(_RESET_MAP.keys()) if modalities is None else set(convert_to_list(modalities))

        # Early-exit if none of the requested modalities are actually loaded —
        # also skips the guard when there is nothing to lose.
        loaded = set(self.get_loaded_modalities())
        if not loaded & target_set:
            return

        if not self.from_insitudata:
            raise ValueError(
                "Cannot unload: this object is not backed by a saved project "
                "(from_insitudata is False), so the in-memory data cannot be "
                "reloaded. Save the object with 'saveas()' first to avoid "
                "permanent data loss. To discard in-memory data intentionally, "
                "use 'del xd.<modality>'."
            )
        self._raise_if_diverged("unload()")

        cleared = []
        for modality in _RESET_MAP:
            if modality not in target_set:
                continue
            if self._clear_modality(modality, verbose=False):
                cleared.append(modality)

        import gc
        gc.collect()

        if cleared and verbose:
            logger.info("Unloaded modalities: %s", ", ".join(cleared))

    def get_modality(self, modality: str):
        """Return the data object for the specified modality.

        Args:
            modality: Name of the modality attribute (e.g. ``"cells"``,
                ``"images"``, ``"annotations"``).

        Returns:
            The modality data object (type depends on modality).
        """
        return getattr(self, modality)

    def get_loaded_modalities(self):
        """Return a list of modality names that are currently loaded (non-empty).

        Returns:
            A :class:`list` of modality name strings, e.g.
            ``["cells", "images", "annotations"]``.
        """
        loaded_modalities = []
        for m in MODALITIES:
            try:
                if not getattr(self, m).is_empty:
                    loaded_modalities.append(m)
            except AttributeError:
                # exception for transcripts
                if getattr(self, m) is not None:
                    loaded_modalities.append(m)

        #loaded_modalities = [m for m in MODALITIES if getattr(self, m) is not None]
        return loaded_modalities

    def remove_history(self,
                       verbose: bool = True
                       ):
        """Delete all but the committed save of each modality from disk.

        InSituPy preserves previous saves as time-stamped sub-folders.  This
        method removes every save of ``annotations``, ``cells`` and ``regions``
        except the one the project's ``.ispy`` file marks as current (not the
        one with the newest name, which is unreliable under clock skew),
        freeing disk space.  Sub-folders InSituPy did not create are left
        alone.  ``history`` entries of deleted saves are dropped as well.

        Args:
            verbose: If ``True``, log how many entries were removed per
                modality. Defaults to ``True``.

        Raises:
            RuntimeError: If no project is linked.
        """
        if self._path is None:
            raise RuntimeError(
                "Cannot remove history: no project is linked. Save the object first."
            )

        removed = prune_uncommitted(self._path, metadata=self._metadata)
        if verbose:
            for cat, n_removed in removed.items():
                if n_removed > 0:
                    logger.info("Removed %d entries from '.%s'.", n_removed, cat)
                else:
                    logger.info("No history found for '%s'.", cat)

    def remove_modality(self,
                        modality: str
                        ):
        """Remove a modality from the object and its metadata.

        Deletes the attribute and its entry from ``metadata["data"]``.
        If the modality does not exist, a warning is logged.

        Args:
            modality: Name of the modality to remove (e.g. ``"images"``,
                ``"transcripts"``).
        """
        if hasattr(self, modality):
            # delete attribute from InSituData object
            delattr(self, modality)

            # delete metadata
            self.metadata["data"].pop(modality, None) # returns None if key does not exist

        else:
            logger.warning("No modality '%s' found. Nothing removed.", modality)

    def _update_to_existing_project(
        self,
        path: str | os.PathLike | Path | None,
        verbose: bool = True,
        sync_images: bool = False,
        images_only: bool = False,
        overwrite_images: bool = False
        ):
        """Write the changed modalities into the existing project at *path* and commit.

        The ``.ispy`` write is the commit: it is the last step, and it is atomic.
        If anything fails before it, the save directories written so far are
        deleted and the in-memory metadata is restored, so the previously
        committed state stays what loaders read and the object stays consistent.
        """
        # Snapshot so a failure before the .ispy commit leaves nothing behind.
        _saved_meta = deepcopy(self._metadata)
        try:
            self._write_project_update(
                path=path,
                verbose=verbose,
                sync_images=sync_images,
                images_only=images_only,
                overwrite_images=overwrite_images,
            )
        except Exception:
            discard_new_saves(path, before=_saved_meta, after=self._metadata)
            self._metadata = _saved_meta
            raise

    def _write_project_update(
        self,
        path: str | os.PathLike | Path | None,
        verbose: bool = True,
        sync_images: bool = False,
        images_only: bool = False,
        overwrite_images: bool = False
        ):
        if verbose:
            logger.info("Updating project in %s", path)

        # sync identifiers into metadata before writing
        self._metadata["uid"] = self._uid
        self._metadata["slide_id"] = self._slide_id
        self._metadata["sample_id"] = self._sample_id

        # save images
        if sync_images and not self._images.is_empty:
            if verbose:
                if overwrite_images:
                    logger.info("Syncing images (overwriting existing)...")
                else:
                    logger.info("Syncing images (saving new images only)...")
            img_path = path / "images"
            savepaths = self._images.save(
                path=img_path,
                as_zarr=True,
                return_savepaths=True,
                overwrite=overwrite_images,
                verbose=verbose
            )

            # update metadata for any newly saved images
            if "images" not in self._metadata["data"]:
                self._metadata["data"]["images"] = {}
            for n, s in savepaths.items():
                self._metadata["data"]["images"][n] = Path(relpath(s, path)).as_posix()

        # skip other modalities if images_only is True
        if not images_only:
            # save cells
            if not self._cells.is_empty:
                cells = self._cells
                if verbose:
                    logger.info("Updating cells...")
                _save_cells(
                    cells=cells,
                    path=path,
                    metadata=self._metadata,
                    overwrite=True
                )

            # save annotations
            if not self._annotations.is_empty:
                annotations = self._annotations
                if verbose:
                    logger.info("Updating annotations...")
                _save_annotations(
                    annotations=annotations,
                    path=path,
                    metadata=self._metadata
                )

            # save regions
            if not self._regions.is_empty:
                regions = self._regions
                if verbose:
                    logger.info("Updating regions...")
                _save_regions(
                    regions=regions,
                    path=path,
                    metadata=self._metadata
                )

            # save units - last, so the (unversioned) units swap is the final write before
            # the .ispy commit. A hard crash between this swap and the .ispy write can still
            # pair new units with the old cells/geometries; that residual closes only once
            # units are versioned like the other modalities.
            if not self._units.is_empty:
                if verbose:
                    logger.info("Updating units...")
                _save_units(units=self._units, path=path, metadata=self._metadata, overwrite=True)

        # save version of InSituPy
        self._metadata["version"] = __version__

        if "method_params" in self._metadata:
            # move method_params key to end of metadata
            self._metadata["method_params"] = self._metadata.pop("method_params")

        # write Xeniumdata metadata to json file
        xd_metadata_path = path / ISPY_METADATA_FILE
        write_dict_to_json(dictionary=self._metadata, file=xd_metadata_path)

        if verbose:
            logger.info("Saved.")


