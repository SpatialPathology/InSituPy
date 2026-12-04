from warnings import warn


### DEPRECATED INSITUDATA FUNCTIONS
def read_all(self, *args, **kwargs):
    """Deprecated. Use ``load_all`` instead."""
    warn("`read_all` is deprecated. Use `load_all` instead.", DeprecationWarning, stacklevel=2)

def read_annotations(self, *args, **kwargs):
    """Deprecated. Use ``load_annotations`` instead."""
    warn("`read_annotations` is deprecated. Use `load_annotations` instead.", DeprecationWarning, stacklevel=2)

def read_regions(self, *args, **kwargs):
    """Deprecated. Use ``load_regions`` instead."""
    warn("`read_regions` is deprecated. Use `load_regions` instead.", DeprecationWarning, stacklevel=2)

def read_cells(self, *args, **kwargs):
    """Deprecated. Use ``load_cells`` instead."""
    warn("`read_cells` is deprecated. Use `load_cells` instead.", DeprecationWarning, stacklevel=2)

def read_images(self, *args, **kwargs):
    """Deprecated. Use ``load_images`` instead."""
    warn("`read_images` is deprecated. Use `load_images` instead.", DeprecationWarning, stacklevel=2)

def read_transcripts(self, *args, **kwargs):
    """Deprecated. Use ``load_transcripts`` instead."""
    warn("`read_transcripts` is deprecated. Use `load_transcripts` instead.", DeprecationWarning, stacklevel=2)

def read_xenium(self, *args, **kwargs):
    """Deprecated. Use ``insitupy.io.read_xenium()`` instead."""
    warn("`read_xenium` is deprecated. Use `insitupy.io.read_xenium()` instead.", DeprecationWarning, stacklevel=2)

def normalize_and_transform(self, *args, **kwargs):
    """Deprecated. Use ``insitupy.preprocessing.normalize_and_transform()`` instead."""
    warn("`normalize_and_transform()` is deprecated. Use `insitupy.preprocessing.normalize_and_transform()` instead.", DeprecationWarning, stacklevel=2)

def reduce_dimensions(self, *args, **kwargs):
    """Deprecated. Use ``insitupy.preprocessing.reduce_dimensions()`` and ``insitupy.preprocessing.cluster_cells()`` instead."""
    warn("`reduce_dimensions()` is deprecated. Instead, use `insitupy.preprocessing.reduce_dimensions()` for dimensionality reduction and `insitupy.preprocessing.cluster_cells()` for clustering.", DeprecationWarning, stacklevel=2)

def save_current_colorlegend(self, *args, **kwargs):
    """Deprecated. Use ``.save_colorlegends()`` instead."""
    warn("`save_current_colorlegend()` is deprecated. Use `.save_colorlegends()` instead.", DeprecationWarning, stacklevel=2)

def add_alt(self, *args, **kwargs):
    """Deprecated. Use ``.cells.add_*()`` instead."""
    warn("`add_alt()` is deprecated. Use `.cells.add_{}()` instead.", DeprecationWarning, stacklevel=2)

#def add_baysor(self, *args, **kwargs):
    #warn("`add_baysor()` is deprecated. Use `.cells.add_{}()` instead.", DeprecationWarning, stacklevel=2)

def store_geometries(self, *args, **kwargs):
    """Deprecated. Use ``sync_geometries()`` or the 'Sync Geometries' button in the napari viewer instead."""
    warn("`store_geometries()` is deprecated. Use the `sync_geometries()` or the 'Sync Geometries' button in the napari viewer instead.", DeprecationWarning, stacklevel=2)

def sync_geometries(self, *args, **kwargs):
    """Deprecated. Use the standalone ``sync_geometries()`` function or the 'Sync Geometries' button in the napari viewer instead."""
    warn("`store_geometries()` as function of `InSituData` is deprecated. Use `sync_geometries()` as external function or the 'Sync Geometries' button in the napari viewer instead.", DeprecationWarning, stacklevel=2)

def save_colorlegends(self, *args, **kwargs):
    """Deprecated. Use the standalone ``save_colorlegends()`` function or the 'Save Colorlegends' button in the napari viewer instead."""
    warn("`save_colorlegends()` as function of `InSituData` is deprecated. Use `save_colorlegends()` as external function or the 'Save Colorlegends' button in the napari viewer instead.", DeprecationWarning, stacklevel=2)
