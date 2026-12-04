from . import _core, containers, datasets, experiment, experimental, io, utils
from . import images as im
from . import plotting as pl
from . import preprocessing as pp
from . import tools as tl
from ._constants import CACHE, WITH_NAPARI
from ._core.data import InSituData
from ._exceptions import InSituPyDeprecationWarning
from ._module_aliases import register_module_aliases as _register_module_aliases
from ._version import __author__, __email__, __version__
from .experiment.data import InSituExperiment

# Submodules that need an optional extra are imported on first attribute access, so a missing
# extra gives an install hint instead of an AttributeError. They are deliberately not in
# ``__all__``: ``from insitupy import *`` must keep working without the extras.
_LAZY_SUBMODULES = {
    "spatialdata": "pip install \"insitupy-spatial[spatialdata]\"",
    "interactive": "pip install \"insitupy-spatial[viewer]\"",
}


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        import importlib

        try:
            module = importlib.import_module(f"{__name__}.{name}")
        except ImportError as err:
            # Only a missing third-party package is turned into an install hint; other
            # ImportErrors are bugs and are passed on unchanged. InSituPy's own wrappers
            # re-raise a plain ImportError, so look through the cause chain for the original.
            missing = None
            cause = err
            while cause is not None:
                if isinstance(cause, ImportError) and cause.name and cause.name.split(".")[0] != __name__:
                    missing = cause.name.split(".")[0]
                    break
                cause = cause.__cause__ or cause.__context__
            if missing is None:
                raise
            from ._exceptions import MissingPackageError
            raise MissingPackageError(missing, _LAZY_SUBMODULES[name]) from err
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_SUBMODULES))


__all__ = [
    "__version__",
    "__author__",
    "__email__",
    "InSituData",
    "InSituExperiment",
    "InSituPyDeprecationWarning",
    "_core",
    "containers",
    "datasets",
    "experiment",
    "experimental",
    "im",
    "io",
    "pl",
    "pp",
    "tl",
    "utils",
]

# configure logging
from ._logging import setup_logging as _setup_logging

_setup_logging()
del _setup_logging

# Make the short aliases importable (`from insitupy.tl import dge`). Sphinx autodoc >= 9 imports the
# module path of `pp.x` / `tl.x` / `im.x` API entries instead of walking attributes, so without this
# those API pages render empty. `insitupy.pp` etc. as attributes stay the real submodules.
_register_module_aliases(__name__, {"im": im, "pl": pl, "pp": pp, "tl": tl})
del _register_module_aliases
