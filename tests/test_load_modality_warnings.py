"""Loader warnings: direct load_x() reports a missing modality, load_all() stays quiet (U-B10)."""

import warnings

import pytest

from insitupy._core.data import InSituData
from insitupy._exceptions import ModalityNotFoundWarning

from tests.test_experiment_load_warnings import _make_xd_with_boundaries


def _pathless():
    return InSituData(path=None, metadata=None, slide_id="s", sample_id="s",
                      method_name="t", method_params={})


@pytest.fixture
def saved_project_path(tmp_path):
    # a project with cells but without regions, units, images and transcripts on disk
    xd = _make_xd_with_boundaries(0)
    xd.saveas(tmp_path / "project", verbose=False)
    return tmp_path / "project"


@pytest.mark.parametrize("loader", ["load_annotations", "load_regions"])
def test_pathless_loader_warns_instead_of_type_error(loader):
    xd = _pathless()

    with pytest.warns(UserWarning, match="saved InSituPy project"):
        getattr(xd, loader)()


def test_pathless_load_all_warns_once():
    xd = _pathless()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        xd.load_all()

    assert len([w for w in caught if "saved InSituPy project" in str(w.message)]) == 1


def test_direct_loader_warns_about_missing_modality_without_verbose(saved_project_path):
    xd = InSituData.read(saved_project_path, load_all=False)

    with pytest.warns(ModalityNotFoundWarning):
        xd.load_regions()
    with pytest.warns(ModalityNotFoundWarning):
        xd.load_units()


def test_load_all_stays_quiet_about_missing_modalities(saved_project_path):
    xd = InSituData.read(saved_project_path, load_all=False)

    with warnings.catch_warnings():
        warnings.simplefilter("error", ModalityNotFoundWarning)
        xd.load_all()

    assert not xd.cells.is_empty


def test_load_all_verbose_still_warns_about_missing_modalities(saved_project_path):
    xd = InSituData.read(saved_project_path, load_all=False)

    with pytest.warns(ModalityNotFoundWarning):
        xd.load_all(verbose=True)


@pytest.mark.parametrize(
    "method",
    # InSituExperiment.load_units exists only in 0.13
    ["load_all", "load_annotations", "load_cells", "load_images", "load_regions", "load_transcripts"],
)
def test_experiment_loaders_stay_quiet_about_missing_modalities(tmp_path, method):
    # experiment loads loop over samples; a sample without a modality is not worth a warning each
    from insitupy.experiment.data import InSituExperiment

    exp = InSituExperiment()
    for i in range(2):
        exp.add(_make_xd_with_boundaries(i))
    exp.saveas(tmp_path / "exp")
    exp = InSituExperiment.read(tmp_path / "exp")

    with warnings.catch_warnings():
        warnings.simplefilter("error", ModalityNotFoundWarning)
        getattr(exp, method)()


def test_save_to_new_path_forwards_verbose(tmp_path, caplog):
    # U-B17: save(path, verbose=False) used to let saveas() log at its default verbose=True
    xd = _make_xd_with_boundaries(1)

    with caplog.at_level("INFO"):
        xd.save(tmp_path / "quiet", verbose=False)

    assert not [r for r in caplog.records if r.name.startswith("insitupy")]


def test_experiment_load_transcripts_warns_on_ignored_filename(tmp_path):
    # U-B18: the parameter never had an effect
    from insitupy.experiment.data import InSituExperiment

    exp = InSituExperiment()

    with pytest.warns(UserWarning, match="transcript_filename"):
        exp.load_transcripts(transcript_filename="other.parquet")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        exp.load_transcripts()
