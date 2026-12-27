"""Layout of the dock widgets in the napari window (`insitupy.interactive._docks`)."""

import dask.dataframe as dd
import pandas as pd
import pytest

from insitupy import WITH_NAPARI

pytestmark = pytest.mark.skipif(not WITH_NAPARI, reason="napari is required for these tests")

if WITH_NAPARI:
    from qtpy.QtCore import QPoint, QPointF, Qt
    from qtpy.QtGui import QWheelEvent
    from qtpy.QtWidgets import QApplication, QComboBox, QDockWidget, QPushButton

    from insitupy._core._napari import _add_widgets_to_viewer
    from insitupy._core.data import InSituData
    from insitupy.containers.cell_data import CellData
    from insitupy.interactive._configs import config_manager
    from insitupy.interactive._docks import PanelScrollArea, create_panels

    from .test_viewer_units_and_cells_widgets import (
        _make_boundaries,
        _make_cells_table,
        _make_units,
    )

SHOW_TABS = {"Cells", "Units", "Transcripts", "Boundaries"}


def _make_data(cells=True, units=True, transcripts=True):
    xd = InSituData(path=None, metadata=None, slide_id="slide1", sample_id="s1",
                    method_name="test", method_params={})
    if cells:
        celldata = CellData(table=_make_cells_table(["c1", "c2", "c3"]), boundaries=_make_boundaries())
        xd.cells.add_celldata(cd=celldata, key="main", is_main=True)
    if units:
        xd.add_units(_make_units(["v1", "v2"], unit_type="visium"))
    if transcripts:
        xd._transcripts = dd.from_pandas(pd.DataFrame({
            "x_location": [1.0, 2.0], "y_location": [1.0, 2.0], "feature_name": ["a", "b"],
        }), npartitions=1)
    return xd


def _process_events():
    for _ in range(10):
        QApplication.processEvents()


@pytest.fixture
def open_viewer(make_napari_viewer):
    """Open a viewer with all InSituPy widgets, sized for a 14 inch screen."""
    def _open(show_transcripts=True, **data_kwargs):
        data = _make_data(**data_kwargs)
        uid = config_manager.add_config(data=data)
        viewer = make_napari_viewer(title=f"#{uid}: s1")
        window = viewer.window._qt_window
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.show()
        window.resize(1512, 840)
        _add_widgets_to_viewer(data=data, viewer=viewer, show_transcripts=show_transcripts)
        _process_events()
        return viewer, config_manager[uid]
    return _open


def _docks(viewer):
    docks = viewer.window._qt_window.findChildren(QDockWidget)
    return {d.windowTitle(): d for d in docks}


def _tab_group(viewer, name):
    docks = _docks(viewer)
    return {name} | {d.windowTitle() for d in viewer.window._qt_window.tabifiedDockWidgets(docks[name])}


def _is_front(viewer, name):
    return not _docks(viewer)[name].visibleRegion().isEmpty()


def _reset(viewer):
    buttons = _docks(viewer)["Utilities"].findChildren(QPushButton)
    next(b for b in buttons if b.text() == "Reset Widgets").click()
    _process_events()


class TestDefaultLayout:

    @pytest.mark.parametrize("kwargs", [
        {},
        {"transcripts": False},
        {"show_transcripts": False},
        {"units": False},
    ])
    def test_cells_tab_is_in_front(self, open_viewer, kwargs):
        viewer, _ = open_viewer(**kwargs)
        assert _is_front(viewer, "Cells")
        assert _is_front(viewer, "Geometries")
        for name in _tab_group(viewer, "Cells") - {"Cells"}:
            assert not _is_front(viewer, name)

    def test_units_tab_is_in_front_without_cells(self, open_viewer):
        viewer, _ = open_viewer(cells=False)
        assert _is_front(viewer, "Units")
        assert _tab_group(viewer, "Units") == {"Units", "Transcripts"}

    def test_tab_groups(self, open_viewer):
        viewer, _ = open_viewer()
        assert _tab_group(viewer, "Cells") == SHOW_TABS
        assert _tab_group(viewer, "Geometries") == {"Navigate to cell", "Filter cells", "Geometries"}

    @pytest.mark.parametrize("transcripts", [True, False])
    def test_fits_on_a_small_screen_without_squeezing(self, open_viewer, transcripts):
        viewer, config = open_viewer(transcripts=transcripts)
        window = viewer.window._qt_window
        assert window.minimumSizeHint().height() < 840
        assert window.height() == 840

        for panel in config.panels:
            if panel.group == "legend":
                continue
            content = panel.content
            if isinstance(content, PanelScrollArea):
                if _is_front(viewer, panel.name):
                    assert content.verticalScrollBar().maximum() == 0, panel.name
                content = content.widget()
            # a maximum below the needed height squeezes the rows and cuts off the text
            assert content.maximumHeight() >= content.minimumSizeHint().height(), panel.name
            assert content.height() >= content.minimumSizeHint().height(), panel.name

    def test_unknown_panel_name(self, open_viewer):
        viewer, _ = open_viewer()
        with pytest.raises(ValueError, match="Unknown panel names"):
            create_panels(viewer, {"Show data": None})


class TestResetWidgets:

    def test_restores_closed_hidden_and_floating_widgets(self, open_viewer):
        viewer, config = open_viewer()
        names = set(_docks(viewer))
        contents = [panel.content for panel in config.panels]

        docks = _docks(viewer)
        docks["Transcripts"].destroyOnClose()
        docks["Color legend"].destroyOnClose()
        docks["Cells"].close()
        docks["Geometries"].setFloating(True)
        _process_events()

        for _ in range(2):  # repeated resets do not add duplicates
            _reset(viewer)
            all_docks = viewer.window._qt_window.findChildren(QDockWidget)
            assert len(all_docks) == len(names)
            assert set(_docks(viewer)) == names
            assert _tab_group(viewer, "Cells") == SHOW_TABS
            assert _is_front(viewer, "Cells")
            assert not _docks(viewer)["Geometries"].isFloating()

        # the same widgets are docked again, so their state and connections are kept
        assert [panel.content for panel in config.panels] == contents

    def test_show_button_adds_layer_after_reset(self, open_viewer):
        viewer, config = open_viewer()
        _reset(viewer)
        cells = next(p for p in config.panels if p.name == "Cells").content.widget()._magic_widget
        cells.key.value = "gene_0"
        cells.call_button.native.click()
        _process_events()
        assert "main-gene_0" in viewer.layers


def test_wheel_scrolls_panel_instead_of_changing_values(open_viewer):
    viewer, config = open_viewer()
    cells = next(p for p in config.panels if p.name == "Cells").content
    combo = cells.widget().findChildren(QComboBox)[0]
    combo.clearFocus()
    before = combo.currentIndex()
    viewer.window._qt_window.resize(1512, 640)
    _process_events()
    assert cells.verticalScrollBar().maximum() > 0

    pos = QPointF(combo.rect().center())
    event = QWheelEvent(pos, QPointF(combo.mapToGlobal(pos.toPoint())), QPoint(0, 0), QPoint(0, -120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(combo, event)
    assert combo.currentIndex() == before
    assert cells.verticalScrollBar().value() > 0
