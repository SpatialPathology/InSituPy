"""Layout of the InSituPy dock widgets ("panels") in the napari window.

This is the only place that defines names, order, tab groups and sizes of the panels. The panels
are kept in ``ViewerConfig.panels``, so "Reset Widgets" can dock the same widgets again - with
their content and signal connections - after they were closed, hidden, moved or floated.
"""
from dataclasses import dataclass
from typing import TYPE_CHECKING

from insitupy._constants import WITH_NAPARI

if TYPE_CHECKING:
    import napari

if WITH_NAPARI:
    from qtpy.QtCore import QEvent, QObject, QSize, Qt
    from qtpy.QtWidgets import (
        QAbstractSpinBox,
        QApplication,
        QComboBox,
        QFrame,
        QScrollArea,
        QSizePolicy,
        QStyle,
        QWidget,
    )

    # Smallest height a scrollable panel can be squeezed to
    _MIN_SCROLL_HEIGHT = 75

    # Panel names in display order. Panels of one group share a tab bar.
    PANEL_GROUPS = {
        "select": ("Select data",),
        "show": ("Cells", "Units", "Transcripts", "Boundaries"),
        "tools": ("Navigate to cell", "Filter cells", "Geometries"),
        "utilities": ("Utilities",),
        "legend": ("Color legend",),
    }
    # Preferred front tab per group. Otherwise the first available panel is in front.
    _FRONT_PANEL = {"tools": "Geometries"}
    _LEFT_GROUPS = ("legend",)
    # Small panels that keep their natural height instead of being scrollable
    _FIXED_HEIGHT_GROUPS = ("select", "utilities")

    class _WheelGuard(QObject):
        """Let the mouse wheel scroll the panel instead of changing an unfocused input."""

        def eventFilter(self, obj, event):
            if event.type() == QEvent.Type.Wheel and not obj.hasFocus():
                QApplication.sendEvent(self.parent().viewport(), event)
                return True
            return False

    class PanelScrollArea(QScrollArea):
        """Vertical scroll area that asks for the height its content needs, but can shrink."""

        def __init__(self, content: QWidget):
            super().__init__()
            self.setWidgetResizable(True)
            self.setFrameShape(QFrame.Shape.NoFrame)
            self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.setWidget(content)

            self._wheel_guard = _WheelGuard(self)
            for input_type in (QComboBox, QAbstractSpinBox):
                for child in content.findChildren(input_type):
                    child.installEventFilter(self._wheel_guard)

        def _with_scrollbar(self, width: int) -> int:
            return width + self.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)

        def sizeHint(self) -> QSize:
            content = self.widget()
            return QSize(
                self._with_scrollbar(content.sizeHint().width()),
                content.minimumSizeHint().height(),
            )

        def minimumSizeHint(self) -> QSize:
            hint = self.widget().minimumSizeHint()
            return QSize(self._with_scrollbar(hint.width()), min(hint.height(), _MIN_SCROLL_HEIGHT))

        def eventFilter(self, obj, event):
            if obj is self.widget() and event.type() == QEvent.Type.LayoutRequest:
                self.updateGeometry()
            return super().eventFilter(obj, event)

    @dataclass
    class Panel:
        """A widget that is ready to be docked."""

        name: str
        group: str
        content: QWidget

    def create_panels(
        viewer: "napari.Viewer",
        widgets: dict,
        max_width: int = 500,
    ) -> list[Panel]:
        """Prepare widgets for docking.

        Args:
            viewer: The napari viewer the widgets belong to.
            widgets: Maps panel names (see ``PANEL_GROUPS``) to Qt or magicgui widgets. ``None``
                values are skipped.
            max_width: Maximum width of the panels on the right side in pixels.

        Returns:
            Panels in display order.
        """
        unknown = set(widgets) - {name for names in PANEL_GROUPS.values() for name in names}
        if unknown:
            raise ValueError(f"Unknown panel names: {sorted(unknown)}.")

        panels = []
        for group, names in PANEL_GROUPS.items():
            for name in names:
                widget = widgets.get(name)
                if widget is None:
                    continue

                if hasattr(widget, "reset_choices"):
                    # napari only does this for magicgui widgets that are docked directly
                    events = viewer.layers.events
                    for event in (events.inserted, events.removed, events.reordered, events.renamed):
                        event.connect(widget.reset_choices)

                content = getattr(widget, "native", widget)
                if group in _LEFT_GROUPS:
                    pass
                elif group in _FIXED_HEIGHT_GROUPS:
                    content.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
                    content.setMaximumWidth(max_width)
                else:
                    # keep the rows together at the top if the panel is higher than its content
                    content.layout().addStretch(1)
                    content = PanelScrollArea(content)
                    content.setMaximumWidth(max_width)
                panels.append(Panel(name=name, group=group, content=content))
        return panels

    def dock_panels(viewer: "napari.Viewer", panels: list[Panel]) -> None:
        """Dock all panels in their default layout. Panels that are already docked are moved back."""
        window = viewer.window
        main_window = window._qt_window

        for panel in panels:
            dock = _get_dock(panel)
            if dock is not None:
                window.remove_dock_widget(dock)

        groups: dict[str, list] = {}
        for panel in panels:
            dock = window.add_dock_widget(
                panel.content,
                name=panel.name,
                area="left" if panel.group in _LEFT_GROUPS else "right",
                add_vertical_stretch=False,
            )
            panel.content.show()  # removing a dock hides its content
            docks = groups.setdefault(panel.group, [])
            if docks:
                main_window.tabifyDockWidget(docks[-1], dock)
            docks.append(dock)

        # Qt applies the tabs lazily, but raising and resizing docks only work on existing tabs
        main_window.layout().activate()

        # napari and Qt bring the tab that was added last to the front
        fronts = {}
        for group, docks in groups.items():
            front = next((d for d in docks if d.name == _FRONT_PANEL.get(group)), docks[0])
            front.show()
            front.raise_()
            fronts[group] = front

        # Start with enough height for the content of each group, otherwise Qt distributes the
        # height evenly and the large panels have to be scrolled although there is enough space.
        right = [group for group in groups if group not in _LEFT_GROUPS]
        main_window.resizeDocks(
            [fronts[group] for group in right],
            [max(_natural_height(dock) for dock in groups[group]) for group in right],
            Qt.Orientation.Vertical,
        )
        if "legend" in fronts:
            # the layer controls keep their minimum height, the legend gets most of the rest
            qt_viewer = window._qt_viewer
            main_window.resizeDocks(
                [qt_viewer.dockLayerControls, qt_viewer.dockLayerList, fronts["legend"]],
                [1, 5, 9],
                Qt.Orientation.Vertical,
            )

    def _natural_height(dock) -> int:
        """Height at which the content of a dock is fully visible."""
        # the size hints are only right after the napari style was applied to all children
        for widget in (dock, *dock.findChildren(QWidget)):
            widget.ensurePolished()
            widget.updateGeometry()  # drops cached size hints
        return dock.sizeHint().height()

    def _get_dock(panel: Panel):
        """Return the dock widget that currently holds the panel, or None if it was closed."""
        return panel.content.parentWidget()
