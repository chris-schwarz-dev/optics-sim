"""Interactive camera-lens simulator (Qt via qtpy + matplotlib).

Left: lens, zoom, focus distance, aperture, analysis field / band / pixel
pitch, and a live first-order readout. Right: tabs for the lens layout,
geometric aberrations, PSF / MTF and image simulation.

Responsiveness: while a slider moves, only the configuration (paraxial
solve, ms) and the layout / readout are refreshed. The heavier tabs are
recomputed in a worker thread once the controls have been still for a
moment; results that arrive for an outdated state are dropped.
"""

import sys
import traceback
from functools import lru_cache

# qtpy picks whichever Qt binding works (PyQt5 / PySide6 / ...); import it
# before matplotlib's Qt backend so both use the same binding
from qtpy.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from qtpy.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout,
                               QGroupBox, QLabel, QMainWindow, QPlainTextEdit, QProgressBar,
                               QSlider, QSplitter, QTabWidget, QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from optics.imaging.prescription import Lens, LensState, available_lenses
from . import panels
from .elementstab import ElementsTab
from .imagetab import ImageTab

THIRD_STOPS = (1.0, 1.1, 1.2, 1.4, 1.6, 1.7, 1.8, 2.0, 2.2, 2.5, 2.8, 3.2, 3.5, 4.0, 4.5, 5.0, 5.6, 6.3, 7.1,
               8.0, 9.0, 10.0, 11.0, 13.0, 14.0, 16.0, 18.0, 20.0, 22.0)
SLIDER_STEPS = 1000


@lru_cache(maxsize=8)
def load_lens(lens_id):
    return Lens.load(lens_id)


@lru_cache(maxsize=64)
def configure(lens_id, zoom, distance, fno):
    """Cached LensConfig per (rounded) state. Each config owns its own ray /
    field cache, so the worker thread uses separate instances."""
    return load_lens(lens_id).configure(LensState(zoom=zoom, object_distance=distance, f_number=fno))


class _Signals(QObject):
    done = Signal(object, object, object)       # (job key, tab name, data)
    failed = Signal(object, object, str)


class Job(QRunnable):
    def __init__(self, key, tab, fn, *args):
        super().__init__()
        self.setAutoDelete(False)      # the window keeps a reference until the result arrives
        self.key, self.tab, self.fn, self.args = key, tab, fn, args
        self.signals = _Signals()

    def run(self):
        try:
            self.signals.done.emit(self.key, self.tab, self.fn(*self.args))
        except Exception:
            self.signals.failed.emit(self.key, self.tab, traceback.format_exc())


class PlotTab(QWidget):
    def __init__(self, parent=None, figsize=(10, 7)):
        super().__init__(parent)
        self.fig = Figure(figsize=figsize, layout=None)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.status = QLabel("")
        lay = QVBoxLayout(self)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.status)

    def redraw(self):
        self.canvas.draw_idle()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Camera lens simulator")
        self.pool = QThreadPool.globalInstance()
        self.pool.setMaxThreadCount(2)
        self._jobs = []
        self.lens_ids = available_lenses()
        if not self.lens_ids:
            raise SystemExit("no lens files in data/lenses")

        # --- controls
        self.lens_box = QComboBox()
        for lid in self.lens_ids:
            self.lens_box.addItem(load_lens(lid).name, lid)
        self.zoom = QSlider(Qt.Horizontal)
        self.zoom.setRange(0, SLIDER_STEPS)
        self.zoom_label = QLabel()
        self.focus = QSlider(Qt.Horizontal)
        self.focus.setRange(0, SLIDER_STEPS)
        self.focus_label = QLabel()
        self.aperture = QSlider(Qt.Horizontal)
        self.aperture_label = QLabel()
        self.field_box = QComboBox()
        for rf in (0.0, 0.3, 0.5, 0.7, 0.85, 1.0):
            self.field_box.addItem(f"{rf:.0%} of half-diagonal", rf)
        self.field_box.setCurrentIndex(3)
        self.band_box = QComboBox()
        for name in panels.BANDS:
            self.band_box.addItem(name)
        self.pixel = QDoubleSpinBox()
        self.pixel.setRange(1.0, 10.0)
        self.pixel.setSingleStep(0.1)
        self.pixel.setValue(3.34)
        self.pixel.setSuffix(" um")
        self.pixel_mtf = QCheckBox("include pixel-aperture MTF")
        self.readout = QPlainTextEdit()
        self.readout.setReadOnly(True)
        self.readout.setStyleSheet("font-family: Consolas, monospace; font-size: 9pt;")
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: #a05000; font-size: 8pt;")

        box = QGroupBox("Lens state")
        form = QFormLayout(box)
        form.addRow("Lens", self.lens_box)
        form.addRow(self.zoom_label, self.zoom)
        form.addRow(self.focus_label, self.focus)
        form.addRow(self.aperture_label, self.aperture)
        box2 = QGroupBox("Analysis")
        form2 = QFormLayout(box2)
        form2.addRow("Field (fans, PSF)", self.field_box)
        form2.addRow("Spectrum", self.band_box)
        form2.addRow("Pixel pitch", self.pixel)
        form2.addRow(self.pixel_mtf)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setVisible(False)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addWidget(box)
        lv.addWidget(box2)
        lv.addWidget(QLabel("First-order data"))
        lv.addWidget(self.readout, 1)
        lv.addWidget(self.busy)
        lv.addWidget(self.note)
        left.setMinimumWidth(330)

        # --- tabs
        self.tabs = QTabWidget()
        self.layout_tab = PlotTab()
        self.aberr_tab = PlotTab()
        self.psf_tab = PlotTab()
        self.image_tab = ImageTab(self)
        self.elements_tab = ElementsTab(self)
        self.tabs.addTab(self.layout_tab, "Layout")
        self.tabs.addTab(self.elements_tab, "Elements")
        self.tabs.addTab(self.aberr_tab, "Aberrations")
        self.tabs.addTab(self.psf_tab, "PSF / MTF")
        self.tabs.addTab(self.image_tab, "Image simulation")

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(self.tabs)
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)
        self.resize(1500, 900)

        # --- wiring
        self.heavy_timer = QTimer(self)
        self.heavy_timer.setSingleShot(True)
        self.heavy_timer.setInterval(350)
        self.heavy_timer.timeout.connect(self.launch_heavy)
        self.lens_box.currentIndexChanged.connect(self.on_lens)
        for s in (self.zoom, self.focus, self.aperture):
            s.valueChanged.connect(self.on_state)
        for w in (self.field_box, self.band_box):
            w.currentIndexChanged.connect(lambda *_: self.heavy_timer.start())
        self.pixel.valueChanged.connect(lambda *_: self.heavy_timer.start())
        self.pixel_mtf.toggled.connect(lambda *_: self.heavy_timer.start())
        self.tabs.currentChanged.connect(lambda *_: self.heavy_timer.start())
        self.tabs.currentChanged.connect(lambda *_: self._update_elements())
        self._dirty = {"aberr": True, "psf": True}
        self.on_lens()

    # --- state -------------------------------------------------------------------
    @property
    def lens(self):
        return load_lens(self.lens_box.currentData())

    def _fno_values(self):
        fmax = self.lens.max_aperture(self.zoom.value() / SLIDER_STEPS)
        vals = [fmax] + [v for v in THIRD_STOPS if v > fmax + 0.05]
        return vals

    def state_key(self):
        lens = self.lens
        zoom = round(self.zoom.value() / SLIDER_STEPS, 3) if lens.is_zoom else 0.0
        s = self.focus.value() / SLIDER_STEPS
        mfd = lens.min_focus(zoom)
        distance = None if s <= 0 or mfd <= 0 else round(mfd / s, 1)
        vals = self._fno_values()
        idx = min(self.aperture.value(), len(vals) - 1)
        fno = round(vals[idx], 3)
        return (self.lens_box.currentData(), zoom, distance, fno)

    def on_lens(self):
        lens = self.lens
        self.zoom.blockSignals(True)
        self.zoom.setValue(0)
        self.zoom.setEnabled(lens.is_zoom)
        self.zoom.blockSignals(False)
        self.focus.blockSignals(True)
        self.focus.setValue(0)
        self.focus.blockSignals(False)
        self._reset_aperture_range()
        src = lens.source.get("type", "")
        self.note.setText(lens.disclaimer + (f"  [{src}]" if src else ""))
        self.on_state()

    def _reset_aperture_range(self):
        self.aperture.blockSignals(True)
        n = len(self._fno_values())
        cur = self.aperture.value()
        self.aperture.setRange(0, n - 1)
        self.aperture.setValue(min(cur, n - 1))
        self.aperture.blockSignals(False)

    def on_state(self):
        self._reset_aperture_range()
        key = self.state_key()
        lens = self.lens
        _, zoom, distance, fno = key
        self.zoom_label.setText(f"Zoom  {lens.nominal_efl(zoom):.1f} mm")
        self.focus_label.setText("Focus  " + ("infinity" if distance is None else f"{distance / 1000:.3g} m"))
        self.aperture_label.setText(f"Aperture  F/{fno:.2g}")
        try:
            cfg = configure(*key)
        except ValueError as e:
            self.readout.setPlainText(f"cannot configure: {e}")
            return
        self.readout.setPlainText(panels.readout_text(cfg))
        panels.draw_layout_tab(self.layout_tab.fig, cfg)
        self.layout_tab.redraw()
        self._cfg = cfg
        self._elements_stale = True
        self._update_elements()
        self._dirty = {"aberr": True, "psf": True}
        self.image_tab.state_changed()
        self.heavy_timer.start()

    def _update_elements(self):
        """Elements tab (paraxial + Seidel: fast enough to run on the GUI thread)."""
        if self.tabs.currentWidget() is not self.elements_tab or not getattr(self, "_elements_stale", True):
            return
        try:
            self.elements_tab.update_cfg(self._cfg)
        except Exception:
            print(traceback.format_exc(), file=sys.stderr)
        self._elements_stale = False

    # --- heavy tabs ----------------------------------------------------------------
    def launch_heavy(self):
        key = self.state_key()
        tab = self.tabs.currentWidget()
        rf = self.field_box.currentData()
        band = panels.BANDS[self.band_box.currentText()]
        full = key + (rf, self.band_box.currentText(), self.pixel.value(), self.pixel_mtf.isChecked())
        self._current = full
        if tab is self.aberr_tab:
            self._start(full, "aberr", panels.compute_aberrations, self._fresh_cfg(key), rf)
        elif tab is self.psf_tab:
            self._start(full, "psf", panels.compute_psf_mtf, self._fresh_cfg(key), rf, band,
                        self.pixel.value(), self.pixel_mtf.isChecked())

    def _fresh_cfg(self, key):
        lens_id, zoom, distance, fno = key
        return load_lens(lens_id).configure(LensState(zoom=zoom, object_distance=distance, f_number=fno))

    def _start(self, key, tab, fn, *args):
        job = Job(key, tab, fn, *args)
        job.signals.done.connect(self._on_done)
        job.signals.failed.connect(self._on_failed)
        self._jobs.append(job)
        self.busy.setVisible(True)
        self.pool.start(job)

    def _finish_job(self):
        self._jobs = [j for j in self._jobs if j.signals is not self.sender()]
        self.busy.setVisible(bool(self._jobs))

    def _on_done(self, key, tab, data):
        self._finish_job()
        if key != getattr(self, "_current", None):
            return
        if tab == "aberr":
            panels.draw_aberrations(self.aberr_tab.fig, data)
            self.aberr_tab.redraw()
            self.aberr_tab.status.setText("")
        elif tab == "psf":
            panels.draw_psf_mtf(self.psf_tab.fig, data)
            self.psf_tab.redraw()
            vf = data["info"]["valid_fraction"]
            self.psf_tab.status.setText(f"working F/{data['diff_limit'][0]:.2f}; "
                                        f"unvignetted pupil {vf:.0%} at this field")

    def _on_failed(self, key, tab, msg):
        self._finish_job()
        target = {"aberr": self.aberr_tab, "psf": self.psf_tab}.get(tab)
        if target is not None:
            target.status.setText("analysis failed: " + msg.strip().splitlines()[-1])
        print(msg, file=sys.stderr)


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    w = MainWindow()
    w.show()
    return app.exec()
