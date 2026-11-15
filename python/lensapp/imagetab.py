"""Image-simulation tab: a scene (built-in test chart or the user's photo)
rendered through the current lens state -- a full-sensor preview (distortion,
vignetting, colour fringing, overall blur) plus 100% crops at the native
pixel pitch (centre, mid-field, corner), each next to the ideal image."""

import traceback

import numpy as np
from qtpy.QtCore import QObject, QRunnable, Signal
from qtpy.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton,
                            QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from optics.imaging import image_sim as S


class _Sig(QObject):
    progress = Signal(float)
    done = Signal(object, object)
    failed = Signal(str)


class RenderJob(QRunnable):
    def __init__(self, key, cfg, scene, pixel_um, preview_px):
        super().__init__()
        self.setAutoDelete(False)
        self.key, self.cfg, self.scene, self.pixel_um, self.preview_px = key, cfg, scene, pixel_um, preview_px
        self.sig = _Sig()

    def run(self):
        try:
            cfg, scene = self.cfg, self.scene
            prog = lambda f, lo, hi: self.sig.progress.emit(lo + (hi - lo) * f)
            preview, _ = S.render(cfg, scene, width_px=self.preview_px, progress=lambda f: prog(f, 0.0, 0.45))
            table = S.psf_table(cfg, self.pixel_um, progress=lambda f: prog(f, 0.45, 0.9))
            hmax = cfg.lens.max_image_height
            sw, sh = cfg.lens.sensor_mm
            corner = (0.97 * sw / 2, 0.97 * sh / 2)
            mid = (0.0, 0.5 * hmax)
            crops = []
            for name, c in (("centre", (0.0, 0.0)), ("mid-field", mid), ("corner", corner)):
                sim, _ = S.render_crop(cfg, scene, c, size_px=192, pixel_um=self.pixel_um, table=table)
                ideal = S.ideal_crop(cfg, scene, c, size_px=192, pixel_um=self.pixel_um)
                crops.append((name, c, sim, ideal))
            self.sig.progress.emit(1.0)
            self.sig.done.emit(self.key, dict(preview=preview, crops=crops))
        except Exception:
            self.sig.failed.emit(traceback.format_exc())


class ImageTab(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.scene = None
        self.scene_name = "test chart"
        self.scene_box = QComboBox()
        self.scene_box.addItems(["Test chart (Siemens stars)", "Load photo..."])
        self.render_btn = QPushButton("Render")
        self.quality = QComboBox()
        self.quality.addItems(["Preview 640 px", "Preview 960 px", "Preview 1296 px"])
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.status = QLabel("Rendering takes ~0.5-2 min (per-channel PSFs across the field).")
        top = QHBoxLayout()
        top.addWidget(QLabel("Scene"))
        top.addWidget(self.scene_box)
        top.addWidget(self.quality)
        top.addWidget(self.render_btn)
        top.addWidget(self.progress, 1)
        self.fig = Figure(figsize=(10, 7))
        self.canvas = FigureCanvasQTAgg(self.fig)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.status)
        self.scene_box.activated.connect(self.on_scene)
        self.render_btn.clicked.connect(self.start_render)
        self._job = None

    def on_scene(self, idx):
        if idx == 1:
            path, _ = QFileDialog.getOpenFileName(self, "Scene image", "", "Images (*.png *.jpg *.jpeg *.tif *.tiff)")
            if not path:
                self.scene_box.setCurrentIndex(0)
                return
            from PIL import Image
            im = Image.open(path).convert("RGB")
            # fill the 4:3 sensor (centre crop), at most native resolution
            w, h = im.size
            target = 4 / 3
            if w / h > target:
                nw = int(h * target)
                im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
            else:
                nh = int(w / target)
                im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
            if im.size[0] > 5184:
                im = im.resize((5184, 3888), Image.LANCZOS)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            self.scene = arr ** 2.2          # to linear light
            self.scene_name = path
        else:
            self.scene = None
            self.scene_name = "test chart"
        self.status.setText(f"Scene: {self.scene_name}")

    def state_changed(self):
        if self._job is None:
            self.status.setText("Lens state changed -- press Render to simulate.")

    def start_render(self):
        if self._job is not None:
            return
        if self.scene is None:
            self.scene = S.test_chart()
        key = self.main.state_key()
        cfg = self.main._fresh_cfg(key)
        px = int(self.quality.currentText().split()[1])
        self._job = RenderJob(key, cfg, self.scene, self.main.pixel.value(), px)
        self._job.sig.progress.connect(lambda f: self.progress.setValue(int(f * 1000)))
        self._job.sig.done.connect(self.on_done)
        self._job.sig.failed.connect(self.on_failed)
        self.render_btn.setEnabled(False)
        self.status.setText("Rendering...")
        self.main.pool.start(self._job)

    def on_failed(self, msg):
        self._job = None
        self.render_btn.setEnabled(True)
        self.status.setText("Render failed: " + msg.strip().splitlines()[-1])
        print(msg)

    def on_done(self, key, data):
        self._job = None
        self.render_btn.setEnabled(True)
        lens_id, zoom, dist, fno = key
        lens = self.main.lens
        dtxt = "infinity" if dist is None else f"{dist / 1000:.3g} m"
        self.status.setText(f"Rendered: {lens.nominal_efl(zoom):.1f} mm, F/{fno:.2g}, focus {dtxt}  "
                            f"(scene: {self.scene_name})")
        disp = lambda a: np.clip(a, 0, 1) ** (1 / 2.2)
        self.fig.clear()
        gs = self.fig.add_gridspec(2, 6, height_ratios=[2.2, 1], hspace=0.15, wspace=0.05)
        ax = self.fig.add_subplot(gs[0, :])
        ax.imshow(disp(data["preview"]))
        ax.set_title("full sensor (preview resolution)", fontsize=9)
        ax.axis("off")
        h, w = data["preview"].shape[:2]
        sw, sh = lens.sensor_mm
        for name, c, sim, ideal in data["crops"]:
            cx = (c[0] / sw + 0.5) * w
            cy = (0.5 - c[1] / sh) * h
            ax.plot(cx, cy, "s", mfc="none", mec="yellow", ms=8)
        for k, (name, c, sim, ideal) in enumerate(data["crops"]):
            a1 = self.fig.add_subplot(gs[1, 2 * k])
            a1.imshow(disp(ideal), interpolation="nearest")
            a1.set_title(f"{name}: ideal", fontsize=8)
            a1.axis("off")
            a2 = self.fig.add_subplot(gs[1, 2 * k + 1])
            a2.imshow(disp(sim), interpolation="nearest")
            a2.set_title(f"{name}: lens (100%)", fontsize=8)
            a2.axis("off")
        self.canvas.draw_idle()
