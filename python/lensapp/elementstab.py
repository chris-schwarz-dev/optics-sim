"""Elements tab: what every lens element does.

Top: the cross-section with numbered elements (the selected one
highlighted) and a signed matrix of each component's third-order (Seidel)
contributions. Right: a table of the elements and, for the selected one,
its description and the role of its group."""

import html
import math

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (QAbstractItemView, QHeaderView, QLabel, QSplitter, QTableWidget, QTableWidgetItem,
                            QTextBrowser, QVBoxLayout, QWidget)

from optics.imaging.elements import ABERR_TERMS, UNITS, describe
from optics.imaging.layout import draw_layout
from optics.imaging.seidel import NAMES

# diverging: blue (negative) - neutral grey - red (positive)
DIVERGING = LinearSegmentedColormap.from_list("contrib", ["#2a78d6", "#f0efec", "#e34948"])
SHORT = {"SI": "spherical", "SII": "coma", "SIII": "astigmatism", "SIV": "Petzval", "SV": "distortion",
         "CI": "axial colour", "CII": "lateral colour"}
COLUMNS = ("Element", "Group", "Shape", "Glass", "f (mm)", "Power")


class ElementsTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.fig = Figure(figsize=(9, 7))
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.text = QTextBrowser()
        self.note = QLabel(
            "Seidel (third-order) contributions for the full aperture and the corner of the frame: transverse "
            "ray error on the sensor in um (distortion in %). Red and blue have opposite signs, so a red and a "
            "blue entry in one row cancel. In a fast or very wide lens higher orders are large, so the totals "
            "overstate the real blur; the element-by-element balance is what the chart shows.")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: #555; font-size: 11px;")

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(self.canvas, 1)
        lv.addWidget(self.note)
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.table)
        right.addWidget(self.text)
        right.setStretchFactor(1, 1)
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([800, 520])
        lay = QVBoxLayout(self)
        lay.addWidget(split)

        self.cfg = None
        self.desc = None
        self.selected = 1
        self.table.itemSelectionChanged.connect(self._on_select)

    # ------------------------------------------------------------------------------
    def update_cfg(self, cfg):
        self.cfg = cfg
        self.desc = describe(cfg)
        n = len(self.desc.elements)
        self.selected = min(max(self.selected, 1), n)
        self._fill_table()
        self._draw()
        self._show_text()

    def _fill_table(self):
        d = self.desc
        self.table.blockSignals(True)
        self.table.setRowCount(len(d.elements))
        for r, e in enumerate(d.elements):
            g = d.groups[e.group].name.split(" ")[0] if e.group >= 0 else ""
            f = "-" if not math.isfinite(e.focal_mm) or abs(e.focal_mm) > 1e5 else f"{e.focal_mm:+.1f}"
            vals = (f"E{e.number}", g, e.shape, f"{e.glass_class.split(' (')[0]}  {e.nd:.3f}/{e.vd:.1f}", f,
                    "" if e.is_cover else f"{e.power_share:+.0%}")
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c in (4, 5):
                    it.setTextAlignment(int(Qt.AlignRight | Qt.AlignVCenter))
                self.table.setItem(r, c, it)
        self.table.selectRow(self.selected - 1)
        self.table.blockSignals(False)

    def _on_select(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows or self.desc is None:
            return
        self.selected = rows[0].row() + 1
        self._draw()
        self._show_text()

    def _draw(self):
        d, cfg = self.desc, self.cfg
        fig = self.fig
        fig.clear()
        gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.35)
        ax = fig.add_subplot(gs[0])
        sel = d.elements[self.selected - 1]
        outlines = draw_layout(ax, cfg, rel_fields=(0.0, 1.0), n_rays=5, show_rays=True,
                               highlight={sel.surfaces[0]}, ray_alpha=0.35)
        last_z, level = -1e9, 0
        for e in d.elements:
            if e.surfaces[0] in outlines and not e.is_cover:
                zc, h = outlines[e.surfaces[0]]
                # stagger labels of elements that sit close together (cemented pairs)
                level = level + 1 if zc - last_z < 3.5 else 0
                last_z = zc
                ax.annotate(f"E{e.number}", (zc, h), xytext=(0, 4 + 11 * level), textcoords="offset points",
                            ha="center",
                            va="bottom", fontsize=8, fontweight="bold" if e.number == sel.number else "normal",
                            color="#222")
        ax.set_title(f"{cfg.lens.name}: elements (selected E{sel.number})", fontsize=10)
        ax.set_xlabel("")

        # signed contribution matrix: rows = aberrations, columns = components
        comps = [c for c in d.components if not d.elements[c.elements[0] - 1].is_cover]
        cover = [c for c in d.components if d.elements[c.elements[0] - 1].is_cover]
        comps = comps + cover
        labels = [("E" + "+".join(str(n) for n in c.elements)) if not d.elements[c.elements[0] - 1].is_cover
                  else "cover" for c in comps]
        M = np.array([[c.values[t] for c in comps] for t in ABERR_TERMS])
        norm = np.max(np.abs(M), axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        axm = fig.add_subplot(gs[1])
        axm.imshow(M / norm, cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
        for i, t in enumerate(ABERR_TERMS):
            for j in range(len(comps)):
                v = M[i, j]
                s = f"{v:+.1f}" if t == "SV" else f"{v:+.0f}"
                axm.text(j, i, s, ha="center", va="center", fontsize=7, color="#1a1a19")
        totals = [d.totals[t] for t in ABERR_TERMS]
        axm.set_yticks(range(len(ABERR_TERMS)))
        axm.set_yticklabels([f"{SHORT[t]} ({UNITS[t]})" for t in ABERR_TERMS], fontsize=8)
        axm.set_xticks(range(len(comps)))
        axm.set_xticklabels(labels, fontsize=8)
        sel_col = next(j for j, c in enumerate(comps) if sel.number in c.elements)
        axm.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
            (sel_col - 0.5, -0.5), 1, len(ABERR_TERMS), fill=False, ec="#f2a541", lw=2))
        ax2 = axm.secondary_yaxis("right")
        ax2.set_yticks(range(len(ABERR_TERMS)))
        ax2.set_yticklabels([(f"{v:+.1f}" if t == "SV" else f"{v:+.0f}") for t, v in zip(ABERR_TERMS, totals)],
                            fontsize=8)
        axm.annotate("lens total", (1.0, -0.5), xycoords=("axes fraction", "data"), xytext=(4, 2),
                     textcoords="offset points", ha="left", va="bottom", fontsize=8, color="#555")
        axm.set_title("Third-order contributions per component (colour scaled per row)", fontsize=10)
        for sp in axm.spines.values():
            sp.set_visible(False)
        fig.subplots_adjust(left=0.16, right=0.9, top=0.95, bottom=0.06)
        self.canvas.draw_idle()

    def _show_text(self):
        d = self.desc
        e = d.elements[self.selected - 1]
        parts = [f"<h3>E{e.number}: {html.escape(e.shape)}</h3>"]
        parts += [f"<p>{html.escape(n)}</p>" for n in e.notes]
        if e.group >= 0:
            g = d.groups[e.group]
            f = "afocal" if not math.isfinite(g.focal_mm) or abs(g.focal_mm) > 1e5 else f"f = {g.focal_mm:+.1f} mm"
            members = ", ".join(f"E{m}" for m in g.elements)
            parts.append(f"<h4>{html.escape(g.name)} ({members}; {f})</h4>")
            if g.role:
                parts.append(f"<p>{html.escape(g.role)}</p>")
        self.text.setHtml("".join(parts))
