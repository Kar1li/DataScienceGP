#!/usr/bin/env python3
"""
A small dependency-free SVG chart library.

matplotlib could not be installed in this environment, and figures are a
required deliverable, so charts are emitted as hand-built SVG. This is not a
hardship: SVG is text, it scales losslessly in a report or slide deck, and it
sidesteps font/renderer issues entirely.

Everything is plain string formatting -- no third-party imports.

Typical use:
    f = Figure(820, 520, "Popularity vs. score", "log(popularity)", "score")
    f.set_range(xmin, xmax, ymin, ymax)
    f.grid()
    f.scatter(xs, ys, colors=[...])
    f.save("figures/x.svg")
"""
from __future__ import annotations

import html
import math
from pathlib import Path

# colour-blind-safe qualitative palette (Okabe-Ito)
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
           "#56B4E9", "#F0E442", "#000000"]
GRID = "#e6e6e6"
AXIS = "#333333"
MUTED = "#666666"


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def nice_ticks(lo: float, hi: float, n: int = 6) -> list[float]:
    """Human-friendly tick values covering [lo, hi]."""
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return [lo]
    raw = (hi - lo) / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            step = m * mag
            break
    else:
        step = 10 * mag
    start = math.floor(lo / step) * step
    out, v = [], start
    while v <= hi + step * 1e-9:
        if v >= lo - step * 1e-9:
            out.append(round(v, 10))
        v += step
    return out


def fmt_tick(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:g}B"
    if a >= 1e6:
        return f"{v / 1e6:g}M"
    if a >= 1e3:
        return f"{v / 1e3:g}k"
    if a >= 1:
        return f"{v:g}"
    return f"{v:.3g}"


def diverging(t: float) -> str:
    """Blue (t=0) -> white (t=0.5) -> red (t=1) for correlation heatmaps."""
    t = max(0.0, min(1.0, t))
    if t < 0.5:
        u = t / 0.5
        r = int(59 + (255 - 59) * u)
        g = int(76 + (255 - 76) * u)
        b = int(192 + (255 - 192) * u)
    else:
        u = (t - 0.5) / 0.5
        r = int(255 + (178 - 255) * u)
        g = int(255 + (24 - 255) * u)
        b = int(255 + (43 - 255) * u)
    return f"#{r:02x}{g:02x}{b:02x}"


class Figure:
    """One coordinate system, plus primitives that draw into it."""

    def __init__(self, w=820, h=520, title="", xlabel="", ylabel="",
                 pad_left=78, pad_right=24, pad_top=52, pad_bottom=64):
        self.w, self.h = w, h
        self.title, self.xlabel, self.ylabel = title, xlabel, ylabel
        self.pl, self.pr = pad_left, pad_right
        self.pt, self.pb = pad_top, pad_bottom
        self.x0 = self.y0 = 0.0
        self.x1 = self.y1 = 1.0
        self.items: list[str] = []
        self._legend: list[tuple[str, str]] = []
        self._legend_pos = "ne"

    # -- geometry ---------------------------------------------------------
    @property
    def iw(self):
        return self.w - self.pl - self.pr

    @property
    def ih(self):
        return self.h - self.pt - self.pb

    def set_range(self, x0, x1, y0, y1):
        if x1 <= x0:
            x1 = x0 + 1
        if y1 <= y0:
            y1 = y0 + 1
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1
        return self

    def auto_range(self, xs, ys, pad=0.05):
        xs = [v for v in xs if math.isfinite(v)]
        ys = [v for v in ys if math.isfinite(v)]
        if not xs or not ys:
            return self.set_range(0, 1, 0, 1)
        dx = (max(xs) - min(xs)) or 1
        dy = (max(ys) - min(ys)) or 1
        return self.set_range(min(xs) - pad * dx, max(xs) + pad * dx,
                              min(ys) - pad * dy, max(ys) + pad * dy)

    def X(self, v):
        return self.pl + (v - self.x0) / (self.x1 - self.x0) * self.iw

    def Y(self, v):
        return self.pt + self.ih - (v - self.y0) / (self.y1 - self.y0) * self.ih

    # -- primitives -------------------------------------------------------
    def grid(self, nx=6, ny=6, fmtx=fmt_tick, fmty=fmt_tick):
        xt, yt = nice_ticks(self.x0, self.x1, nx), nice_ticks(self.y0, self.y1, ny)
        for v in yt:
            y = self.Y(v)
            self.items.append(f'<line x1="{self.pl}" y1="{y:.1f}" '
                              f'x2="{self.pl + self.iw}" y2="{y:.1f}" '
                              f'stroke="{GRID}" stroke-width="1"/>')
            self.items.append(self._text(self.pl - 8, y + 4, fmty(v),
                                         anchor="end", fill=MUTED, size=12))
        for v in xt:
            x = self.X(v)
            self.items.append(f'<line x1="{x:.1f}" y1="{self.pt}" '
                              f'x2="{x:.1f}" y2="{self.pt + self.ih}" '
                              f'stroke="{GRID}" stroke-width="1"/>')
            self.items.append(self._text(x, self.pt + self.ih + 18, fmtx(v),
                                         anchor="middle", fill=MUTED, size=12))
        # axes
        self.items.append(f'<line x1="{self.pl}" y1="{self.pt + self.ih}" '
                          f'x2="{self.pl + self.iw}" y2="{self.pt + self.ih}" '
                          f'stroke="{AXIS}" stroke-width="1.4"/>')
        self.items.append(f'<line x1="{self.pl}" y1="{self.pt}" '
                          f'x2="{self.pl}" y2="{self.pt + self.ih}" '
                          f'stroke="{AXIS}" stroke-width="1.4"/>')
        return self

    def _text(self, x, y, s, anchor="middle", fill=AXIS, size=13, weight="normal",
              rotate=None):
        tr = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate else ""
        return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
                f'font-family="Helvetica,Arial,sans-serif" font-size="{size}" '
                f'font-weight="{weight}" fill="{fill}"{tr}>{esc(s)}</text>')

    def scatter(self, xs, ys, colors=None, r=3.0, alpha=0.55, labels=None):
        if colors is None:
            colors = [PALETTE[0]] * len(xs)
        for i, (x, y) in enumerate(zip(xs, ys)):
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            c = colors[i]
            self.items.append(
                f'<circle cx="{self.X(x):.2f}" cy="{self.Y(y):.2f}" r="{r}" '
                f'fill="{c}" fill-opacity="{alpha}"/>')
        if labels:
            for name, c in labels:
                self._legend.append((name, c))
        return self

    def line(self, xs, ys, color=None, width=2.2, dash=None, label=None):
        c = color or PALETTE[0]
        pts = " ".join(f"{self.X(x):.2f},{self.Y(y):.2f}"
                       for x, y in zip(xs, ys)
                       if math.isfinite(x) and math.isfinite(y))
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<polyline points="{pts}" fill="none" stroke="{c}" '
                          f'stroke-width="{width}" stroke-linejoin="round"{d}/>')
        if label:
            self._legend.append((label, c))
        return self

    def hline(self, y, color=None, width=1.4, dash="5,4", label=None):
        c = color or PALETTE[1]
        self.items.append(f'<line x1="{self.pl}" y1="{self.Y(y):.1f}" '
                          f'x2="{self.pl + self.iw}" y2="{self.Y(y):.1f}" '
                          f'stroke="{c}" stroke-width="{width}" '
                          f'stroke-dasharray="{dash}"/>')
        if label:
            self._legend.append((label, c))
        return self

    def histogram(self, values, bins=40, color=None, alpha=0.75, rwidth=0.94):
        c = color or PALETTE[0]
        vals = [v for v in values if math.isfinite(v)]
        if not vals:
            return self
        lo, hi = self.x0, self.x1
        width = (hi - lo) / bins
        counts = [0] * bins
        for v in vals:
            k = int((v - lo) / width)
            k = min(max(k, 0), bins - 1)
            counts[k] += 1
        ymax = self.y1
        for i, ct in enumerate(counts):
            if ct == 0:
                continue
            x = self.X(lo + i * width)
            wpx = (self.X(lo + (i + 1) * width) - x) * rwidth
            y = self.Y(ct)
            hpx = self.Y(0) - y
            self.items.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{wpx:.2f}" '
                              f'height="{max(hpx, 0):.2f}" fill="{c}" '
                              f'fill-opacity="{alpha}"/>')
        return self

    def bars(self, labels, values, color=None, alpha=0.9, horizontal=False):
        c = color or PALETTE[0]
        n = len(values)
        if n == 0:
            return self
        for i, v in enumerate(values):
            if horizontal:
                y = self.Y(self.y0 + (i + 0.5) * (self.y1 - self.y0) / n)
                ytop = self.Y(self.y0 + (i + 0.85) * (self.y1 - self.y0) / n)
                x0 = self.X(max(0, self.x0))
                x1 = self.X(v)
                self.items.append(
                    f'<rect x="{x0:.2f}" y="{ytop:.2f}" '
                    f'width="{max(x1 - x0, 0):.2f}" '
                    f'height="{max(y - ytop, 1):.2f}" fill="{c}" '
                    f'fill-opacity="{alpha}"/>')
                self.items.append(self._text(self.pl - 8, y - 1, labels[i],
                                             anchor="end", size=12, fill=AXIS))
            else:
                x = self.X(self.x0 + (i + 0.1) * (self.x1 - self.x0) / n)
                wpx = (self.x1 - self.x0) / n * 0.8 / (self.x1 - self.x0) * self.iw
                y = self.Y(v)
                hpx = self.Y(self.y0) - y
                self.items.append(
                    f'<rect x="{x:.2f}" y="{y:.2f}" width="{wpx:.2f}" '
                    f'height="{max(hpx, 0):.2f}" fill="{c}" fill-opacity="{alpha}"/>')
        return self

    def grouped_bars(self, labels, series: dict[str, list[float]], alpha=0.9):
        names = list(series.keys())
        n, m = len(labels), len(names)
        if n == 0 or m == 0:
            return self
        slot = (self.x1 - self.x0) / n
        for si, name in enumerate(names):
            c = PALETTE[si % len(PALETTE)]
            for i, v in enumerate(series[name]):
                cx = self.x0 + (i + 0.5) * slot
                left = cx + (si / m - 0.5) * slot * 0.82
                right = cx + ((si + 1) / m - 0.5) * slot * 0.82
                x = self.X(left)
                wpx = self.X(right) - x
                y = self.Y(v)
                hpx = self.Y(self.y0) - y
                self.items.append(
                    f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(wpx, 1):.2f}" '
                    f'height="{max(hpx, 0):.2f}" fill="{c}" '
                    f'fill-opacity="{alpha}"/>')
            self._legend.append((name, c))
        for i, lab in enumerate(labels):
            self.items.append(self._text(self.X(self.x0 + (i + 0.5) * slot),
                                         self.pt + self.ih + 36, lab,
                                         size=12, fill=MUTED))
        return self

    def boxplot(self, groups: dict[str, list[float]], alpha=0.8):
        names = list(groups.keys())
        n = len(names)
        if n == 0:
            return self
        slot = (self.x1 - self.x0) / n
        for i, name in enumerate(names):
            vals = sorted(v for v in groups[name] if math.isfinite(v))
            if not vals:
                continue
            def q(p):
                if len(vals) == 1:
                    return vals[0]
                pos = p * (len(vals) - 1)
                lo = int(math.floor(pos))
                hi = min(lo + 1, len(vals) - 1)
                return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)
            q1, med, q3 = q(0.25), q(0.5), q(0.75)
            iqr = q3 - q1
            lo_w = max(vals[0], q1 - 1.5 * iqr)
            hi_w = min(vals[-1], q3 + 1.5 * iqr)
            cx = self.x0 + (i + 0.5) * slot
            w = slot * 0.34
            c = PALETTE[i % len(PALETTE)]
            self.items.append(f'<line x1="{self.X(cx):.1f}" y1="{self.Y(lo_w):.1f}" '
                              f'x2="{self.X(cx):.1f}" y2="{self.Y(hi_w):.1f}" '
                              f'stroke="{c}" stroke-width="1.6"/>')
            self.items.append(
                f'<rect x="{self.X(cx - w / 2):.1f}" y="{self.Y(q3):.1f}" '
                f'width="{self.X(cx + w / 2) - self.X(cx - w / 2):.1f}" '
                f'height="{max(self.Y(q1) - self.Y(q3), 1):.1f}" fill="{c}" '
                f'fill-opacity="0.35" stroke="{c}" stroke-width="1.6"/>')
            self.items.append(f'<line x1="{self.X(cx - w / 2):.1f}" y1="{self.Y(med):.1f}" '
                              f'x2="{self.X(cx + w / 2):.1f}" y2="{self.Y(med):.1f}" '
                              f'stroke="{c}" stroke-width="2.6"/>')
            self.items.append(self._text(self.X(cx), self.pt + self.ih + 36,
                                         name, size=12, fill=MUTED))
        return self

    def heatmap(self, matrix, labels, vmin=-1, vmax=1, cell=None):
        n = len(labels)
        if n == 0:
            return self
        cw = cell or min(self.iw / n, self.ih / n)
        ch = cw
        ox = self.pl + (self.iw - cw * n) / 2
        oy = self.pt + (self.ih - ch * n) / 2
        for i in range(n):
            for j in range(n):
                v = matrix[i][j]
                t = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.5
                self.items.append(
                    f'<rect x="{ox + j * cw:.1f}" y="{oy + i * ch:.1f}" '
                    f'width="{cw:.1f}" height="{ch:.1f}" fill="{diverging(t)}" '
                    f'stroke="#ffffff" stroke-width="0.6"/>')
                if cw > 34:
                    self.items.append(self._text(
                        ox + (j + 0.5) * cw, oy + (i + 0.62) * ch,
                        f"{v:.2f}", size=max(8, int(cw * 0.24)), fill="#111111"))
            self.items.append(self._text(ox - 6, oy + (i + 0.62) * ch, labels[i],
                                         anchor="end", size=11, fill=AXIS))
        if cw > 34:
            for j in range(n):
                self.items.append(self._text(ox + (j + 0.5) * cw, oy - 6,
                                             labels[j], anchor="start", size=11,
                                             fill=AXIS, rotate=-45))
        return self

    def note(self, x, y, s, size=12, fill=MUTED, anchor="start"):
        self.items.append(self._text(self.X(x), self.Y(y), s, anchor=anchor,
                                     size=size, fill=fill))
        return self

    # -- output -----------------------------------------------------------
    def svg(self) -> str:
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" '
               f'height="{self.h}" viewBox="0 0 {self.w} {self.h}">',
               f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>']
        if self.title:
            out.append(self._text(self.w / 2, 28, self.title, size=17,
                                  weight="bold"))
        if self.xlabel:
            out.append(self._text(self.pl + self.iw / 2, self.h - 14,
                                  self.xlabel, size=13, fill=AXIS))
        if self.ylabel:
            out.append(self._text(18, self.pt + self.ih / 2, self.ylabel,
                                  size=13, fill=AXIS, rotate=-90))
        out += self.items
        # legend
        if self._legend:
            lx, ly = self.pl + self.iw - 168, self.pt + 14
            out.append(f'<rect x="{lx - 10}" y="{ly - 14}" width="172" '
                       f'height="{22 * len(self._legend) + 8}" fill="#ffffff" '
                       f'fill-opacity="0.88" stroke="{GRID}"/>')
            for k, (name, c) in enumerate(self._legend):
                yy = ly + k * 22
                out.append(f'<rect x="{lx}" y="{yy - 8}" width="12" height="12" '
                           f'fill="{c}"/>')
                out.append(self._text(lx + 18, yy + 2, name, anchor="start",
                                      size=12))
        out.append("</svg>")
        return "\n".join(out)

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.svg(), encoding="utf-8")
