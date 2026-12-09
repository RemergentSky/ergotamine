#!/usr/bin/env python3
"""Render Woodblock Craft Distillery benchmark SVG + 2400x1350 PNG charts from locked receipts."""

from __future__ import annotations

import ctypes
import json
import pathlib
from collections import defaultdict
from xml.sax.saxutils import escape

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAIRED_JSONL = ROOT / "runs/paired_held_out_75_gpt62sol/arm_outcomes.jsonl"
ASSETS = ROOT / "assets"


class RsvgRectangle(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("width", ctypes.c_double),
        ("height", ctypes.c_double),
    ]


def render_svg_to_png(svg_path: pathlib.Path, png_path: pathlib.Path, width: int = 2400, height: int = 1350) -> None:
    cairo = ctypes.CDLL("libcairo.so.2")
    rsvg = ctypes.CDLL("librsvg-2.so.2")

    rsvg.rsvg_handle_new_from_file.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    rsvg.rsvg_handle_new_from_file.restype = ctypes.c_void_p
    rsvg.rsvg_handle_render_document.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(RsvgRectangle),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    rsvg.rsvg_handle_render_document.restype = ctypes.c_int

    cairo.cairo_image_surface_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    cairo.cairo_image_surface_create.restype = ctypes.c_void_p
    cairo.cairo_create.argtypes = [ctypes.c_void_p]
    cairo.cairo_create.restype = ctypes.c_void_p
    cairo.cairo_surface_write_to_png.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    cairo.cairo_surface_write_to_png.restype = ctypes.c_int
    cairo.cairo_destroy.argtypes = [ctypes.c_void_p]
    cairo.cairo_surface_destroy.argtypes = [ctypes.c_void_p]

    gobject = ctypes.CDLL("libgobject-2.0.so.0")
    gobject.g_object_unref.argtypes = [ctypes.c_void_p]

    err = ctypes.c_void_p(None)
    handle = rsvg.rsvg_handle_new_from_file(str(svg_path).encode("utf-8"), ctypes.byref(err))
    if not handle:
        raise RuntimeError(f"Failed to load SVG {svg_path}")

    surface = cairo.cairo_image_surface_create(0, width, height)
    cr = cairo.cairo_create(surface)
    viewport = RsvgRectangle(0.0, 0.0, float(width), float(height))
    ok = rsvg.rsvg_handle_render_document(handle, cr, ctypes.byref(viewport), ctypes.byref(err))
    if not ok:
        raise RuntimeError(f"Failed to render SVG {svg_path}")
    status = cairo.cairo_surface_write_to_png(surface, str(png_path).encode("utf-8"))
    cairo.cairo_destroy(cr)
    cairo.cairo_surface_destroy(surface)
    gobject.g_object_unref(handle)
    if status != 0:
        raise RuntimeError(f"cairo_surface_write_to_png returned {status}")


# --- Shared Woodblock Craft Distillery Palette ---
BG_OUTER = "#15100B"
BG_PANEL = "#0E0A07"
BG_SUBCARD = "#17110C"
BORDER_AMBER = "#D97706"
BORDER_INNER = "#683909"
BORDER_DIM = "#3D2614"
CREAM = "#F5E6C8"
CREAM_SOFT = "#D6C6A8"
SAND_MUTED = "#9B8C73"
VIOLET = "#A78BFA"
AMBER = "#F59E0B"
TERRACOTTA = "#E05A3A"
EMERALD = "#34D399"

FONT_SANS = "Lato, DejaVu Sans, sans-serif"
FONT_MONO = "Noto Sans Mono, DejaVu Sans Mono, monospace"


def load_paired_series():
    rows = [json.loads(line) for line in PAIRED_JSONL.read_text().splitlines() if line.strip()]
    by_task = defaultdict(dict)
    meta = {}
    for r in rows:
        tid = r["task_id"]
        by_task[tid][r["arm"]] = r
        meta[tid] = (r["language"], r["difficulty"])

    def cost(r):
        return float((r.get("coordinator_usage") or {}).get("cost_usd", 0.0)) + float(
            (r.get("frontier_subagent_usage") or {}).get("cost_usd", 0.0)
        )

    lang_order = {"rust": 0, "python": 1, "swift": 2}
    ordered_tids = sorted(by_task.keys(), key=lambda t: (lang_order[meta[t][0]], t))

    cum = {"arm_a": [0.0], "arm_b": [0.0], "arm_c": [0.0]}
    for tid in ordered_tids:
        for arm in ("arm_a", "arm_b", "arm_c"):
            cum[arm].append(cum[arm][-1] + cost(by_task[tid][arm]))

    lang_stats = {}
    for lang in ("swift", "python", "rust"):
        tids = [t for t in ordered_tids if meta[t][0] == lang]
        lang_stats[lang] = {
            "n": len(tids),
            "a": sum(cost(by_task[t]["arm_a"]) for t in tids),
            "b": sum(cost(by_task[t]["arm_b"]) for t in tids),
            "c": sum(cost(by_task[t]["arm_c"]) for t in tids),
            "pa": sum(1 for t in tids if by_task[t]["arm_a"]["passed"]),
            "pb": sum(1 for t in tids if by_task[t]["arm_b"]["passed"]),
            "pc": sum(1 for t in tids if by_task[t]["arm_c"]["passed"]),
        }

    diff_stats = {}
    for diff in ("easy", "medium", "hard"):
        tids = [t for t in ordered_tids if meta[t][1] == diff]
        diff_stats[diff] = {
            "n": len(tids),
            "a": sum(cost(by_task[t]["arm_a"]) for t in tids),
            "b": sum(cost(by_task[t]["arm_b"]) for t in tids),
            "c": sum(cost(by_task[t]["arm_c"]) for t in tids),
            "pa": sum(1 for t in tids if by_task[t]["arm_a"]["passed"]),
            "pb": sum(1 for t in tids if by_task[t]["arm_b"]["passed"]),
            "pc": sum(1 for t in tids if by_task[t]["arm_c"]["passed"]),
        }

    return ordered_tids, cum, lang_stats, diff_stats


def woodblock_frame(
    title: str,
    eyebrow_right: str,
    headline_a: str,
    headline_accent: str,
    subtitle: str,
    stamps: list[tuple[str, str, str]],
) -> list[str]:
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 675" width="1200" height="675">',
        f"  <title>{escape(title)}</title>",
        "  <defs>",
        '    <linearGradient id="bg_grad" x1="0" y1="0" x2="1200" y2="675" gradientUnits="userSpaceOnUse">',
        '      <stop offset="0%" stop-color="#19130D"/>',
        f'      <stop offset="55%" stop-color="{BG_OUTER}"/>',
        '      <stop offset="100%" stop-color="#110C08"/>',
        "    </linearGradient>",
        '    <linearGradient id="armb_area" x1="0" y1="0" x2="0" y2="1">',
        f'      <stop offset="0%" stop-color="{VIOLET}" stop-opacity="0.22"/>',
        f'      <stop offset="100%" stop-color="{VIOLET}" stop-opacity="0.01"/>',
        "    </linearGradient>",
        '    <linearGradient id="pareto_area" x1="0" y1="0" x2="0" y2="1">',
        f'      <stop offset="0%" stop-color="{VIOLET}" stop-opacity="0.16"/>',
        f'      <stop offset="100%" stop-color="{VIOLET}" stop-opacity="0.01"/>',
        "    </linearGradient>",
        '    <linearGradient id="savings_fill" x1="0" y1="0" x2="1" y2="0">',
        f'      <stop offset="0%" stop-color="{AMBER}" stop-opacity="0.06"/>',
        f'      <stop offset="100%" stop-color="{VIOLET}" stop-opacity="0.18"/>',
        "    </linearGradient>",
        "  </defs>",
        '  <rect width="1200" height="675" fill="url(#bg_grad)"/>',
        f'  <rect x="14" y="14" width="1172" height="647" fill="none" stroke="{BORDER_AMBER}" stroke-width="1.6"/>',
        f'  <rect x="21" y="21" width="1158" height="633" fill="none" stroke="{BORDER_INNER}" stroke-width="0.9"/>',
        f'  <rect x="12" y="12" width="4" height="4" fill="{AMBER}"/>',
        f'  <rect x="1184" y="12" width="4" height="4" fill="{AMBER}"/>',
        f'  <rect x="12" y="659" width="4" height="4" fill="{AMBER}"/>',
        f'  <rect x="1184" y="659" width="4" height="4" fill="{AMBER}"/>',
        f'  <text x="44" y="48" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" letter-spacing="1.4" fill="{TERRACOTTA}">REMERGENT SKY · CRAFT MODEL DISTILLERY™</text>',
        f'  <text x="398" y="48" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" letter-spacing="1.2" fill="{AMBER}">{escape(eyebrow_right)}</text>',
        f'  <text x="44" y="84" font-family="{FONT_SANS}" font-size="26.5" font-weight="900" fill="{CREAM}">{escape(headline_a)}<tspan fill="{VIOLET}">{escape(headline_accent)}</tspan></text>',
        f'  <text x="44" y="109" font-family="{FONT_MONO}" font-size="10.8" font-weight="400" fill="{SAND_MUTED}">{escape(subtitle)}</text>',
    ]
    box_x, box_y, box_w, box_h = 842, 34, 314, 84
    lines += [
        f'  <rect x="{box_x}" y="{box_y}" width="{box_w}" height="{box_h}" fill="{BG_PANEL}" stroke="{BORDER_AMBER}" stroke-width="1.2"/>',
        f'  <rect x="{box_x+4}" y="{box_y+4}" width="{box_w-8}" height="{box_h-8}" fill="none" stroke="{BORDER_INNER}" stroke-width="0.8" stroke-dasharray="3 3"/>',
    ]
    col_w = box_w / len(stamps)
    for idx, (val, lbl, col) in enumerate(stamps):
        cx = box_x + col_w * idx + col_w / 2
        if idx > 0:
            dx = box_x + col_w * idx
            lines.append(
                f'  <line x1="{dx:.1f}" y1="{box_y+14}" x2="{dx:.1f}" y2="{box_y+box_h-14}" stroke="{BORDER_DIM}" stroke-width="1"/>'
            )
        lines.append(
            f'  <text x="{cx:.1f}" y="{box_y+43}" text-anchor="middle" font-family="{FONT_MONO}" font-size="20" font-weight="700" fill="{col}">{escape(val)}</text>'
        )
        lines.append(
            f'  <text x="{cx:.1f}" y="{box_y+63}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{CREAM_SOFT}">{escape(lbl)}</text>'
        )

    lines.append(
        f'  <line x1="44" y1="129" x2="1156" y2="129" stroke="{BORDER_INNER}" stroke-width="1" stroke-dasharray="4 4"/>'
    )
    return lines


def build_paired_spend_svg() -> str:
    _, cum, lang_stats, diff_stats = load_paired_series()

    lines = woodblock_frame(
        title="Paired Frontier Subagent Benchmark — 75 Held-Out Tasks",
        eyebrow_right="·  BATCH 01  ·  PAIRED 75-TASK BENCHMARK",
        headline_a="Local ergotamine cuts gpt-6.2-sol spend ",
        headline_accent="-19.7% at 100% pass",
        subtitle="225 execution-verified runs (30 Python · 25 Rust · 20 Swift) · 0 timeouts · 0 infra errors · M5 Pro 64 GB ($0 local)",
        stamps=[
            ("-19.7%", "vs Sol alone", VIOLET),
            ("-41.6%", "vs Sol + Sol", EMERALD),
            ("75/75", "100% pass", AMBER),
        ],
    )

    lx, ly, lw, lh = 44, 144, 678, 456
    lines += [
        f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="{BG_PANEL}" stroke="{BORDER_DIM}" stroke-width="1.1"/>',
        f'  <text x="{lx+18}" y="{ly+26}" font-family="{FONT_MONO}" font-size="11.2" font-weight="700" letter-spacing="0.8" fill="{CREAM}">CUMULATIVE FRONTIER API SPEND ACROSS 75 HELD-OUT TASKS</text>',
        f'  <text x="{lx+lw-18}" y="{ly+26}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.8" fill="{SAND_MUTED}">Cheaper on 54/75 (72%, p=0.00018)</text>',
    ]

    px0, py0 = lx + 54, ly + 56
    pw, ph = 492, 344
    px1, py1 = px0 + pw, py0 + ph
    max_y = 8.2

    def sx(i: int) -> float:
        return px0 + (i / 75.0) * pw

    def sy(v: float) -> float:
        return py1 - (v / max_y) * ph

    zones = [
        (0, 25, "RUST (25)", "#1E1610", "-5.5%"),
        (25, 55, "PYTHON (30)", "#15110C", "-14.0%"),
        (55, 75, "SWIFT (20)", "#211626", "-35.1%"),
    ]
    for a, b, label, fill, delta in zones:
        zx0, zx1 = sx(a), sx(b)
        lines.append(
            f'  <rect x="{zx0:.1f}" y="{py0}" width="{zx1-zx0:.1f}" height="{ph}" fill="{fill}" fill-opacity="0.72"/>'
        )
        if a > 0:
            lines.append(
                f'  <line x1="{zx0:.1f}" y1="{py0}" x2="{zx0:.1f}" y2="{py1}" stroke="{BORDER_INNER}" stroke-width="0.9" stroke-dasharray="3 4"/>'
            )
        zm = (zx0 + zx1) / 2
        lines.append(
            f'  <text x="{zm:.1f}" y="{py0+17}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" font-weight="700" letter-spacing="0.8" fill="{SAND_MUTED}">{label}</text>'
        )
        d_col = VIOLET if "SWIFT" in label else CREAM_SOFT
        lines.append(
            f'  <text x="{zm:.1f}" y="{py0+31}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" font-weight="700" fill="{d_col}">B vs A: {delta}</text>'
        )

    for ytick in (0, 1, 2, 3, 4, 5, 6, 7, 8):
        yy = sy(ytick)
        lines.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#2A1F16" stroke-width="0.9"/>')
        lines.append(
            f'  <text x="{px0-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" fill="{SAND_MUTED}">${ytick}</text>'
        )

    lines.append(f'  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="{BORDER_INNER}" stroke-width="1.1"/>')
    lines.append(f'  <line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="{BORDER_INNER}" stroke-width="1.1"/>')

    for xt in (0, 25, 55, 75):
        xx = sx(xt)
        lines.append(f'  <line x1="{xx:.1f}" y1="{py1}" x2="{xx:.1f}" y2="{py1+5}" stroke="{BORDER_INNER}" stroke-width="1"/>')
        lines.append(
            f'  <text x="{xx:.1f}" y="{py1+18}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="{SAND_MUTED}">{xt}</text>'
        )
    lines.append(
        f'  <text x="{px0 + pw/2:.1f}" y="{py1+36}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.8" fill="{SAND_MUTED}">Task Index (grouped by repository language · identical clean checkouts)</text>'
    )

    poly_pts = [f"{sx(i):.1f},{sy(cum['arm_a'][i]):.1f}" for i in range(76)] + [
        f"{sx(i):.1f},{sy(cum['arm_b'][i]):.1f}" for i in range(75, -1, -1)
    ]
    lines.append(f'  <polygon points="{" ".join(poly_pts)}" fill="url(#savings_fill)"/>')

    b_area = (
        [f"{sx(0):.1f},{py1:.1f}"]
        + [f"{sx(i):.1f},{sy(cum['arm_b'][i]):.1f}" for i in range(76)]
        + [f"{sx(75):.1f},{py1:.1f}"]
    )
    lines.append(f'  <polygon points="{" ".join(b_area)}" fill="url(#armb_area)"/>')

    def poly(arm: str) -> str:
        return " ".join(f"{sx(i):.1f},{sy(cum[arm][i]):.1f}" for i in range(76))

    lines.append(
        f'  <polyline points="{poly("arm_c")}" fill="none" stroke="{TERRACOTTA}" stroke-width="2.4" stroke-dasharray="6 3"/>'
    )
    lines.append(f'  <polyline points="{poly("arm_a")}" fill="none" stroke="{AMBER}" stroke-width="2.5"/>')
    lines.append(f'  <polyline points="{poly("arm_b")}" fill="none" stroke="{VIOLET}" stroke-width="3.3"/>')

    end_a, end_b, end_c = cum["arm_a"][-1], cum["arm_b"][-1], cum["arm_c"][-1]
    ex = sx(75)
    for val, col, r in [(end_c, TERRACOTTA, 4.5), (end_a, AMBER, 4.5), (end_b, VIOLET, 5.5)]:
        lines.append(
            f'  <circle cx="{ex:.1f}" cy="{sy(val):.1f}" r="{r}" fill="{col}" stroke="{BG_PANEL}" stroke-width="1.5"/>'
        )

    gx = ex + 12
    yc, ya, yb = sy(end_c), sy(end_a), sy(end_b)
    lines += [
        f'  <text x="{gx:.1f}" y="{yc-4:.1f}" font-family="{FONT_MONO}" font-size="13.5" font-weight="700" fill="{TERRACOTTA}">${end_c:.2f}</text>',
        f'  <text x="{gx:.1f}" y="{yc+10:.1f}" font-family="{FONT_MONO}" font-size="9.4" fill="{CREAM_SOFT}">Ctrl C · Sol+Sol</text>',
        f'  <text x="{gx:.1f}" y="{yc+22:.1f}" font-family="{FONT_MONO}" font-size="9.4" fill="{TERRACOTTA}">74/75 · +37.5%</text>',
        f'  <text x="{gx:.1f}" y="{ya-6:.1f}" font-family="{FONT_MONO}" font-size="13.5" font-weight="700" fill="{AMBER}">${end_a:.2f}</text>',
        f'  <text x="{gx:.1f}" y="{ya+8:.1f}" font-family="{FONT_MONO}" font-size="9.4" fill="{CREAM_SOFT}">Arm A · Sol alone</text>',
        f'  <text x="{gx:.1f}" y="{ya+20:.1f}" font-family="{FONT_MONO}" font-size="9.4" fill="{AMBER}">73/75 · baseline</text>',
        f'  <text x="{gx:.1f}" y="{yb+6:.1f}" font-family="{FONT_MONO}" font-size="14.5" font-weight="700" fill="{VIOLET}">${end_b:.2f}</text>',
        f'  <text x="{gx:.1f}" y="{yb+20:.1f}" font-family="{FONT_MONO}" font-size="9.4" font-weight="700" fill="{CREAM}">Arm B · +Ergo</text>',
        f'  <text x="{gx:.1f}" y="{yb+32:.1f}" font-family="{FONT_MONO}" font-size="9.4" font-weight="700" fill="{EMERALD}">75/75 · -19.7%</text>',
    ]

    leg_x, leg_y = px0 + 12, py0 + 48
    lines += [
        f'  <rect x="{leg_x}" y="{leg_y}" width="218" height="72" rx="4" fill="{BG_SUBCARD}" fill-opacity="0.92" stroke="{BORDER_DIM}" stroke-width="0.9"/>',
        f'  <line x1="{leg_x+12}" y1="{leg_y+18}" x2="{leg_x+34}" y2="{leg_y+18}" stroke="{TERRACOTTA}" stroke-width="2.4" stroke-dasharray="5 2"/>',
        f'  <text x="{leg_x+42}" y="{leg_y+21}" font-family="{FONT_MONO}" font-size="9.6" fill="{CREAM_SOFT}">Ctrl C: Sol + Sol sub</text>',
        f'  <line x1="{leg_x+12}" y1="{leg_y+38}" x2="{leg_x+34}" y2="{leg_y+38}" stroke="{AMBER}" stroke-width="2.5"/>',
        f'  <text x="{leg_x+42}" y="{leg_y+41}" font-family="{FONT_MONO}" font-size="9.6" fill="{CREAM_SOFT}">Arm A: Sol alone</text>',
        f'  <line x1="{leg_x+12}" y1="{leg_y+58}" x2="{leg_x+34}" y2="{leg_y+58}" stroke="{VIOLET}" stroke-width="3.2"/>',
        f'  <text x="{leg_x+42}" y="{leg_y+61}" font-family="{FONT_MONO}" font-size="9.6" font-weight="700" fill="{CREAM}">Arm B: Sol + ergotamine</text>',
    ]

    # --- RIGHT TOP CARD: By Language ---
    rx, ry1, rw, rh1 = 740, 144, 416, 232
    lines += [
        f'  <rect x="{rx}" y="{ry1}" width="{rw}" height="{rh1}" fill="{BG_PANEL}" stroke="{BORDER_DIM}" stroke-width="1.1"/>',
        f'  <text x="{rx+18}" y="{ry1+26}" font-family="{FONT_MONO}" font-size="11.2" font-weight="700" letter-spacing="0.8" fill="{CREAM}">FRONTIER SPEND BY LANGUAGE</text>',
        f'  <text x="{rx+rw-18}" y="{ry1+26}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.6" fill="{SAND_MUTED}">Arm B vs A / C</text>',
    ]

    max_lang_usd = 2.65
    bar_x0 = rx + 82
    bar_max_w = 196
    lang_rows = [
        ("Swift", "swift"),
        ("Python", "python"),
        ("Rust", "rust"),
    ]
    for idx, (label, key) in enumerate(lang_rows):
        st = lang_stats[key]
        row_y = ry1 + 48 + idx * 60
        pct_a = (st["b"] - st["a"]) / st["a"] * 100.0
        pct_c = (st["b"] - st["c"]) / st["c"] * 100.0
        lines.append(
            f'  <text x="{rx+18}" y="{row_y+14}" font-family="{FONT_SANS}" font-size="13.5" font-weight="800" fill="{CREAM}">{label}</text>'
        )
        lines.append(
            f'  <text x="{rx+18}" y="{row_y+29}" font-family="{FONT_MONO}" font-size="9" fill="{SAND_MUTED}">n={st["n"]}</text>'
        )

        bars = [
            (st["c"], TERRACOTTA, 0, f"${st['c']:.2f}"),
            (st["a"], AMBER, 13, f"${st['a']:.2f}"),
            (st["b"], VIOLET, 26, f"${st['b']:.2f}"),
        ]
        for val, col, dy, txt in bars:
            bw = max(6.0, (val / max_lang_usd) * bar_max_w)
            lines.append(
                f'  <rect x="{bar_x0}" y="{row_y+dy}" width="{bw:.1f}" height="9.5" rx="2" fill="{col}" fill-opacity="0.9"/>'
            )
            lines.append(
                f'  <text x="{bar_x0+bw+6:.1f}" y="{row_y+dy+8.5}" font-family="{FONT_MONO}" font-size="9.2" fill="{col if col==VIOLET else CREAM_SOFT}">{txt}</text>'
            )

        pill_x = rx + rw - 82
        pill_col = EMERALD if pct_a < -20 else VIOLET
        lines += [
            f'  <rect x="{pill_x}" y="{row_y+2}" width="66" height="22" rx="4" fill="#1B1524" stroke="{pill_col}" stroke-width="0.9"/>',
            f'  <text x="{pill_x+33}" y="{row_y+16.5}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="{pill_col}">{pct_a:.1f}%</text>',
            f'  <text x="{pill_x+33}" y="{row_y+36}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.6" fill="{SAND_MUTED}">{pct_c:.0f}% vs C</text>',
        ]

    # --- RIGHT BOTTOM CARD: By Difficulty ---
    ry2, rh2 = 392, 208
    lines += [
        f'  <rect x="{rx}" y="{ry2}" width="{rw}" height="{rh2}" fill="{BG_PANEL}" stroke="{BORDER_DIM}" stroke-width="1.1"/>',
        f'  <text x="{rx+18}" y="{ry2+26}" font-family="{FONT_MONO}" font-size="11.2" font-weight="700" letter-spacing="0.8" fill="{CREAM}">SAVINGS SCALE WITH DIFFICULTY</text>',
        f'  <text x="{rx+rw-18}" y="{ry2+26}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.6" fill="{SAND_MUTED}">Arm B vs Arm A</text>',
    ]
    diff_rows = [
        ("Easy", "easy", "21/21 pass"),
        ("Medium", "medium", "38/38 pass"),
        ("Hard", "hard", "16/16 vs 14/16 A"),
    ]
    max_pct = 30.0
    dbar_x0 = rx + 114
    dbar_max_w = 158
    for idx, (label, key, pnote) in enumerate(diff_rows):
        st = diff_stats[key]
        row_y = ry2 + 48 + idx * 50
        pct_a = (st["b"] - st["a"]) / st["a"] * 100.0
        pct_c = (st["b"] - st["c"]) / st["c"] * 100.0
        bw = (abs(pct_a) / max_pct) * dbar_max_w
        is_hard = key == "hard"
        bar_col = EMERALD if is_hard else VIOLET
        lines += [
            f'  <text x="{rx+18}" y="{row_y+14}" font-family="{FONT_SANS}" font-size="12.8" font-weight="800" fill="{CREAM if is_hard else CREAM_SOFT}">{label} <tspan font-family="{FONT_MONO}" font-size="9.2" font-weight="400" fill="{SAND_MUTED}">({st["n"]})</tspan></text>',
            f'  <text x="{rx+18}" y="{row_y+29}" font-family="{FONT_MONO}" font-size="8.6" fill="{AMBER if is_hard else SAND_MUTED}">{pnote}</text>',
            f'  <rect x="{dbar_x0}" y="{row_y+4}" width="{dbar_max_w}" height="16" rx="3" fill="{BG_SUBCARD}" stroke="{BORDER_DIM}" stroke-width="0.7"/>',
            f'  <rect x="{dbar_x0}" y="{row_y+4}" width="{bw:.1f}" height="16" rx="3" fill="{bar_col}" fill-opacity="0.88"/>',
            f'  <text x="{dbar_x0+dbar_max_w+10}" y="{row_y+16}" font-family="{FONT_MONO}" font-size="11.8" font-weight="700" fill="{bar_col}">{pct_a:.1f}%</text>',
            f'  <text x="{dbar_x0+dbar_max_w+10}" y="{row_y+30}" font-family="{FONT_MONO}" font-size="8.5" fill="{SAND_MUTED}">${st["b"]:.2f} vs ${st["a"]:.2f} ({pct_c:.0f}% C)</text>',
        ]

    fy = 616
    lines += [
        f'  <rect x="44" y="{fy}" width="1112" height="30" fill="{BG_PANEL}" stroke="{BORDER_INNER}" stroke-width="0.9"/>',
        f'  <text x="58" y="{fy+19}" font-family="{FONT_MONO}" font-size="9.8" fill="{CREAM_SOFT}"><tspan font-weight="700" fill="{VIOLET}">LOCAL ($0):</tspan> 12.28M in / 360.6K out @ 89.6 tok/s · -29% frontier cache reads · -32% reasoning</text>',
        f'  <text x="1142" y="{fy+19}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.8" fill="{SAND_MUTED}"><tspan font-weight="700" fill="{AMBER}">TRADE-OFF:</tspan> 124.3s med vs 63.0s (A) · 85% follow-up</text>',
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def build_pareto_svg() -> str:
    lines = woodblock_frame(
        title="Cost-Accuracy Pareto Frontier — 75 Held-Out Repositories",
        eyebrow_right="·  BATCH 01  ·  75-TASK FRONTIER PARETO",
        headline_a="sol + ergotamine matches gpt-6.2-astra at ",
        headline_accent="3.6× lower API cost",
        subtitle="75 held-out Python/Rust/Swift repos · Network-disabled Docker verifiers · 0 timeouts · 0 infra errors",
        stamps=[
            ("3.6×", "vs astra (-72%)", EMERALD),
            ("4.5×", "Swift savings", VIOLET),
            ("$0.00", "62.7% local", AMBER),
        ],
    )

    lx, ly, lw, lh = 44, 144, 678, 456
    lines += [
        f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="{BG_PANEL}" stroke="{BORDER_DIM}" stroke-width="1.1"/>',
        f'  <text x="{lx+18}" y="{ly+26}" font-family="{FONT_MONO}" font-size="11.2" font-weight="700" letter-spacing="0.8" fill="{CREAM}">COST–ACCURACY PARETO FRONTIER (75 HELD-OUT REPOS)</text>',
        f'  <text x="{lx+lw-18}" y="{ly+26}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.8" fill="{SAND_MUTED}">Upper-left = strictly better</text>',
    ]

    px0, py0 = lx + 64, ly + 56
    pw, ph = 584, 344
    px1, py1 = px0 + pw, py0 + ph
    max_x = 16.0
    min_y, max_y = 40.0, 113.0

    def sx(usd: float) -> float:
        return px0 + (usd / max_x) * pw

    def sy(pct: float) -> float:
        return py1 - ((pct - min_y) / (max_y - min_y)) * ph

    for yt in (40, 50, 60, 70, 80, 90, 100):
        yy = sy(yt)
        stroke = BORDER_INNER if yt == 100 else "#2A1F16"
        dash = ' stroke-dasharray="4 4"' if yt == 100 else ""
        lines.append(
            f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="0.9"{dash}/>'
        )
        lines.append(
            f'  <text x="{px0-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" fill="{CREAM_SOFT if yt==100 else SAND_MUTED}">{yt}%</text>'
        )

    for xt in (0, 2, 4, 6, 8, 10, 12, 14, 16):
        xx = sx(xt)
        lines.append(f'  <line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" stroke="#231912" stroke-width="0.8"/>')
        lines.append(
            f'  <text x="{xx:.1f}" y="{py1+18}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="{SAND_MUTED}">${xt}</text>'
        )

    lines.append(f'  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="{BORDER_INNER}" stroke-width="1.1"/>')
    lines.append(f'  <line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="{BORDER_INNER}" stroke-width="1.1"/>')
    lines.append(
        f'  <text x="{px0 + pw/2:.1f}" y="{py1+37}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="{SAND_MUTED}">Total Frontier API Spend Across 75 Tasks (USD · Lower is Better)</text>'
    )

    area_pts = [
        f"{sx(0.0):.1f},{py1:.1f}",
        f"{sx(0.0):.1f},{sy(62.7):.1f}",
        f"{sx(4.0756):.1f},{sy(100.0):.1f}",
        f"{sx(14.6597):.1f},{sy(100.0):.1f}",
        f"{sx(14.6597):.1f},{py1:.1f}",
    ]
    lines.append(f'  <polygon points="{" ".join(area_pts)}" fill="url(#pareto_area)"/>')
    lines.append(
        f'  <polyline points="{sx(0.0):.1f},{sy(49.3):.1f} {sx(0.0):.1f},{sy(62.7):.1f} {sx(4.0756):.1f},{sy(100.0):.1f}" fill="none" stroke="{VIOLET}" stroke-width="2.6" stroke-dasharray="6 3"/>'
    )

    x_armb, x_astra, y_100 = sx(4.0756), sx(14.6597), sy(100.0)
    y_dim = sy(108.0)
    lines += [
        f'  <line x1="{x_armb:.1f}" y1="{y_100-11:.1f}" x2="{x_armb:.1f}" y2="{y_dim-4:.1f}" stroke="{EMERALD}" stroke-width="1.1" stroke-dasharray="2 2"/>',
        f'  <line x1="{x_astra:.1f}" y1="{y_100-10:.1f}" x2="{x_astra:.1f}" y2="{y_dim-4:.1f}" stroke="{EMERALD}" stroke-width="1.1" stroke-dasharray="2 2"/>',
        f'  <line x1="{x_armb+8:.1f}" y1="{y_dim:.1f}" x2="{x_astra-8:.1f}" y2="{y_dim:.1f}" stroke="{EMERALD}" stroke-width="2.0"/>',
        f'  <polygon points="{x_armb+1:.1f},{y_dim:.1f} {x_armb+10:.1f},{y_dim-4:.1f} {x_armb+10:.1f},{y_dim+4:.1f}" fill="{EMERALD}"/>',
        f'  <polygon points="{x_astra-1:.1f},{y_dim:.1f} {x_astra-10:.1f},{y_dim-4:.1f} {x_astra-10:.1f},{y_dim+4:.1f}" fill="{EMERALD}"/>',
    ]
    mid_x = (x_armb + x_astra) / 2
    lines += [
        f'  <rect x="{mid_x-124:.1f}" y="{y_dim-13:.1f}" width="248" height="24" rx="4" fill="#101B16" stroke="{EMERALD}" stroke-width="1"/>',
        f'  <text x="{mid_x:.1f}" y="{y_dim+2.5:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.0" font-weight="700" fill="{EMERALD}">Same 75/75 · 3.6× cheaper (-72.2%)</text>',
    ]

    # 1. ergotamine ACI-20
    x1, y1 = sx(0.0), sy(49.3)
    lines += [
        f'  <circle cx="{x1:.1f}" cy="{y1:.1f}" r="6" fill="{BG_PANEL}" stroke="{VIOLET}" stroke-width="2.4"/>',
        f'  <text x="{x1+14:.1f}" y="{y1-2:.1f}" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="{CREAM_SOFT}">ergotamine v5.7b <tspan font-family="{FONT_MONO}" font-size="9.8" fill="{SAND_MUTED}">(ACI-20)</tspan></text>',
        f'  <text x="{x1+14:.1f}" y="{y1+12:.1f}" font-family="{FONT_MONO}" font-size="9.6" fill="{VIOLET}">49.3% (37/75) · $0.00 · 56% Rust</text>',
    ]

    # 2. ergotamine ACI+k=3
    x2, y2 = sx(0.0), sy(62.7)
    lines += [
        f'  <circle cx="{x2:.1f}" cy="{y2:.1f}" r="9.5" fill="{VIOLET}" fill-opacity="0.22"/>',
        f'  <circle cx="{x2:.1f}" cy="{y2:.1f}" r="6.5" fill="{VIOLET}" stroke="{CREAM}" stroke-width="1.5"/>',
        f'  <text x="{x2+15:.1f}" y="{y2-2:.1f}" font-family="{FONT_SANS}" font-size="12" font-weight="800" fill="{CREAM}">ergotamine v5.7b <tspan font-family="{FONT_MONO}" font-size="9.8" fill="{VIOLET}">(ACI+k=3)</tspan></text>',
        f'  <text x="{x2+15:.1f}" y="{y2+13:.1f}" font-family="{FONT_MONO}" font-size="9.6" fill="{EMERALD}">62.7% (47/75) · $0.00 · 80% Swift</text>',
    ]

    # 3. sol + ergotamine (Hero Pareto Apex)
    x3, y3 = sx(4.0756), sy(100.0)
    card_x, card_y, card_w, card_h = px0 + 10, sy(95.5), 156, 56
    lines += [
        f'  <circle cx="{x3:.1f}" cy="{y3:.1f}" r="14" fill="{VIOLET}" fill-opacity="0.24"/>',
        f'  <circle cx="{x3:.1f}" cy="{y3:.1f}" r="8.2" fill="{VIOLET}" stroke="{AMBER}" stroke-width="2.2"/>',
        f'  <rect x="{card_x}" y="{card_y:.1f}" width="{card_w}" height="{card_h}" rx="4" fill="{BG_SUBCARD}" stroke="{VIOLET}" stroke-width="1.2"/>',
        f'  <line x1="{x3:.1f}" y1="{card_y:.1f}" x2="{x3:.1f}" y2="{y3+11:.1f}" stroke="{VIOLET}" stroke-width="1.2"/>',
        f'  <text x="{card_x+10}" y="{card_y+17:.1f}" font-family="{FONT_MONO}" font-size="8.6" font-weight="700" fill="{EMERALD}">★ PARETO OPTIMAL</text>',
        f'  <text x="{card_x+10}" y="{card_y+33:.1f}" font-family="{FONT_SANS}" font-size="12.2" font-weight="900" fill="{CREAM}">sol + ergotamine</text>',
        f'  <text x="{card_x+10}" y="{card_y+48:.1f}" font-family="{FONT_MONO}" font-size="9.8" font-weight="700" fill="{VIOLET}">100% (75/75) · $4.08</text>',
    ]

    # 4. gpt-6.2-sol alone
    x4, y4 = sx(5.0774), sy(97.3)
    lx4, ly4 = sx(5.6), sy(75.5)
    lines += [
        f'  <line x1="{x4:.1f}" y1="{y4+7:.1f}" x2="{lx4-8:.1f}" y2="{ly4-14:.1f}" stroke="{AMBER}" stroke-width="1.1" stroke-dasharray="2 2"/>',
        f'  <circle cx="{x4:.1f}" cy="{y4:.1f}" r="6.5" fill="{AMBER}" stroke="{BG_PANEL}" stroke-width="1.5"/>',
        f'  <text x="{lx4:.1f}" y="{ly4:.1f}" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="800" fill="{AMBER}">gpt-6.2-sol alone</text>',
        f'  <text x="{lx4:.1f}" y="{ly4+14:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{CREAM_SOFT}">97.3% (73/75) · $5.08</text>',
        f'  <text x="{lx4:.1f}" y="{ly4+26:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.0" fill="{SAND_MUTED}">63.0s med (Arm A)</text>',
    ]

    # 5. sol + sol subagent
    x5, y5 = sx(6.9810), sy(98.7)
    lx5, ly5 = sx(9.2), sy(88.5)
    lines += [
        f'  <line x1="{x5+5:.1f}" y1="{y5+5:.1f}" x2="{lx5-40:.1f}" y2="{ly5-11:.1f}" stroke="{TERRACOTTA}" stroke-width="1.1" stroke-dasharray="2 2"/>',
        f'  <circle cx="{x5:.1f}" cy="{y5:.1f}" r="6.5" fill="{TERRACOTTA}" stroke="{BG_PANEL}" stroke-width="1.5"/>',
        f'  <text x="{lx5:.1f}" y="{ly5:.1f}" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="800" fill="{TERRACOTTA}">sol + sol subagent</text>',
        f'  <text x="{lx5:.1f}" y="{ly5+14:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{CREAM_SOFT}">98.7% (74/75) · $6.98</text>',
        f'  <text x="{lx5:.1f}" y="{ly5+26:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.0" fill="{SAND_MUTED}">91.0s med (Control C)</text>',
    ]

    # 6. gpt-6.2-astra alone
    x6, y6 = sx(14.6597), sy(100.0)
    ly6 = sy(77.5)
    lines += [
        f'  <rect x="{x6-7:.1f}" y="{y6-7:.1f}" width="14" height="14" rx="2" fill="{CREAM}" stroke="{AMBER}" stroke-width="1.8"/>',
        f'  <line x1="{x6:.1f}" y1="{y6+9:.1f}" x2="{x6-4:.1f}" y2="{ly6-14:.1f}" stroke="{CREAM_SOFT}" stroke-width="1.1" stroke-dasharray="2 2"/>',
        f'  <text x="{x6+8:.1f}" y="{ly6:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="12" font-weight="800" fill="{CREAM}">gpt-6.2-astra alone</text>',
        f'  <text x="{x6+8:.1f}" y="{ly6+14:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.8" fill="{AMBER}">100% (75/75) · $14.66</text>',
        f'  <text x="{x6+8:.1f}" y="{ly6+27:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.0" fill="{SAND_MUTED}">60.7s med · fastest wall</text>',
    ]

    # --- RIGHT TOP PANEL: 6-Configuration Scorecard ---
    rx, ry1, rw, rh1 = 740, 144, 416, 276
    lines += [
        f'  <rect x="{rx}" y="{ry1}" width="{rw}" height="{rh1}" fill="{BG_PANEL}" stroke="{BORDER_DIM}" stroke-width="1.1"/>',
        f'  <text x="{rx+16}" y="{ry1+25}" font-family="{FONT_MONO}" font-size="11.2" font-weight="700" letter-spacing="0.8" fill="{CREAM}">75-TASK HEAD-TO-HEAD SCORECARD</text>',
    ]

    cols_x = [rx + 16, rx + 190, rx + 244, rx + 292, rx + 352, rx + 400]
    hy = ry1 + 50
    lines += [
        f'  <line x1="{rx+14}" y1="{hy+7}" x2="{rx+rw-14}" y2="{hy+7}" stroke="{BORDER_INNER}" stroke-width="0.9"/>',
        f'  <text x="{cols_x[0]}" y="{hy}" font-family="{FONT_MONO}" font-size="9.2" font-weight="700" fill="{SAND_MUTED}">CONFIGURATION</text>',
        f'  <text x="{cols_x[1]}" y="{hy}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.2" font-weight="700" fill="{SAND_MUTED}">ALL</text>',
        f'  <text x="{cols_x[2]}" y="{hy}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.2" font-weight="700" fill="{SAND_MUTED}">SWIFT</text>',
        f'  <text x="{cols_x[3]}" y="{hy}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.2" font-weight="700" fill="{SAND_MUTED}">HARD</text>',
        f'  <text x="{cols_x[4]}" y="{hy}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.2" font-weight="700" fill="{SAND_MUTED}">USD</text>',
        f'  <text x="{cols_x[5]}" y="{hy}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.2" font-weight="700" fill="{SAND_MUTED}">WALL</text>',
    ]

    table_rows = [
        ("ergotamine (ACI-20)", "49.3%", "45%", "13%", "$0.00", "136s", False, CREAM_SOFT),
        ("ergotamine (ACI+k=3)", "62.7%", "80%", "50%", "$0.00", "97s", False, VIOLET),
        ("sol + ergotamine ★", "100%", "100%", "100%", "$4.08", "124s", True, CREAM),
        ("gpt-6.2-sol alone", "97.3%", "90%", "88%", "$5.08", "63s", False, AMBER),
        ("sol + sol subagent", "98.7%", "100%", "94%", "$6.98", "91s", False, TERRACOTTA),
        ("gpt-6.2-astra alone", "100%", "100%", "100%", "$14.66", "61s", False, CREAM),
    ]
    for idx, (name, ov, sw, hd, usd, wall, highlight, ncol) in enumerate(table_rows):
        ry = hy + 28 + idx * 33
        if highlight:
            lines.append(
                f'  <rect x="{rx+10}" y="{ry-16}" width="{rw-20}" height="28" rx="3" fill="#231932" stroke="{VIOLET}" stroke-width="1"/>'
            )
        elif idx % 2 == 1:
            lines.append(f'  <rect x="{rx+10}" y="{ry-16}" width="{rw-20}" height="28" rx="2" fill="#15100B"/>')
        fw = "700" if highlight else "400"
        usd_col = (
            EMERALD
            if (highlight or usd == "$0.00")
            else (TERRACOTTA if usd in ("$6.98", "$14.66") else CREAM_SOFT)
        )
        lines += [
            f'  <text x="{cols_x[0]}" y="{ry+1}" font-family="{FONT_SANS}" font-size="11.2" font-weight="{"900" if highlight else "700"}" fill="{ncol}">{escape(name)}</text>',
            f'  <text x="{cols_x[1]}" y="{ry+1}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.2" font-weight="{fw}" fill="{EMERALD if ov=="100%" else CREAM_SOFT}">{ov}</text>',
            f'  <text x="{cols_x[2]}" y="{ry+1}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.2" font-weight="{fw}" fill="{CREAM_SOFT}">{sw}</text>',
            f'  <text x="{cols_x[3]}" y="{ry+1}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.2" font-weight="{fw}" fill="{CREAM_SOFT}">{hd}</text>',
            f'  <text x="{cols_x[4]}" y="{ry+1}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.4" font-weight="700" fill="{usd_col}">{usd}</text>',
            f'  <text x="{cols_x[5]}" y="{ry+1}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{SAND_MUTED}">{wall}</text>',
        ]

    # --- RIGHT BOTTOM PANEL: Key Takeaways ---
    ry2, rh2 = 434, 166
    lines += [
        f'  <rect x="{rx}" y="{ry2}" width="{rw}" height="{rh2}" fill="{BG_PANEL}" stroke="{BORDER_DIM}" stroke-width="1.1"/>',
        f'  <text x="{rx+16}" y="{ry2+24}" font-family="{FONT_MONO}" font-size="11" font-weight="700" letter-spacing="0.8" fill="{AMBER}">WHY HYBRID BEATS BOTH ALONE</text>',
        f'  <circle cx="{rx+22}" cy="{ry2+48}" r="3.2" fill="{VIOLET}"/>',
        f'  <text x="{rx+33}" y="{ry2+52}" font-family="{FONT_SANS}" font-size="11.4" font-weight="700" fill="{CREAM}">Complementary Swift specialist</text>',
        f'  <text x="{rx+33}" y="{ry2+67}" font-family="{FONT_MONO}" font-size="9.4" fill="{SAND_MUTED}">$0 ergotamine (80% Sw) solved both Hard Swift</text>',
        f'  <text x="{rx+33}" y="{ry2+79}" font-family="{FONT_MONO}" font-size="9.4" fill="{SAND_MUTED}">repos that gpt-6.2-sol missed (-78% vs astra).</text>',
        f'  <circle cx="{rx+22}" cy="{ry2+101}" r="3.2" fill="{EMERALD}"/>',
        f'  <text x="{rx+33}" y="{ry2+105}" font-family="{FONT_SANS}" font-size="11.4" font-weight="700" fill="{CREAM}">4.5× Swift · 3.6× overall vs gpt-6.2-astra</text>',
        f'  <text x="{rx+33}" y="{ry2+120}" font-family="{FONT_MONO}" font-size="9.4" fill="{SAND_MUTED}">Same 75/75 verified pass rate ($4.08 vs $14.66).</text>',
        f'  <circle cx="{rx+22}" cy="{ry2+141}" r="3.2" fill="{AMBER}"/>',
        f'  <text x="{rx+33}" y="{ry2+145}" font-family="{FONT_SANS}" font-size="11.4" font-weight="700" fill="{CREAM}">Clear operating trade-off</text>',
        f'  <text x="{rx+33}" y="{ry2+159}" font-family="{FONT_MONO}" font-size="9.4" fill="{SAND_MUTED}">astra wins speed (61s); sol+ergo wins $/pass.</text>',
    ]

    fy = 616
    lines += [
        f'  <rect x="44" y="{fy}" width="1112" height="30" fill="{BG_PANEL}" stroke="{BORDER_INNER}" stroke-width="0.9"/>',
        f'  <text x="58" y="{fy+19}" font-family="{FONT_MONO}" font-size="9.8" fill="{CREAM_SOFT}"><tspan font-weight="700" fill="{VIOLET}">MODEL:</tspan> Ergotamine-Coder-26B-A3B Q8_0 (25.91 GiB) on M5 Pro 64 GB via Splash · Apache 2.0</text>',
        f'  <text x="1142" y="{fy+19}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.8" fill="{SAND_MUTED}">huggingface.co/RemergentSky/Ergotamine-Coder-26B-A3B-GGUF</text>',
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def build_uplift_svg() -> str:
    lines = woodblock_frame(
        title="Held-Out 75-Task Coding Uplift — Ergotamine-Coder-26B-A3B vs Stock Inkling-2-Mini",
        eyebrow_right="·  BATCH 01  ·  75-TASK WEIGHTS & HARNESS UPLIFT",
        headline_a="Distillation & ACI stack cleanly: ",
        headline_accent="+73% v0 · 62.7% ACI (4× Hard)",
        subtitle="75 held-out tasks (30 Python · 25 Rust · 20 Swift) · Identical 25.91 GiB Q8_0 via Splash · M5 Pro 64 GB ($0)",
        stamps=[
            ("+73.3%", "v0 rel · p=.007", VIOLET),
            ("62.7%", "ACI+k=3 · +16pp", EMERALD),
            ("4.0×", "Hard (8/16)", AMBER),
        ],
    )

    def draw_panel(
        px: int,
        py: int,
        pw: int,
        ph: int,
        title: str,
        badge: str,
        badge_col: str,
        rows: list[tuple[str, str, float, float, str, str, bool]],
        footer_note: str,
    ) -> list[str]:
        out = [
            f'  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="{BG_PANEL}" stroke="{BORDER_DIM}" stroke-width="1.1"/>',
            f'  <text x="{px+18}" y="{py+26}" font-family="{FONT_MONO}" font-size="11.2" font-weight="700" letter-spacing="0.8" fill="{CREAM}">{escape(title)}</text>',
            f'  <rect x="{px+pw-172}" y="{py+11}" width="154" height="22" rx="4" fill="#1B1524" stroke="{badge_col}" stroke-width="0.9"/>',
            f'  <text x="{px+pw-95}" y="{py+25.5}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" font-weight="700" fill="{badge_col}">{escape(badge)}</text>',
            # Legend row
            f'  <rect x="{px+18}" y="{py+44}" width="12" height="8" rx="1.5" fill="#6F6353"/>',
            f'  <text x="{px+36}" y="{py+51.5}" font-family="{FONT_MONO}" font-size="9.4" fill="{SAND_MUTED}">Stock Inkling-2-Mini (Q8_0)</text>',
            f'  <rect x="{px+232}" y="{py+44}" width="12" height="8" rx="1.5" fill="{VIOLET}"/>',
            f'  <text x="{px+250}" y="{py+51.5}" font-family="{FONT_MONO}" font-size="9.4" font-weight="700" fill="{CREAM_SOFT}">Ergotamine-Coder-26B-A3B (Q8_0)</text>',
            f'  <line x1="{px+18}" y1="{py+62}" x2="{px+pw-18}" y2="{py+62}" stroke="{BORDER_DIM}" stroke-width="0.9"/>',
        ]

        # Plot bar area
        bar_x0 = px + 108
        bar_max_w = 248
        max_pct = 100.0
        n_rows = len(rows)
        start_y = py + 78
        row_step = 68 if n_rows == 5 else 82

        # Vertical gridlines at 0%, 25%, 50%, 75%, 100%
        grid_bot = start_y + (n_rows - 1) * row_step + 46
        for gt in (0, 25, 50, 75, 100):
            gx = bar_x0 + (gt / max_pct) * bar_max_w
            out.append(
                f'  <line x1="{gx:.1f}" y1="{start_y-6}" x2="{gx:.1f}" y2="{grid_bot}" stroke="#261C14" stroke-width="0.8" stroke-dasharray="2 3"/>'
            )
            out.append(
                f'  <text x="{gx:.1f}" y="{grid_bot+14}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" fill="{SAND_MUTED}">{gt}%</text>'
            )

        for idx, (label, count_lbl, base_pct, ergo_pct, base_frac, delta_txt, spotlight) in enumerate(rows):
            ry = start_y + idx * row_step
            if spotlight:
                out.append(
                    f'  <rect x="{px+12}" y="{ry-6}" width="{pw-24}" height="52" rx="4" fill="#1B1424" stroke="{VIOLET}" stroke-width="0.9" stroke-opacity="0.7"/>'
                )
            bw_base = max(4.0, (base_pct / max_pct) * bar_max_w)
            bw_ergo = max(4.0, (ergo_pct / max_pct) * bar_max_w)
            ergo_col = EMERALD if ("Hard" in label or "Overall" in label) else (VIOLET if ergo_pct >= base_pct else AMBER)
            delta_col = EMERALD if ("+" in delta_txt or "×" in delta_txt) else SAND_MUTED

            out += [
                f'  <text x="{px+20}" y="{ry+15}" font-family="{FONT_SANS}" font-size="13.2" font-weight="{"900" if spotlight else "800"}" fill="{CREAM if spotlight else CREAM_SOFT}">{escape(label)}</text>',
                f'  <text x="{px+20}" y="{ry+31}" font-family="{FONT_MONO}" font-size="9.0" fill="{SAND_MUTED}">{escape(count_lbl)}</text>',
                # Base bar
                f'  <rect x="{bar_x0}" y="{ry+3}" width="{bw_base:.1f}" height="13" rx="2" fill="#6F6353"/>',
                f'  <text x="{bar_x0+bw_base+6:.1f}" y="{ry+13}" font-family="{FONT_MONO}" font-size="9.4" fill="{SAND_MUTED}">{base_pct:.1f}% ({escape(base_frac.split("->")[0])})</text>',
                # Ergotamine bar
                f'  <rect x="{bar_x0}" y="{ry+21}" width="{bw_ergo:.1f}" height="15" rx="2" fill="{ergo_col}"/>',
                f'  <text x="{bar_x0+bw_ergo+6:.1f}" y="{ry+32.5}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700" fill="{CREAM}">{ergo_pct:.1f}% ({escape(base_frac.split("->")[1])})</text>',
                # Right delta pill
                f'  <rect x="{px+pw-96}" y="{ry+8}" width="78" height="24" rx="4" fill="{BG_SUBCARD}" stroke="{delta_col}" stroke-width="0.9"/>',
                f'  <text x="{px+pw-57}" y="{ry+23.5}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.2" font-weight="700" fill="{delta_col}">{escape(delta_txt)}</text>',
            ]

        out.append(
            f'  <text x="{px+18}" y="{py+ph-14}" font-family="{FONT_MONO}" font-size="9.4" fill="{SAND_MUTED}">{escape(footer_note)}</text>'
        )
        return out

    # Left panel: Pure Single-Pass (v0)
    v0_rows = [
        ("Overall", "75 tasks", 20.0, 34.7, "15/75->26/75", "+73.3% rel", True),
        ("Python", "30 tasks", 16.7, 23.3, "5/30->7/30", "+6.7 pp", False),
        ("Rust", "25 tasks", 32.0, 48.0, "8/25->12/25", "+16.0 pp", False),
        ("Swift", "20 tasks", 10.0, 35.0, "2/20->7/20", "3.5×", False),
    ]
    lines += draw_panel(
        px=44,
        py=144,
        pw=548,
        ph=456,
        title="1. PURE SINGLE-PASS (v0 · WEIGHTS ONLY)",
        badge="+13/−2 · p = 0.0074",
        badge_col=VIOLET,
        rows=v0_rows,
        footer_note="Strict single-pass apples-to-apples · 0.10 tool err/turn · 103.6 tok/s",
    )

    # Right panel: Identical Agentic Harness (ACI v1 + k=3)
    aci_rows = [
        ("Overall", "75 tasks", 46.7, 62.7, "35/75->47/75", "+16.0 pp", True),
        ("Python", "30 tasks", 33.3, 63.3, "10/30->19/30", "+30.0 pp", False),
        ("Rust", "25 tasks", 56.0, 48.0, "14/25->12/25", "−8.0 pp", False),
        ("Swift", "20 tasks", 55.0, 80.0, "11/20->16/20", "+25.0 pp", False),
        ("Hard Subset", "16 tasks", 12.5, 50.0, "2/16->8/16", "4.0×", True),
    ]
    lines += draw_panel(
        px=608,
        py=144,
        pw=548,
        ph=456,
        title="2. IDENTICAL HARNESS (ACI v1 + k=3)",
        badge="+17/−5 · p = 0.0169",
        badge_col=EMERALD,
        rows=aci_rows,
        footer_note="Exact same turn-8 commit-fork on both · 101.1 vs 89.9 tok/s (+12.5%)",
    )

    fy = 616
    lines += [
        f'  <rect x="44" y="{fy}" width="1112" height="30" fill="{BG_PANEL}" stroke="{BORDER_INNER}" stroke-width="0.9"/>',
        f'  <text x="58" y="{fy+19}" font-family="{FONT_MONO}" font-size="9.8" fill="{CREAM_SOFT}"><tspan font-weight="700" fill="{VIOLET}">DISTILLATION BUDGET:</tspan> $171.55 total cloud compute · Balanced ReST^EM SFT + 5.31% drift on-policy DPO</text>',
        f'  <text x="1142" y="{fy+19}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.8" fill="{SAND_MUTED}"><tspan font-weight="700" fill="{AMBER}">SAFETY &amp; D1:</tspan> 0/72 viol · 100% D1 · 146 tok/s @ 32K</text>',
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    paired_svg = ASSETS / "ergotamine-paired-spend-75.svg"
    paired_png = ASSETS / "ergotamine-paired-spend-75.png"
    pareto_svg = ASSETS / "ergotamine-frontier-pareto-75.svg"
    pareto_png = ASSETS / "ergotamine-frontier-pareto-75.png"
    uplift_svg = ASSETS / "ergotamine-uplift-75.svg"
    uplift_png = ASSETS / "ergotamine-uplift-75.png"

    paired_svg.write_text(build_paired_spend_svg(), encoding="utf-8")
    render_svg_to_png(paired_svg, paired_png, 2400, 1350)

    pareto_svg.write_text(build_pareto_svg(), encoding="utf-8")
    render_svg_to_png(pareto_svg, pareto_png, 2400, 1350)

    uplift_svg.write_text(build_uplift_svg(), encoding="utf-8")
    render_svg_to_png(uplift_svg, uplift_png, 2400, 1350)

    for p in (paired_svg, paired_png, pareto_svg, pareto_png, uplift_svg, uplift_png):
        print(f"Wrote {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
