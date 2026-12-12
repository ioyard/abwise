"""Draw the abwise logo and README banner: logo, wordmark, headline and install command.

Writes ``docs/logo.svg`` and a dark and a light banner, which the README serves with
``<picture>`` so the banner matches the reader's GitHub theme. The logo and wordmark are small
isometric cubes; the headline is pixel squares because GitHub serves SVGs as images, without web
fonts. ``tests/test_docs.py`` fails when a checked-in file differs from what this script draws.

Usage: uv run python scripts/make_banner.py   (rewrites docs/logo.svg and docs/banner-*.svg)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGO = ROOT / "docs" / "logo.svg"
BANNERS = {theme: ROOT / "docs" / f"banner-{theme}.svg" for theme in ("dark", "light")}
ALT = (
    "abwise: A/B test statistics in one CLI, built for agents and pipelines. "
    "Install with uv tool install abwise"
)
HEADLINE = ("A/B test statistics in one CLI", "built for agents and pipelines")
INSTALL = "$ uv tool install abwise"
W, H = 560, 234
TILE = "#101c24"
# Cube faces, light to dark: (top, left, right). "ab" is Steel, "wise" and the accent Pine.
STEEL = ("#deedea", "#99b8bc", "#587884")
PINE = ("#30dd8e", "#00a757", "#067644")
# The wordmark on a light page uses darker faces so it keeps its contrast.
WORDMARK_FACES = {
    "dark": (STEEL, PINE),
    "light": (("#82a3ab", "#435e6b", "#243d49"), ("#23c47d", "#0b9054", "#086a41")),
}
# theme: (headline, install box, install text)
PALETTE = {"dark": ("#b9cdd1", "#14262f", "#deedea"), "light": ("#3b5661", TILE, "#deedea")}
# Cube spacing: each cube is drawn at this fraction of its 5-unit grid pitch.
CUBE_SCALE = 0.68
CUBE = (
    "M-3.75 -2.25 0-4.375 3.75-2.25V2.25L0 4.375 -3.75 2.25Z",  # silhouette, left face colour
    "M0-.125 3.75-2.25V2.25L0 4.375Z",  # right face
    "M0-4.375 3.75-2.25 0-.125 -3.75-2.25Z",  # top face
)
# The "ab" monogram. Columns 4 and 5 are the stroke the two letters share.
MONOGRAM = (
    ".########.",
    "##..##..##",
    "##..##..##",
    "#########.",
    "##..##..##",
    "##..##..##",
    "##..#####.",
)
# The "abwise" wordmark: "a" for "ab" faces, "w" for "wise" faces.
WORDMARK = (
    ".aaaa..aaaaa..ww....ww.wwww..wwwww.wwwwww",
    "aa..aa.aa..aa.ww....ww..ww..ww.....ww....",
    "aa..aa.aa..aa.ww....ww..ww..ww.....ww....",
    "aaaaaa.aaaaa..ww.ww.ww..ww...wwww..wwwww.",
    "aa..aa.aa..aa.ww.ww.ww..ww......ww.ww....",
    "aa..aa.aa..aa.ww.ww.ww..ww......ww.ww....",
    "aa..aa.aaaaa...ww..ww..wwww.wwwww..wwwwww",
)
# A blinking cursor after the install command; still for readers who ask for reduced motion.
STYLE = (
    "<style>.cursor{animation:blink 1.1s steps(1) infinite}@keyframes blink{50%{opacity:0}}"
    "@media (prefers-reduced-motion:reduce){.cursor{animation:none}}</style>"
)

_GLYPHS = """
A 01110 10001 10001 11111 10001 10001 10001
B 11110 10001 11110 10001 10001 10001 11110
C 01111 10000 10000 10000 10000 10000 01111
D 11110 10001 10001 10001 10001 10001 11110
E 11111 10000 11110 10000 10000 10000 11111
F 11111 10000 11110 10000 10000 10000 10000
G 01111 10000 10000 10111 10001 10001 01111
H 10001 10001 11111 10001 10001 10001 10001
I 11111 00100 00100 00100 00100 00100 11111
J 00111 00010 00010 00010 00010 10010 01100
K 10001 10010 10100 11000 10100 10010 10001
L 10000 10000 10000 10000 10000 10000 11111
M 10001 11011 10101 10101 10001 10001 10001
N 10001 11001 10101 10011 10001 10001 10001
O 01110 10001 10001 10001 10001 10001 01110
P 11110 10001 10001 11110 10000 10000 10000
Q 01110 10001 10001 10001 10101 10010 01101
R 11110 10001 10001 11110 10100 10010 10001
S 01111 10000 10000 01110 00001 00001 11110
T 11111 00100 00100 00100 00100 00100 00100
U 10001 10001 10001 10001 10001 10001 01110
V 10001 10001 10001 10001 10001 01010 00100
W 10001 10001 10001 10101 10101 10101 01010
X 10001 10001 01010 00100 01010 10001 10001
Y 10001 10001 01010 00100 00100 00100 00100
Z 11111 00001 00010 00100 01000 10000 11111
0 01110 10001 10011 10101 11001 10001 01110
1 00100 01100 00100 00100 00100 00100 01110
2 01110 10001 00001 00110 01000 10000 11111
3 11110 00001 00001 01110 00001 00001 11110
4 00010 00110 01010 10010 11111 00010 00010
5 11111 10000 11110 00001 00001 10001 01110
6 00110 01000 10000 11110 10001 10001 01110
7 11111 00001 00010 00100 01000 01000 01000
8 01110 10001 10001 01110 10001 10001 01110
9 01110 10001 10001 01111 00001 00010 01100
. 00000 00000 00000 00000 00000 01100 01100
, 00000 00000 00000 00000 01100 00100 01000
- 00000 00000 00000 11111 00000 00000 00000
+ 00000 00100 00100 11111 00100 00100 00000
% 11001 11010 00010 00100 01000 01011 10011
/ 00001 00010 00010 00100 01000 01000 10000
_ 00000 00000 00000 00000 00000 00000 11111
$ 00100 01111 10100 01110 00101 11110 00100
"""
FONT: dict[str, Sequence[str]] = {" ": ["00000"] * 7}
for _line in _GLYPHS.strip().splitlines():
    FONT[_line[0]] = _line[2:].split()


def text(s: str, x: float, y: float, px: float, fill: str) -> str:
    """Pixel text, 5x7 glyphs on a 6-pixel pitch, top-left at (x, y)."""
    d = "".join(
        f"M{_n(x + (i * 6 + c) * px)} {_n(y + r * px)}h{_n(px)}v{_n(px)}h-{_n(px)}z"
        for i, ch in enumerate(s.upper())
        for r, row in enumerate(FONT[ch])
        for c, bit in enumerate(row)
        if bit == "1"
    )
    return f'<path d="{d}" fill="{fill}"/>'


def width(s: str, px: float) -> float:
    return (len(s) * 6 - 1) * px


def rect(x: float, y: float, w: float, h: float, fill: str, extra: str = "") -> str:
    return f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(w)}" height="{_n(h)}" fill="{fill}"{extra}/>'


def _n(v: float) -> str:
    return f"{round(v, 2):g}"


def mix(a: str, b: str, t: float) -> str:
    """The colour a fraction ``t`` of the way from ``a`` to ``b``."""
    start, end = ([int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in (a, b))
    # Halves round up, as in the JavaScript the design was drawn with.
    return "#" + "".join(
        f"{math.floor(s + (e - s) * t + 0.5):02x}" for s, e in zip(start, end, strict=True)
    )


def cube(faces: Sequence[str]) -> str:
    top, left, right = faces
    return "".join(
        f'<path d="{d}" fill="{c}"/>' for d, c in zip(CUBE, (left, right, top), strict=True)
    )


def logo_mark() -> str:
    """The monogram on its tile, in a 64x64 box. The shared stroke blends Steel into Pine."""
    body = f'<rect width="64" height="64" rx="16" fill="{TILE}"/>'
    for y, row in enumerate(MONOGRAM):
        for x, cell in enumerate(row):
            if cell != "#":
                continue
            if x < 4:
                faces: Sequence[str] = STEEL
            elif x > 5:
                faces = PINE
            else:  # 0.5, 0 and 1 shift top, left and right so the blend reads as lit from the left
                faces = [mix(STEEL[k], PINE[k], (x - 4 + (0.5, 0, 1)[k]) / 2) for k in range(3)]
            at = f"translate({_n(9.5 + x * 5)} {_n(17 + y * 5)}) scale({CUBE_SCALE})"
            body += f'<g transform="{at}">{cube(faces)}</g>'
    return body


def render_logo() -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" role="img" '
        f'aria-label="abwise"><title>abwise</title>{logo_mark()}</svg>\n'
    )


def wordmark(theme: str, x: float, y: float, scale: float) -> str:
    """The wordmark, one cube per cell on a 5-unit pitch, drawn by reference to two cubes."""
    ab, wise = WORDMARK_FACES[theme]
    defs = "".join(
        f'<g id="{name}" transform="scale({CUBE_SCALE})">{cube(faces)}</g>'
        for name, faces in (("ab", ab), ("wise", wise))
    )
    uses = "".join(
        f'<use xlink:href="#{"ab" if cell == "a" else "wise"}" x="{c * 5}" y="{r * 5}"/>'
        for r, row in enumerate(WORDMARK)
        for c, cell in enumerate(row)
        if cell != "."
    )
    return f'<defs>{defs}</defs><g transform="translate({_n(x)} {_n(y)}) scale({_n(scale)})">{uses}</g>'


def render(theme: str) -> str:
    """The banner SVG for one GitHub theme, centred, on a transparent background."""
    muted, box, ink = PALETTE[theme]
    body = f'<g transform="translate(42 3) scale({_n(86 / 64)})">{logo_mark()}</g>'
    body += wordmark(theme, 153.5, 19, 1.8)
    for i, line in enumerate(HEADLINE):
        body += text(line, (W - width(line, 3)) / 2, 114 + i * 28, 3, muted)
    box_w = width(INSTALL + "  ", 3) + 52
    box_x = (W - box_w) / 2
    body += rect(box_x, 180, box_w, 50, box, ' rx="10"')
    body += text(INSTALL[0], box_x + 26, 194, 3, PINE[0])
    body += text(INSTALL[1:], box_x + 26 + 6 * 3, 194, 3, ink)
    body += rect(box_x + 26 + width(INSTALL + " ", 3) + 3, 194, 15, 21, PINE[0], ' class="cursor"')
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'viewBox="0 0 {W} {H}" role="img" aria-label="{escape(ALT, quote=True)}">'
        f"{STYLE}<title>{escape(ALT)}</title>{body}</svg>\n"
    )


if __name__ == "__main__":
    LOGO.write_text(render_logo(), encoding="utf-8")
    print(LOGO.relative_to(ROOT))
    for theme, path in BANNERS.items():
        path.write_text(render(theme), encoding="utf-8")
        print(path.relative_to(ROOT))
