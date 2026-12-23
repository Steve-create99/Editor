"""Eden AI flower mark drawn with cairo, with the motion controls the animations need.

Geometry is measured from the 1024px app logo (centre 512,512): six leaves on stems around a dot,
alternating cream and coral. Units below are logo pixels from the centre.
"""
import math
import numpy as np
from scipy.interpolate import PchipInterpolator

NAVY = (0x1A / 255, 0x12 / 255, 0x30 / 255)
CREAM = (1.0, 0xF4 / 255, 0xEC / 255)
CORAL = (0xE9 / 255, 0x8A / 255, 0x6B / 255)

# leaf half-width along the leaf axis (u = distance from centre)
_U = [84, 85, 86, 88, 92, 100, 112, 130, 152, 175, 192, 212, 232, 252, 272, 288]
_HW = [0, 6, 8.5, 11.5, 15, 24, 33, 41, 45.5, 45, 43.5, 38.5, 32, 23, 12, 0]
_u = np.linspace(84, 288, 90)
_hw = np.maximum(PchipInterpolator(_U, _HW)(_u), 0)
LEAF_R = 288

# leaf directions in screen degrees (0 = right, 90 = down); top leaf first, going clockwise
BASE_ANGLES = [-90, -30, 30, 90, 150, 210]
BASE_COLORS = [CREAM, CORAL, CREAM, CORAL, CREAM, CORAL]


def other(c):
    return CORAL if c is CREAM else CREAM


def ease_io(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ease_out_back(x, k=1.70158):
    x = min(max(x, 0.0), 1.0) - 1
    return 1 + (k + 1) * x ** 3 + k * x ** 2


def draw_flower(ctx, cx, cy, s, rot=0.0, flips=None, grows=None, dot=1.0, colors=None,
                bg=NAVY, alpha=1.0, push=None):
    """s: scale (1 = 1024px logo size). rot: degrees. flips: per-leaf flip angle in radians
    (leaf turns on its own long axis; edge-on at pi/2, other face at pi). grows: per-leaf 0..1.
    push: per-leaf radial offset in logo px."""
    flips = flips if flips is not None else [0.0] * 6
    grows = grows if grows is not None else [1.0] * 6
    colors = colors or BASE_COLORS
    push = push if push is not None else [0.0] * 6
    for i in range(6):
        g = grows[i]
        if g <= 0.001:
            continue
        phi = flips[i]
        c = math.cos(phi)
        w = max(abs(c), 0.045)                      # never fully vanish: a thin sliver like the reference
        col = colors[i] if c >= 0 else other(colors[i])
        shade = 1 - 0.22 * abs(math.sin(phi))        # face darkens as it turns away from us
        col = tuple(min(1, ch * shade) for ch in col)
        ctx.save()
        ctx.translate(cx, cy)
        ctx.rotate(math.radians(BASE_ANGLES[i] + rot))
        ctx.scale(s * g, s * g)
        ctx.translate(push[i], 0)
        # stem
        ctx.set_source_rgba(*col, alpha)
        ctx.rectangle(40, -4.2, 50, 8.4)
        ctx.fill()
        # leaf blade (flip squashes it across its width)
        ctx.move_to(_u[0], 0)
        for u, h in zip(_u, _hw):
            ctx.line_to(u, h * w)
        for u, h in zip(_u[::-1], _hw[::-1]):
            ctx.line_to(u, -h * w)
        ctx.close_path()
        ctx.fill()
        # midrib cut-out
        if w > 0.12:
            if bg is None:
                ctx.set_operator(0)                  # cairo.OPERATOR_CLEAR: punch a real hole (transparent export)
                ctx.set_source_rgba(0, 0, 0, 1)
            else:
                ctx.set_source_rgba(*bg, alpha)
            ctx.move_to(101, -5.2 * w)
            ctx.line_to(206, -0.6 * w)
            ctx.line_to(206, 0.6 * w)
            ctx.line_to(101, 5.2 * w)
            ctx.close_path()
            ctx.fill()
            ctx.set_operator(2)                      # cairo.OPERATOR_OVER
        ctx.restore()
    if dot > 0.001:
        ctx.set_source_rgba(*CREAM, alpha)
        ctx.arc(cx, cy, 27 * s * dot, 0, 2 * math.pi)
        ctx.fill()


def wave(t, start, stagger=0.085, dur=0.62, turns=1.0):
    """Flip angles for a wave that runs clockwise round the flower, starting at `start` seconds.
    turns=1 -> each leaf does a half turn (pi): colours swap, as the mark is symmetric under 60deg."""
    out = []
    for i in range(6):
        x = (t - start - i * stagger) / dur
        out.append(math.pi * turns * ease_io(x))
    return out


def wave_push(t, start, stagger=0.085, dur=0.62, amt=10.0):
    """Leaves lift a little away from the centre while they flip."""
    return [amt * math.sin(math.pi * min(max((t - start - i * stagger) / dur, 0), 1)) for i in range(6)]
