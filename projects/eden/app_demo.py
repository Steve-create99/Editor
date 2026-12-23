"""Eden AI in an app screen, 1080x1920 @60fps.
Scene 1: chats list, the Eden mark lives in a floating button and keeps moving while it sits there.
Tap -> the mark flies to the centre and becomes the hero of the Eden AI chat (greeting, suggestions).
The user types, sends; the mark shrinks into the reply avatar, "thinks" (fast turn + continuous flip waves),
then the answer streams in.
usage: python app_demo.py OUT.mp4"""
import sys, os, math, subprocess, numpy as np, cairo
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flower import draw_flower, wave, wave_push, ease_io, ease_out_back, NAVY, CREAM, CORAL, LEAF_R

OUT = sys.argv[1]
W, H, FPS, DUR = 1080, 1920, 60, 17.0
INK = (0x24 / 255, 0x1A / 255, 0x40 / 255)          # raised surface
INK2 = (0x2E / 255, 0x23 / 255, 0x4F / 255)
MUTED = (0.70, 0.66, 0.78)
F = "Inter"

def lerp(a, b, x): return a + (b - a) * x
def seg(t, a, b): return ease_io((t - a) / (b - a))
def clamp01(x): return min(max(x, 0.0), 1.0)

def rrect(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0); ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi); ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()

def text(ctx, s, x, y, size, col, weight=cairo.FONT_WEIGHT_NORMAL, alpha=1.0, align="left", face=F):
    ctx.select_font_face(face, cairo.FONT_SLANT_NORMAL, weight); ctx.set_font_size(size)
    ext = ctx.text_extents(s)
    if align == "center": x -= ext.x_advance / 2
    elif align == "right": x -= ext.x_advance
    ctx.set_source_rgba(*col, alpha); ctx.move_to(x, y); ctx.show_text(s); ctx.new_path()
    return ext.x_advance

def wrap(ctx, s, size, maxw, weight=cairo.FONT_WEIGHT_NORMAL):
    ctx.select_font_face(F, cairo.FONT_SLANT_NORMAL, weight); ctx.set_font_size(size)
    lines, cur = [], ""
    for w_ in s.split():
        trial = (cur + " " + w_).strip()
        if ctx.text_extents(trial).x_advance > maxw and cur:
            lines.append(cur); cur = w_
        else: cur = trial
    if cur: lines.append(cur)
    return lines

# ---------------------------------------------------------------- motion of the mark
WAVES = [1.0, 3.2, 6.9, 9.6]                       # idle flip waves
THINK = (11.75, 13.6)                              # thinking: waves back to back
THINK_WAVES = [THINK[0] + k * 0.42 for k in range(5)]
TAP = 4.2

def mark_state(t):
    waves = WAVES + THINK_WAVES
    flips = [sum(f) for f in zip(*[wave(t, w0, stagger=0.06 if w0 in THINK_WAVES else 0.085,
                                        dur=0.5 if w0 in THINK_WAVES else 0.62) for w0 in waves])]
    push = [sum(p) for p in zip(*[wave_push(t, w0) for w0 in WAVES])]
    # rotation: slow idle drift, a spin-up while thinking
    spin = 9 * t
    th = clamp01((t - THINK[0]) / (THINK[1] - THINK[0]))
    spin += 300 * (th - math.sin(2 * math.pi * th) / (2 * math.pi)) if t > THINK[0] else 0
    if t > THINK[1]: spin += 0
    breath = 1 + 0.02 * math.sin(2 * math.pi * t / 3.2)
    return flips, push, spin, breath

# ---------------------------------------------------------------- scene pieces
CHATS = [("Ama", "See you at 6 then", "20:51", CORAL), ("Study Group", "Kofi: who has the slides?", "20:40", (0.48, 0.42, 0.85)),
         ("Mum", "Did you eat?", "20:12", (0.36, 0.70, 0.62)), ("Kwame", "That match was crazy", "19:58", (0.92, 0.70, 0.35)),
         ("Gym Crew", "Leg day tomorrow 5am", "19:30", (0.55, 0.62, 0.92)), ("Esi", "Photo", "18:47", (0.86, 0.48, 0.66)),
         ("Yaw", "Okay bro", "17:05", (0.42, 0.66, 0.86)), ("Design Team", "New logo looks clean", "16:22", CORAL)]

def status_bar(ctx):
    text(ctx, "20:57", 70, 82, 36, CREAM, cairo.FONT_WEIGHT_BOLD)
    ctx.set_source_rgb(*CREAM)
    for k in range(4):                                         # signal
        ctx.rectangle(860 + k * 13, 78 - 8 - k * 6, 9, 8 + k * 6); ctx.fill()
    rrect(ctx, 930, 56, 64, 30, 8); ctx.set_line_width(3); ctx.stroke()
    rrect(ctx, 936, 62, 44, 18, 4); ctx.fill()
    ctx.rectangle(996, 65, 5, 12); ctx.fill()

def chats_screen(ctx, t, a):
    if a <= 0: return
    text(ctx, "Chats", 60, 250, 76, CREAM, cairo.FONT_WEIGHT_BOLD, a)
    rrect(ctx, 50, 300, 980, 96, 48); ctx.set_source_rgba(*INK, a); ctx.fill()
    text(ctx, "Search", 130, 362, 36, MUTED, alpha=a)
    ctx.set_source_rgba(*MUTED, a); ctx.set_line_width(4)
    ctx.arc(95, 348, 14, 0, 2 * math.pi); ctx.stroke(); ctx.move_to(105, 358); ctx.line_to(116, 369); ctx.stroke()
    for i, (name, msg, tm, col) in enumerate(CHATS):
        y = 470 + i * 168
        ctx.set_source_rgba(*col, a); ctx.arc(120, y + 50, 58, 0, 2 * math.pi); ctx.fill()
        text(ctx, name[0], 120, y + 68, 52, NAVY, cairo.FONT_WEIGHT_BOLD, a, "center")
        text(ctx, name, 210, y + 36, 42, CREAM, cairo.FONT_WEIGHT_BOLD, a)
        text(ctx, msg, 210, y + 92, 36, MUTED, alpha=a)
        text(ctx, tm, 1020, y + 36, 30, MUTED, alpha=a, align="right")

def eden_header(ctx, t, a, flips, spin):
    if a <= 0: return
    ctx.set_source_rgba(*CREAM, a); ctx.set_line_width(6); ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(78, 172); ctx.line_to(56, 194); ctx.line_to(78, 216); ctx.stroke()
    draw_flower(ctx, 158, 194, 0.115, rot=spin, flips=flips, alpha=a, bg=bgcol(194))
    bx = 212 + text(ctx, "Eden AI", 212, 210, 44, CREAM, cairo.FONT_WEIGHT_BOLD, a) + 26
    ctx.set_source_rgba(*CORAL, a); ctx.arc(bx, 196, 14, 0, 2 * math.pi); ctx.fill()
    ctx.set_source_rgba(*NAVY, a); ctx.set_line_width(4)
    ctx.move_to(bx - 7, 196); ctx.line_to(bx - 2, 202); ctx.line_to(bx + 8, 190); ctx.stroke()
    ctx.set_line_cap(cairo.LINE_CAP_BUTT)
    ctx.set_source_rgba(1, 1, 1, 0.07 * a); ctx.rectangle(0, 262, W, 2); ctx.fill()

SUGGEST = ["Help me plan my week", "Give me a quick study tip", "Write a caption for my post"]
PROMPT = "Plan a healthy week for me"
REPLY = ("Here's an easy one: move 30 minutes a day, sleep before 11, drink 2 litres of water "
         "and prep your meals on Sunday. Want me to make it a checklist?")

def input_bar(ctx, t, a, typed, cursor):
    if a <= 0: return
    y = 1700
    ctx.set_source_rgba(*INK, a); ctx.arc(95, y + 50, 50, 0, 2 * math.pi); ctx.fill()
    ctx.set_source_rgba(*CREAM, a); ctx.set_line_width(5)
    ctx.move_to(95, y + 30); ctx.line_to(95, y + 70); ctx.move_to(75, y + 50); ctx.line_to(115, y + 50); ctx.stroke()
    rrect(ctx, 165, y, 740, 100, 50); ctx.set_source_rgba(*INK, a); ctx.fill()
    if typed:
        adv = text(ctx, typed, 210, y + 63, 38, CREAM, alpha=a)
    else:
        adv = 0; text(ctx, "Ask Eden AI", 210, y + 63, 38, MUTED, alpha=a)
    if cursor and (int(t * 2.2) % 2 == 0):
        ctx.set_source_rgba(*CORAL, a); ctx.rectangle(212 + adv, y + 28, 4, 46); ctx.fill()
    ctx.set_source_rgba(*CORAL, a); ctx.arc(985, y + 50, 50, 0, 2 * math.pi); ctx.fill()
    ctx.set_source_rgba(*NAVY, a); ctx.set_line_width(6); ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(985, y + 74); ctx.line_to(985, y + 28); ctx.move_to(966, y + 46); ctx.line_to(985, y + 27)
    ctx.line_to(1004, y + 46); ctx.stroke(); ctx.set_line_cap(cairo.LINE_CAP_BUTT)

def bgcol(y):
    x = clamp01(y / H); top = (0.125, 0.09, 0.22)
    return tuple(lerp(a, b, x) for a, b in zip(top, NAVY))

# ---------------------------------------------------------------- timeline
FAB = (950, 1690); FAB_S = 0.205                   # floating button on the chats list
HERO = (540, 640); HERO_S = 0.50
AVATAR = (110, 660); AVATAR_S = 0.12
TYPE = (7.6, 9.4); SEND = 10.2

def render(t):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H); ctx = cairo.Context(surf)
    ctx.set_antialias(cairo.ANTIALIAS_BEST)
    g = cairo.LinearGradient(0, 0, 0, H); g.add_color_stop_rgb(0, 0.125, 0.09, 0.22); g.add_color_stop_rgb(1, *NAVY)
    ctx.set_source(g); ctx.paint()
    flips, push, spin, breath = mark_state(t)

    # scene blend: chats list -> Eden chat
    x = seg(t, TAP + 0.15, TAP + 0.75)
    status_bar(ctx)
    ctx.save(); ctx.translate(-120 * x, 0); chats_screen(ctx, t, 1 - x); ctx.restore()
    eden_header(ctx, t, seg(t, TAP + 0.5, TAP + 1.0), flips, spin)

    # where the mark is and how big
    fly = ease_io((t - TAP - 0.1) / 0.9)
    to_avatar = ease_io((t - SEND - 0.35) / 0.9)
    intro = ease_out_back((t - 0.15) / 0.7)
    mx, my = lerp(FAB[0], HERO[0], fly), lerp(FAB[1], HERO[1], fly) - 120 * math.sin(math.pi * fly)
    ms = lerp(FAB_S, HERO_S, fly)
    mx, my, ms = lerp(mx, AVATAR[0], to_avatar), lerp(my, AVATAR[1], to_avatar), lerp(ms, AVATAR_S, to_avatar)
    ms *= breath

    # floating button disc behind the mark while it sits on the chats list
    disc = 1 - seg(t, TAP + 0.05, TAP + 0.45)
    if disc > 0:
        r = 92 * intro
        tap = clamp01((t - TAP) / 0.45)
        if 0 < tap < 1:                                            # tap ripple
            ctx.set_source_rgba(*CREAM, 0.25 * (1 - tap)); ctx.arc(FAB[0], FAB[1], r * (1 + 0.9 * tap), 0, 2 * math.pi); ctx.fill()
        ctx.set_source_rgba(0, 0, 0, 0.35 * disc); ctx.arc(FAB[0], FAB[1] + 10, r + 4, 0, 2 * math.pi); ctx.fill()
        ctx.set_source_rgba(*INK2, disc); ctx.arc(FAB[0], FAB[1], r, 0, 2 * math.pi); ctx.fill()
    grows = [ease_out_back((t - 0.25 - i * 0.07) / 0.55) for i in range(6)]
    draw_flower(ctx, mx, my, ms, rot=spin, flips=flips, grows=grows, dot=ease_out_back((t - 0.15) / 0.4),
                push=push, bg=INK2 if disc > 0.5 else bgcol(my))

    # greeting + suggestions (leave when the message is sent)
    leave = seg(t, SEND, SEND + 0.45)
    ga = seg(t, TAP + 0.8, TAP + 1.3) * (1 - leave)
    if ga > 0:
        text(ctx, "Good evening", W / 2, 1010 + 30 * (1 - ga), 64, CREAM, cairo.FONT_WEIGHT_BOLD, ga, "center")
        text(ctx, "What can I help you grow today?", W / 2, 1085 + 30 * (1 - ga), 38, MUTED, alpha=ga, align="center")
    for k, s in enumerate(SUGGEST):
        a = seg(t, TAP + 1.1 + 0.12 * k, TAP + 1.6 + 0.12 * k) * (1 - leave)
        if a <= 0: continue
        y = 1270 + k * 128 + 40 * (1 - a)
        rrect(ctx, 60, y, 960, 104, 30); ctx.set_source_rgba(*INK, a); ctx.fill()
        draw_flower(ctx, 118, y + 52, 0.06, rot=30 * k, alpha=a, bg=INK)
        text(ctx, s, 170, y + 65, 38, CREAM, alpha=a)

    # input bar with typing
    ia = seg(t, TAP + 1.2, TAP + 1.7)
    n = int(len(PROMPT) * clamp01((t - TYPE[0]) / (TYPE[1] - TYPE[0])))
    typed = PROMPT[:n] if t < SEND else ""
    input_bar(ctx, t, ia, typed, TYPE[0] - 0.6 < t < SEND)

    # user bubble flies up from the input
    if t >= SEND:
        b = ease_out_back((t - SEND) / 0.55, 1.2)
        ctx.select_font_face(F, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL); ctx.set_font_size(40)
        bw = ctx.text_extents(PROMPT).x_advance + 80
        by = lerp(1700, 420, b)
        rrect(ctx, 1020 - bw, by, bw, 104, 40); ctx.set_source_rgba(*CORAL, clamp01(b * 2)); ctx.fill()
        text(ctx, PROMPT, 1020 - bw + 40, by + 66, 40, NAVY, alpha=clamp01(b * 2))

    # assistant reply streams in next to the avatar
    if t >= THINK[1] - 0.1:
        lines = wrap(ctx, REPLY, 40, 790)
        chars = int(len(REPLY) * clamp01((t - THINK[1]) / 2.4))
        shown, left = [], chars
        for ln in lines:
            shown.append(ln[:max(0, left)]); left -= len(ln) + 1
        a = seg(t, THINK[1] - 0.1, THINK[1] + 0.2)
        h = 60 + 58 * len(lines)
        rrect(ctx, 180, 610, 850, h, 40); ctx.set_source_rgba(*INK, a); ctx.fill()
        for k, ln in enumerate(shown):
            if ln: text(ctx, ln, 220, 678 + 58 * k, 40, CREAM, alpha=a)
    elif t > SEND + 0.9:                                   # thinking dots
        a = seg(t, SEND + 0.9, SEND + 1.2)
        for k in range(3):
            d = 0.5 + 0.5 * math.sin(2 * math.pi * (t * 1.6 - k * 0.18))
            ctx.set_source_rgba(*MUTED, a * (0.35 + 0.65 * d)); ctx.arc(200 + k * 34, 662 - 8 * d, 9, 0, 2 * math.pi); ctx.fill()

    fade = min(clamp01(t / 0.3), clamp01((DUR - t) / 0.5))
    if fade < 1:
        ctx.set_source_rgba(*NAVY, 1 - fade); ctx.paint()
    return np.frombuffer(surf.get_data(), np.uint8).reshape(H, W, 4)

if "--stills" in sys.argv:
    import cv2
    ts = [0.6, 2.0, 3.35, 4.6, 5.8, 8.5, 10.6, 12.5, 15.5]
    cv2.imwrite(OUT, np.hstack([cv2.resize(render(tt)[..., :3], (270, 480), interpolation=cv2.INTER_AREA) for tt in ts]))
    sys.exit()
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(FPS),
                       "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
for n in range(int(DUR * FPS)):
    ff.stdin.write(render(n / FPS).tobytes())
ff.stdin.close(); ff.wait()
print("done")
