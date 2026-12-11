#!/usr/bin/env python3
"""
Глитч-глаз из ASCII-символов в окне.

Установка:   pip install pygame numpy pillow
Запуск:      python ascii_eye.py

Управление:  мышь - глаз следит за курсором
             ПРОБЕЛ - вызвать глитч вручную
             ESC / закрыть окно - выход
"""
import math
import random
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------- параметры ----------
COLS, ROWS = 240, 108         # сетка символов (мелкая, плотная)
CW, CH = 4, 6                 # размер ячейки в пикселях
W, H = COLS * CW, ROWS * CH   # размер окна 960x648
SW, SH = 360, 243             # разрешение внутренней "сцены" с глазом
UNIT = 480 / 360               # 480x324 (координаты глаза) -> сцена
LOOP = 8.1                    # длина цикла, сек
# (начало, конец, сила глитча, степень моргания)
# глитчи и моргания разведены: во время моргания глитча нет
EVENTS = [(2.0, 2.9, .70, 0), (4.8, 5.2, 0, 1.0),
          (6.3, 7.0, 1.00, 0), (7.45, 7.95, .80, 0)]

RAMP = " .'`,:;-~+i!l1tfrxnuvczXYUJCL0OZmwqdbkhao*#MW&8%B@"
rng = np.random.default_rng(7)


# ---------- глифы ----------
def load_font():
    for name in ("DejaVuSansMono-Bold.ttf", "consolab.ttf", "Menlo.ttc",
                 "Courier New Bold.ttf", "cour.ttf", "LiberationMono-Bold.ttf"):
        try:
            return ImageFont.truetype(name, 6)
        except OSError:
            pass
    return ImageFont.load_default()


def build_masks():
    font = load_font()
    out = []
    for ch in RAMP:
        im = Image.new("L", (CW, CH), 0)
        ImageDraw.Draw(im).text((CW / 2, CH / 2), ch, fill=255, font=font, anchor="mm")
        out.append(np.asarray(im, dtype=np.float32) / 255.0)
    return np.stack(out)  # (N, CH, CW)


MASKS = build_masks()
NR = len(RAMP)


# ---------- шум ----------
def hs(x, y):
    h = np.sin(x * 127.1 + y * 311.7) * 43758.5453
    return h - np.floor(h)


def vnoise(x, y):
    xi, yi = np.floor(x), np.floor(y)
    xf, yf = x - xi, y - yi
    u, v = xf * xf * (3 - 2 * xf), yf * yf * (3 - 2 * yf)
    return (hs(xi, yi) * (1 - u) * (1 - v) + hs(xi + 1, yi) * u * (1 - v) +
            hs(xi, yi + 1) * (1 - u) * v + hs(xi + 1, yi + 1) * u * v)


CX_, CY_ = np.meshgrid(np.arange(COLS, dtype=np.float32), np.arange(ROWS, dtype=np.float32))
_n = vnoise(CX_ / 13, CY_ / 9) * .65 + vnoise(CX_ / 4.5, CY_ / 3.3) * .35
PX, PY = CX_ / COLS, CY_ / ROWS
TRI = ((np.abs(PX - .15) < .17) & (PY > 1 - .42 * (1 - np.abs(PX - .15) / .17))) | \
      ((np.abs(PX - .55) < .06) & (PY > 1 - .12 * (1 - np.abs(PX - .55) / .06))) | \
      ((np.abs(PX - .96) < .10) & (PY > 1 - .28 * (1 - np.abs(PX - .96) / .10)))


def background(seed):
    """Синие 'цифровые' кластеры вокруг глаза."""
    v = np.where(_n > .6, (_n - .6) * 2.6, 0.0)
    v = np.where(hs(CX_, CY_ + seed * 7) < .4, v * .3, v)
    w = (.55 + .45 * hs(CX_, CY_ * 3 + seed)) * np.where(CY_ % 2 == 1, .7, 1.0)
    w = w * (hs(CX_, CY_ + seed) < .75)
    v = np.where(TRI, np.maximum(v, w), v)
    top = (PY < .3) & (_n > .52)
    v = np.where(top, np.maximum(v, hs(CX_ + seed, CY_) * .8), v)
    return np.clip(v, 0, 1).astype(np.float32)


# ---------- геометрия глаза (в координатах 480x324) ----------
Lp, Rp, CU, CD, CXc, NB = (28, 140), (545, 215), -48, 322, 262, 160
_t = np.linspace(0, 1, NB)
_q = 1 - _t
LID_X = _q * _q * Lp[0] + 2 * _t * _q * CXc + _t * _t * Rp[0]
UP_Y = _q * _q * Lp[1] + 2 * _t * _q * CU + _t * _t * Rp[1]
DN_Y = _q * _q * Lp[1] + 2 * _t * _q * CD + _t * _t * Rp[1]

GX, GY = np.meshgrid((np.arange(SW) + .5) * UNIT, (np.arange(SH) + .5) * UNIT)
GX, GY = GX.astype(np.float32), GY.astype(np.float32)
YU0 = np.interp(GX[0], LID_X, UP_Y).astype(np.float32)[None, :]
YD = np.interp(GX[0], LID_X, DN_Y).astype(np.float32)[None, :]
INSIDE_X = ((GX >= Lp[0]) & (GX <= Rp[0]))
FIB = rng.random(512).astype(np.float32)
FIB = np.convolve(np.r_[FIB, FIB[:4]], np.ones(2) / 2, "same")[:512]


def grad(vals, stops):
    """stops: [(pos, (r,g,b)), ...] -> (...,3)"""
    pos = [p for p, _ in stops]
    return np.stack([np.interp(vals, pos, [c[i] for _, c in stops]) for i in range(3)], -1)


def draw_eye(gx, gy, pupil, closure):
    """Возвращает premultiplied RGB (SH,SW,3) 0..255 и alpha (SH,SW)."""
    ix, iy = 240 + gx, 130 + gy
    yu = YU0 + (YD - YU0) * closure
    dxs = INSIDE_X
    inside = (GY >= yu) & (GY <= YD) & dxs

    # --- склера: серо-белая, темнее к левому уголку, лёгкие жилки
    scl = grad(GX, [(28, (52, 56, 76)), (110, (112, 118, 140)),
                    (330, (172, 178, 198)), (545, (214, 217, 230))])
    vein = (np.sin(GX * .21 + np.sin(GY * .13) * 3) * np.sin(GY * .31 + GX * .05) > .93)
    scl = scl * (1 - .25 * vein[..., None])

    # --- радужка: яркая синяя, светлый циановый воротничок у зрачка, радиальные волокна
    dx, dy = (GX - ix) / 142, (GY - iy) / 148
    rr = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    fib = FIB[((ang + math.pi) / (2 * math.pi) * 511).astype(int)]
    spokes = .5 + .5 * np.sin(ang * 26 + 2.5 * np.sin(ang * 5 + 1.0))
    ir = grad(rr, [(0, (4, 10, 30)), (.44, (8, 20, 50)), (.47, (170, 225, 255)),
                   (.56, (95, 190, 255)), (.70, (45, 140, 255)), (.84, (30, 110, 255)),
                   (.93, (14, 60, 175)), (1, (2, 8, 30))])
    fibm = ((fib - .5) * .9 + (spokes - .5) * .7) * np.where(rr > .46, 1, 0)
    ray = np.clip((spokes - .55) * 2.2, 0, 1) * np.clip(1 - np.abs(rr - .62) / .2, 0, 1)
    ir = ir * (1 + fibm * np.where(rr < .95, 1, 0))[..., None]
    ir = ir + ray[..., None] * np.array([45, 75, 20], np.float32)       # светлые лучи
    ir = np.clip(ir, 0, 255)
    ir_mask = np.clip((1.0 - rr) * 60, 0, 1)[..., None]
    outline = np.exp(-((rr - .975) / .045) ** 2)[..., None]               # чёрный лимб
    ring = np.clip((rr - .90) * 9, 0, 1)[..., None]
    ir = ir * (1 - ring * .8)
    col = scl * (1 - ir_mask) + ir * ir_mask
    col = col * (1 - outline * 1.0)

    # --- зрачок + мягкий блик
    pr = 64 * pupil
    dist = np.hypot(GX - ix, GY - iy)
    pm = np.clip((pr * 1.04 - dist) / (pr * .12), 0, 1)[..., None]
    col = col * (1 - pm * .97)
    hd = np.hypot(GX - (ix - 4), GY - (iy - 8))
    glow = np.exp(-(hd / 13.0) ** 2)[..., None]
    col = col + glow * (255 - col) * 1.0
    col = col + (np.exp(-(hd / 34.0) ** 2) * 110)[..., None] * np.array([.55, .75, 1.0]) * pm

    # --- тени от век (сильная сверху, мягкая снизу)
    du = np.clip((GY - yu) / 85.0, 0, 1)
    dd = np.clip((YD - GY) / 45.0, 0, 1)
    col = col * (.42 + .58 * du ** .7)[..., None] * (.55 + .45 * dd ** .6)[..., None]

    # --- края век
    up_line = np.clip(1 - np.abs(GY - yu) / 5.0, 0, 1)
    cr_line = np.clip(1 - np.abs(GY - (yu - 16)) / 1.8, 0, 1) * .5
    dn_line = np.clip(1 - np.abs(GY - YD) / 3.5, 0, 1)
    line = np.clip(np.maximum.reduce([up_line, cr_line, dn_line]) * dxs, 0, 1)
    soft = np.clip(1 - np.minimum(np.abs(GY - yu), np.abs(GY - YD)) / 1.5, 0, 1)
    mask = np.clip(inside.astype(np.float32) + soft * dxs * .5, 0, 1)
    col = col * (1 - line[..., None] * .96)

    # --- тёмная кожа вокруг глаза затеняет фон
    sh = np.clip(1.0 - np.sqrt(((GX - 262) / 345) ** 2 + ((GY - 150) / 215) ** 2), 0, 1)
    shadow = np.clip(sh * 1.7, 0, .96)
    alpha = np.clip(np.maximum(mask, shadow), 0, 1)
    rgb = col * mask[..., None]
    return rgb.astype(np.float32), alpha.astype(np.float32)


def downsample(rgb, alpha):
    a = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((COLS, ROWS), Image.BOX)
    b = Image.fromarray((alpha * 255).astype(np.uint8)).resize((COLS, ROWS), Image.BOX)
    return np.asarray(a, np.float32), np.asarray(b, np.float32) / 255.0


def ascii_frame(rgb, alpha, seed):
    bg = background(seed) * (1 - alpha)
    # rgb уже premultiplied по маске глаза; фон добавляем в синих тонах
    haze = (.05 + .10 * _n) * (1 - alpha)
    col = rgb + bg[..., None] * np.array([40, 140, 255], np.float32) + haze[..., None] * np.array([10, 45, 120], np.float32)
    lum = col.max(axis=2) / 255          # яркость по сильнейшему каналу: синий не тонет
    k = np.minimum(NR - 1, np.floor(np.power(np.clip(lum, 0, 1), .9) * NR * .85)).astype(int)
    flick = (hs(CX_ + seed, CY_) < .18) & (k > 0)
    k = np.where(flick, np.clip(k + np.where(hs(CY_, CX_ + seed) < .5, -2, 2), 1, NR - 1), k)
    col = np.clip(col * 1.25, 0, 255)
    m = MASKS[k]                                   # (ROWS, COLS, CH, CW)
    m = m.transpose(0, 2, 1, 3)                    # (ROWS, CH, COLS, CW)
    out = (.30 + .70 * np.power(m, .7))[..., None] * col[:, None, :, None, :]  # (ROWS, CH, COLS, CW, 3)
    return out.reshape(H, W, 3)


# ---------- глитч ----------
class Glitch:
    COLORS = [(200, 255, 0, .55), (30, 30, 255, .6), (0, 255, 120, .4), (255, 230, 0, .5)]

    def __init__(self):
        self.bands, self.blocks, self.split, self.vj, self.t = [], [], 0, 0, 0.0

    def refresh(self, g):
        r = random.random
        self.bands = []
        for _ in range(int(3 + g * 14)):
            h = int(6 + r() * (20 + g * 50))
            self.bands.append((int(r() * (H - h)), h, int((r() - .5) * 2 * (30 + g * 220))))
        self.blocks = []
        for _ in range(int(g * 16)):
            self.blocks.append((int(r() * W), int(r() * H), int(12 + r() * 140), int(4 + r() * 26),
                                int((r() - .5) * 300), random.choice(self.COLORS)))
        self.split = int(3 + g * 16 * r()) if g > .1 else 0
        self.vj = int((r() - .5) * 18 * g) if r() < .4 else 0

    def clear(self):
        self.bands, self.blocks, self.split, self.vj = [], [], 0, 0

    def apply(self, img):
        if self.vj:
            img = np.roll(img, self.vj, axis=0)
        for y, h, dx in self.bands:
            img[y:y + h] = np.roll(img[y:y + h], dx, axis=1)
        src = img.copy()
        for x, y, w, h, sx, (cr, cg, cb, ca) in self.blocks:
            x0 = max(0, min(W - w, x + sx))
            blk = src[y:y + h, x0:x0 + w]
            h2, w2 = min(h, H - y), min(w, W - x)
            blk = blk[:h2, :w2] + np.array([cr, cg, cb], np.float32) * ca
            img[y:y + h2, x:x + w2] = blk
        if self.split:
            img[..., 0] = np.roll(img[..., 0], self.split, axis=1)
            img[..., 2] = np.roll(img[..., 2], -self.split, axis=1)
        return img


# ---------- состояние ----------
class EyeState:
    def __init__(self):
        self.tgx = self.tgy = self.cgx = self.cgy = 0.0
        self.last_ptr = -9.0
        self.glitch = Glitch()
        self.gl_t = 0.0
        self.forced = None   # (старт, длина) ручного глитча

    def pointer(self, mx, my, now):
        self.tgx = (mx / W - .5) * 100
        self.tgy = (my / H - .5) * 40
        self.last_ptr = now

    def trigger(self, now):
        self.forced = (now, .9)

    def envelope(self, now):
        lt = now % LOOP
        for s, e, I, B in EVENTS:
            if s <= lt <= e:
                p = (lt - s) / (e - s)
                return I, B, math.sin(math.pi * p)
        if self.forced:
            s, d = self.forced
            if now - s <= d:
                p = (now - s) / d
                return .9, .5, math.sin(math.pi * p)
            self.forced = None
        return 0.0, 0.0, 0.0

    def render(self, now):
        seed = int(now * 6)
        I, B, sp = self.envelope(now)
        g = I * min(1.0, sp * 2.4) * (.6 + .4 * float(hs(np.float32(seed), 3.0)))
        closure = min(.97, B * sp * sp)
        jolt = (float(hs(np.float32(seed), 9.0)) - .5) * 40 * sp if I else 0.0
        if g > 0:
            if now - self.gl_t > .07:
                self.gl_t = now
                self.glitch.refresh(g)
        else:
            self.glitch.clear()
        if now - self.last_ptr > 2.5:
            self.tgx, self.tgy = math.sin(now * .5) * 6, math.cos(now * .37) * 3
        self.cgx += (self.tgx - self.cgx) * .12
        self.cgy += (self.tgy - self.cgy) * .12
        pupil = .97 + .03 * math.sin(now * 1.7) - g * .1 * float(hs(np.float32(seed), 5.0))

        rgb, alpha = draw_eye(self.cgx + jolt, self.cgy, pupil, closure)
        rgb, alpha = downsample(rgb, alpha)
        img = ascii_frame(rgb, alpha, seed)
        img = self.glitch.apply(img)
        if g > 0:
            img = img * (1 + .45 * g * float(hs(np.float32(seed), 1.0)))
        img[::3] *= .88   # лёгкие строчные полосы
        return np.clip(img, 0, 255).astype(np.uint8)


# ---------- окно ----------
def main():
    import pygame
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("ASCII Eye")
    clock = pygame.time.Clock()
    state = EyeState()
    t0 = time.time()
    running = True
    while running:
        now = time.time() - t0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                state.trigger(now)
            elif ev.type == pygame.MOUSEMOTION:
                state.pointer(ev.pos[0], ev.pos[1], now)
        frame = state.render(now)
        surf = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        screen.blit(surf, (0, 0))
        pygame.display.flip()
        clock.tick(30)
    pygame.quit()


if __name__ == "__main__":
    if "--png" in sys.argv:           # отладка: сохранить кадры без окна
        st = EyeState()
        for name, tt in (("calm", 0.5), ("glitch", 4.6), ("blink", 6.6)):
            Image.fromarray(st.render(tt)).save(f"eye_{name}.png")
    else:
        main()