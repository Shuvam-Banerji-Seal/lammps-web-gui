"""Typography: Pillow-rendered text as premultiplied float RGBA patches, cached."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FONT_DIR = '/usr/share/fonts/opentype/inter/'
FONTS = {
    'display-bold': FONT_DIR + 'InterDisplay-Bold.otf',
    'display-black': FONT_DIR + 'InterDisplay-Black.otf',
    'display-semibold': FONT_DIR + 'InterDisplay-SemiBold.otf',
    'display-medium': FONT_DIR + 'InterDisplay-Medium.otf',
    'display-light': FONT_DIR + 'InterDisplay-Light.otf',
    'display-thin': FONT_DIR + 'InterDisplay-Thin.otf',
    'regular': FONT_DIR + 'Inter-Regular.otf',
    'medium': FONT_DIR + 'Inter-Medium.otf',
    'semibold': FONT_DIR + 'Inter-SemiBold.otf',
    'mono': '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
    'mono-bold': '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',
}
_font_cache, _img_cache = {}, {}


def font(name, size):
    k = (name, size)
    if k not in _font_cache:
        _font_cache[k] = ImageFont.truetype(FONTS[name], size)
    return _font_cache[k]


def text(s, name='display-bold', size=64, color=(0.93, 0.90, 0.85), tracking=0.0, blur=0.0, pad=None):
    """Render a single line. tracking in em (letter spacing). Returns premult float RGBA (h, w, 4)."""
    key = (s, name, size, tuple(np.round(color, 3)), round(tracking, 3), round(blur, 1))
    if key in _img_cache:
        return _img_cache[key]
    f = font(name, size)
    pad = int(size * 0.35 + blur * 3) if pad is None else pad
    asc, desc = f.getmetrics()
    if tracking == 0:
        w = int(f.getlength(s))
    else:
        w = int(sum(f.getlength(ch) for ch in s) + tracking * size * max(0, len(s) - 1))
    h = asc + desc
    im = Image.new('L', (w + 2 * pad, h + 2 * pad), 0)
    d = ImageDraw.Draw(im)
    if tracking == 0:
        d.text((pad, pad), s, font=f, fill=255)
    else:
        x = pad
        for ch in s:
            d.text((x, pad), ch, font=f, fill=255)
            x += f.getlength(ch) + tracking * size
    if blur > 0:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(im, np.float32)[..., None] / 255.0
    out = np.concatenate([a * np.asarray(color, np.float32), a], -1)
    out.flags.writeable = False
    if len(_img_cache) > 3000:
        _img_cache.clear()
    _img_cache[key] = (out, pad)
    return _img_cache[key]


def size_of(s, name, size, tracking=0.0):
    f = font(name, size)
    if tracking == 0:
        w = f.getlength(s)
    else:
        w = sum(f.getlength(ch) for ch in s) + tracking * size * max(0, len(s) - 1)
    asc, desc = f.getmetrics()
    return w, asc + desc


def rounded_rect(w, h, r, fill=(0.12, 0.10, 0.08), alpha=1.0, border=None, border_w=1.5):
    """Premultiplied RGBA rounded rectangle patch (supersampled edges)."""
    ss = 3
    im = Image.new('L', (w * ss, h * ss), 0)
    ImageDraw.Draw(im).rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], r * ss, fill=255)
    a = np.asarray(im.resize((w, h), Image.LANCZOS), np.float32)[..., None] / 255 * alpha
    rgb = np.ones((h, w, 3), np.float32) * np.asarray(fill, np.float32)
    if border is not None:
        im2 = Image.new('L', (w * ss, h * ss), 0)
        bw = int(border_w * ss)
        ImageDraw.Draw(im2).rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], r * ss, outline=255, width=bw)
        b = np.asarray(im2.resize((w, h), Image.LANCZOS), np.float32)[..., None] / 255
        rgb = rgb * (1 - b) + np.asarray(border, np.float32) * b
    return np.concatenate([rgb * a, a], -1)
