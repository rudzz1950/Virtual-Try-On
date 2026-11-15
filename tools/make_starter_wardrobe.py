"""Generate the optional starter wardrobe bundled with the Fitroom app.

Draws front-view garments (tops and bottoms) as transparent PNGs with realistic
proportions and writes starter.json with anchors, style tags, formality and fit.
Output: android/app/src/main/assets/starter/

    python tools/make_starter_wardrobe.py
"""
import json
import math
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parents[1] / "android" / "app" / "src" / "main" / "assets" / "starter"
SS = 2  # supersampling


def S(pts):
    return [(x * SS, y * SS) for x, y in pts]


def fabric(color, size, grain=10):
    img = Image.new("RGB", size, color)
    noise = Image.effect_noise(size, grain).convert("L").point(lambda v: 128 + (v - 128) // 3)
    return ImageChops.overlay(img, Image.merge("RGB", [noise] * 3))


def finish(body, outline, size, seams=()):
    """Edge darkening + seam shading, then alpha from the outline."""
    shade = Image.new("L", size, 0)
    ImageDraw.Draw(shade).polygon(S(outline), fill=255)
    shade = shade.filter(ImageFilter.GaussianBlur(26 * SS)).point(lambda v: 150 + v * 105 // 255)
    lines = Image.new("L", size, 255)
    ld = ImageDraw.Draw(lines)
    for a, b in seams:
        ld.line(S([a, b]), fill=165, width=5 * SS)
    lines = lines.filter(ImageFilter.GaussianBlur(3 * SS))
    body = ImageChops.multiply(body, Image.merge("RGB", [ImageChops.multiply(shade, lines)] * 3))
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon(S(outline), fill=255)
    rgba = body.convert("RGBA")
    rgba.putalpha(mask)
    return rgba


# ---- tops ---------------------------------------------------------------------

def top(item):
    W, H = 800, 760
    long = item["category"] in ("LONG_SLEEVE", "SHIRT", "KNIT")
    a = {"neck": (400, 64), "seamL": (212, 108), "seamR": (588, 108), "armpitL": (240, 300), "armpitR": (560, 300),
         "hemL": (244, 708), "hemR": (556, 708)}
    if long:
        a |= {"cuffOutL": (64, 612), "cuffInL": (140, 634), "cuffOutR": (736, 612), "cuffInR": (660, 634)}
    else:
        a |= {"cuffOutL": (96, 300), "cuffInL": (170, 358), "cuffOutR": (704, 300), "cuffInR": (630, 358)}
    collar = item.get("collar") == "shirt"
    neck = [(400 + 72 * math.cos(t), 58 + (20 if collar else 34) * math.sin(t)) for t in [math.pi * i / 12 for i in range(13)]]
    outline = [a["seamL"], (328, 56), *reversed(neck), (472, 56), a["seamR"], a["cuffOutR"], a["cuffInR"], a["armpitR"],
               (552, 500), a["hemR"], (400, 714), a["hemL"], (248, 500), a["armpitL"], a["cuffInL"], a["cuffOutL"]]
    size = (W * SS, H * SS)
    body = fabric(item["color"], size, 14 if item["category"] == "KNIT" else 10)
    d = ImageDraw.Draw(body)
    if item.get("stripes"):
        for y in range(0, H * SS, 44 * SS):
            d.rectangle([0, y, W * SS, y + 18 * SS], fill=item["stripes"])
    if item.get("graphic"):
        cx, cy, r = 400 * SS, 330 * SS, 105 * SS
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=item["graphic"][0])
        d.polygon([(cx - r * .95, cy + r * .35), (cx - r * .25, cy - r * .45), (cx + r * .1, cy), (cx + r * .45, cy - r * .6), (cx + r * .95, cy + r * .35)], fill=item["graphic"][1])
        d.rectangle([cx - r, cy + r * .35, cx + r, cy + r], fill=item["color"])
    rib = tuple(max(0, c - 26) for c in item["color"])
    if collar:
        placket = item.get("placket", rib)
        d.rectangle([386 * SS, 70 * SS, 414 * SS, 708 * SS], fill=placket)
        for y in range(120, 700, 82):
            d.ellipse([393 * SS, (y - 7) * SS, 407 * SS, (y + 7) * SS], fill=item.get("buttons", (238, 236, 228)))
        d.polygon(S([(328, 56), (400, 92), (372, 128)]), fill=rib)
        d.polygon(S([(472, 56), (400, 92), (428, 128)]), fill=rib)
        if item.get("pocket"):
            d.rectangle([462 * SS, 190 * SS, 540 * SS, 270 * SS], outline=rib, width=4 * SS)
    else:
        d.line(S([(328, 56), *reversed(neck), (472, 56)]), fill=rib, width=15 * SS, joint="curve")
    for side in "LR":
        d.line(S([a[f"cuffOut{side}"], a[f"cuffIn{side}"]]), fill=rib, width=16 * SS)
    d.line(S([a["hemL"], (400, 714), a["hemR"]]), fill=rib, width=12 * SS)
    seams = [(a["seamL"], a["armpitL"]), (a["seamR"], a["armpitR"])]
    keep = ["neck", "seamL", "seamR", "armpitL", "armpitR", "hemL", "hemR", "cuffOutL", "cuffInL", "cuffOutR", "cuffInR"]
    return finish(body, outline, size, seams), (W, H), {k: a[k] for k in keep}


# ---- bottoms -------------------------------------------------------------------

def bottom(item):
    cat = item["category"]
    if cat == "SKIRT":
        W, H = 600, 640
        a = {"waistL": (196, 24), "waistR": (404, 24), "hemL": (96, 616), "hemR": (504, 616)}
        outline = [a["waistL"], a["waistR"], a["hemR"], (300, 622), a["hemL"]]
        size = (W * SS, H * SS)
        body = fabric(item["color"], size)
        d = ImageDraw.Draw(body)
        for i in range(1, 6):  # pleats
            x0 = 196 + i * 208 / 6; x1 = 96 + i * 408 / 6
            d.line(S([(x0, 60), (x1, 610)]), fill=tuple(max(0, c - 18) for c in item["color"]), width=3 * SS)
        d.rectangle([196 * SS, 24 * SS, 404 * SS, 56 * SS], fill=tuple(max(0, c - 24) for c in item["color"]))
        return finish(body, outline, size), (W, H), a

    short = cat == "SHORTS"
    W, H = 600, (560 if short else 1040)
    hemY = H - 24
    crotchY = 300 if not short else 270
    a = {"waistL": (150, 24), "waistR": (450, 24), "crotch": (300, crotchY),
         "legOutL": (128 if short else 142, hemY), "legInL": (292 if short else 284, hemY),
         "legOutR": (472 if short else 458, hemY), "legInR": (308 if short else 316, hemY)}
    outline = [a["waistL"], a["waistR"], (462, crotchY), a["legOutR"], a["legInR"], a["crotch"], a["legInL"], a["legOutL"], (138, crotchY)]
    size = (W * SS, H * SS)
    body = fabric(item["color"], size, 16 if item.get("denim") else 10)
    d = ImageDraw.Draw(body)
    dark = tuple(max(0, c - 28) for c in item["color"])
    d.rectangle([150 * SS, 24 * SS, 450 * SS, 64 * SS], fill=item.get("band", dark))
    if not item.get("elastic"):
        d.line(S([(300, 64), (300, 200)]), fill=dark, width=4 * SS)                       # fly
        d.arc([150 * SS, 40 * SS, 260 * SS, 170 * SS], 0, 90, fill=dark, width=4 * SS)       # pockets
        d.arc([340 * SS, 40 * SS, 450 * SS, 170 * SS], 90, 180, fill=dark, width=4 * SS)
    if item.get("crease"):
        for x in (213, 387):
            d.line(S([(x, 80), (x, hemY)]), fill=tuple(min(255, c + 16) for c in item["color"]), width=3 * SS)
    if item.get("elastic"):
        for x in (213, 387):
            d.rectangle([(x - 30) * SS, (hemY - 40) * SS, (x + 30) * SS, hemY * SS], fill=dark)
    if item.get("denim"):
        stitch = (196, 140, 60)
        d.line(S([(300, 64), (300, 210)]), fill=stitch, width=2 * SS)
        for x in (150, 450):
            d.line(S([(x, 64), (x + (6 if x < 300 else -6), hemY)]), fill=stitch, width=2 * SS)
    seams = [((300, 64), a["crotch"])]
    return finish(body, outline, size, seams), (W, H), a


ITEMS = [
    # Tops
    dict(id="navy-tee", name="Navy Tee", category="TEE", color=(32, 48, 88), aesthetics=["CASUAL", "MINIMALIST"], formality=1, fit="REGULAR"),
    dict(id="breton-tee", name="Breton Stripe Tee", category="TEE", color=(238, 236, 228), stripes=(30, 40, 78), aesthetics=["PREPPY", "CLASSIC"], formality=2, fit="REGULAR"),
    dict(id="summit-tee", name="Summit Graphic Tee", category="TEE", color=(24, 24, 26), graphic=((232, 140, 52), (250, 244, 230)), aesthetics=["STREETWEAR", "CASUAL"], formality=1, fit="RELAXED"),
    dict(id="white-oxford", name="White Oxford Shirt", category="SHIRT", collar="shirt", color=(240, 240, 236), placket=(226, 226, 222), buttons=(250, 250, 250), pocket=True, aesthetics=["CLASSIC", "PREPPY", "MINIMALIST"], formality=3, fit="SLIM"),
    dict(id="denim-shirt", name="Denim Shirt", category="SHIRT", collar="shirt", color=(62, 96, 140), placket=(48, 78, 116), pocket=True, aesthetics=["CASUAL", "BOHEMIAN"], formality=2, fit="REGULAR"),
    dict(id="crimson-ls", name="Crimson Long Sleeve", category="LONG_SLEEVE", color=(150, 28, 40), aesthetics=["CASUAL", "GLAM"], formality=2, fit="REGULAR"),
    dict(id="black-knit", name="Black Fine Knit", category="KNIT", color=(28, 28, 30), aesthetics=["MINIMALIST", "EDGY", "CLASSIC"], formality=3, fit="SLIM"),
    dict(id="sage-ls", name="Sage Long Sleeve", category="LONG_SLEEVE", color=(132, 156, 120), aesthetics=["BOHEMIAN", "CASUAL"], formality=2, fit="RELAXED"),
    # Bottoms
    dict(id="indigo-jeans", name="Indigo Jeans", category="PANTS", color=(40, 58, 96), denim=True, aesthetics=["CASUAL", "CLASSIC", "STREETWEAR"], formality=2, fit="SLIM"),
    dict(id="charcoal-trousers", name="Charcoal Trousers", category="PANTS", color=(58, 60, 66), crease=True, aesthetics=["CLASSIC", "MINIMALIST"], formality=4, fit="SLIM"),
    dict(id="khaki-chinos", name="Khaki Chinos", category="PANTS", color=(190, 168, 124), aesthetics=["PREPPY", "CLASSIC"], formality=3, fit="REGULAR"),
    dict(id="grey-joggers", name="Grey Joggers", category="PANTS", color=(128, 130, 136), elastic=True, band=(110, 112, 118), aesthetics=["SPORTY", "STREETWEAR"], formality=1, fit="RELAXED"),
    dict(id="navy-shorts", name="Navy Chino Shorts", category="SHORTS", color=(36, 50, 84), aesthetics=["CASUAL", "PREPPY"], formality=1, fit="REGULAR"),
    dict(id="black-skirt", name="Black Pleated Skirt", category="SKIRT", color=(26, 26, 28), aesthetics=["MINIMALIST", "CLASSIC", "EDGY"], formality=3, fit="REGULAR"),
    dict(id="rust-skirt", name="Rust Midi Skirt", category="SKIRT", color=(170, 84, 48), aesthetics=["BOHEMIAN", "ROMANTIC"], formality=2, fit="RELAXED"),
]

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = []
    for it in ITEMS:
        is_top = it["category"] in ("TEE", "LONG_SLEEVE", "SHIRT", "KNIT")
        img, (w, h), anchors = (top if is_top else bottom)(it)
        img = img.resize((w, h), Image.LANCZOS)
        img.save(OUT / f"{it['id']}.png", optimize=True)
        catalog.append({
            "id": it["id"], "name": it["name"], "category": it["category"], "file": f"{it['id']}.png",
            "width": w, "height": h, "aesthetics": it["aesthetics"], "formality": it["formality"], "fit": it["fit"],
            "anchors": {k: {"x": float(v[0]), "y": float(v[1])} for k, v in anchors.items()},
        })
    (OUT / "starter.json").write_text(json.dumps(catalog, indent=1), encoding="utf-8")
    print(f"wrote {len(catalog)} garments to {OUT}")
