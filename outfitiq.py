"""OutfitIQ. Usage: python outfitiq.py --input input.png --output report.png --clusters 4"""
from __future__ import annotations
import argparse, colorsys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def hexcode(rgb):
    return "#%02X%02X%02X" % tuple(int(round(x)) for x in rgb)

def hue_name(h):
    for boundary, name in [(15,"red"),(45,"orange"),(70,"yellow"),(155,"green"),(205,"cyan"),(255,"blue"),(285,"violet"),(330,"magenta"),(360,"red")]:
        if h < boundary: return name
    return "red"

def hue_rgb(h, s=.62, v=.82):
    return np.array(colorsys.hsv_to_rgb((h % 360) / 360, s, v)) * 255

def kmeans(pixels, k, iterations=30):
    """Group garment pixels into K representative RGB colours."""
    rng = np.random.default_rng(42)
    centres = pixels[rng.choice(len(pixels), k, replace=False)].astype(float)
    for _ in range(iterations):
        labels = np.argmin(((pixels[:,None] - centres[None,:]) ** 2).sum(2), axis=1)
        new = np.array([pixels[labels == i].mean(0) if np.any(labels == i) else centres[i] for i in range(k)])
        if np.allclose(centres, new, atol=.5): break
        centres = new
    return centres, labels

def palette_diagnostics(image, clusters):
    """Extract palette and clustering diagnostics for transparent in-app reporting."""
    all_pixels = np.asarray(image.convert("RGB")).reshape(-1,3)
    # Filter the near-white studio background so clothing colours dominate.
    pixels = all_pixels[np.min(all_pixels, axis=1) < 235]
    if len(pixels) < clusters: raise ValueError("Too few non-background pixels for the requested clusters.")
    if len(pixels) > 20000: pixels = pixels[np.random.default_rng(42).choice(len(pixels), 20000, replace=False)]
    centres, labels = kmeans(pixels.astype(float), clusters)
    counts = np.bincount(labels, minlength=clusters); order = np.argsort(counts)[::-1]
    assigned_centres = centres[labels]
    within_cluster_mse = float(np.mean(np.sum((pixels - assigned_centres) ** 2, axis=1)))
    diagnostics = {
        "sampled_pixels": int(len(pixels)),
        "foreground_ratio": float(len(pixels) / len(all_pixels) * 100),
        "within_cluster_mse": within_cluster_mse,
    }
    return centres[order], counts[order] / counts.sum() * 100, diagnostics

def foreground_preview(image):
    """Create an explainable preview of pixels retained for colour clustering."""
    pixels = np.asarray(image.convert("RGB")).copy()
    foreground = np.min(pixels, axis=2) < 235
    pixels[~foreground] = np.array([238, 243, 247], dtype=np.uint8)
    return Image.fromarray(pixels)

def cluster_feature_map(image, centres):
    """Visualise the K-means features by colouring each pixel with its assigned centre."""
    pixels = np.asarray(image.convert("RGB"))
    flat_pixels = pixels.reshape(-1, 3).astype(float)
    foreground_mask = np.min(flat_pixels, axis=1) < 235
    feature_positions = np.flatnonzero(foreground_mask)
    quantised = np.full_like(flat_pixels, [238, 243, 247])
    for start in range(0, len(feature_positions), 100_000):
        positions = feature_positions[start:start + 100_000]
        distances = ((flat_pixels[positions, None] - centres[None, :]) ** 2).sum(2)
        labels = np.argmin(distances, axis=1)
        quantised[positions] = centres[labels]
    return Image.fromarray(np.clip(quantised, 0, 255).astype(np.uint8).reshape(pixels.shape))

def palette(image, clusters):
    """Return dominant RGB centres and coverage percentages for compatibility."""
    centres, shares, _ = palette_diagnostics(image, clusters)
    return centres, shares

def get_font(size, bold=False):
    for p in (["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else ["/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]):
        if Path(p).exists(): return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def report(source, centres, shares):
    output = Image.new("RGB", (1120,970), "#FAFAFA"); d = ImageDraw.Draw(output)
    regular, small, title = get_font(22), get_font(18), get_font(45, True)
    d.rectangle((0,0,1120,112), fill="#243043")
    d.text((50,24), "OutfitIQ", font=title, fill="white")
    d.text((52,78), "Explainable clothing colour analysis", font=get_font(20), fill="#CADAEA")
    output.paste(source.convert("RGB").resize((400,400)), (55,145)); d.rectangle((55,145,455,545), outline="#D2D2D2", width=2)
    d.text((55,558), "Input clothing image", font=regular, fill="#2D2D2D")
    d.text((525,150), "Detected dominant palette", font=get_font(28, True), fill="#243043")
    for i, (colour, share) in enumerate(zip(centres, shares)):
        y=205+i*76; d.rectangle((525,y,598,y+52), fill=tuple(map(int,colour)), outline="#777777")
        d.text((620,y+12), f"{hexcode(colour)}   {share:.1f}%", font=regular, fill="#2C2C2C")
    main=centres[0]; hue=colorsys.rgb_to_hsv(*(main/255))[0]*360
    suggestions=[hue_rgb(hue+180), hue_rgb(hue+30), hue_rgb(hue+120)]
    d.text((55,635), "Colour compatibility suggestions", font=get_font(28, True), fill="#243043")
    for i, (colour, label) in enumerate(zip(suggestions,["Complementary accent","Analogous accent","Triadic accent"])):
        x=55+i*335; c=tuple(map(int,colour)); ink="#1A1A1A" if .299*c[0]+.587*c[1]+.114*c[2]>155 else "white"
        d.rectangle((x,685,x+280,795), fill=c, outline="#646464")
        d.text((x+16,714), label, font=small, fill=ink); d.text((x+16,753),hexcode(colour),font=get_font(25,True),fill=ink)
    d.text((55,850),"Why this works",font=get_font(26,True),fill="#243043")
    text=(f"Main colour: {hue_name(hue)} ({hexcode(main)}). The complementary option sits opposite it on the colour wheel for contrast; the analogous and triadic choices offer softer and balanced alternatives.")
    words,line,y=text.split(),"",890
    for word in words:
        candidate=(line+" "+word).strip()
        if d.textlength(candidate,font=small)>1000: d.text((55,y),line,font=small,fill="#323232"); y+=27; line=word
        else: line=candidate
    d.text((55,y),line,font=small,fill="#323232")
    return output

def main():
    p=argparse.ArgumentParser(description="Extract and explain clothing colours.")
    p.add_argument("--input",required=True,help="JPG or PNG clothing image"); p.add_argument("--output",required=True,help="Generated PNG report")
    p.add_argument("--clusters",type=int,default=4,choices=range(2,9),metavar="2-8"); args=p.parse_args()
    source=Image.open(args.input); centres,shares=palette(source,args.clusters); result=report(source,centres,shares)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True); result.save(args.output)
    print("Detected:", ", ".join(f"{hexcode(c)} ({s:.1f}%)" for c,s in zip(centres,shares)))
    print(f"Saved analysis image to {args.output}")
if __name__ == "__main__": main()
