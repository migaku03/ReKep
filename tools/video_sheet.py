"""Tile video frames at given sim steps into one labelled PNG.
python tools/video_sheet.py video.mp4 out.png START END STEP [crop x0 y0 x1 y1]"""
import sys
import numpy as np
import imageio.v2 as iio
from PIL import Image, ImageDraw

OFF = 47  # frame index = step - OFF (video starts after reset; frames = steps - 46)
vid, out, a, b, s = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
crop = [int(v) for v in sys.argv[6:10]] if len(sys.argv) >= 10 else None
r = iio.get_reader(vid)
n = r.count_frames()
steps = list(range(a, b + 1, s))
tiles = []
for st in steps:
    i = min(max(st - OFF, 0), n - 1)
    im = Image.fromarray(r.get_data(i))
    if crop:
        im = im.crop(crop)
    im = im.resize((240, int(240 * im.height / im.width)))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 70, 14], fill=(0, 0, 0))
    d.text((2, 1), f"step {st}", fill=(255, 255, 0))
    tiles.append(im)
cols = 6
rows = (len(tiles) + cols - 1) // cols
W, H = tiles[0].width, tiles[0].height
sheet = Image.new("RGB", (cols * W, rows * H), (40, 40, 40))
for k, t in enumerate(tiles):
    sheet.paste(t, ((k % cols) * W, (k // cols) * H))
sheet.save(out)
print(out, sheet.size, f"{n} frames")
