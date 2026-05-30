import os, io, random, requests, mimetypes
from PIL import Image, ImageDraw
from config import HF_API_KEY

API = "https://router.huggingface.co/hf-inference/models/facebook/detr-resnet-101"

path = input("Image Path: ")

if not os.path.isfile(path):
    exit("File not found.")

img_bytes = open(path, "rb").read()

mime = mimetypes.guess_type(path)[0] or "image/jpeg"

r = requests.post(
    API,
    headers={
        "Authorization": f"Bearer {HF_API_KEY}",
        "Content-Type": mime
    },
    data=img_bytes
)

if r.status_code != 200:
    exit("Error: " + r.text)

dets = r.json()

if not dets:
    exit("No objects detected.")

img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
draw = ImageDraw.Draw(img)

counts = {}

for d in dets:

    if d["score"] < 0.5:
        continue

    b = d["box"]

    x1, y1 = b["xmin"], b["ymin"]
    x2, y2 = b["xmax"], b["ymax"]

    color = tuple(random.randint(0,255) for _ in range(3))

    draw.rectangle([x1,y1,x2,y2], outline=color, width=3)

    draw.text((x1, y1-15), d["label"], fill=color)

    counts[d["label"]] = counts.get(d["label"], 0) + 1

out = "output.jpg"

img.save(out)

print("\nSaved as", out)

print("\nDetected Objects:\n")

for k, v in counts.items():
    print(k, ":", v)


