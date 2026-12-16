import io
import numpy as np
from PIL import Image, ImageChops


def ela_image(img, quality=90):
    """Error Level Analysis: difference between an image and its re-saved JPEG."""
    img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return ImageChops.difference(img, Image.open(buf))


def extract_features(path):
    with Image.open(path) as img:
        ela = np.asarray(ela_image(img).resize((256, 256)), dtype=np.float32)
    feats = []
    for c in range(3):
        ch = ela[:, :, c]
        feats += [ch.mean(), ch.std(), ch.max(), np.percentile(ch, 95)]
    # Edited regions usually differ from the rest, so compare 8x8 blocks
    blocks = ela.mean(axis=2).reshape(8, 32, 8, 32).mean(axis=(1, 3))
    feats += [blocks.mean(), blocks.std(), blocks.max(), blocks.max() - blocks.min()]
    return np.array(feats)