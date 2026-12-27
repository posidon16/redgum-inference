"""DeepSeek 1214 inline images. No URL fetches or host filesystem paths."""
import base64
import binascii
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import io
import math
import threading

IMAGE = 129264
MAX_IMAGES = 8
MAX_BYTES = 8 << 20
MAX_PIXELS = 16_777_216
FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
DIGEST = "738f4fb1c922d8abe4a62c77c1bf82d58791c9ae18b5fbe1dba4f6cfa821cc2b"


def verify(path):
    import numpy
    from PIL import Image
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Incorrect Redgum vision safetensors file")


def grid(width, height):
    if min(width, height) <= 0 or max(width, height) > 16384 or width * height > MAX_PIXELS:
        raise ValueError("Image dimensions exceed limits")
    if width * height < 544**2:
        scale = 544 / math.sqrt(width * height)
        width, height = int(width * scale), int(height * scale)
    h, w = (height+13)//14, (width+13)//14
    if cost(h, w) > 1024:
        ratio = height / width
        cols = math.sqrt(1022 / ratio + 0.25) - 0.5
        rows = cols * ratio
        if cols < 1:
            h, w = 1533, 3
        elif rows < 1:
            h, w = 3, 3063
        else:
            scale = min(int(cols)*42/width, int(rows)*42/height)
            h, w = int(height*scale/14), int(width*scale/14)
    if min(h, w) < 1 or cost(h, w) > 1024:
        raise ValueError("Unsupported image aspect ratio")
    return h, w


def cost(h, w):
    return 2 + ((h+2)//3) * (1+(w+2)//3)


def inline(block):
    if block.get("type") == "image":
        source = block["source"]
        if source.get("type") != "base64":
            raise ValueError("Expected an inline image")
        url = "data:" + source["media_type"] + ";base64," + source["data"]
    else:
        item = block["image_url"]
        url = item if isinstance(item, str) else item["url"]
    if not isinstance(url, str) or not url.startswith("data:image/"):
        raise ValueError("Use an inline image data URL")
    return url


@dataclass(frozen=True)
class Patches:
    h: int
    w: int
    digest: str
    data: bytes


def unpack(url):
    if not isinstance(url, str):
        raise ValueError("Invalid image")
    head, sep, payload = url.partition(",")
    fmt = FORMATS.get(head[5:-7])
    if not (fmt and sep and head.startswith("data:") and head.endswith(";base64")
            and 0 < len(payload) <= 4*((MAX_BYTES+2)//3)):
        raise ValueError("Expected inline PNG, JPEG or WebP")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Invalid base64 image") from exc
    if len(raw) > MAX_BYTES:
        raise ValueError("Image exceeds 8 MiB")
    return raw, fmt


def image_header(raw, fmt):
    from PIL import Image
    try:
        image = Image.open(io.BytesIO(raw), formats=[fmt])
        try:
            # Count positions using the same axes as the oriented pixels.
            size = image.size
            if image.getexif().get(274) in (5, 6, 7, 8):
                size = size[::-1]
            shape = grid(*size)
            if getattr(image, "is_animated", False):
                raise ValueError("Animated images are unsupported")
        except Exception:
            image.close()
            raise
        return image, shape
    except (OSError, SyntaxError, Image.DecompressionBombError, OverflowError) as exc:
        raise ValueError("Invalid or oversized image") from exc


def prompt_length(ids, urls):
    # Count the planned span without allocating pixel arrays or importing
    # NumPy into the protocol adapter. Full decoding happens in the worker.
    count = len(ids)
    if len(urls) > MAX_IMAGES or ids.count(IMAGE) != len(urls):
        raise ValueError("Image placeholder mismatch")
    for url in urls:
        image, shape = image_header(*unpack(url))
        image.close()
        count += cost(*shape) - 1
    return count


def decode(raw, fmt):
    import numpy as np
    from PIL import Image, ImageOps
    try:
        image, (h, w) = image_header(raw, fmt)
        with image:
            ImageOps.exif_transpose(image, in_place=True)
            rgb = ImageOps.pad(image.convert("RGB"), (14*w, 14*h), color=(127, 127, 127))
    except (OSError, SyntaxError, Image.DecompressionBombError, OverflowError) as exc:
        raise ValueError("Invalid or oversized image") from exc
    x = np.asarray(rgb, dtype=np.float32)
    x /= 255
    x -= 0.5
    x *= 2
    bits = x.view(np.uint32)
    result = ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype("<u2")
    data = result.reshape(h, 14, w, 14, 3).transpose(0, 2, 4, 1, 3).tobytes()
    return Patches(h, w, hashlib.sha256(data).hexdigest(), data)


class PatchCache:
    def __init__(self, limit=64 << 20):
        self.lock = threading.Lock()
        self.limit = limit
        self.used = 0
        self.items = OrderedDict()

    def get(self, url):
        raw, fmt = unpack(url)
        key = (fmt, hashlib.sha256(raw).digest())
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
            item = decode(raw, fmt)
            self.items[key] = item
            self.used += len(item.data)
            while self.used > self.limit:
                self.used -= len(self.items.popitem(last=False)[1].data)
            return item


CACHE = PatchCache()


def expand(ids, urls):
    if not isinstance(urls, list) or not 0 < len(urls) <= MAX_IMAGES or ids.count(IMAGE) != len(urls):
        raise ValueError("Expected one to eight matching image blocks")
    result, records = [], []
    for token in ids:
        if token != IMAGE:
            result.append(token)
        else:
            patch = CACHE.get(urls[len(records)])
            records.append((len(result), patch))
            result.extend([IMAGE]*cost(patch.h, patch.w))
    return result, records
