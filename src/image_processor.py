"""Image validation and preprocessing for the plant disease classifier.

The preprocessing here MUST match what was used when the models were trained
(see Notebook 01: RGB, 224x224, bilinear resize, uint8 arrays).
"""
import base64
import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMG_SIZE = 224
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}
MIN_SIDE = 64  # PlantWild cleaning removed images under 100 px; be lenient but reject tiny files

# How pixel values are scaled before they enter each network.
#   "mobilenet_v2" -> x / 127.5 - 1   (tf.keras.applications.mobilenet_v2.preprocess_input)
#   "rescale"      -> x / 255
#   "none"         -> raw 0-255 (use for EfficientNet, or any model with a built-in Rescaling layer)
PREPROCESS_MODES = ("mobilenet_v2", "rescale", "none")


class ImageProcessor:
    """Validates uploads and converts them to model-ready batches."""

    def __init__(self, img_size: int = IMG_SIZE):
        self.img_size = img_size

    # ---------- validation ----------
    @staticmethod
    def allowed_file(filename: str) -> bool:
        return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

    def load(self, file_storage) -> Image.Image:
        """Read an uploaded file into an RGB PIL image or raise ValueError with a friendly message."""
        if file_storage is None or not file_storage.filename:
            raise ValueError("Please choose an image first.")
        if not self.allowed_file(file_storage.filename):
            raise ValueError("Unsupported file type. Upload a JPG, PNG, WEBP or BMP image.")
        try:
            img = Image.open(file_storage.stream)
            img.load()
        except (UnidentifiedImageError, OSError):
            raise ValueError("That file could not be read as an image.")
        img = ImageOps.exif_transpose(img).convert("RGB")
        if min(img.size) < MIN_SIDE:
            raise ValueError(f"Image is too small ({img.size[0]}x{img.size[1]}). Use at least {MIN_SIDE}px per side.")
        return img

    # ---------- preprocessing ----------
    def to_batch(self, img: Image.Image, mode: str = "none") -> np.ndarray:
        """Resize to IMG_SIZE x IMG_SIZE and return a float32 array of shape (1, H, W, 3)."""
        if mode not in PREPROCESS_MODES:
            raise ValueError(f"Unknown preprocess mode: {mode}")
        arr = np.asarray(img.resize((self.img_size, self.img_size), Image.BILINEAR), dtype=np.float32)
        if mode == "mobilenet_v2":
            arr = arr / 127.5 - 1.0
        elif mode == "rescale":
            arr = arr / 255.0
        return arr[None, ...]

    # ---------- display ----------
    @staticmethod
    def to_data_uri(img: Image.Image, max_side: int = 640) -> str:
        """Small JPEG data-URI so the result page can show the upload without saving it to disk."""
        thumb = img.copy()
        thumb.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
