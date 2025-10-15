import cv2
import numpy as np
import os

def normalize_lighting(img):
    """Equalize brightness and contrast across the image."""
    img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
    return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)

def enhance_texture(img):
    """Resize and sharpen texture for better defect visibility."""
    img = cv2.resize(img, (960, 960))
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])  # sharpening
    return cv2.filter2D(img, -1, kernel)

def preprocess_streetview(image_path: str):
    """
    Full preprocessing pipeline for Street View images.
    1. Reads image
    2. Normalizes lighting
    3. Enhances texture and sharpness
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.imread(image_path)
    # img = normalize_lighting(img)
    img = enhance_texture(img)
    return img
