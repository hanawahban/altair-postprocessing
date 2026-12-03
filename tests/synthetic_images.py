"""SYNTHETIC photos and control points. Test use only: nothing here is measured."""

import cv2
import numpy as np
import pandas as pd
from rasterio.warp import transform


def scene(width=640, height=480, seed=0):
    """Blue 'water' on the left, green 'vegetation' and grey 'roofs' on the right."""
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width, 3), np.uint8)
    image[:, :width // 2] = (150, 100, 30)                    # BGR blue
    image[:height // 2, width // 2:] = (40, 150, 60)          # green
    image[height // 2:, width // 2:] = (130, 130, 135)        # grey
    noise = rng.integers(-25, 25, image.shape)
    return np.clip(image.astype(int) + noise, 0, 255).astype(np.uint8)


def write_images(folder, times, blurred=()):
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for i, when in enumerate(times):
        picture = scene(seed=i)
        if i in blurred:
            picture = cv2.GaussianBlur(picture, (0, 0), 8)
        name = f"{when:%Y%m%dT%H%M%S}.{when.microsecond // 1000:03d}Z.jpg"
        cv2.imwrite(str(folder / name), picture)
        names.append(name)
    return names


def control_points(config, run_id, file, pixel_m=0.1, width=640, height=480):
    """A straight-down view centred on the study area: 1 pixel = pixel_m metres."""
    aoi = config["aoi"]
    x, y = transform("EPSG:4326", config["crs"], [aoi["lon"]], [aoi["lat"]])
    pixels = np.array([[50, 50], [600, 60], [580, 430], [40, 420], [320, 240], [200, 100]])
    ground_x = x[0] + (pixels[:, 0] - width / 2) * pixel_m
    ground_y = y[0] - (pixels[:, 1] - height / 2) * pixel_m
    lon, lat = transform(config["crs"], "EPSG:4326", list(ground_x), list(ground_y))
    return pd.DataFrame({"run_id": run_id, "file": file, "px": pixels[:, 0], "py": pixels[:, 1],
                         "lat": lat, "lon": lon})
