"""Georeferencing: lens calibration, clicking control points and homographies.

The ground is assumed flat; tall buildings will be displaced.
"""

import json

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform as warp_points


def lens_calibration(folder, config):
    """Camera matrix and distortion from checkerboard photos."""
    settings = config["georef"]
    pattern = tuple(settings["checkerboard_inner_corners"])
    board = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    board[:, :2] = np.mgrid[:pattern[0], :pattern[1]].T.reshape(-1, 2)
    board *= settings["checkerboard_square_mm"]
    objects, corners_list, size, used = [], [], None, []
    for path in sorted(folder.iterdir()):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None or (size and gray.shape[::-1] != size):
            continue
        found, corners = cv2.findChessboardCorners(gray, pattern)
        if not found:
            continue
        size = gray.shape[::-1]
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
        objects.append(board)
        corners_list.append(corners)
        used.append(path.name)
    if len(used) < 5:
        raise ValueError(f"checkerboard found in only {len(used)} photos; take at least 5")
    error, matrix, distortion, _, _ = cv2.calibrateCamera(objects, corners_list, size, None, None)
    result = {"image_size": list(size), "camera_matrix": matrix.tolist(),
              "distortion": distortion.ravel().tolist(), "rms_error_px": float(error),
              "photos": used,
              "hfov_deg": float(2 * np.degrees(np.arctan(size[0] / (2 * matrix[0, 0]))))}
    path = config["paths"]["labels"] / settings["lens_file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    return result, path


def load_lens(config, shape):
    path = config["paths"]["labels"] / config["georef"]["lens_file"]
    if not path.exists():
        return None
    lens = json.loads(path.read_text())
    return lens if lens["image_size"] == [shape[1], shape[0]] else None


def undistort_points(points, lens):
    if lens is None:
        return points
    matrix = np.array(lens["camera_matrix"])
    return cv2.undistortPoints(points.reshape(-1, 1, 2).astype(np.float64), matrix,
                               np.array(lens["distortion"]), P=matrix).reshape(-1, 2)


def load_points(config, run_id, file):
    path = config["paths"]["labels"] / config["georef"]["gcp_file"]
    if not path.exists():
        return None
    table = pd.read_csv(path)
    table = table[(table["run_id"] == run_id) & (table["file"] == file)]
    return table if len(table) else None


def fit_homography(pixels, ground, threshold):
    """Homography from pixels to ground metres (offset removed for precision)."""
    origin = ground.mean(axis=0)
    method = cv2.RANSAC if len(pixels) > 4 else 0
    matrix, inliers = cv2.findHomography(pixels, ground - origin, method, threshold)
    if matrix is None:
        raise ValueError("control points do not define a homography (are they on one line?)")
    return matrix, origin, inliers


def project(matrix, origin, pixels):
    return cv2.perspectiveTransform(pixels.reshape(-1, 1, 2).astype(np.float64),
                                    matrix).reshape(-1, 2) + origin


def held_out_error(pixels, ground, threshold):
    """Leave one point out, fit on the rest, measure the miss. Needs 5 or more."""
    if len(pixels) < 5:
        return np.nan
    misses = []
    for i in range(len(pixels)):
        keep = np.arange(len(pixels)) != i
        matrix, origin, _ = fit_homography(pixels[keep], ground[keep], threshold)
        misses.append(np.linalg.norm(project(matrix, origin, pixels[i:i + 1])[0] - ground[i]))
    return float(np.sqrt(np.mean(np.square(misses))))


def georeference(path, config, run_id):
    """Warp one image onto a north-up grid in the project CRS; None without points."""
    points = load_points(config, run_id, path.name)
    if points is None or len(points) < config["georef"]["min_points"]:
        return None
    image = cv2.imread(str(path))
    lens = load_lens(config, image.shape)
    pixels = points[["px", "py"]].to_numpy(float)
    if lens:
        image = cv2.undistort(image, np.array(lens["camera_matrix"]), np.array(lens["distortion"]))
        pixels = undistort_points(pixels, lens)
    x, y = warp_points("EPSG:4326", config["crs"], list(points["lon"]), list(points["lat"]))
    ground = np.column_stack([x, y])
    threshold = config["georef"]["ransac_threshold_m"]
    matrix, origin, inliers = fit_homography(pixels, ground, threshold)
    height, width = image.shape[:2]
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], float)
    # a corner above the horizon cannot be placed on flat ground
    depth = np.c_[corners, np.ones(4)] @ matrix[2]
    if np.any(depth <= 0) if depth[0] > 0 else np.any(depth >= 0):
        raise ValueError(f"{path.name}: image includes the horizon; cannot be mapped flat")
    footprint = project(matrix, origin, corners)
    left, bottom = footprint.min(axis=0)
    right, top = footprint.max(axis=0)
    area = cv2.contourArea(footprint.astype(np.float32) - origin.astype(np.float32))
    size = max(np.sqrt(area / (width * height)),
               max(right - left, top - bottom) / config["georef"]["max_output_px"])
    columns, rows = int(np.ceil((right - left) / size)), int(np.ceil((top - bottom) / size))
    to_grid = np.array([[1 / size, 0, (origin[0] - left) / size],
                        [0, -1 / size, (top - origin[1]) / size], [0, 0, 1]])
    warp = to_grid @ matrix
    warped = cv2.warpPerspective(image, warp, (columns, rows))
    covered = cv2.warpPerspective(np.full((height, width), 255, np.uint8), warp, (columns, rows),
                                  flags=cv2.INTER_NEAREST) > 0
    return {"file": path.name, "image": warped, "covered": covered, "warp": warp,
            "transform": from_origin(left, top, size, size), "pixel_m": float(size),
            "footprint": footprint, "lens_corrected": lens is not None,
            "points": len(points), "inliers": int(inliers.sum()) if inliers is not None else len(points),
            "rmse_m": held_out_error(pixels, ground, threshold)}


def save_geotiff(result, path, crs):
    rgb = result["image"][:, :, ::-1]
    with rasterio.open(path, "w", driver="GTiff", dtype="uint8", count=4,
                       width=rgb.shape[1], height=rgb.shape[0], crs=crs,
                       transform=result["transform"], compress="deflate") as out:
        for band in range(3):
            out.write(rgb[:, :, band], band + 1)
        out.write(result["covered"].astype(np.uint8) * 255, 4)


def click_points(run_id, file, config):
    """Interactive tool: click a point in the photo, then type its latitude, longitude."""
    import matplotlib
    matplotlib.use("TkAgg" if matplotlib.get_backend().lower() != "macosx" else "macosx", force=True)
    import matplotlib.pyplot as plt

    path = config["paths"]["runs"] / run_id / config["ingest"]["images_dir"] / file
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    figure, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image[:, :, ::-1])
    ax.set_title("click a landmark, then type 'lat, lon' in the terminal; press Enter in the "
                 "figure when finished (4 minimum, 6 or more preferred)")
    rows = []
    while True:
        clicked = plt.ginput(1, timeout=0)
        if not clicked:
            break
        px, py = clicked[0]
        ax.plot(px, py, "+", color="#cc79a7", markersize=14)
        ax.annotate(str(len(rows) + 1), (px, py), color="#cc79a7")
        plt.draw()
        text = input(f"point {len(rows) + 1} latitude, longitude (empty to skip): ").strip()
        if not text:
            continue
        lat, lon = (float(v) for v in text.split(","))
        rows.append({"run_id": run_id, "file": file, "px": px, "py": py, "lat": lat, "lon": lon})
    plt.close(figure)
    if not rows:
        return 0
    out = config["paths"]["labels"] / config["georef"]["gcp_file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        old = old[~((old["run_id"] == run_id) & (old["file"] == file))]
        table = pd.concat([old, table])
    table.to_csv(out, index=False)
    return len(rows)
