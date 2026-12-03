"""Land-cover classes from satellite reflectance.

Water is decided the same way for both methods: a per-scene Otsu threshold on
MNDWI, then "water in at least half of the scenes". Land is then split by
method A (rules on indices) or method B (random forest trained on WorldCover).
"""

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from .preprocess import REFLECTIVE

WATER, BUILT, BARE, VEGETATION = 1, 2, 3, 4
CLASSES = {WATER: "water", BUILT: "built-up", BARE: "bare/reclaimed", VEGETATION: "vegetation"}
CLASS_KEYS = {"water": "water", "built-up": "built_up", "bare/reclaimed": "bare_reclaimed",
              "vegetation": "vegetation"}
# colour-blind-safe (Okabe-Ito)
COLOURS = {0: "#bdbdbd", WATER: "#0072b2", BUILT: "#d55e00", BARE: "#f0e442",
           VEGETATION: "#009e73"}
WORLDCOVER_CLASSES = {80: WATER, 50: BUILT, 60: BARE, 10: VEGETATION, 20: VEGETATION,
                      30: VEGETATION, 40: VEGETATION, 90: VEGETATION, 95: VEGETATION}


def safe_ratio(a, b):
    """Normalised difference. Slightly negative reflectance is clipped first."""
    a, b = np.maximum(a, 1e-4), np.maximum(b, 1e-4)
    return (a - b) / (a + b)


def indices(bands):
    """bands: dict of reflectance arrays."""
    return {"mndwi": safe_ratio(bands["green"], bands["swir1"]),
            "ndvi": safe_ratio(bands["nir"], bands["red"]),
            "ndbi": safe_ratio(bands["swir1"], bands["nir"])}


def water_mask(green, swir1, valid, settings):
    """Per-scene Otsu water mask. Returns (mask, threshold used)."""
    mndwi = safe_ratio(green, swir1)
    low, high = settings["otsu_limits"]
    values = mndwi[valid & np.isfinite(mndwi)]
    threshold = threshold_otsu(values) if values.size and np.ptp(values) > 0 else 0.0
    if not low <= threshold <= high:
        threshold = 0.0
    return (mndwi > threshold) & valid, float(threshold)


def features(composite):
    """(pixels, features) array from a composite of shape (bands, rows, columns)."""
    bands = dict(zip(REFLECTIVE, composite))
    layers = [*composite, *indices(bands).values()]
    return np.stack([layer.ravel() for layer in layers], axis=1)


def worldcover_labels(codes):
    labels = np.zeros(codes.shape, np.uint8)
    for code, value in WORLDCOVER_CLASSES.items():
        labels[codes == code] = value
    return labels


def erode_classes(labels, pixels):
    """Drop pixels near class edges, where reference labels are least reliable."""
    if not pixels:
        return labels.copy()
    out = np.zeros_like(labels)
    for value in CLASSES:
        out[ndimage.binary_erosion(labels == value, iterations=pixels)] = value
    return out


def sample_training(labels, composite, resolution, settings):
    rng = np.random.default_rng(settings["seed"])
    data = features(composite)
    flat = erode_classes(labels, settings["edge_erosion_px"]).ravel()
    usable = np.isfinite(data).all(axis=1)
    chosen = []
    for value in CLASSES:
        pool = np.flatnonzero((flat == value) & usable)
        size = min(len(pool), settings["samples_per_class"])
        chosen.append(rng.choice(pool, size, replace=False))
    chosen = np.concatenate(chosen)
    if len(np.unique(flat[chosen])) < 2:
        raise ValueError("training needs at least two classes")
    rows, columns = np.unravel_index(chosen, labels.shape)
    block = max(round(settings["block_m"] / resolution), 1)
    groups = (rows // block) * 10000 + columns // block
    return data[chosen], flat[chosen], groups


def new_forest(settings):
    return RandomForestClassifier(n_estimators=settings["trees"],
                                  min_samples_leaf=settings["min_leaf"],
                                  class_weight="balanced", random_state=settings["seed"],
                                  n_jobs=-1)


def block_cross_validation(x, y, groups, settings):
    """Predict each spatial block with a model that never saw that block."""
    folds = min(settings["folds"], len(np.unique(groups)))
    predicted = np.zeros_like(y)
    for train, test in GroupKFold(folds).split(x, y, groups):
        predicted[test] = new_forest(settings).fit(x[train], y[train]).predict(x[test])
    return predicted


def scores(truth, predicted, classes=tuple(CLASSES)):
    """Confusion matrix (rows = truth), overall accuracy, kappa and F1."""
    classes = list(classes)
    matrix = confusion_matrix(truth, predicted, labels=classes)
    present = [c for c in classes if (np.asarray(truth) == c).any()]
    f1 = f1_score(truth, predicted, labels=classes, average=None, zero_division=0)
    return {"matrix": matrix,
            "overall": float(np.mean(np.asarray(truth) == np.asarray(predicted))),
            "kappa": float(cohen_kappa_score(truth, predicted)) if len(present) > 1 else np.nan,
            "f1": {c: float(v) if c in present else np.nan for c, v in zip(classes, f1)},
            "support": {c: int((np.asarray(truth) == c).sum()) for c in classes}}


def classify_rules(composite, water, settings):
    bands = dict(zip(REFLECTIVE, composite))
    rules = settings["rules"]
    brightness = (bands["blue"] + bands["green"] + bands["red"]) / 3
    out = np.where(brightness >= rules["bare_brightness"], BARE, BUILT).astype(np.uint8)
    out[indices(bands)["ndvi"] >= rules["vegetation_ndvi"]] = VEGETATION
    return finish(out, composite, water)


def classify_forest(model, composite, water):
    """Water comes from occurrence; the forest chooses among the land classes."""
    data = features(composite)
    usable = np.isfinite(data).all(axis=1)
    out = np.zeros(len(data), np.uint8)
    if usable.any():
        probability = model.predict_proba(data[usable])
        land = model.classes_ != WATER
        out[usable] = model.classes_[land][probability[:, land].argmax(axis=1)]
    return finish(out.reshape(composite.shape[1:]), composite, water)


def finish(out, composite, water):
    """water: 1 water, 0 land, NaN never observed."""
    out[water == 1] = WATER
    out[~np.isfinite(water) | ((water == 0) & ~np.isfinite(composite).all(axis=0))] = 0
    return out
