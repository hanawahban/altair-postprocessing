"""Surface classes in drop images: superpixels, a rule baseline and a random forest."""

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from skimage.segmentation import mark_boundaries, slic
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from .contracts import CLASS_COLOURS, CLASS_IDS
from .outputs import Recorder
from .satellite.classify import scores

WATER, BUILT, BARE, VEGETATION, OTHER = (CLASS_IDS[n] for n in
                                         ["water", "built_up", "bare_reclaimed", "vegetation",
                                          "other"])
NAMES = {v: k for k, v in CLASS_IDS.items()}
KEYS = {"w": WATER, "a": BUILT, "b": BARE, "v": VEGETATION, "o": OTHER}


def load_work_image(path, config):
    image = cv2.imread(str(path))
    if image is None:
        return None
    width = config["surfaces"]["work_width_px"]
    if image.shape[1] > width:
        image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])),
                           interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def superpixels(image, config):
    """Deterministic: the same image and settings give the same segment numbers."""
    s = config["surfaces"]
    return slic(image, n_segments=s["segments"], compactness=s["compactness"], start_label=0)


def segment_features(image, segments):
    """Colour (RGB, HSV, excess green) and simple texture for each superpixel."""
    rgb = image.astype(np.float32) / 255
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hsv[:, :, 0] /= 360
    gray = rgb.mean(axis=2)
    total = rgb.sum(axis=2) + 1e-6
    excess = (2 * rgb[:, :, 1] - rgb[:, :, 0] - rgb[:, :, 2]) / total
    gradient = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    layers = [*np.moveaxis(rgb, 2, 0), *np.moveaxis(hsv, 2, 0), excess, gradient, gray]
    flat = segments.ravel()
    count = np.bincount(flat)
    means = [np.bincount(flat, layer.ravel()) / count for layer in layers]
    square = np.bincount(flat, (gray ** 2).ravel()) / count
    means.append(np.sqrt(np.maximum(square - means[-1] ** 2, 0)))  # texture
    return np.column_stack(means)


def rule_classes(features, config):
    """Baseline from colour only. Column order follows segment_features."""
    rules = config["surfaces"]["rules"]
    hue, value, excess = features[:, 3], features[:, 5], features[:, 6]
    out = np.full(len(features), BUILT)
    low, high = rules["bare_hue"]
    out[(hue >= low) & (hue <= high) & (value >= rules["bare_value"])] = BARE
    low, high = rules["water_hue"]
    out[(hue >= low) & (hue <= high) & (features[:, 4] > 0.2)] = WATER
    out[excess >= rules["vegetation_excess_green"]] = VEGETATION
    out[value < rules["shadow_value"]] = OTHER
    return out


def load_labels(config):
    path = config["paths"]["labels"] / config["surfaces"]["labels_file"]
    return (pd.read_csv(path), path) if path.exists() else (None, None)


def training_data(config):
    """Features of every labelled superpixel from every run. Group = image."""
    labels, path = load_labels(config)
    if labels is None or labels.empty:
        return None
    x, y, groups, files = [], [], [], [path]
    for number, ((run, file), part) in enumerate(labels.groupby(["run_id", "file"])):
        source = config["paths"]["runs"] / run / config["ingest"]["images_dir"] / file
        image = load_work_image(source, config) if source.exists() else None
        if image is None:
            continue
        s = config["surfaces"]
        if (part["segments"] != s["segments"]).any() or (part["compactness"] != s["compactness"]).any():
            raise ValueError(f"{file}: labels were made with other superpixel settings")
        features = segment_features(image, superpixels(image, config))
        x.append(features[part["segment"].to_numpy()])
        y.append(part["class"].map(CLASS_IDS).to_numpy())
        groups.append(np.full(len(part), number))
        files.append(source)
    if not x:
        return None
    return np.vstack(x), np.concatenate(y).astype(int), np.concatenate(groups), files


def forest(config):
    return RandomForestClassifier(n_estimators=config["surfaces"]["trees"],
                                  class_weight="balanced",
                                  random_state=config["surfaces"]["seed"])


def evaluate(x, y, groups, config):
    """Cross-validation split by image, never by pixel, with the rule baseline."""
    images = len(np.unique(groups))
    if images < 2 or len(np.unique(y)) < 2:
        return None
    predicted = np.zeros_like(y)
    for train, test in GroupKFold(min(config["surfaces"]["folds"], images)).split(x, y, groups):
        predicted[test] = forest(config).fit(x[train], y[train]).predict(x[test])
    classes = tuple(CLASS_IDS.values())
    return {"forest": scores(y, predicted, classes),
            "rules": scores(y, rule_classes(x, config), classes), "images": images,
            "too_few": images < config["surfaces"]["min_images"]}


def evaluation_text(result, version):
    lines = ["# Drop-image classification", "", f"- Code version: {version}",
             f"- Labelled images: {result['images']} (split by image)"]
    if result["too_few"]:
        lines.append("- TOO FEW IMAGES for these numbers to mean much.")
    for method in ("forest", "rules"):
        r = result[method]
        lines += ["", f"## {method}", "", f"Overall {r['overall']:.2f}, kappa {r['kappa']:.2f}", "",
                  "| truth \\ map | " + " | ".join(CLASS_IDS) + " | F1 | labelled |",
                  "|" + "---|" * (len(CLASS_IDS) + 3)]
        for i, (name, value) in enumerate(CLASS_IDS.items()):
            f1 = r["f1"][value]
            lines.append(f"| {name} | " + " | ".join(map(str, r["matrix"][i])) +
                         f" | {'not measured' if np.isnan(f1) else f'{f1:.2f}'} | "
                         f"{r['support'][value]} |")
    return "\n".join(lines) + "\n"


def run_surfaces(images_result, info, config):
    """Class map for every kept image. Without labels the rule baseline is used."""
    index, paths = images_result["index"], images_result["paths"]
    kept = [p for p, k in zip(paths, index["kept"]) if k]
    data = training_data(config)
    result = {"maps": {}, "method": None, "evaluation": None}
    if not kept:
        return result, []
    model, files = None, []
    if data is not None:
        x, y, groups, files = data
        if len(np.unique(y)) > 1:
            model = forest(config).fit(x, y)
            result["evaluation"] = evaluate(x, y, groups, config)
    result["method"] = "random forest" if model else "colour rules (unvalidated baseline)"
    recorder = Recorder(config, [*info["inputs"], *kept, *files], {"surfaces": config["surfaces"]})
    run = info["run_id"]
    for path in kept:
        image = load_work_image(path, config)
        segments = superpixels(image, config)
        features = segment_features(image, segments)
        classes = model.predict(features) if model else rule_classes(features, config)
        result["maps"][path.name] = classes[segments].astype(np.uint8)
    colours = ListedColormap([CLASS_COLOURS[n] for n in CLASS_IDS])
    shown = list(result["maps"])[:6]
    fig, axes = plt.subplots(len(shown), 2, figsize=(9, 3.2 * len(shown)), squeeze=False)
    for row, name in zip(axes, shown):
        path = next(p for p in kept if p.name == name)
        row[0].imshow(load_work_image(path, config))
        row[1].imshow(result["maps"][name], cmap=colours, vmin=1, vmax=5, interpolation="nearest")
        row[0].set_title(name, fontsize=8)
        row[1].set_title(result["method"], fontsize=8)
        for ax in row:
            ax.axis("off")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CLASS_COLOURS[n], label=n)
                        for n in CLASS_IDS], loc="lower center", ncol=5, frameon=False, fontsize=8)
    recorder.figure(fig, "figures", run, "surface_classes.png")
    if result["evaluation"]:
        recorder.text(evaluation_text(result["evaluation"], recorder.version),
                      "tables", run, "surface_accuracy.md")
    return result, recorder.written


def label_tool(run_id, file, config):
    """Interactive: point at a superpixel and press w, a, b, v or o. Close to save."""
    import matplotlib
    matplotlib.use("macosx" if matplotlib.get_backend().lower() == "macosx" else "TkAgg", force=True)
    import matplotlib.pyplot as plt

    path = config["paths"]["runs"] / run_id / config["ingest"]["images_dir"] / file
    image = load_work_image(path, config)
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    segments = superpixels(image, config)
    out = config["paths"]["labels"] / config["surfaces"]["labels_file"]
    old = pd.read_csv(out) if out.exists() else None
    chosen = {}
    if old is not None:
        mine = old[(old["run_id"] == run_id) & (old["file"] == file)]
        chosen = dict(zip(mine["segment"], mine["class"]))
    figure, ax = plt.subplots(figsize=(13, 9))
    overlay = mark_boundaries(image, segments)

    def draw():
        shown = overlay.copy()
        for segment, name in chosen.items():
            colour = np.array(matplotlib.colors.to_rgb(CLASS_COLOURS[name]))
            shown[segments == segment] = 0.45 * shown[segments == segment] + 0.55 * colour
        ax.clear()
        ax.imshow(shown)
        ax.set_title("point at a patch and press: w water, a artificial, b bare, v vegetation, "
                     "o other, x remove. Close the window to save.")
        figure.canvas.draw_idle()

    def pressed(event):
        if event.inaxes != ax or event.xdata is None:
            return
        segment = int(segments[int(event.ydata), int(event.xdata)])
        if event.key == "x":
            chosen.pop(segment, None)
        elif event.key in KEYS:
            chosen[segment] = NAMES[KEYS[event.key]]
        else:
            return
        draw()

    figure.canvas.mpl_connect("key_press_event", pressed)
    draw()
    plt.show()
    s = config["surfaces"]
    table = pd.DataFrame([{"run_id": run_id, "file": file, "segment": k, "class": v,
                           "segments": s["segments"], "compactness": s["compactness"]}
                          for k, v in sorted(chosen.items())])
    if old is not None:
        table = pd.concat([old[~((old["run_id"] == run_id) & (old["file"] == file))], table])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    return len(chosen)
