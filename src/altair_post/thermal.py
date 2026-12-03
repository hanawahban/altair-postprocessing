"""Thermal frames (MLX90640). Optional: a run without them is perfectly valid."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .outputs import Recorder


def read_frame(path, shape):
    """A frame as .npy or as text with rows x columns numbers; None if unreadable."""
    try:
        if path.suffix.lower() == ".npy":
            values = np.load(path, allow_pickle=False).astype(float)
        else:
            text = path.read_text().replace(",", " ").split()
            values = np.array([float(v) for v in text])
        return values.reshape(shape)
    except (ValueError, OSError, UnicodeDecodeError):
        return None


def mask_bad(frame, settings):
    low, high = settings["valid_range_c"]
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(frame) & (frame >= low) & (frame <= high), frame, np.nan)


def run_thermal(info, config):
    folder = config["paths"]["runs"] / info["run_id"] / config["ingest"]["thermal_dir"]
    if info["thermal_files"] is None:
        return {"valid_frames": None, "reason": "no thermal data in this run"}, []
    settings = config["thermal"]
    paths = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))
    good, rejected = [], []
    for path in paths:
        frame = read_frame(path, settings["shape"])
        if frame is None:
            rejected.append((path.name, "unreadable or wrong size"))
            continue
        frame = mask_bad(frame, settings)
        if np.isfinite(frame).mean() < settings["min_valid_fraction"]:
            rejected.append((path.name, "too many bad pixels"))
        else:
            good.append((path, frame))
    recorder = Recorder(config, [*info["inputs"], *paths], {"thermal": settings})
    run = info["run_id"]
    if good:
        shown = good[:12]
        columns = min(4, len(shown))
        rows = -(-len(shown) // columns)
        low = min(np.nanmin(f) for _, f in shown)
        high = max(np.nanmax(f) for _, f in shown)
        fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 2.6 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (path, frame) in zip(axes.flat, shown):
            image = ax.imshow(frame, cmap="cividis", vmin=low, vmax=high)
            ax.set_title(path.name, fontsize=8)
        fig.colorbar(image, ax=axes, label="apparent temperature (°C)")
        fig.suptitle(f"Run {run}: thermal frames, emissivity {settings['emissivity']} assumed")
        recorder.figure(fig, "figures", run, "thermal.png")
    lines = [f"# Thermal: run {run}", "", f"- Code version: {recorder.version}",
             f"- Frames found: {len(paths)}; valid: {len(good)}",
             f"- Emissivity {settings['emissivity']} is an assumption; values are apparent "
             "temperatures. Describe broad contrasts only.", ""]
    lines += [f"- rejected {name}: {why}" for name, why in rejected]
    recorder.text("\n".join(lines) + "\n", "tables", run, "thermal.md")
    return {"valid_frames": len(good), "reason": None}, recorder.written
