"""Radio link: packets received against expected, signal strength, thumbnails."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .outputs import Recorder


def delivery(table, info, radio):
    """Exact only with a packet counter. radio: radio-log table when the main one is the SD log."""
    counter = pd.to_numeric(table["packet_id"], errors="coerce").dropna()
    estimate = None
    if len(table) > 1 and table["t_rel_s"].notna().all():
        median = table["t_rel_s"].diff().median()
        if median > 0:
            estimate = len(table) / (round(table["t_rel_s"].max() / median) + 1)
    result = {"value": None, "reason": "no packet counter", "received": None, "expected": None,
              "estimate_from_interval": None if info["source"] == "sd_log" else estimate}
    if counter.empty:
        return result
    if info["source"] == "sd_log":
        heard = (pd.to_numeric(radio["packet_id"], errors="coerce").dropna()
                 if radio is not None else pd.Series(dtype=float))
        if heard.empty:
            return {**result, "reason": "no radio log with a packet counter"}
        sent = set(counter)
        received, expected = len(sent & set(heard)), len(sent)
    else:
        received, expected = counter.nunique(), int(counter.max() - counter.min() + 1)
    if expected < received:
        return {**result, "reason": "counter is inconsistent"}
    return {**result, "value": received / expected, "received": received,
            "expected": expected, "reason": None}


def delivery_text(result):
    if result["value"] is None:
        return f"not measured ({result['reason']})"
    return (f"{result['received']} of {result['expected']} packets "
            f"({100 * result['value']:.1f}%)")


def run_link(table, info, radio, config):
    result = delivery(table, info, radio)
    signal = radio if radio is not None else table
    recorder = Recorder(config, info["inputs"], {})
    run = info["run_id"]
    have_signal = signal[["rssi", "snr"]].notna().any().any()
    lines = [f"# Radio link: run {run}", "", f"- Code version: {recorder.version}",
             f"- Packet delivery: {delivery_text(result)}"]
    if result["value"] is None and result["estimate_from_interval"] is not None:
        lines.append(f"- ESTIMATE ONLY, from the median interval: about "
                     f"{100 * result['estimate_from_interval']:.0f}%. Not used for scoring.")
    lines += [f"- Signal strength (RSSI, SNR): {'recorded' if have_signal else 'not measured'}",
              f"- Thumbnails received: "
              f"{'not measured (no thumbnails folder)' if info['thumbnail_files'] is None else info['thumbnail_files']}"]
    folder = config["paths"]["runs"] / run
    thumbs = folder / config["ingest"]["thumbnails_dir"]
    images = folder / config["ingest"]["images_dir"]
    pairs = []
    if thumbs.is_dir():
        for path in sorted(p for p in thumbs.iterdir() if p.is_file() and not p.name.startswith(".")):
            original = next(iter(images.glob(f"{path.stem}.*")), None) if images.is_dir() else None
            lines.append(f"- {path.name}: {path.stat().st_size} bytes")
            pairs.append((path, original))
    if pairs:
        fig, axes = plt.subplots(len(pairs[:8]), 2, figsize=(8, 3 * len(pairs[:8])), squeeze=False)
        for row, (thumb, original) in zip(axes, pairs):
            for ax, path, title in zip(row, (thumb, original), ("received", "original")):
                ax.axis("off")
                if path is None:
                    ax.set_title(f"{title}: no matching file", fontsize=8)
                    continue
                picture = plt.imread(path)
                ax.imshow(picture)
                ax.set_title(f"{title}: {path.name} {picture.shape[1]}x{picture.shape[0]}", fontsize=8)
        recorder.figure(fig, "figures", run, "thumbnails.png")
    if have_signal and table["height_m"].notna().any() and signal is table:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
        for ax, column, label in zip(axes, ["rssi", "snr"], ["RSSI (dBm)", "SNR (dB)"]):
            ax.plot(table[column], table["height_m"], "o", color="#0072b2", markersize=3)
            ax.set_xlabel(label)
        axes[0].set_ylabel("height (m)")
        recorder.figure(fig, "figures", run, "signal_height.png")
    recorder.text("\n".join(lines) + "\n", "tables", run, "link.md")
    return result, recorder.written
