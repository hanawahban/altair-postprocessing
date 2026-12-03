"""Small helpers so that every output gets its provenance file."""

import json
import math

from .provenance import git_commit, write_meta


class Recorder:
    """Saves outputs and writes <file>.meta.json beside each one."""

    def __init__(self, config, inputs, parameters):
        self.config, self.inputs, self.parameters = config, list(inputs), parameters
        self.version = git_commit(config["_root"])
        self.written = []

    def path(self, kind, *parts):
        path = self.config["paths"][kind].joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def done(self, path, extra=()):
        write_meta(path, [*self.inputs, *extra], self.parameters, self.config)
        self.written.append(path)
        return path

    def table(self, frame, kind, *parts):
        path = self.path(kind, *parts)
        frame.to_csv(path, index=False, float_format="%.4f")
        return self.done(path)

    def text(self, text, kind, *parts):
        path = self.path(kind, *parts)
        path.write_text(text)
        return self.done(path)

    def json(self, data, kind, *parts):
        return self.text(json.dumps(clean(data), indent=2) + "\n", kind, *parts)

    def figure(self, fig, kind, *parts, dpi=130):
        import matplotlib.pyplot as plt

        path = self.path(kind, *parts)
        fig.text(0.99, 0.004, f"code {self.version}", ha="right", fontsize=7, color="#52514e")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return self.done(path)


def clean(value):
    """Make numpy values and NaN safe for JSON (NaN becomes null, never zero)."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "item") and getattr(value, "ndim", 1) == 0:
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def markdown_table(frame, digits=1):
    def show(v):
        if isinstance(v, float):
            return "not measured" if math.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |",
             "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(show(v) for v in row) + " |"
              for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines)
