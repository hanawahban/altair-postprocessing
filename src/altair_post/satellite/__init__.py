"""Satellite download and preprocessing."""

from .fetch import download_all, search_all
from .report import write_outputs


def run_satellite(config, refresh=False):
    scenes = search_all(config, refresh=refresh)
    failures = download_all(scenes, config)
    return write_outputs(scenes, failures, config)
