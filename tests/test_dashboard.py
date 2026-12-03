"""Every dashboard page, with a full SYNTHETIC export, nothing, and a file missing."""

import json
import sys

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from conftest import ROOT  # noqa: E402
from make_dashboard_fixture import make_fixture  # noqa: E402

PAGES = ["views/summary.py", "views/reclamation.py", "views/drop.py", "views/compare.py"]


def run(monkeypatch, folder, page):
    monkeypatch.setattr(sys, "argv", ["app.py", "--data", str(folder)])
    monkeypatch.syspath_prepend(str(ROOT / "dashboard"))
    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60)
    app.run()
    if page != PAGES[0]:
        app.switch_page(page).run()
    assert not app.exception, app.exception
    return app


def text(app):
    return " ".join(str(e.value) for kind in (app.markdown, app.error, app.title) for e in kind)


@pytest.mark.parametrize("page", PAGES)
def test_full_synthetic_export(monkeypatch, tmp_path, page):
    app = run(monkeypatch, make_fixture(tmp_path / "full"), page)
    assert "Synthetic test data" in text(app)
    assert "Not produced yet" not in text(app)


@pytest.mark.parametrize("page", PAGES)
def test_empty_folder(monkeypatch, tmp_path, page):
    app = run(monkeypatch, tmp_path, page)
    assert "pipeline has not been run" in text(app)


@pytest.mark.parametrize("page,missing", [
    (PAGES[0], "change_matrix.csv"), (PAGES[1], "area_timeseries.csv"),
    (PAGES[2], "flight.json"), (PAGES[3], "scales/index.json")])
def test_one_file_missing(monkeypatch, tmp_path, page, missing):
    folder = make_fixture(tmp_path / "part")
    (folder / missing).unlink()
    run(monkeypatch, folder, page)


def test_chart_times_are_readable(monkeypatch, tmp_path):
    folder = make_fixture(tmp_path / "times")
    monkeypatch.setattr(sys, "argv", ["app.py", "--data", str(folder)])
    monkeypatch.syspath_prepend(str(ROOT / "dashboard"))
    import data
    assert data.telemetry()["clock"].notna().all()


def test_wrong_column_is_named(monkeypatch, tmp_path):
    folder = make_fixture(tmp_path / "bad")
    (folder / "scorecard.csv").write_text("id,criterion\nS1,x\n")
    assert "scorecard.csv is missing the column" in text(run(monkeypatch, folder, PAGES[0]))


def test_wrong_schema_version(monkeypatch, tmp_path):
    folder = make_fixture(tmp_path / "old")
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["schema_version"] = "0.1"
    (folder / "manifest.json").write_text(json.dumps(manifest))
    assert "schema version" in text(run(monkeypatch, folder, PAGES[0]))
