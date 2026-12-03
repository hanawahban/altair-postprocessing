# ALTAIR results dashboard

Shows what the pipeline wrote to `outputs/dashboard/`. It computes no results
itself, and it works with Wi-Fi off.

## Install once

From the repository folder, in the pipeline's environment:

```bash
pip install -r dashboard/requirements.txt
```

## Rebuild and open

```bash
python -m altair_post all --run <run_id>               # rebuild the results
cd dashboard && streamlit run app.py -- --data ../outputs/dashboard
```

Run it from inside `dashboard/` so that the theme and font in `.streamlit/` load.

Keep the Streamlit version pinned: the styling depends on its internal names.
Run it on a laptop; it is not deployed online.

## Layout

| File | Job |
|---|---|
| `app.py` | page setup, navigation, footer |
| `ui.py` | colours, CSS, banner, tables, maps, chart style |
| `data.py` | the only code that reads files |
| `views/` | one file per page |
| `../src/altair_post/contracts.py` | file names, columns and class numbers shared with the pipeline |

## Try it without real photos

```bash
python tests/make_dashboard_fixture.py /tmp/altair_fixture
cd dashboard && streamlit run app.py -- --data /tmp/altair_fixture
```

Every page then says that the data is synthetic.
