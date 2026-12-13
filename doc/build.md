# Build

```bash
quarto preview --port 4322   # local dev server (fixed port; ai-lectures uses 4321)
quarto render                # build to _site/
```

## Self-contained, reproducible builds

Same rules as `ai-lectures`: fresh clone + `conda env create -f environment.yml` (on Windows: `python setup.py`, which installs `d2` from its release) + `quarto render` must work. `_extensions/` is committed; every build tool is declared in `environment.yml`.
