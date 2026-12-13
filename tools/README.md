# tools/

## `freeze_cells.py`: frozen output

- **Rendering never trains or samples.** A cell that trains, samples, or draws from a model trained in the deck is shown to the student as `#| eval: false` with `#| label: frz-<name>`; a hidden cell marked `# frozen display` after it prints the saved text, and a saved figure is placed after it as an image. `python tools/freeze_cells.py <deck>.qmd --write` (without `--write` it saves nothing and lists what would change) runs the deck's cells once in slide order, as a student copying the slides would, and writes `data/runs/frozen/<deck>.json` (printed text), `<deck>-frz-<name>-<n>.png` (figures) and `<deck>.npz` (arrays listed in the tool). Rerun it for a deck when a frozen cell or a cell before it changes, then check the slide text against the new output. Reason: a deploy renders the changed decks, and training at render made one deck take a minute.
- Seeds: a frozen cell still sets an explicit seed (`torch.manual_seed`, `np.random.seed`, or `random.seed`) in that cell, never once at the top of the deck: the seed lets the student's own run reproduce the slide, and random calls added in other cells cannot shift it. Seeds are taught content too (a Tweak changes one to show what moves).

## `fig_cap.py`: the limit on displayed figures

- **Displayed figures are limited to 1920x1080 and 256 colors by `tools/fig_cap.py`.** Pixels beyond Full HD only add weight. matplotlib sets a size only through `figsize` x dpi, so the module replaces its PNG output and redraws a figure that is over the limit at a lower dpi (shrinking a finished PNG blurs it and makes the file larger). It loads at kernel start through `_environment` (`IPYTHONDIR=.ipython`) and `.ipython/profile_default/startup/`; decks need no code for it. `tools/freeze_cells.py` saves through the same limit and keeps the pixel size of an image that already exists, so a rerun does not change the slide.
