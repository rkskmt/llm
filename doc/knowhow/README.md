# doc/knowhow/: know-how for when the situation comes up

Ordinary deck editing does not need these files. Find the row for your situation and read that file. The rules for editing decks are in [../README.md](../README.md).

## Something does not behave as expected

| Situation | Read |
|---|---|
| a displayed figure has fewer pixels or colors than the code asked for | [tools/README.md](../../tools/README.md) |
| a CSS change does not show | [css.md](css.md), then [stale-cache.md](stale-cache.md) |
| a change to `_metadata.yaml`, the extension's CSS or JavaScript, or a `.qmd` does not appear | [stale-cache.md](stale-cache.md) |
| frozen output looks stale | [tools/README.md](../../tools/README.md) |
| a fresh clone does not build | [build.md](build.md) |

## Before you do or change something

| Before … | Read |
|---|---|
| previewing or building the site | [build.md](build.md) |
| deploying | [deploy.md](deploy.md) |
| changing `environment.yml`, `_quarto.yml`, `_extensions/` or `setup.py` | [build.md](build.md) |
| changing CSS, the theme, JavaScript or `_metadata.yaml` | [css.md](css.md) |
| changing `tools/` (frozen output, seeds, figure limit) | [tools/README.md](../../tools/README.md) |
| changing `tools/refimpl/`, or training a checkpoint again | [refimpl.md](refimpl.md) |
