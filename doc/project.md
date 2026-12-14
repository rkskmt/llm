# Project

## Project Overview

Quarto-based lecture website ("LLM Lectures"). Sequel to the [ai-lectures](https://github.com/rkskmt/ai-lectures) course: students who built an MNIST classifier from scratch now build a small GPT from scratch. Slide decks in Japanese.

**Read [doc/course-arc.md](course-arc.md) before writing or restructuring any lecture** — it holds the course-wide narrative (the opening passages of lm-introduction, the two halves of the course, per-lecture specs) and the list of measured facts every observation callout must be based on.

## Tech Stack

Identical to `ai-lectures`: Quarto website, vendored **cleanslidekit-revealjs** extension, Python 3 via Jupyter kernel, MathJax, **D2** diagrams, Quarto's built-in lightbox (no extension). Conda env is `llm` (`environment.yml`; same packages as `ai-lectures`).
