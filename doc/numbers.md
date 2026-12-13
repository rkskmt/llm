# Numbers and results in slide text

Course-specific additions:

- **Do not copy the output into the prose, and never state running times** (same rule as ai-lectures). The printed output and the figure already show the numbers and samples; prose that repeats them only creates text to re-check whenever the output changes. Write only what the output cannot say: the property it shows, or a prediction made before running. Running times (「約20分」「このPCで」「数秒」) depend on the machine: never write them.
- **Numbers are mostly unnecessary** (same rule as ai-lectures' `doc/slide-tone-rules.md`). Do not use a count for emphasis (「1つの」「3本だけで」「たった2つ」). Write a number only when the number itself is the content (「語彙は75文字」「4部品を決まった順に組む」).
- **Every numeric or behavioral claim in an observation callout must come from a measured run** of the reference implementation (`tools/refimpl/`). Measured facts live in [doc/course-arc.md](course-arc.md) §実測ログ. Re-measure before changing model sizes in a deck.
