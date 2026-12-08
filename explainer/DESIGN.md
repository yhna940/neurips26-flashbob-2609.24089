# Explainer design notes

## Revision, 2026-12-07: dark theme and Manim figures

At the author's request the page moved to a 3Blue1Brown-style dark look, and the explanatory figures became Manim videos:

- Surface `#1c1c1c`, panels `#262626`, ink `#ececec`, graphite `#a3a3a3`, rules `#404040`.
- Methods: math `#d97706`, hvp-m `#8b5cf6`, hvp-s `#ec4899`, flashbob `#0d9488`. `validate_palette.py --mode dark --surface #1c1c1c --pairs all` passes; the flashbob/hvp-s pair is a CVD WARN (ΔE 6.9), legal because every series is labelled.
- The mechanism animation and a new "why two numbers" figure are Manim scenes (`figures.py`), rendered to `media/` and shown as muted looping videos with controls. They play only while on screen, and never on their own under reduced motion. The hero squares and the charts stay interactive SVG, recoloured.
- This supersedes the token values below and the decision to keep the light grey background.

## Brief

- **Subject**: exact second derivatives through softmax attention, and the GPU memory wall that the naive method hits.
- **Audience**: ML researchers and engineers, plus hackathon judges. They know attention but not backward-over-backward.
- **Primary job**: in ten seconds, show that the PyTorch reference needs memory that grows with N², hits the 80 GB A100 at N=8,192, and that FlashBoB stays nearly flat. Then show what the reproduction confirmed, and the one surprise.

## Plan (first pass)

- **Color**:
  - plate `#EEF1F4` is the background, a cool instrument grey.
  - ink `#17202B` is for text.
  - graphite `#586473` is for secondary text and axes.
  - matrix `#B0245C` marks the N × N tensors and PyTorch math.
  - flashbob `#00897B` marks FlashBoB.
  - hvp-m `#6A5FB5` and hvp-s `#C07A12` are the other two baselines, used in charts only.
  - The four series colors pass `validate_palette.js` (light, surface `#EEF1F4`).
- **Type**:
  - Schibsted Grotesk sets headings, the UI, and every number, with tabular figures.
  - Newsreader sets the body prose, a serif with generous leading.
  - Monospace appears only inside code blocks.
- **Layout**: one left-aligned reading column (about 64ch). Figures break out to the full content width (1,120 px) and share the column's left edge.

```
FlashBoB, reproduced                              Paper  Code  Kernel
Second derivatives through attention,
without the N × N matrix.
lede (serif, 2-3 lines)

+---- 80 GB of A100 memory ----+   +---- 80 GB of A100 memory ----+
|                              |   |                              |
|  [N×N grid square grows]     |   |  [small teal square]         |
+------------------------------+   +------------------------------+
PyTorch math SDPA                  FlashBoB
peak memory, time per step         peak memory, time per step
[Replay]  Sequence length N ----o---------- (8 measured stops)

Why the second backward is hard       (prose + 3-step chain)
How FlashBoB avoids it                (tile animation, math | FlashBoB)
What the reproduction found           (latency chart, ratio-to-paper chart)
Use it                                (get_local_kernel snippet)
Limits and credits
```

- **Principles**:
  - The memory box is drawn to scale. Square area equals measured peak memory as a share of the A100's 81,920 MiB. Nothing in the hero is decorative.
  - Every number comes from `data.js`, which `build_data.py` generates from the result JSON.
  - There is one orchestrated motion moment: the hero plays through the lengths once on load. Other motion only answers clicks.

## Review against the brief (second pass)

- The first instinct for the hero was a big speedup number ("24x") with a small label. That is the default template, and it hides the actual story, memory growth. **Changed** to the memory-to-scale squares.
- A dark background with a bright accent was considered for the "GPU" feel. It is a listed default. **Kept** the light instrument grey, which also prints and screenshots well for the GIF.
- Section headings are plain sentence-case questions and statements, with no eyebrow labels and no numbering. Only the mechanism animation is a real sequence, so only it gets step captions.
- Cards are not used. Each section is prose plus at most one figure.
- The one bold element is the overflowing magenta square at N=8,192. Everything else stays quiet.

## Notes for the FuseLSE page

Reuse the layout, type, and plate/ink/graphite. Give FuseLSE its own hero metaphor: HBM reads by a nine-kernel chain versus one pass. Use its own accent pair so the two pages are siblings, not copies.

## Revision, 2026-12-08: interaction, math, and layout

- The Manim clips lost the browser's controls, which covered the captions burned into the bottom of each video; a click on the video, or the button under it, plays or pauses.
- Formulas are typeset with a local copy of KaTeX (`vendor/katex/`), so the page still loads nothing but fonts from the network.
- A verdict strip under the hero gives the verdict and its key numbers before the explanation starts.
- On wide screens a figure keeps the 52rem chart width and puts its caption in the column beside it, instead of leaving the right third of the page empty.
- The hero opens at N = 4,096 instead of animating from N = 256, where both squares are nearly empty; "Grow N from 256" plays the sweep.
- A stepper walks the two passes one program at a time, following `_row_pass_kernel` and `_col_pass_kernel` in `square.py`: the row pass writes α, E, and D at the end of each row, and the column pass reads them back. The prose now says the row pass also stores D.
- A small chart compares the paper's SDPA math reference with the released benchmark's hand-written BF16 one, by time or memory.
