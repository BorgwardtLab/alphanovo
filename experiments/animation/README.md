# Overview animation

Renders a short looping GIF that explains AlphaNovo to a general audience, for example in a
social-media post. It simplifies Fig. 1 of the manuscript into three parts shown under the
paper title:

1. **Sequence**: the sequencing model reads a peptide from a mass spectrum. Fragment
   annotation names the b and y ion peaks in the spectrum and marks the bonds that break to
   produce them, and the residues between unmarked bonds are kept as an unordered bag,
   written in brackets.
2. **Expand**: predicted peptides that the reference explains are set aside, and the others
   are appended to the search database.
3. **Search**: an established search engine confirms peptides against the expanded database.

Sequences, reference entries and peak intensities are illustrative. A prediction counts as
explained when a reference stretch equals it after treating I and L as the same residue and
the residues of a bag as unordered; the near-isobaric substitutions of the real check are
not shown.

## Rendering

The folder is its own uv project, separate from the AlphaNovo environment, with
[manim](https://www.manim.community) as the animation engine. Rendering also needs `ffmpeg`,
the [Arimo](https://fonts.google.com/specimen/Arimo) font and Menlo, which ships with macOS.
On macOS, manim's pycairo dependency is built from source and needs `cairo` and `pkg-config`:

```bash
brew install cairo pkg-config ffmpeg
```

From the repository root, render the GIF with

```bash
make -C experiments/animation
```

which writes `outputs/animation/alphanovo_overview.gif`, 720 px square at 15 frames per
second. `SIZE_PX`, `FRAME_RATE` and `MEDIA_DIR` override the size, frame rate and output
directory; give `MEDIA_DIR` as an absolute path:

```bash
make -C experiments/animation SIZE_PX=1080 MEDIA_DIR=/path/to/output
```

The repository README shows a copy of the default render at `assets/alphanovo_overview.gif`;
replace it after re-rendering:

```bash
cp outputs/animation/alphanovo_overview.gif assets/
```

The paper title, step captions, example sequences and colours are constants at the top of
`overview.py`.
