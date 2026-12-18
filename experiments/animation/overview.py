"""Animated overview of the three AlphaNovo phases for a general audience.

The scene simplifies Fig. 1 of the manuscript. The sequencing model reads a peptide from a
spectrum, fragment annotation leaves residues without ordering evidence as an unordered bag,
peptides that the reference cannot explain are appended to the search database, and an
established search engine confirms them. Sequences, reference entries and peak intensities
are illustrative; fragment m/z values are singly charged b and y ions of the example peptide.
A prediction counts as explained here when a reference stretch equals it after treating I and
L as the same residue and its unresolved residues as an unordered bag; the near-isobaric
substitutions of the real check are not shown.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import manimpango
from manim import (
    BOLD,
    DOWN,
    ITALIC,
    LEFT,
    NORMAL,
    ORIGIN,
    PI,
    RIGHT,
    UP,
    WHITE,
    Animation,
    Arrow,
    Circle,
    Create,
    DashedLine,
    DashedVMobject,
    FadeIn,
    FadeOut,
    GrowArrow,
    Line,
    ManimColor,
    MarkupText,
    Rectangle,
    ReplacementTransform,
    RoundedRectangle,
    Scene,
    SurroundingRectangle,
    Text,
    Transform,
    TransformFromCopy,
    VGroup,
    VMobject,
    config,
    there_and_back,
)
from manim.typing import Point3DLike

# All coordinates below assume a square frame eight units wide; render at a square resolution.
config.frame_width = 8
config.frame_height = 8

SANS_FONT = "Arimo"
MONO_FONT = "Menlo"

INK = ManimColor("#3a3f45")
MUTED = ManimColor("#6b7380")
OUTLINE = ManimColor("#9aa1ab")
INACTIVE = ManimColor("#c9ced5")
NEUTRAL_FILL = ManimColor("#eef0f3")
MODEL_FILL = ManimColor("#e4edf6")
MODEL_OUTLINE = ManimColor("#86a9c8")
MATCH_FILL = ManimColor("#cfdfef")
NOVEL = ManimColor("#1f7a6d")
NOVEL_FILL = ManimColor("#e1f0ec")
EQUIVALENT = ManimColor("#7b5ea7")
B_ION_COLOR = ManimColor("#3682ba")
Y_ION_COLOR = ManimColor("#ee6445")

STROKE_WIDTH = 2.5

PAPER_TITLE = ("Revealing the hidden proteome", "with AlphaNovo")
STEPS = (
    ("Sequence", "Read peptides directly from mass spectra"),
    ("Expand", "Add peptides the reference cannot explain"),
    ("Search", "Confirm them with established search engines"),
)


@dataclass(frozen=True)
class Prediction:
    """Predicted peptide; the unresolved residues lack fragment evidence for their order."""

    sequence: str
    unresolved: range | None = None

    @property
    def notation(self) -> str:
        """Sequence with the unresolved residues as a sorted bag in brackets."""
        if self.unresolved is None:
            return self.sequence
        start, stop = self.unresolved.start, self.unresolved.stop
        return f"{self.sequence[:start]}[{''.join(sorted(self.sequence[start:stop]))}]{self.sequence[stop:]}"

    def notation_indices(self, positions: Iterable[int]) -> list[int]:
        """Map residue positions to characters of the notation; a bag residue selects the whole bag."""
        bag = self.unresolved
        if bag is None:
            return sorted(positions)
        indices = set()
        for position in positions:
            if position in bag:
                indices.update(range(bag.start, bag.stop + 2))
            else:
                indices.add(position + 2 if position >= bag.stop else position)
        return sorted(indices)


@dataclass(frozen=True)
class Explanation:
    """Reference stretch that explains a prediction."""

    entry_index: int
    start: int
    stretch: str


EXAMPLE = Prediction("GKTINAR", range(2, 5))
# Fragment pairs (b ion, y ion) of the example peptide by the bond that breaks, each as
# (m/z, relative intensity). Bonds 3 and 4 yield no fragments, which leaves the order of
# residues 3 to 5 unresolved.
FRAGMENT_PAIRS = {
    1: ((58.03, 0.25), (702.43, 0.50)),
    2: ((186.12, 0.60), (574.33, 0.80)),
    5: ((514.30, 0.40), (246.16, 0.70)),
    6: ((585.34, 0.35), (175.12, 1.00)),
}
# Peaks without a b or y assignment. Apart from the lysine and arginine ion at 129.10, they match no
# fragment of the example peptide, so none of them hints at the order of the unresolved residues.
UNASSIGNED_PEAKS = (
    (113.06, 0.12),
    (129.10, 0.26),
    (218.12, 0.10),
    (322.19, 0.14),
    (431.25, 0.09),
    (543.30, 0.12),
    (640.38, 0.10),
    (668.40, 0.16),
)
MZ_MAX = 780.0

REFERENCE_ENTRIES = ("MKWVTFISLLRFD…", "PDLSALDVEKVQN…")
PREDICTIONS = (Prediction("MKWFTVISLLR", range(3, 6)), EXAMPLE, Prediction("PDISALDVEK"), Prediction("SPDLVNK"))


def canonical(residues: str, unresolved: range | None) -> str:
    """Collapse the equivalences under which a reference stretch explains a prediction."""
    letters = list(residues.replace("I", "L"))
    if unresolved is not None:
        letters[unresolved.start : unresolved.stop] = sorted(letters[unresolved.start : unresolved.stop])
    return "".join(letters)


def explain(prediction: Prediction) -> Explanation | None:
    """Find a reference stretch that explains the prediction, if there is one."""
    length = len(prediction.sequence)
    target = canonical(prediction.sequence, prediction.unresolved)
    for entry_index, entry in enumerate(REFERENCE_ENTRIES):
        for start in range(len(entry) - length + 1):
            stretch = entry[start : start + length]
            if canonical(stretch, prediction.unresolved) == target:
                return Explanation(entry_index, start, stretch)
    return None


EXPLANATIONS = tuple(explain(prediction) for prediction in PREDICTIONS)


def equivalent_residues(prediction: Prediction, stretch: str) -> tuple[list[int], str | None]:
    """Residue positions that match an explaining stretch only by equivalence, and the reason to show."""
    differing = [
        position
        for position, (predicted, reference) in enumerate(zip(prediction.sequence, stretch, strict=True))
        if predicted != reference
    ]
    if not differing:
        return [], None
    bag = prediction.unresolved
    if bag is not None and any(position in bag for position in differing):
        return list(bag), "Unresolved residues match in any order"
    return differing, "I and L have the same mass"


@dataclass(frozen=True)
class WrittenPeptide:
    """Mobjects of the sequenced example peptide that carry over into the next part."""

    boxes: VGroup
    letters: VGroup
    bag: VGroup


def novel_peptides() -> list[str]:
    return [p.sequence for p, explanation in zip(PREDICTIONS, EXPLANATIONS, strict=True) if explanation is None]


def reference_peptides() -> list[str]:
    return [explanation.stretch for explanation in EXPLANATIONS if explanation is not None]


def sans(content: str, font_size: float, color: ManimColor = INK, weight: str = NORMAL, slant: str = NORMAL) -> Text:
    return Text(content, font=SANS_FONT, font_size=font_size, color=color, weight=weight, slant=slant)


def mono(content: str, font_size: float, color: ManimColor = INK) -> Text:
    return Text(content, font=MONO_FONT, font_size=font_size, color=color)


def rounded_box(width: float, height: float, fill: ManimColor, outline: ManimColor) -> RoundedRectangle:
    return RoundedRectangle(
        corner_radius=0.12,
        width=width,
        height=height,
        stroke_color=outline,
        stroke_width=STROKE_WIDTH,
        fill_color=fill,
        fill_opacity=1,
    )


def labelled_box(label: VMobject, width: float, height: float, fill: ManimColor, outline: ManimColor) -> VGroup:
    box = rounded_box(width, height, fill, outline)
    return VGroup(box, label.move_to(box))


def flow_arrow(start: Point3DLike, end: Point3DLike) -> Arrow:
    return Arrow(
        start,
        end,
        buff=0,
        color=INK,
        stroke_width=3,
        tip_length=0.16,
        max_tip_length_to_length_ratio=0.6,
        max_stroke_width_to_length_ratio=20,
    )


def check_mark(color: ManimColor) -> VMobject:
    mark = VMobject(stroke_color=color, stroke_width=4)
    return mark.set_points_as_corners([LEFT * 0.1, DOWN * 0.09 + LEFT * 0.02, UP * 0.11 + RIGHT * 0.13])


def pulse(mobject: VMobject) -> Animation:
    return mobject.animate(rate_func=there_and_back).scale(1.06)


def ion_name(series: str, index: int, color: ManimColor) -> MarkupText:
    return MarkupText(f"{series}<sub>{index}</sub>", font=SANS_FONT, font_size=22, color=color)


def fragment_mark(series: str, index: int, color: ManimColor, corner: Point3DLike, flag: Point3DLike) -> VGroup:
    """Build a fragment flag with its ion name, attached to a peptide bond at the corner of a residue tile."""
    edge = UP if series == "b" else DOWN
    tick = VMobject(stroke_color=color, stroke_width=STROKE_WIDTH)
    tick.set_points_as_corners([corner + edge * 0.16 + flag * 0.2, corner + edge * 0.16, corner + edge * 0.03])
    return VGroup(tick, ion_name(series, index, color).next_to(tick, edge, buff=0.05))


def fragment_marks(tiles: VGroup, bond: int) -> VGroup:
    """Mark the bond after a residue with the b ion on its N-terminal side and the y ion on its C-terminal side."""
    before, after = tiles[bond - 1], tiles[bond]
    return VGroup(
        fragment_mark("b", bond, B_ION_COLOR, (before.get_corner(UP + RIGHT) + after.get_corner(UP + LEFT)) / 2, LEFT),
        fragment_mark(
            "y",
            len(tiles) - bond,
            Y_ION_COLOR,
            (before.get_corner(DOWN + RIGHT) + after.get_corner(DOWN + LEFT)) / 2,
            RIGHT,
        ),
    )


def residue_tiles(sequence: str) -> VGroup:
    """Build one (box, letter) pair per residue."""
    tiles = VGroup(*(VGroup(rounded_box(0.88, 0.88, WHITE, INK), mono(residue, 44)) for residue in sequence))
    return tiles.arrange(RIGHT, buff=0.1)


def step_caption(index: int) -> VGroup:
    title, sentence = STEPS[index]
    badge = Circle(radius=0.23, stroke_width=0, fill_color=INK, fill_opacity=1)
    number = sans(str(index + 1), 22, WHITE, weight=BOLD).move_to(badge)
    name = sans(title, 28, weight=BOLD).next_to(badge, RIGHT, buff=0.16)
    # Anchor on the capital so that descenders do not move the baseline between steps.
    name.shift(UP * (badge.get_y() - name[0].get_y()))
    heading = VGroup(badge, number, name).set_x(0)
    heading.shift(DOWN * (2.98 + badge.get_y()))
    return VGroup(heading, sans(sentence, 24).move_to(DOWN * 3.52))


def paper_title() -> VGroup:
    lines = VGroup(*(sans(line, 30, weight=BOLD) for line in PAPER_TITLE))
    return lines.arrange(DOWN, buff=0.14).move_to(UP * 3.22)


def progress_bars() -> VGroup:
    """Build one segment per step below the title, the first one marked as active."""
    bars = VGroup(*(Rectangle(width=2.3, height=0.06, stroke_width=0, fill_opacity=1) for _ in STEPS))
    bars.set_fill(INACTIVE)
    bars[0].set_fill(INK)
    return bars.arrange(RIGHT, buff=0.1).move_to(UP * 2.55)


class Spectrum(VGroup):
    """Stick spectrum of the example peptide; fragment peaks are addressable by the bond that breaks."""

    def __init__(self, width: float, height: float, stroke_width: float, *, labelled: bool) -> None:
        super().__init__()

        def sticks(peaks: tuple[tuple[float, float], ...]) -> VGroup:
            bases = [RIGHT * width * mz / MZ_MAX for mz, _ in peaks]
            tops = [base + UP * height * intensity for base, (_, intensity) in zip(bases, peaks, strict=True)]
            return VGroup(
                *(Line(base, top, color=INK, stroke_width=stroke_width) for base, top in zip(bases, tops, strict=True))
            )

        unassigned = sticks(UNASSIGNED_PEAKS)
        self.fragment_peaks = {bond: sticks(pair) for bond, pair in FRAGMENT_PAIRS.items()}
        self.sticks = [*unassigned, *(stick for pair in self.fragment_peaks.values() for stick in pair)]
        axis = Line(ORIGIN, RIGHT * width, color=INK, stroke_width=stroke_width)
        self.add(unassigned, *self.fragment_peaks.values(), axis)
        if labelled:
            self.add(sans("m/z", 20, MUTED, slant=ITALIC).next_to(axis, DOWN, buff=0.12).align_to(axis, RIGHT))

    def ion_names(self, bond: int) -> VGroup:
        """Name the b and y peaks of a bond in their ion colours."""
        b_peak, y_peak = self.fragment_peaks[bond]
        return VGroup(
            self._name_peak(ion_name("b", bond, B_ION_COLOR), b_peak),
            self._name_peak(ion_name("y", len(EXAMPLE.sequence) - bond, Y_ION_COLOR), y_peak),
        )

    def _name_peak(self, name: MarkupText, peak: Line) -> MarkupText:
        """Place a name above a peak's tip, or beside it, away from a taller neighbour that the name would cover."""
        tip = peak.get_end()
        reach = name.width / 2 + 0.04
        taller = [stick for stick in self.sticks if stick.get_end()[1] > tip[1] and abs(stick.get_x() - tip[0]) < reach]
        if not taller:
            return name.next_to(tip, UP, buff=0.06)
        nearest = min(taller, key=lambda stick: abs(stick.get_x() - tip[0]))
        return name.next_to(tip, RIGHT if nearest.get_x() < tip[0] else LEFT, buff=0.06)


class Chip(VGroup):
    """Peptide sequence in a rounded box, left-aligned so that stacked chips read as a list."""

    def __init__(self, sequence: str, width: float, height: float, font_size: float) -> None:
        super().__init__()
        self.box = rounded_box(width, height, WHITE, OUTLINE)
        self.label = mono(sequence, font_size).move_to(self.box).align_to(self.box, LEFT).shift(RIGHT * 0.22)
        self.add(self.box, self.label)

    def restyle(self, text: ManimColor, fill: ManimColor, outline: ManimColor) -> list[Animation]:
        return [self.box.animate.set_fill(fill).set_stroke(outline), self.label.animate.set_color(text)]


class Database:
    """Mobjects of the sequence database sheet, before and after candidates are appended."""

    def __init__(self) -> None:
        self.expanded_sheet = rounded_box(3.5, 3.9, WHITE, OUTLINE).move_to(RIGHT * 1.8 + UP * 0.23)
        self.sheet = rounded_box(3.5, 2.1, WHITE, OUTLINE).align_to(self.expanded_sheet, UP + LEFT)
        # Match highlights sit between the sheet and its text.
        self.sheet.set_z_index(-2)
        self.expanded_sheet.set_z_index(-2)
        self.margin_left = self.expanded_sheet.get_left() + RIGHT * 0.3

        self.title = self._place(sans("reference database", 22, weight=BOLD), 0.4)
        self.expanded_title = self._place(sans("expanded database", 22, weight=BOLD), 0.4)
        self.entries = VGroup(*(mono(entry, 24) for entry in REFERENCE_ENTRIES))
        for entry, depth in zip(self.entries, (0.92, 1.38), strict=True):
            self._place(entry, depth)
        self.more = self._place(mono("…", 24, MUTED), 1.76)
        self.divider = DashedLine(ORIGIN, RIGHT * 2.9, dash_length=0.1, color=NOVEL, stroke_width=STROKE_WIDTH)
        self._place(self.divider, 2.1)
        self.heading = self._place(sans("+ new candidates", 22, NOVEL, weight=BOLD), 2.55)
        self.additions = VGroup(*(mono(peptide, 24, NOVEL) for peptide in novel_peptides()))
        for addition, depth in zip(self.additions, (3.06, 3.52), strict=True):
            self._place(addition, depth)

    def _place(self, mobject: VMobject, depth: float) -> VMobject:
        """Left-align a row on the sheet margin at a depth below the sheet's top edge."""
        mobject.align_to(self.margin_left, LEFT)
        return mobject.set_y(self.expanded_sheet.get_top()[1] - depth)

    @property
    def reference_view(self) -> VGroup:
        return VGroup(self.sheet, self.title, self.entries, self.more)

    @property
    def expanded_view(self) -> VGroup:
        rows = (self.expanded_title, self.entries, self.more, self.divider, self.heading, self.additions)
        return VGroup(self.sheet, *rows)

    def open_expansion(self) -> list[Animation]:
        return [
            Transform(self.sheet, self.expanded_sheet),
            FadeOut(self.title),
            FadeIn(self.expanded_title),
            Create(self.divider),
            FadeIn(self.heading),
        ]


def identified_column(
    title: Text, peptides: list[str], text: ManimColor, fill: ManimColor, outline: ManimColor
) -> VGroup:
    """Build a titled list of confirmed peptides, each with a check mark."""
    rows = VGroup()
    for peptide in peptides:
        chip = Chip(peptide, width=3.3, height=0.5, font_size=24)
        chip.box.set_fill(fill).set_stroke(outline)
        chip.label.set_color(text)
        rows.add(VGroup(chip, check_mark(text).move_to(chip.box.get_right() + LEFT * 0.32)))
    rows.arrange(DOWN, buff=0.1)
    return VGroup(title.next_to(rows, UP, buff=0.18).align_to(rows, LEFT), rows)


class Overview(Scene):
    """Looping overview in three parts: sequence, expand, search."""

    def construct(self) -> None:
        missing_fonts = {SANS_FONT, MONO_FONT} - set(manimpango.list_fonts())
        if missing_fonts:
            # Pango substitutes missing fonts silently, which breaks the measured layout.
            raise RuntimeError(f"Install the fonts {sorted(missing_fonts)} before rendering.")
        self.camera.background_color = WHITE

        self.progress = progress_bars()
        self.caption = step_caption(0)
        spectrum = self.input_spectrum()
        self.add(paper_title(), self.progress, self.caption, spectrum)

        written, sequencing_stage = self.sequence(spectrum)
        database, predictions = self.expand(written, sequencing_stage)
        search_stage = self.search(database, predictions)
        # End on the opening frame so that the loop restarts without a jump.
        self.play(FadeOut(search_stage), FadeIn(self.input_spectrum()), *self.enter_step(0), run_time=1.0)

    @staticmethod
    def input_spectrum() -> Spectrum:
        """Spectrum with its axis centred at a fixed height, leaving room below the progress bar for ion names."""
        return Spectrum(width=6.4, height=1.1, stroke_width=3, labelled=True).shift(LEFT * 3.2 + UP * 0.94)

    def enter_step(self, index: int) -> list[Animation]:
        """Swap the caption and move the progress marker to a step."""
        previous = self.caption
        self.caption = step_caption(index)
        marker = [
            bar.animate.set_fill(INK if position == index else INACTIVE) for position, bar in enumerate(self.progress)
        ]
        return [FadeOut(previous, shift=UP * 0.15), FadeIn(self.caption, shift=UP * 0.15), *marker]

    def sequence(self, spectrum: Spectrum) -> tuple[WrittenPeptide, VGroup]:
        """Write the example peptide, annotate its fragments and collect the unresolved residues."""
        to_model = flow_arrow(UP * 0.74, UP * 0.44)
        model = labelled_box(sans("sequencing model", 26), 3.6, 0.8, MODEL_FILL, MODEL_OUTLINE).move_to(UP * 0.04)
        to_peptide = flow_arrow(DOWN * 0.42, DOWN * 0.91)
        tiles = residue_tiles(EXAMPLE.sequence).move_to(DOWN * 1.43)

        self.wait(0.5)
        self.play(GrowArrow(to_model), FadeIn(model, shift=DOWN * 0.15), run_time=0.9)
        self.play(GrowArrow(to_peptide), run_time=0.4)
        for tile in tiles:
            self.play(FadeIn(tile, shift=UP * 0.12), run_time=0.4)
        self.wait(0.4)
        marks, peak_names = self.annotate_fragments(spectrum, tiles)
        self.wait(0.4)
        written = self.collect_bag(tiles, marks)
        self.wait(1.6)
        return written, VGroup(spectrum, peak_names, to_model, model, to_peptide, marks)

    def annotate_fragments(self, spectrum: Spectrum, tiles: VGroup) -> tuple[VGroup, VGroup]:
        """Mark each bond that has fragment evidence on the peptide, and colour and name its peaks in the spectrum."""
        marks, peak_names = VGroup(), VGroup()
        for bond, (b_peak, y_peak) in spectrum.fragment_peaks.items():
            b_mark, y_mark = fragment_marks(tiles, bond)
            names = spectrum.ion_names(bond)
            self.play(
                *(Create(tick) for tick, _ in (b_mark, y_mark)),
                *(FadeIn(name) for _, name in (b_mark, y_mark)),
                b_peak.animate.set_color(B_ION_COLOR),
                y_peak.animate.set_color(Y_ION_COLOR),
                FadeIn(names),
                run_time=0.45,
            )
            marks.add(b_mark, y_mark)
            peak_names.add(names)
        return marks, peak_names

    def collect_bag(self, tiles: VGroup, marks: VGroup) -> WrittenPeptide:
        """Merge the tiles of the unresolved residues into one dashed box and sort their letters."""
        bag = EXAMPLE.unresolved
        members = tiles[bag.start : bag.stop]
        outline = rounded_box(members.width, members.height, WHITE, INK).set_fill(opacity=0).move_to(members)
        outline = DashedVMobject(outline, num_dashes=34)
        label = sans("order unresolved", 20, MUTED).next_to(marks, DOWN, buff=0.08).match_x(outline)

        slots = [tile.get_center() for tile in members]
        ranked = sorted(members, key=lambda tile: tile[1].text)
        shuffle = [tile[1].animate(path_arc=PI / 2).move_to(slot) for tile, slot in zip(ranked, slots, strict=True)]
        self.play(
            *(FadeOut(box) for box, _ in members),
            FadeIn(outline),
            *shuffle,
            FadeIn(label, shift=UP * 0.1),
            run_time=1.0,
        )
        resolved = [tile for position, tile in enumerate(tiles) if position not in bag]
        displayed = [*tiles[: bag.start], *ranked, *tiles[bag.stop :]]
        return WrittenPeptide(
            boxes=VGroup(*(box for box, _ in resolved)),
            letters=VGroup(*(letter[0] for _, letter in displayed)),
            bag=VGroup(outline, label),
        )

    def expand(self, written: WrittenPeptide, sequencing_stage: VGroup) -> tuple[Database, VGroup]:
        """Dismiss predictions that the reference explains and append the others to the database."""
        chips = VGroup(*(Chip(p.notation, width=3.05, height=0.6, font_size=24) for p in PREDICTIONS))
        chips.arrange(DOWN, buff=0.16).align_to(LEFT * 3.55 + UP * 1.73, UP + LEFT)
        heading = sans("predicted peptides", 22, MUTED).next_to(chips, UP, buff=0.22).align_to(chips, LEFT)
        database = Database()

        carried = chips[PREDICTIONS.index(EXAMPLE)]
        arriving = VGroup(*(chip for chip in chips if chip is not carried))
        brackets = (EXAMPLE.unresolved.start, EXAMPLE.unresolved.stop + 1)
        residues = VGroup(*(glyph for index, glyph in enumerate(carried.label) if index not in brackets))
        self.play(
            *self.enter_step(1),
            FadeOut(sequencing_stage, written.bag),
            ReplacementTransform(written.boxes, carried.box),
            ReplacementTransform(written.letters, residues),
            FadeIn(VGroup(*(carried.label[index] for index in brackets)), arriving, heading, database.reference_view),
            run_time=1.2,
        )

        additions = iter(database.additions)
        for chip, prediction, explanation in zip(chips, PREDICTIONS, EXPLANATIONS, strict=True):
            if explanation is None:
                self.append_candidate(chip, database, next(additions))
            else:
                self.dismiss_explained(chip, prediction, explanation, database.entries[explanation.entry_index])
        self.wait(1.0)
        return database, VGroup(chips, heading)

    def dismiss_explained(self, chip: Chip, prediction: Prediction, explanation: Explanation, entry: Text) -> None:
        """Mark the reference stretch that explains a prediction and why it counts as the same."""
        stretch = entry[explanation.start : explanation.start + len(prediction.sequence)]
        highlight = SurroundingRectangle(
            stretch, buff=0.07, corner_radius=0.06, stroke_width=0, fill_color=MATCH_FILL, fill_opacity=1
        ).set_z_index(-1)
        self.play(chip.box.animate.set_fill(MATCH_FILL), FadeIn(highlight), run_time=0.45)

        positions, reason = equivalent_residues(prediction, explanation.stretch)
        if reason is not None:
            predicted = VGroup(*(chip.label[index] for index in prediction.notation_indices(positions)))
            reference = VGroup(*(stretch[position] for position in positions))
            note = sans(reason, 24, EQUIVALENT).move_to(DOWN * 2.15)
            self.play(
                predicted.animate.set_color(EQUIVALENT),
                reference.animate.set_color(EQUIVALENT),
                FadeIn(note, shift=UP * 0.1),
                run_time=0.4,
            )
            self.wait(1.5)
            self.play(FadeOut(note), reference.animate.set_color(INK), run_time=0.25)
        self.play(*chip.restyle(MUTED, NEUTRAL_FILL, INACTIVE), FadeOut(highlight), run_time=0.45)

    def append_candidate(self, chip: Chip, database: Database, addition: Text) -> None:
        first, last = database.entries[0], database.entries[-1]
        scan = Rectangle(width=3.1, height=0.44, stroke_width=0, fill_color=MATCH_FILL, fill_opacity=1)
        scan.set_z_index(-1).move_to(first).match_x(database.sheet)
        self.play(chip.box.animate.set_fill(MATCH_FILL), FadeIn(scan), run_time=0.3)
        self.play(scan.animate.match_y(last), run_time=0.4)
        opening = database.open_expansion() if addition is database.additions[0] else []
        self.play(
            *chip.restyle(NOVEL, NOVEL_FILL, NOVEL),
            FadeOut(scan),
            *opening,
            TransformFromCopy(chip.label, addition),
            run_time=0.75,
        )

    def search(self, database: Database, predictions: VGroup) -> VGroup:
        """Search the spectra against the expanded database and list the confirmed peptides."""
        database_view = database.expanded_view
        spectra = Spectrum(width=2.2, height=1.0, stroke_width=2, labelled=False).move_to(RIGHT * 1.9 + UP * 1.8)
        labels = VGroup(
            sans("expanded database", 22, MUTED).move_to(LEFT * 1.9 + UP * 0.95),
            sans("mass spectra", 22, MUTED).move_to(RIGHT * 1.9 + UP * 0.95),
        )
        self.play(
            *self.enter_step(2),
            FadeOut(predictions),
            database_view.animate.scale_to_fit_height(1.2).move_to(LEFT * 1.9 + UP * 1.8),
            FadeIn(spectra, labels),
            run_time=1.2,
        )

        inputs = VGroup(*(flow_arrow(side * 1.9 + UP * 0.74, side * 1.9 + UP * 0.46) for side in (LEFT, RIGHT)))
        engine = labelled_box(sans("established search engine", 26), 4.6, 0.8, NEUTRAL_FILL, OUTLINE)
        engine.move_to(UP * 0.04)
        self.play(*(GrowArrow(arrow) for arrow in inputs), FadeIn(engine, shift=DOWN * 0.15), run_time=0.75)
        self.play(pulse(engine), run_time=0.75)

        to_results = flow_arrow(DOWN * 0.42, DOWN * 0.82)
        reference = identified_column(sans("reference", 22, MUTED), reference_peptides(), INK, WHITE, OUTLINE)
        discoveries = identified_column(
            sans("AlphaNovo discoveries", 22, NOVEL, weight=BOLD),
            novel_peptides(),
            NOVEL,
            NOVEL_FILL,
            NOVEL,
        )
        reference.move_to(LEFT * 1.8).align_to(DOWN * 0.94, UP)
        discoveries.move_to(RIGHT * 1.8).align_to(DOWN * 0.94, UP)
        self.play(GrowArrow(to_results), run_time=0.5)
        self.play(FadeIn(reference, shift=UP * 0.12), run_time=0.6)
        self.play(FadeIn(discoveries, shift=UP * 0.12), run_time=0.6)
        self.wait(3.0)
        return VGroup(database_view, spectra, labels, inputs, engine, to_results, reference, discoveries)
