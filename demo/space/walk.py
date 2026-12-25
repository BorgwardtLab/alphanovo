import gzip
import json
import os
import re
from base64 import b64encode
from csv import DictReader
from html import escape

from bs4 import BeautifulSoup, Tag
from guide import CELLS, FIELDS, FIGURES, GUIDE, INPUTS, NOTEBOOK, ROOT, SLOT, field_text
from markdown_it import MarkdownIt
from mirrors import measured, mirror, spectra_for_tau, targets
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

MD = MarkdownIt("commonmark", {"html": True}).enable("table")
FORMAT = HtmlFormatter(nowrap=True)
LOGO = '<a class="brand" href="index.html">AlphaNovo</a>'
PACKS = {p: INPUTS / f"AlphaNovo-{p}-inputs.zip" for p in ("HLA", "ISS")}
REPLAY = all(p.is_file() for p in PACKS.values())
COLAB_REF = os.environ.get("COLAB_REVISION", "d3f4bd8cdff1caf6a30f8d6fa030fceb42ff7a08")
if not re.fullmatch(r"[a-zA-Z0-9._-]+", COLAB_REF):
    raise ValueError(f"Use the GitHub commit, branch or tag containing demo/{NOTEBOOK}")
COLAB_URL = f"https://colab.research.google.com/github/MannLabs/alphanovo/blob/{COLAB_REF}/demo/{NOTEBOOK}"
BOOK_LINK = f'<a href="{COLAB_URL}" target="_blank" rel="noopener">Try AlphaNovo in Colab</a>'
CLI_URL = f"https://github.com/MannLabs/alphanovo/blob/{COLAB_REF}/README.md#what-did-my-fasta-miss"

DOWNLOAD = f"""<details class="downloads"><summary>
<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/></svg>Notebook</summary><div>
{BOOK_LINK}
<p>Choose <strong>Run all</strong> to install AlphaNovo and sequence three measured spectra. The full studies use saved reports.</p>
<a href="{NOTEBOOK}" download>Download {NOTEBOOK}</a>
<p class="fetch-copy">The notebook reads the ZIP beside it or downloads the study data from GitHub.</p>
<a href="AlphaNovo-examples.zip" download>Study data</a>
</div></details>"""

COPY = """<button type="button" class="copy" aria-live="polite"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="7" y="6" width="10" height="12" rx="1.9"/><path d="M12 5V2H3v11h3"/></svg>Copy</button>"""


def typefaces() -> str:
    """Embed the original web fonts and their licence for use offline."""
    directory = ROOT / "fonts"
    license_text = (directory / "OFL.txt").read_text()
    rules = [f"/*\n{license_text}\n*/"]
    for file, family, style in [
        ("MonaSansVF", "Mona Sans", "normal"),
        ("MonaSansVF-Italic", "Mona Sans", "italic"),
        ("MonaSansMonoVF", "Mona Sans Mono", "normal"),
    ]:
        data = b64encode((directory / f"{file}.woff2").read_bytes()).decode()
        rules.append(
            f'@font-face{{font-family:"{family}";font-weight:200 900;font-style:{style};'
            f'font-display:swap;src:url(data:font/woff2;base64,{data}) format("woff2")}}'
        )
    return "\n".join(rules)


BASE = typefaces() + (ROOT / "walk.css").read_text()


SCRIPT = (ROOT / "walk.js").read_text()


def markdown(text: str) -> str:
    return (
        MD.render(text)
        .replace("<table>", '<div class="tablewrap fieldtable"><table>')
        .replace("</table>", "</table></div>")
    )


def md(*keys: str) -> str:
    return "".join(markdown(GUIDE[key][1]) for key in keys)


def heading(key: str) -> str:
    tokens = MD.parse(GUIDE[key][1])
    return next(tokens[i + 1].content for i, t in enumerate(tokens) if t.type == "heading_open")


def prose(key: str) -> str:
    text = GUIDE[key][1]
    return markdown("\n".join(s for s in text.splitlines() if not s.startswith(("#", "<a id="))).strip())


def highlight_fragment(code: str, kind: str) -> str:
    if kind == "bash":
        return re.sub(
            r"(alphanovo discover|--[a-z-]+)",
            lambda m: f'<span class="{"cmd" if m[1].startswith("alphanovo") else "flag"}">{m[1]}</span>',
            escape(code),
        )
    lexer = PythonLexer(stripnl=False, ensurenl=False)
    return highlight(code, lexer, FORMAT).removesuffix("\n") + ("\n" if code.endswith("\n") else "")


def codebox(name: str, extra: str = "", contents: tuple[str, str] | None = None) -> str:
    kind, raw = GUIDE[name] if contents is None else contents
    title = "Bash" if kind == "bash" else "Python"
    style = "code terminal" if kind == "bash" else "code"
    if REPLAY and kind == "bash":
        raw = raw.replace("demo/space/fetch.py", "fetch.py").replace(
            "scripts/mirror_plot.py", ".figures/scripts/mirror_plot.py"
        )
    if REPLAY and name == "search":
        raw = raw.replace("iss-evidence.txt", "iss-evidence.txt.gz")
    parts = SLOT.split(raw + extra)
    code = "".join(
        f'<span class="val" data-field="{part}">{escape(field_text(part, kind))}</span>'
        if i % 2
        else highlight_fragment(part, kind)
        for i, part in enumerate(parts)
    )
    return (
        f'<div class="{style}" data-source="{name}"><div class="codebar">'
        f'<span>{title}</span>{COPY}</div><pre class="program">{code}</pre></div>'
    )


def highlight_changes(before: str, after: str) -> tuple[str, ...]:
    return tuple(
        "".join(
            escape(letter) if letter == other else f"<mark>{escape(letter)}</mark>"
            for letter, other in zip(left, right, strict=True)
        )
        for left, right in ((before, after), (after, before))
    )


def format_value(tree: BeautifulSoup, col: Tag, label: str) -> None:
    if label in {
        "Sequence",
        "De novo sequence",
        "matched_sequence",
        "Upstream",
        "From start",
        "Fragment",
        "reference_peptide",
        "best_sequence",
        "amino_acids",
        "codons",
        "hgvsc",
    }:
        col["class"] = "seq"
    if (
        label
        in (
            "Peptides",
            "Unreported",
            "Reported",
            "All spectra",
            "All informative peptides",
            "Nine-mers",
            "Unique to this line",
        )
        and col.text.isdigit()
    ):
        col.string = f"{int(col.text):,}"
    if label == "Charge":
        col.string = f"{float(col.text):.0f}+"
    if label == "status":
        col.string = col.text.replace("_", " ").capitalize()
    if label in {"SNV", "rsid"} and col.text.startswith("rs"):
        name = col.text
        col.clear()
        col.append(tree.new_tag("a", href=f"https://www.ncbi.nlm.nih.gov/snp/{name}"))
        col.a.string = name
    if label == "codons":
        col.string = col.text.upper().replace("/", " → ")
    if label == "in_search":
        col.string = "Yes" if col.text == "True" else "No"


def highlight_residues(col: Tag, label: str, key: str) -> None:
    if key == "receptor-pair" and label == "best_sequence":
        seq = col.text
        col.clear()
        col.append(BeautifulSoup(f"<span>{seq[:7]}<mark>{seq[7]}</mark>{seq[8:]}</span>", "html.parser"))
    if key == "ladder" and label == "matched_sequence":
        seq = col.text
        col["class"] = "seq nested-sequence"
        col.clear()
        col.append(BeautifulSoup(f"{seq[:-8]}<b>{seq[-8:]}</b>", "html.parser"))
        if seq == "PGAIAIHHPNVAEK":
            col.parent["class"] = "accent-row"
    if key in {"enolase-pair", "eno-ions", "ca3-ions"} and label == "Sequence":
        seq = col.text
        col.clear()
        col.append(BeautifulSoup(f'{seq[:6]}<mark data-residue="{seq[6]}">{seq[6]}</mark>{seq[7:]}', "html.parser"))
    if key == "assignments" and label == "De novo sequence":
        peptide = col.text
        if peptide == "PATTAYLHTEPESGK":
            col.clear()
            col.append(BeautifulSoup(f"<mark>{peptide[:-6]}</mark>{peptide[-6:]}", "html.parser"))
    if key == "reported" and label == "Exon 4a":
        if col.text == "True":
            col.parent["class"] = "in-exon"
        col.string = "Yes" if col.text == "True" else "No"


def mark_changes(tr: Tag, fields: list[str], key: str) -> None:
    if key == "compare" and tr.find_all("td")[-1].text.strip() != "0":
        tr["class"] = "accent-row"
    if key in {"hla-peptides", "sncg-match", "eno-hits", "recurrent", "ca3-site", "oxidation"}:
        target = "best_sequence" if key in {"hla-peptides", "oxidation"} else "matched_sequence"
        before, after = [tr.find_all("td")[fields.index(name) - 1] for name in ("reference_peptide", target)]
        for cell, value in zip((before, after), highlight_changes(before.text, after.text), strict=True):
            cell.clear()
            cell.append(BeautifulSoup(value, "html.parser"))


def clean_table(raw: str, key: str) -> str:
    tree = BeautifulSoup(raw, "html.parser")
    table = tree.table
    table.attrs = {}
    for tr in table.find_all("tr"):
        tr.attrs = {}
    header = table.thead.find_all("tr")
    fields = [th.text.strip() for th in header[0].find_all("th")]
    implicit = len(header) == 1 and fields[0] == ""
    if len(header) > 1:
        fields[0] = header[1].th.text
        header[1].decompose()
    names = {
        "status": "Match status",
        "collection": "Library",
        "best_score": "Best score",
        "n_acquisitions": "Runs",
        "in_search": "Reported",
        "spectra": "Spectra",
        "accession": "Accession",
        "start": "Start",
        "best_spec_idx": "Scan",
        "matched_sequence": "Sequence",
        "protein_change": "Change",
        "best_sequence": "De novo",
        "gene": "Gene",
        "mods": "Modification",
        "mod_sites": "Site",
        "organism_or_file": "Organism",
        "reference_peptide": "Reference",
        "hgvsc": "Coding change",
        "amino_acids": "Amino acids",
        "codons": "Codons",
        "input": "dbSNP",
        "rsid": "dbSNP",
        "variant_class": "Variant class",
        "allele_string": "Alleles",
    }
    if key == "sncg-match":
        names["matched_sequence"] = "De novo"
    for i, th in enumerate(header[0].find_all("th")):
        th.string = names.get(fields[i], fields[i])
        if i == 0 and implicit:
            th.decompose()
    responsive = key in {
        "hla-peptides",
        "hla-sequences",
        "hla-spectra",
        "view-snvs",
        "virus",
        "assignments",
        "shared",
        "leader",
        "trypsin",
        "other-support",
        "profile",
        "receptor-pair",
        "recurrent",
        "compare",
        "sncg-match",
        "sncg-ions",
        "tau-hits",
        "reported",
        "ions",
        "eno-hits",
        "b-cells",
        "ebi3",
        "ca3-site",
        "ca3-ions",
        "oxidation",
        "crystallin",
        "eno85",
    } or (key == "co-digest" and len(fields) > 6)
    for tr in table.tbody.find_all("tr"):
        mark_changes(tr, fields, key)
        for i, col in enumerate(tr.find_all(["td", "th"])):
            label = fields[i]
            if i == 0 and implicit:
                col.decompose()
                continue
            format_value(tree, col, label)
            highlight_residues(col, label, key)
            if responsive:
                col["data-label"] = names.get(label, label)
    return '<div class="tablewrap">' + str(table) + "</div>"


def outputs(key: str) -> str:
    if CELLS[key].execution_count is None:
        raise ValueError(f"Run notebook cell {key} before publishing its results.")
    parts = []
    for o in CELLS[key].outputs:
        if o.output_type == "stream":
            body = escape(o.text.strip())
            if not body:
                continue
            parts.append('<div class="outline">' + body + "</div>")
        elif "text/html" in o.data and key == "sizes":
            parts.append(histogram())
        elif "text/html" in o.data:
            parts.append(clean_table(o.data["text/html"], key))
        elif "image/svg+xml" in o.data:
            image = b64encode(o.data["image/svg+xml"].encode()).decode()
            label = {
                "spectrum": "RLATVLPGLEV",
                "eno-plot": "β-enolase",
                "ca3-plot": "Carbonic anhydrase III",
                "sncg-plots": "EDLRPSAPQQEGVASK",
                "tau-plot": "PATTAYLHTEPESGK",
            }[key]
            parts.append(
                f'<figure class="figure-scroller"><img alt="{label} measured and predicted fragment intensities" src="data:image/svg+xml;base64,{image}"></figure>'
            )
    return '<div class="output" data-result="' + key + '">' + "".join(parts) + "</div>" if parts else ""


def details(title: str, content: str, subtitle: str = "", *, opened: bool = False, anchor: str = "") -> str:
    extra = " open" if opened else ""
    if anchor:
        extra += f' id="{anchor}"'
    note = f"<small>{escape(subtitle)}</small>" if subtitle else ""
    return f'<details{extra}><summary>{escape(title)}{note}</summary><div class="inside">{content}</div></details>'


def analysis(key: str, caption: str, *, opened: bool = False) -> str:
    return details(caption, codebox(key), "Python", opened=opened) + outputs(key)


def navigation(active: str) -> str:
    """Provide one local index for browsing and searching the guides."""
    links = [
        ("index", "Overview", "discovery"),
        ("try", "Example spectra", "saved spectrum hdf peaks mirror predictions"),
        ("sample", "Identifying a cell line", "thermo raw PXD006939"),
        ("digest", "Astronaut muscle", "bruker ddaPASEF PXD028435"),
    ]
    sections = [
        ("sample#command", "Run discovery", "install setup fasta command discover own data"),
        ("sample#length", "Peptide lengths", "hla class I"),
        ("sample#host", "Cell type", "human proteins CD22 CD79A CD79B B cells nine-mers receptor"),
        ("sample#misses", "Outside the human reference", "viral EBV EBI3 Epstein-Barr Swiss-Prot HLA"),
        (
            "sample#variants",
            "HLA variants",
            "SNV Humsavar Ensembl dbSNP CD21 CR2 HLA-C HLA-A HLA-B Glu69Thr VSWPGRGEPR",
        ),
        ("sample#comparison", "Compare HLA types", "cell line typing alleles IPD IMGT"),
        ("sample#identity", "Check the filename", "identity deposited label"),
        (
            "digest#discovery",
            "Reproduce the analysis",
            "run discovery command compare MaxQuant published search results",
        ),
        ("digest#chemistry", "Modified reference peptides", "oxidation PTMs deamidation actin crystallin CRYAB ACTA1"),
        ("digest#additional", "Human peptide matches", "Humsavar isoforms Human additional proteins libraries"),
        ("digest#direct", "De novo tau peptide", "MAPT Human additional MaxQuant PATTAYLHTEPESGK"),
        ("digest#sequence", "Tau exon 4a", "MAPT big tau isoform splice junction PATTAYLHTEPESGK"),
        ("digest#fragments", "Tau fragment ions", "y6 y7 y8 mirror plot"),
        ("digest#enolase", "Muscle β-enolase", "ENO3 beta serine asparagine Asn71 Ser71 b6 b7"),
        ("digest#ca3", "Carbonic anhydrase III", "CA3 valine isoleucine Val31 Ile31 methylation rs20571 y5 y6"),
        ("digest#eno85", "β-enolase at position 85", "ENO3 Val85 Ala85 rs238239"),
        ("digest#time", "All 30 muscle runs", "six biopsies injections tau AK A02 β-enolase"),
        ("digest#sncg", "&gamma;-synuclein", "gamma synuclein SNCG Glu110Val E110V Humsavar rs9864 EDLRPSAPQQEGVASK"),
        ("digest#enzymes", "Digestion enzymes", "Lys-C trypsin reagent"),
        ("digest#origins", "Possible contaminants", "rubber casein milk whey sheep rice keratin Hao cRAP"),
    ]
    nav = [
        LOGO,
        """<label class="search">
    <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10" cy="10" r="6.5"/><path d="m15 15 6 6"/></svg>
    <input type="search" aria-label="Search guides" placeholder="Search guides" autocomplete="off" aria-keyshortcuts="Control+k Meta+k"><kbd>⌘ K</kbd></label>""",
    ]
    for i, (slug, title, words) in enumerate(links + sections):
        if i == 2:
            nav.append('<div class="group">Walkthroughs</div>')
        page, _, section = slug.partition("#")
        url = page + ".html" + ("#" + section if section else "")
        attr = ' aria-current="page"' if slug == active else ""
        if i == len(links):
            nav.append('<div class="matches" hidden>')
        nav.append(f'<a href="{url}" data-index="{words}"{attr}>{title}</a>')
    nav.append(f"""</div><p class="empty" role="status" hidden>No matching sections</p>
    <div class="resources">
    <div class="group">Resources</div>
    {BOOK_LINK}
    <a href="AlphaNovo-examples.zip" download>Study data</a>
    <a href="{CLI_URL}">Discovery CLI</a>
    <a href="https://huggingface.co/MannLabs/alphanovo">Model weights</a>
    <a href="https://doi.org/10.64898/2026.12.17.774742">Preprint</a>
    </div>""")
    return '<nav class="rail" id="guides" aria-label="Guides">' + "".join(nav) + "</nav>"


def page(title: str, body: str, active: str) -> str:
    top = f"""<header class="toolbar">
    <button id="menu" type="button" aria-label="Toggle navigation" aria-controls="guides">
    <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 5h18M3 12h18M3 19h18"/></svg></button>
    {LOGO}<a href="https://github.com/MannLabs/alphanovo" class="repo" target="_blank" rel="noopener">GitHub</a>
    {DOWNLOAD}</header>"""
    header = navigation(active) + '<div class="page">' + top
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} | AlphaNovo</title>
<meta name="description" content="Sequence MS/MS spectra with AlphaNovo, identify a cell line and find peptides in astronaut muscle.">
<style>{BASE}</style></head>
<body><div class="shell">{header}{body}</div></div>
<script>{SCRIPT}</script>{"<script>" + (ROOT / "try.js").read_text() + "</script>" if active == "try" else ""}
</body></html>"""


def lengths() -> list[tuple[int, int]]:
    table = next(o.data["text/html"] for o in CELLS["sizes"].outputs if "data" in o)
    return [
        tuple(int(s.text) for s in row.find_all(["th", "td"]))
        for row in BeautifulSoup(table, "html.parser").tbody.find_all("tr")
    ]


def histogram() -> str:
    pairs = lengths()
    peak = max(v for _, v in pairs)
    items = []
    for n, v in pairs:
        kind = " peak" if v == peak else ""
        items.append(
            f'<div class="bin{kind}"><span class="amount">{v:,}</span><div class="rect" style="height:{v * 111 / peak:.2f}px"></div><b>{n}</b></div>'
        )
    return (
        '<figure class="hist"><div class="columns">'
        + "".join(items)
        + "</div><figcaption>Distinct peptide sequences by length in residues</figcaption></figure>"
    )


def preview(name: str) -> dict:
    with gzip.open(ROOT / "previews" / f"{name}-live.json.gz") as source:
        return json.load(source)


def spectra_art() -> str:
    """Draw the postflight spectra at a common m/z scale."""
    spectra = preview("muscle-4386")["plots"]
    colors = ["#6985ff", "#8c82ff", "#aa83ff", "#e986ff", "#ff77cd", "#ff67ae", "#ff9e7a"]
    art = [
        """<svg class="spectra-art" viewBox="0 0 680 350" aria-hidden="true" fill="none">
    <defs>
      <filter id="light" x="-25%" y="-50%" width="150%" height="200%"><feGaussianBlur stdDeviation="3"/></filter>
      <linearGradient id="fade"><stop stop-color="#fff" stop-opacity="0"/><stop offset=".23" stop-color="#fff"/><stop offset=".81" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>
      <mask id="edges"><rect width="100%" height="100%" fill="url(#fade)"/></mask>
    </defs><g mask="url(#edges)">"""
    ]
    for i, plot in enumerate(spectra.values()):
        position = i / (len(spectra) - 1)
        color = colors[round(position * (len(colors) - 1))]
        peaks = [(float(p["mz"]), float(p["intensity"])) for p in DictReader(plot["peaks"].splitlines())]
        maximum = max(v for _, v in peaks)
        x, y = 124 - 162 * position, 224 + 132 * position
        sticks = "".join(f"M{mz * 0.39:.1f} 0v{-141 * v / maximum:.1f}" for mz, v in peaks)
        art.append(f"""<g transform="translate({x} {y}) skewY(-11)" stroke="{color}" stroke-linecap="round">
        <path d="M0 0H690" stroke-opacity=".4"/>
        <path id="trace{i}" d="{sticks}" stroke-width="1.9"/>
        <use href="#trace{i}" stroke-width="4" opacity=".85" filter="url(#light)"/>
        <use href="#trace{i}" stroke="#fff9fc" stroke-width=".5" opacity=".45"/>
        </g>""")
    return "".join(art) + "</g></svg>"


def try_page(*, live: bool) -> str:
    """Keep the CLI inputs in sync with the selected example."""
    location = "the AlphaNovo checkout"
    if REPLAY:
        location = (
            "the unzipped [HLA](AlphaNovo-HLA-inputs.zip) or [astronaut](AlphaNovo-ISS-inputs.zip) example folder"
        )
    body = markdown(
        f'<span id="input-help"></span> Run this command in {location}. '
        "AlphaNovo fetches the model and human proteome on first use."
    )
    command = "uv run alphanovo discover INPUT --human --output DIRECTORY"
    body += (
        codebox("discover-example", contents=("bash", command))
        .replace("INPUT", '<span id="input-path"></span>')
        .replace("DIRECTORY", '<span id="output-path"></span>')
    )
    body += markdown("To reuse the prediction CSV, run the same command with the CSV and a new output directory.")
    body += (
        codebox("discover-csv", contents=("bash", command))
        .replace("INPUT", '<span id="csv-path"></span>')
        .replace("DIRECTORY", "results/review")
    )
    body += markdown("The study pages use full acquisitions. These excerpts contain selected spectra for inspection.")
    source = (ROOT / "try.html").read_text().replace("@@COLAB@@", BOOK_LINK)
    if live:
        source = source.replace('<main class="wide live">', '<main class="wide live" data-inference>')
    examples = {path.stem: preview(path.stem) for path in sorted((ROOT / "examples").glob("*.hdf"))}
    saved = json.dumps(examples, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    source = source.replace("@@RECORDED@@", saved).replace(
        "@@COMMANDS@@", details("Run the same analysis from the command line", body, "Bash")
    )
    return page("Example spectra", source, "try")


def gallery(*, live: bool) -> str:
    """Introduce the example spectra and two studies."""
    actions = (
        f'<a href="try.html">Run AlphaNovo</a>{BOOK_LINK}'
        if live
        else f'{BOOK_LINK}<a href="try.html">Explore saved predictions</a>'
    )
    intro = (
        "Sequence example spectra or upload your own."
        if live
        else "Sequence your own spectra in Colab or inspect 38 examples from two studies here."
    )
    body = f"""<main class="wide gallery">
    <div class="hero">
      {spectra_art()}
      <div class="intro">
        <h1>AlphaNovo</h1>
        <p>AlphaNovo predicts peptide sequences directly from MS/MS spectra. {intro}</p>
        <div>{actions}</div>
      </div>
    </div>
    <div class="studies" id="studies">
      <section><h2><a href="sample.html">Identifying a cell line</a></h2>
      <p>Which of six cell lines produced the peptides in a single Thermo run? Map the nine-mers to human proteins, then follow the sequences missing from the reference.</p>
      <a href="sample.html">Analyze the unlabeled run</a></section>
      <section><h2><a href="digest.html">Astronaut muscle</a></h2>
      <p>Both astronauts had a long form of tau before flight. Two enzyme peptides distinguish them at all three visits. Follow the evidence across six biopsies.</p>
      <a href="digest.html">Analyze the muscle biopsies</a></section>
      <section><h2><a href="digest.html#more">More from the same samples</a></h2>
      <p>Inspect a &gamma;-synuclein substitution, identify the digestion enzymes and trace rubber and milk proteins to a preflight digest.</p>
      <a href="digest.html#more">Explore the other findings</a></section>
    </div>
    <section class="study-files">
      <h2>Run AlphaNovo</h2>
      <p>In Colab, choose <strong>Runtime → Run all</strong>. The notebook installs AlphaNovo and sequences three spectra from a muscle biopsy. Choose another example or supply your own file to run a different sample.</p>
      <p>For the full studies, the notebook analyzes saved reports. You can also download the <a href="AlphaNovo.ipynb" download>same notebook</a> for Jupyter and the <a href="AlphaNovo-examples.zip" download>study data</a>.</p>
    </section>
    </main>"""
    return page("De novo peptide sequencing", body, "index")


def raw_files(*, digest: bool) -> str:
    if digest:
        content = prose("raw-intro") + codebox("get-bruker")
        content += prose("inputs-tryptic") + md("sample-sheet") + codebox("samples") + outputs("samples")
        content += md("published") + codebox("search")
    else:
        content = prose("acquisition") + codebox("get-unknown")
    return details("Start from raw files on PRIDE", content, "Bruker .d" if digest else "Thermo RAW")


def controls(*, digest: bool) -> str:
    key = "discover-digest" if digest else "discover"
    fields = []
    for name in SLOT.findall(GUIDE[key][1]):
        label, value = FIELDS[name]
        attr = f'name="{name}" spellcheck="false" autocomplete="off" required'
        if name in {"digest", "sample"}:
            field = f'<textarea rows="1" {attr}>{escape(value)}</textarea>'
        else:
            field = f'<input type="text" {attr} value="{escape(value)}">'
        fields.append(f"<label><span>{label}</span>{field}</label>")
    if digest:
        helptext = "Enter Bruker `.d` folders or prediction files, one path per line. You can also use a pattern such as `data/*.d`. Supply a MaxQuant table or a CSV or TSV with a `sequence` or `Sequence` column."
    else:
        helptext = "Enter a RAW, mzML, HDF or MGF file to sequence it, or use a prediction table (`.csv` or `.csv.gz`). You can use patterns or enter one file per line."
    helptext += (
        " Choose an empty output directory. For another species, replace `--human` with `--fasta proteins.fasta`."
    )
    form = (
        '<form class="inputs"><div class="inline"><h3>File paths</h3><button type="reset" class="reset">Reset paths</button></div>'
        + "".join(fields)
        + '<small aria-live="polite">Paths update the commands. Results show the public example.</small></form>'
    )
    editor = details("Use your own files", markdown(helptext) + form, "Edit paths", anchor="edit")
    pack = "ISS" if digest else "HLA"
    intro = md("own-digest" if digest else "own-run")
    if REPLAY:
        size = round(PACKS[pack].stat().st_size / 1e6)
        intro = (
            f'<p>Unzip the <a href="AlphaNovo-{pack}-inputs.zip" download>example files ({size} MB)</a> '
            'and run this command in that folder with <a href="https://docs.astral.sh/uv/">uv</a>. '
            "It uses the saved predictions.</p>"
        )
    description = "" if digest else prose("run") + md("scoring")
    return (
        f'<div class="runner" id="command">{intro}{codebox(key)}{description}{editor}{raw_files(digest=digest)}</div>'
    )


def sample_sections() -> list[tuple[str, str, str, str]]:
    first = analysis("counts", "Read the peptide report", opened=True) + md("mapped")
    first += details("Count peptides by length", codebox("sizes"), "Python")
    first += outputs("sizes") + md("origin")
    host = details("Count the nine-mers by source", codebox("genes") + outputs("genes"), "Python")
    host += analysis("profile", "List CD markers identified by nine-mers") + md("b-markers")
    host += analysis("b-cells", "Find the peptides from CD22, CD79A and CD79B") + md("profile-found")
    host += '<p class="try-link">Inspect the spectra for <a href="try.html?example=unknown&amp;scan=51728">CD79A</a> and <a href="try.html?example=unknown&amp;scan=37918">CD79B</a>.</p>'
    missed = analysis("collections", "Group peptide matches by library") + md("virus-question")
    (hit,) = targets("ebv")
    missed += analysis("virus", "Read the viral annotations") + md("spectrum-intro")
    missed += details("Draw the mirror plot", codebox("plot-ebv") + codebox("spectrum"), "Bash & Python")
    missed += mirror(hit)
    missed += details("Inspect the full measured spectrum", measured(hit), "All peaks") + md("virus-found")
    missed += details(
        "What about the peptide from EBI3?",
        md("host-response")
        + codebox("ebi3")
        + outputs("ebi3")
        + md("host-response-result")
        + '<p class="try-link"><a href="try.html?example=unknown&amp;scan=42992">Inspect the EBI3 spectrum</a></p>',
    )
    variants = md("receptor")
    variants += details(
        "Trace the 52 SNVs from Humsavar to Ensembl",
        md("substitution-source")
        + codebox("substitutions")
        + outputs("substitutions")
        + md("snvs")
        + codebox("get-vep")
        + codebox("vep")
        + outputs("vep"),
        "Python",
    )
    variants += details("See all 53 SNV-linked peptides", codebox("view-snvs") + outputs("view-snvs"))
    variants += details(
        "Compare both forms of CD21, an EBV receptor",
        md("receptor-question")
        + codebox("receptor-pair")
        + outputs("receptor-pair")
        + md("individual")
        + '<p class="try-link">Compare the peptides in <a href="try.html?example=unknown&amp;scan=6609">scan 6609</a> and <a href="try.html?example=unknown&amp;scan=6723">scan 6723</a>.</p>',
    )
    variants += '<div id="hla">' + md("hla-question")
    variants += analysis("hla-peptides", "Find HLA peptides spanning SNVs")
    variants += md("charge") + analysis("hla-spectra", "Read both charge states at HLA-C position 38") + md("observed")
    variants += '<p class="try-link"><a href="try.html?example=unknown&amp;scan=20867">Inspect both charge states of the HLA-C peptide</a></p></div>'
    typing = details("Read the HLA types from the sample sheet", codebox("types") + outputs("types"), "Python")
    typing += md("allele-source") + details("Map peptides to the 23 HLA alleles", codebox("alleles"), "Python")
    typing += md("match-intro") + analysis("compare", "Count the peptides each cell line can encode") + md("answer")
    typing += analysis("specific", "Count the peptides unique to one cell line by allele") + md("linked")
    typing += details(
        "See all 16 sequences and their substitutions", codebox("hla-sequences") + outputs("hla-sequences")
    )
    typing += md("overlapping")
    typing += '<p class="try-link"><a href="try.html?example=unknown&amp;scan=35145">Compare two overlapping HLA-B peptides</a></p>'
    identity = analysis("label", "Check the deposited label") + md("label-found")
    return [
        ("length", "Peptide lengths", "lengths", first),
        ("host", "Cell type", "lineage", host),
        ("misses", "Outside the reference", "leftover", missed),
        ("variants", "HLA variants", "variants", variants),
        ("comparison", "HLA types", "typing", typing),
        ("identity", "Check the filename", "reveal", identity),
    ]


def optional_commands(name: str) -> str:
    dom = BeautifulSoup(md(name), "html.parser")
    for number, block in enumerate(dom.select("pre code")):
        kind = block["class"][0].removeprefix("language-")
        code = codebox(f"{name}-{number}", contents=(kind, block.get_text().strip()))
        block.parent.replace_with(BeautifulSoup(code, "html.parser"))
    return str(dom)


def protein_map() -> str:
    """Keep the PXD028435 sequence comparison readable at full and phone widths."""
    desktop = (FIGURES / "tau-map.svg").read_text()
    phone = (FIGURES / "tau-map-phone.svg").read_text()
    diagram = f'<div class="tau-wide">{desktop}</div><div class="tau-narrow">{phone}</div>'
    with (FIGURES / "tau-map.tsv").open() as source:
        entries = list(DictReader(source, delimiter="\t"))
    options = []
    for i, entry in enumerate(entries):
        positions = f"P10636 ({entry['P10636'].lower()})   A0ACI8VNL5 ({entry['A0ACI8VNL5']})"
        options.append(
            f'<option value="{i}" data-location="{escape(positions)}">{entry["Peptide"]} ({entry["Source"]})</option>'
        )
    links = []
    for suffix, mime, label in [
        ("svg", "image/svg+xml", "SVG"),
        ("pdf", "application/pdf", "PDF"),
        ("tsv", "text/tab-separated-values", "Positions (TSV)"),
    ]:
        path = FIGURES / f"tau-map.{suffix}"
        payload = b64encode(path.read_bytes()).decode()
        links.append(f'<a href="data:{mime};base64,{payload}" download="{path.name}">{label}</a>')
    return f"""<figure class="tau-map">
{diagram}
<figcaption><div class="locate"><label for="tau-peptide">Locate a peptide</label>
<select id="tau-peptide">{"".join(options)}</select>
<output for="tau-peptide" aria-live="polite"></output></div>
<div class="tau-links"><a href="#fragments">Inspect the spectra</a><span>{"".join(links)}</span></div></figcaption>
</figure>"""


def injection_map(filename: str, selected_protein: str) -> str:
    """Display the notebook's counts in acquisition order within each biopsy."""
    path = FIGURES / filename
    with path.open() as handle:
        rows = list(DictReader(handle, delimiter="\t"))
    proteins = list(rows[0])[3:]
    tables = []
    for who in ("A02", "AK"):
        table = f'<table><thead><tr><th scope="col">{who}</th><th>Pre</th><th>R+0</th><th>R+14</th></tr></thead><tbody>'
        for protein in proteins:
            table += f'<tr><th scope="row">{protein}</th>'
            for visit in ("Pre", "R+0", "R+14"):
                group = [r for r in rows if r["Astronaut"] == who and r["Visit"] == visit]
                assert len(group) == 5
                when = "before flight" if visit == "Pre" else f"at {visit}"
                n = sum(int(r[protein]) for r in group)
                unit = "spectrum" if n == 1 else "spectra"
                label = f"{protein} in {who} {when}, {n} {unit}"
                cells = "".join(f'<i data-run="{r["ID"]}" data-count="{r[protein]}"></i>' for r in group)
                selected = "true" if who == "AK" and visit == "Pre" and protein == selected_protein else "false"
                table += (
                    f'<td><button type="button" aria-pressed="{selected}" aria-label="{label}">{cells}</button></td>'
                )
            table += "</tr>"
        tables.append(table + "</tbody></table>")
    payload = b64encode(path.read_bytes()).decode()
    return f"""<figure class="injections">
    <figcaption><strong>Five injections per biopsy</strong>
    <a download="{filename}" href="data:text/tab-separated-values;base64,{payload}">Counts</a></figcaption>
    <p>Each green mark represents an injection with a matching spectrum. Select a group of five to see the counts.</p>
    <div>{"".join(tables)}</div>
    <output aria-live="polite"></output></figure>"""


def digest_workflow() -> str:
    """Keep the commands in notebook order, from the two landing runs to all six biopsies."""
    body = controls(digest=True)
    body += details(
        "Count the peptides missing from MaxQuant",
        md("new-peptides") + codebox("new") + outputs("new") + md("digest-found"),
        "Python",
    )
    body += details(
        "Find the human sequences shared by both astronauts",
        prose("human-matches")
        + codebox("libraries")
        + outputs("libraries")
        + md("two")
        + codebox("shared")
        + outputs("shared"),
        "Python",
        anchor="additional",
    )
    body += details(
        "Trace the tau peptide to both biopsies",
        prose("biology")
        + codebox("assignments")
        + outputs("assignments")
        + md("reads")
        + codebox("tau-hits")
        + outputs("tau-hits")
        + md("tau-found")
        + '<div id="reference"></div>'
        + md("direct-question")
        + codebox("reported")
        + outputs("reported")
        + codebox("align")
        + outputs("align")
        + md("digest-proof"),
        "MAPT",
        anchor="direct",
    )
    body += details(
        "Find both forms of each enzyme in the same digest",
        md("eno-question")
        + codebox("recurrent")
        + outputs("recurrent")
        + codebox("eno-hits")
        + outputs("eno-hits")
        + md("eno-pair")
        + codebox("enolase-pair")
        + outputs("enolase-pair")
        + codebox("ca3-site")
        + outputs("ca3-site")
        + codebox("eno85")
        + outputs("eno85"),
        "Humsavar",
    )
    body += details(
        "Count detections across all six biopsies",
        optional_commands("repeat-code")
        + md("sample-group")
        + codebox("support")
        + outputs("support")
        + md("people")
        + codebox("visits")
        + outputs("visits"),
        "30 runs",
    )
    return body


def other_findings() -> str:
    """Keep the secondary observations accessible from their spectra."""
    gamma = (
        analysis("sncg-match", "Compare the reference and de novo sequences")
        + md("sncg-proof")
        + details(
            "Draw the mirror plots and measure the y ions",
            codebox("plot-sncg") + codebox("sncg-ions") + codebox("sncg-plots"),
            "Bash & Python",
        )
        + outputs("sncg-ions")
        + md("sncg-result")
        + '<div class="mirror-pair">'
        + "".join(mirror(t) for t in targets("sncg"))
        + "</div>"
        + '<p class="try-link"><a href="try.html?example=muscle-4386&amp;scan=35455">Inspect both &gamma;-synuclein spectra</a></p>'
    )
    enzymes = (
        analysis("leader", "Find the most frequent unreported peptide shared by both runs")
        + md("lysc")
        + analysis("ladder", "Align the peptides ending at Lys360")
        + md("nested")
        + analysis("trypsin", "Find the most frequent trypsin peptide")
        + md("protocol")
        + md("extras-summary")
        + analysis("other-support", "Count spectra across all 30 runs")
        + md("extras-result")
    )
    other = details("List the contaminant library matches", codebox("background") + outputs("background"), "Python")
    other += md("rubber") + details("Look up the three peptide positions", codebox("rubber-peptides"), "Python")
    other += outputs("rubber-peptides") + md("co-occurrence")
    other += details("Count spectra by protein and injection", codebox("co-digest") + outputs("co-digest"), "Python")
    other += injection_map("injections.tsv", "Rubber factor") + md("other-conclusion")
    other += '<p class="try-link"><a href="try.html?example=muscle-4385">Inspect nine spectra from the preflight digest</a></p>'
    return (
        details("A valine substitution in AK after landing", prose("sncg") + gamma, "SNCG", anchor="sncg")
        + details("Twelve peptides from the digestion enzyme Lys-C", prose("enzymes") + enzymes, anchor="enzymes")
        + details(
            "Rubber and milk peptides in the preflight digest from AK",
            prose("other-proteins") + other,
            anchor="origins",
        )
    )


def digest_sections() -> list[tuple[str, str, str, str]]:
    proof = prose("fragment") + analysis("predict", "Calculate the fragment m/z values") + md("check-intro")
    proof += details("Draw the three mirror plots", codebox("plot-tau") + codebox("tau-plot"), "Bash & Python")
    proof += spectra_for_tau() + md("read-ions") + analysis("ions", "Read the y6, y7 and y8 peaks") + md("conclusion")
    proof += '<p class="try-link"><a href="try.html?example=muscle-4383&amp;scan=35448">Inspect both tau spectra from A02</a></p>'
    tau = protein_map() + md("aligned")
    tau += details("Inspect the three tau spectra", proof, "A02 and AK", anchor="fragments")
    eno = (
        md("eno-proof")
        + details(
            "Draw the β-enolase mirrors and read the measured peaks",
            codebox("plot-eno") + md("eno-method") + codebox("eno-ions") + codebox("eno-plot"),
            "Bash & Python",
        )
        + outputs("eno-ions")
        + md("eno-found")
    )
    reference, variant = [
        next(t for t in targets(seq) if t["run"] == "4386") for seq in ("AVENINNTLGPALLQK", "AVENINSTLGPALLQK")
    ]
    assert [reference["spec_idx"], variant["spec_idx"]] == [93262, 94512]
    eno += f'<div class="mirror-pair">{mirror(reference)}{mirror(variant)}</div>'
    eno += '<p class="try-link"><a href="try.html?example=muscle-4386&amp;scan=93262">Inspect both β-enolase peptides</a></p>'
    eno = details("Compare the Asn71 and Ser71 spectra", eno, "ENO3")
    site85 = md("site85-summary")
    site85 += '<p class="try-link">Compare <a href="try.html?example=muscle-4385&amp;scan=13814">Val85</a> and <a href="try.html?example=muscle-4385&amp;scan=8755">Ala85</a> before flight.</p>'
    eno += details("A second difference at position 85", site85, "Val85Ala", anchor="eno85")
    ca3 = md("methylation")
    ca3 += details(
        "Draw the carbonic anhydrase mirrors and read the measured peaks",
        codebox("plot-ca3") + codebox("ca3-ions") + codebox("ca3-plot"),
        "Bash & Python",
    )
    ca3 += outputs("ca3-ions") + md("ca3-result")
    ca3_pair = [
        next(t for t in targets(seq) if t["spec_idx"] == scan)
        for seq, scan in (("GENQSPVELHTK", 29753), ("GENQSPIELHTK", 37572))
    ]
    ca3 += '<div class="mirror-pair">' + "".join(mirror(t) for t in ca3_pair) + "</div>"
    ca3 += '<p class="try-link">Inspect the <a href="try.html?example=muscle-4386&amp;scan=29753">Val31</a> and <a href="try.html?example=muscle-4386&amp;scan=37572">Ile31</a> peptides.</p>'
    ca3 = details("Compare the Val31 and Ile31 spectra", ca3, "CA3")
    chemistry = details(
        "Oxidation of phenylalanine in muscle actin",
        codebox("oxidation") + outputs("oxidation") + md("actin"),
        "ACTA1",
    )
    chemistry += details(
        "An apparent isoform of alpha-B crystallin",
        md("crystal-question") + codebox("crystallin") + outputs("crystallin") + md("crystallin-result"),
        "CRYAB",
    )
    return [
        ("sequence", "Tau in muscle", "align-title", tau),
        ("time", "Across biopsies", "biopsy-result", injection_map("forms.tsv", "Tau 4a-L")),
        ("enolase", "β-enolase", "enolase", eno),
        ("ca3", "Carbonic anhydrase", "ca3", ca3),
        ("discovery", "Run discovery", "run-digest", digest_workflow()),
        ("more", "Other findings", "optional", other_findings()),
        ("chemistry", "Modified peptides", "chemistry", chemistry),
    ]


def space(*, digest: bool) -> str:
    active = "digest" if digest else "sample"
    intro = "tryptic" if digest else "intro"
    title = heading(intro)
    mast = f'<div class="mast"><h1>{escape(title)}</h1>{prose(intro)}</div>'
    header = mast
    if not digest:
        header += controls(digest=False)
    sections = digest_sections() if digest else sample_sections()
    toc = '<aside aria-label="Contents"><div>Contents</div>'
    if not digest:
        toc += '<a href="#command">Run discovery</a>'
    toc += "".join(f'<a href="#{key}">{label}</a>' for key, label, _, _ in sections)
    toc += '<a href="#reports">Reports and data</a></aside>'
    article = ""
    for key, _, note, content in sections:
        text = md(note).replace(f'<a id="{key}"></a>', "")
        article += f'<section id="{key}">{text}{content}</section>'
    reports = details("Guide to the reports", prose("outputs"))
    reuse = details(
        "Use another reference proteome",
        prose("reuse") + optional_commands("reuse-digest" if digest else "reuse-unknown"),
    )
    reports += details(
        "Run the Python examples",
        markdown(
            "Use the [notebook](AlphaNovo.ipynb) to run the analysis from saved reports. For a fresh analysis, work in your analysis directory and start with these imports."
        )
        + codebox("imports"),
        "Python",
    )
    other = (
        '<a href="sample.html">Identify the cell line</a>'
        if digest
        else '<a href="digest.html">Analyze astronaut muscle</a>'
    )
    lower = f'<section id="reports">{reports}{reuse}</section><div class="navline"><a href="#command">Back to the command</a>{other}</div>'
    body = f'<div class="layout"><main class="study">{header}<article>{article}{lower}</article><footer>{md("citations")}</footer></main>{toc}</div>'
    return page(title, body, active)
