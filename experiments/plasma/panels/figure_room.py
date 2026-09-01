import hashlib
import json
import os
from html import escape
from pathlib import Path

import typer

from experiments.plasma.panels.plasma_figure_narrative import PANELS

app = typer.Typer(add_completion=False)
MANUAL_TITLES = {
    "plasma_cross_donor_ig_legend": "Cross-donor IG source key",
    "plasma_sankey_grouped": "Grouped peptide-origin flow",
}


CATEGORY_ORDER = (
    "Main figure",
    "Search yield and origin",
    "IG cohort and private pairs",
    "BCR sequence validation",
    "Variable-to-constant junctions",
)

CURATED_STEMS = (
    "fig4",
    "plasma_search_yield",
    "plasma_partial_origins_pie",
    "plasma_dia_confirmed_origins",
    "plasma_sankey_grouped",
    "plasma_prep_replication",
    "plasma_all_peptide_sample_distance_matrix",
    "plasma_alphanovo_confirmation_curve",
    "plasma_origin_rarefaction",
    "plasma_origin_prep_complementarity",
    "ig_donor_spread",
    "plasma_ig_by_donor",
    "plasma_private_pair_counts",
    "plasma_private_pair_fractions",
    "plasma_cross_donor_ig_fractional",
    "plasma_cross_donor_ig_incidence",
    "plasma_cross_donor_ig_unique_source",
    "plasma_cross_donor_ig_legend",
    "plasma_private_ig_owner_heatmap",
    "plasma_private_ig_owner_rank",
    "plasma_bcr_retained_by_donor",
    "plasma_bcr_cdr_localization",
    "plasma_bcr_cdr_tracks",
    "plasma_bcr_overlapping_peptides",
    "plasma_bcr_ig_germline_sharing",
    "plasma_bcr_imgt_coverage",
    "plasma_vc_junction_mirrors",
)

DEFAULT_COLLAGE_STEMS = (
    "plasma_search_yield",
    "plasma_partial_origins_pie",
    "plasma_private_pair_counts",
    "plasma_private_pair_fractions",
    "plasma_bcr_imgt_coverage",
    "plasma_vc_junction_mirrors",
    "plasma_alphanovo_confirmation_curve",
    "plasma_bcr_cdr_localization",
    "plasma_origin_rarefaction",
)


def panel_category(path: Path) -> str:
    """Return the report-gallery category for one curated panel."""
    stem = path.stem
    if stem == "fig4":
        return "Main figure"
    if "vc_junction" in stem:
        return "Variable-to-constant junctions"
    if stem.startswith(
        ("plasma_bcr_", "plasma_private_ig", "plasma_private_pair", "plasma_cross_donor_ig")
    ) or stem in {
        "ig_donor_spread",
        "plasma_ig_by_donor",
    }:
        return "BCR sequence validation" if stem.startswith("plasma_bcr_") else "IG cohort and private pairs"
    return "Search yield and origin"


def panel_title(path: Path) -> str:
    """Return the registered title for one curated panel."""
    if path.stem == "fig4":
        return "Figure 4 — plasma personal proteome"
    notes = {note.stem: note for note in PANELS}
    if path.stem in notes:
        return notes[path.stem].title
    if path.stem not in MANUAL_TITLES:
        raise KeyError(f"panel narrative missing for {path.stem}")
    return MANUAL_TITLES[path.stem]


def _file_sha256(path: Path) -> str:
    """Return one file's SHA-256 without allocating its complete contents."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _script_json(value: object) -> str:
    """Serialize JSON without allowing data to terminate its script element."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")


def panel_assets(panel_dir: Path, science_path: Path, report_dir: Path) -> list[dict[str, object]]:
    """Build ordered report assets from one generation-bound panel directory.

    Parameters
    ----------
    panel_dir : pathlib.Path
        Directory containing current panel PNGs and optional same-stem PDFs.
    science_path : pathlib.Path
        JSON object mapping every curated stem to its question, interpretation, reading, and limit.
    report_dir : pathlib.Path
        Directory containing the emitted HTML, used to make relative asset URLs.

    Returns
    -------
    list[dict[str, object]]
        Ordered panel metadata ready for HTML serialization.
    """
    paths_by_stem = {stem: panel_dir / f"{stem}.png" for stem in CURATED_STEMS}
    missing = {stem for stem, path in paths_by_stem.items() if not path.is_file()}
    if missing:
        raise FileNotFoundError(f"curated panel PNGs missing: {sorted(missing)}")
    science = json.loads(science_path.read_text())
    if not isinstance(science, dict):
        raise TypeError(f"{science_path} must contain a JSON object")

    assets = []
    for stem in CURATED_STEMS:
        path = paths_by_stem[stem]
        if stem not in science:
            raise KeyError(f"panel science explanation missing for {stem}")
        digest = _file_sha256(path)
        pdf = path.with_suffix(".pdf")
        pdf_url = ""
        if pdf.is_file():
            pdf_digest = _file_sha256(pdf)
            pdf_url = f"{os.path.relpath(pdf, report_dir)}?v={pdf_digest[:12]}"
        assets.append(
            {
                "title": panel_title(path),
                "category": panel_category(path),
                "png": f"{os.path.relpath(path, report_dir)}?v={digest[:12]}",
                "pdf": pdf_url,
                "stem": stem,
                "science": science[stem],
            }
        )
    return assets


def panel_gallery(assets: list[dict[str, object]]) -> str:
    """Render categorized HTML gallery sections for the curated panel assets."""
    groups: dict[str, list[dict[str, object]]] = {category: [] for category in CATEGORY_ORDER}
    for asset in assets:
        groups.setdefault(asset["category"], []).append(asset)
    unknown = set(groups) - set(CATEGORY_ORDER)
    if unknown:
        raise ValueError(f"panel categories outside CATEGORY_ORDER: {sorted(unknown)}")
    sections = []
    for category in CATEGORY_ORDER:
        category_assets = groups.get(category, [])
        if not category_assets:
            continue
        cards = []
        for asset in category_assets:
            science = asset["science"]
            if not isinstance(science, dict):
                raise TypeError(f"panel science for {asset['stem']} is not an object")
            links = f'<a href="{escape(str(asset["png"]))}">PNG</a>'
            if asset["pdf"]:
                links += f' · <a href="{escape(str(asset["pdf"]))}">PDF</a>'
            science_html = (
                f'<p class="science-question"><strong>Question:</strong> {escape(science["question"])}</p>'
                f"<p><strong>Interpretation:</strong> {escape(science['takeaway'])}</p>"
                f'<details class="science-detail"><summary>Analysis definition and limit</summary>'
                f"<p><strong>Read as:</strong> {escape(science['read'])}</p>"
                f"<p><strong>Limit:</strong> {escape(science['caution'])}</p></details>"
            )
            cards.append(
                f'<article class="panel-card" data-panel-category="{escape(str(asset["category"]))}" '
                f'data-panel-stem="{escape(str(asset["stem"]))}" '
                f'data-panel-search="{escape((str(asset["title"]) + " " + str(asset["stem"]) + " " + science["question"] + " " + science["takeaway"]).lower())}">'
                f'<img loading="lazy" src="{escape(str(asset["png"]))}" alt="{escape(str(asset["title"]))}" data-lightbox>'
                f'<div class="panel-copy"><h3>{escape(str(asset["title"]))}</h3>{science_html}'
                f'<p class="small">{links} · <code>{escape(str(asset["stem"]))}</code></p>'
                f'<button class="add-from-atlas" type="button" data-add-stem="{escape(str(asset["stem"]))}">Add to collage</button>'
                f"</div></article>"
            )
        sections.append(
            f'<details class="panel-group" open><summary>{escape(category)} <span>({len(cards)})</span></summary>'
            f'<div class="panel-gallery">{"".join(cards)}</div></details>'
        )
    return "".join(sections)


def _artifact_links(panel_dir: Path, bundle_root: Path, report_dir: Path) -> str:
    """Render data links relative to the report for both bundle and rebuilt layouts."""

    def href(path: Path) -> str:
        return escape(os.path.relpath(path, report_dir))

    return (
        '<section id="files"><h2>Data behind this document</h2><div class="artifact-list">'
        f'<div class="artifact"><h3>Current panels</h3><a href="{href(panel_dir)}">PNG, PDF and SVG files</a></div>'
        '<div class="artifact"><h3>Partial-origin mapping</h3>'
        f'<a href="{href(bundle_root / "results/partial_origins_resolved9/partial_origin_assignments.tsv")}">assignments TSV</a> · '
        f'<a href="{href(bundle_root / "results/partial_origins_resolved9/partial_origin_summary.json")}">summary JSON</a></div>'
        '<div class="artifact"><h3>Current BCR mappings</h3>'
        f'<a href="{href(bundle_root / "results/bcr/04_match_repertoires/peptide_matches.tsv")}">repertoire matches</a> · '
        f'<a href="{href(bundle_root / "results/bcr/05_place_regions/peptide_regions.tsv")}">IMGT/CDR placements</a></div>'
        '<div class="artifact"><h3>Bundle provenance</h3>'
        f'<a href="{href(bundle_root / "provenance/bundle_summary.json")}">generation summary</a> · '
        f'<a href="{href(bundle_root / "provenance/bundle_manifest.tsv")}">file manifest</a></div></div></section>'
    )


def build_html(panel_dir: Path, science_path: Path, output: Path, bundle_root: Path) -> str:
    """Return the complete interactive figure-room document."""
    assets = panel_assets(panel_dir, science_path, output.parent)
    replacements = {
        "__PANEL_GALLERY__": panel_gallery(assets),
        "__PANEL_COUNT__": str(len(assets)),
        "__PANEL_DATA__": _script_json(assets),
        "__PANEL_CATEGORIES__": "".join(f"<option>{escape(category)}</option>" for category in CATEGORY_ORDER),
        "__DEFAULT_COLLAGE__": _script_json(DEFAULT_COLLAGE_STEMS),
        "__ARTIFACT_LINKS__": _artifact_links(panel_dir, bundle_root, output.parent),
    }
    missing_tokens = [token for token in replacements if token not in TEMPLATE]
    if missing_tokens:
        raise RuntimeError(f"template lacks substitution tokens: {missing_tokens}")
    html = TEMPLATE
    for token, value in replacements.items():
        html = html.replace(token, value)
    return html


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Plasma personal-proteome figure room</title>
<style>
:root{--night:#2e3440;--card:#3b4252;--raised:#434c5e;--border:#4c566a;--text:#d8dee9;--heading:#eceff4;--frost:#88c0d0;--good:#a3be8c;--warn:#ebcb8b;--bad:#bf616a;--muted:#9aa5b1;--ink:#2e3440}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--night);color:var(--text);font:15px/1.5 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}a{color:var(--frost)}code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#242933;padding:.1rem .35rem;border-radius:.25rem}nav{position:sticky;top:0;z-index:20;background:rgba(46,52,64,.95);backdrop-filter:blur(10px);border-bottom:1px solid var(--border)}nav .inner{max-width:1480px;margin:auto;display:flex;gap:1.2rem;align-items:center;padding:.75rem 1.2rem;overflow:auto;white-space:nowrap}nav strong{color:var(--heading);margin-right:auto}nav a{text-decoration:none;color:var(--text);font-size:.9rem}main{max-width:1480px;margin:auto;padding:2rem 1.2rem 5rem}.hero{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(320px,.8fr);gap:1rem;align-items:stretch}.card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:1.1rem;box-shadow:0 8px 24px rgba(0,0,0,.12)}h1,h2,h3{color:var(--heading);line-height:1.2}h1{font-size:clamp(2rem,5vw,4rem);margin:.2rem 0 .8rem;letter-spacing:-.04em}h2{margin:3rem 0 1rem;font-size:1.6rem}h3{margin:.2rem 0 .65rem;font-size:1rem}.eyebrow{text-transform:uppercase;letter-spacing:.14em;color:var(--frost);font-size:.78rem;font-weight:700}.lede{font-size:1.08rem;max-width:78ch}.notice{border-left:4px solid var(--warn);background:#353b48;padding:.85rem 1rem;border-radius:6px;margin:1rem 0}.metrics{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.7rem}.metric{background:var(--raised);border:1px solid var(--border);border-radius:9px;padding:.8rem}.metric .value{font-size:1.7rem;color:var(--heading);font-weight:750}.metric .label{color:var(--muted);font-size:.82rem}.pill{display:inline-block;border-radius:999px;padding:.2rem .55rem;font-size:.76rem;font-weight:700;color:var(--ink)}.strong{background:var(--good)}.tentative{background:var(--warn)}.unresolved{background:var(--bad);color:var(--heading)}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}.grid.three{grid-template-columns:repeat(3,minmax(0,1fr))}.figure-card{padding:.55rem;background:#f7f7f7}.figure-card img{display:block;width:100%;height:auto;cursor:zoom-in}.figure-card figcaption{color:#39414d;background:#f7f7f7;padding:.7rem .55rem .3rem;font-size:.86rem}.wide{grid-column:1/-1}.calibration{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem}.tier-box{background:var(--raised);border:1px solid var(--border);border-radius:9px;padding:.85rem}.tier-box strong{color:var(--heading)}.table-shell{overflow:auto;border:1px solid var(--border);border-radius:9px}table{width:100%;border-collapse:collapse;min-width:900px;background:var(--card)}th,td{padding:.55rem .65rem;border-bottom:1px solid var(--border);text-align:left;vertical-align:top}th{position:sticky;top:0;background:var(--raised);color:var(--heading);font-size:.78rem;text-transform:uppercase;letter-spacing:.04em}td{font-size:.86rem}tr:hover td{background:#414958}.controls{display:grid;grid-template-columns:2fr repeat(3,1fr);gap:.65rem;margin-bottom:.8rem}.controls input,.controls select{width:100%;border:1px solid var(--border);border-radius:7px;background:#242933;color:var(--text);padding:.65rem}.pagination{display:flex;align-items:center;gap:.6rem;margin:.8rem 0}.pagination button,.download{border:1px solid var(--border);background:var(--raised);color:var(--text);border-radius:7px;padding:.55rem .75rem;cursor:pointer;text-decoration:none}.pagination button:disabled{opacity:.4;cursor:not-allowed}.state{color:var(--muted);font-size:.88rem}.artifact-list{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.7rem}.artifact{background:var(--raised);border:1px solid var(--border);border-radius:8px;padding:.75rem}.artifact a{word-break:break-all}dialog{max-width:min(96vw,1500px);border:1px solid var(--border);border-radius:10px;background:var(--card);color:var(--text);padding:.7rem}dialog img{max-width:100%;display:block}dialog::backdrop{background:rgba(20,24,31,.85)}.close{float:right;background:var(--bad);color:white;border:0;border-radius:6px;padding:.4rem .65rem;cursor:pointer}.small{font-size:.82rem;color:var(--muted)}@media(max-width:900px){.hero,.grid,.grid.three,.calibration,.artifact-list{grid-template-columns:1fr}.controls{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,1fr)}}
.panel-toolbar{display:grid;grid-template-columns:2fr 1fr auto;gap:.65rem;margin-bottom:.8rem}.panel-toolbar input,.panel-toolbar select{width:100%;border:1px solid var(--border);border-radius:7px;background:#242933;color:var(--text);padding:.65rem}.panel-toolbar button{border:1px solid var(--border);border-radius:7px;background:var(--raised);color:var(--text);padding:.65rem .85rem;cursor:pointer}.panel-group{margin:1rem 0;border:1px solid var(--border);border-radius:10px;background:var(--card);overflow:hidden}.panel-group>summary{cursor:pointer;padding:.85rem 1rem;background:var(--raised);color:var(--heading);font-weight:700}.panel-group>summary span{color:var(--muted);font-weight:500}.panel-gallery{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem;padding:1rem}.panel-card{background:#f7f7f7;border-radius:9px;overflow:hidden;color:#39414d;border:1px solid #d8dee9}.panel-card img{display:block;width:100%;height:auto;cursor:zoom-in}.panel-copy{padding:.75rem}.panel-copy h3{color:#2e3440}.panel-copy p{margin:.35rem 0}.panel-copy code{background:#e5e9f0;color:#2e3440}.panel-card[hidden]{display:none}@media(max-width:900px){.panel-gallery,.panel-toolbar{grid-template-columns:1fr}}
</style>
<style>
.analysis-terms{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem}.analysis-term{border-left:3px solid var(--frost);padding:.15rem .8rem}.analysis-term dt{color:var(--heading);font-weight:750}.analysis-term dd{margin:.15rem 0;color:var(--text)}
.collage-toolbar{display:grid;grid-template-columns:minmax(16rem,2fr) auto auto auto auto;gap:.6rem;align-items:center;margin:1rem 0}.collage-toolbar select,.collage-toolbar button,.collage-actions button{border:1px solid var(--border);border-radius:7px;background:#242933;color:var(--text);padding:.58rem .72rem;font:inherit}.collage-toolbar button,.collage-actions button{cursor:pointer}.collage-state{color:var(--muted);font-variant-numeric:tabular-nums}
.collage-grid{display:grid;grid-template-columns:repeat(var(--collage-columns,3),minmax(0,1fr));gap:1rem;align-items:start}.collage-card{background:var(--card);border:1px solid var(--border);border-radius:10px;overflow:hidden;box-shadow:0 6px 18px rgba(0,0,0,.18)}.collage-card.dragging{opacity:.35}.collage-card.drop-target{outline:3px solid var(--frost);outline-offset:2px}.collage-card img{display:block;width:100%;height:auto;background:white;cursor:zoom-in}.collage-copy{padding:.8rem}.collage-copy h3{font-size:1rem;margin:0 0 .4rem}.collage-copy p{font-size:.9rem;margin:.35rem 0}.collage-actions{display:flex;gap:.35rem;margin-top:.65rem}.collage-actions button{padding:.3rem .5rem;font-size:.8rem}.collage-actions .remove{margin-left:auto;color:#f4c4c4}.drag-hint{cursor:grab;color:var(--muted);user-select:none}.science-detail{margin:.55rem 0}.science-detail summary{cursor:pointer;color:var(--frost)}.science-detail p{margin:.45rem 0}.panel-copy p{margin:.45rem 0}
.panel-copy .add-from-atlas{border:1px solid #8f9baa;border-radius:6px;background:#e5e9f0;color:#2e3440;padding:.4rem .6rem;cursor:pointer}.panel-copy .add-from-atlas:disabled{cursor:default;opacity:.55}
@media(max-width:900px){.analysis-terms{grid-template-columns:1fr}.collage-toolbar{grid-template-columns:1fr 1fr}.collage-toolbar select:first-child{grid-column:1/-1}.collage-grid{grid-template-columns:1fr!important}}
@media print{body{background:white;color:black}nav,.hero,#panels,#explorer,#files,dialog{display:none!important}main{max-width:none;padding:0}#methods{margin:0 0 8mm}.analysis-terms{grid-template-columns:repeat(4,minmax(0,1fr));gap:4mm}.analysis-term{border-left-color:#555}.analysis-term dt,.analysis-term dd{color:black;font-size:9pt}#collage{margin:0}#collage>p,.collage-toolbar,.collage-actions{display:none!important}.collage-grid{grid-template-columns:repeat(2,minmax(0,1fr))!important;gap:8mm}.collage-card{border:1px solid #777;box-shadow:none;break-inside:avoid}.collage-copy h3,.collage-copy p{color:black}}
</style>
</head>
<body>
<nav><div class="inner"><strong>Plasma personal-proteome figure room</strong><a href="#collage">Meeting collage</a><a href="#panels">Candidate plots</a><a href="#methods">Analysis terms</a><a href="#files">Files</a></div></nav>
<main>
<section class="hero">
<div class="card"><div class="eyebrow">Johannes Müller-Reif discussion copy</div><h1>Plasma personal-proteome figure room</h1><p class="lede">One document for selecting and arranging the current plasma, repertoire, and partial-origin results. The copy assumes mass-spectrometry and blood-proteomics expertise; it defines only constructs introduced by this analysis.</p><div class="notice"><strong>Use the collage first.</strong> Drag plots into discussion order, remove weak panels, and print the result. The candidate shelf below holds the nonredundant alternatives.</div></div>
<div class="card"><div class="metrics"><div class="metric"><div class="value">47,438</div><div class="label">origin-population peptides</div></div><div class="metric"><div class="value">32,736</div><div class="label">strict-unassigned peptides</div></div><div class="metric"><div class="value">369</div><div class="label">expanded IG matches</div></div><div class="metric"><div class="value">32,367</div><div class="label">still unassigned</div></div></div><p class="small">The partial outer ring applies exact, PR #290 anchor-bag, and full generalized mass-equivalent matching at the nine-resolved-residue floor.</p></div>
</section>

<section id="methods"><h2>Analysis terms</h2><dl class="analysis-terms">
<div class="analysis-term"><dt>Origin population</dt><dd>The 47,438 accepted peptide sequences with at least nine model-resolved residues that enter source assignment.</dd></div>
<div class="analysis-term"><dt>Accepted</dt><dd>Retained by the paired-DIA search at peptide <em>q</em> ≤ 0.01. Acceptance supports detection, not sequence correctness or biological origin.</dd></div>
<div class="analysis-term"><dt>Strict origin</dt><dd>The first searched source class that explains the complete proposed sequence under the prespecified source-priority rule.</dd></div>
<div class="analysis-term"><dt>Partial outer ring</dt><dd>The outer ring subdivides only the 32,736 strict-unassigned peptides. It contains 369 pooled IG-compatible peptides and 32,367 that remain unassigned.</dd></div>
<div class="analysis-term"><dt>Expanded relation</dt><dd>Matching is ordered exact, composition-preserving anchor bag at fixed offsets, then full generalized mass-equivalent expansion including modified spellings. I/L is collapsed throughout.</dd></div>
<div class="analysis-term"><dt>Private peptide-repertoire pair</dt><dd>A peptide paired with the sole donor repertoire containing it among these 18 repertoires. “Private” is cohort-local, not population-private.</dd></div>
<div class="analysis-term"><dt>Owner detection</dt><dd>The repertoire owner's paired plasma DIA contains that private peptide. “Owner + others” means the owner and at least one other donor contain it.</dd></div>
<div class="analysis-term"><dt>Inference limit</dt><dd>The hatched outer wedge is sequence compatibility, not a second identification. This plasma mapping has no source-specific shuffled-catalogue control.</dd></div>
</dl></section>

<section id="collage"><h2>Meeting collage</h2><p>Drag cards, or use the arrow buttons, to set the narrative. Remove changes only this collage. Print saves the collage without the controls.</p><div class="collage-toolbar"><select id="collage-add-select" aria-label="Plot to add"></select><button id="collage-add-button" type="button">Add plot</button><select id="collage-columns" aria-label="Collage columns"><option value="2">2 columns</option><option value="3" selected>3 columns</option></select><button id="collage-reset" type="button">Reset</button><button id="collage-print" type="button">Print collage</button></div><p class="collage-state" id="collage-state"></p><div class="collage-grid" id="collage-grid"></div></section>

<section id="panels"><h2>Candidate plots</h2><p>Current, nonredundant plots only. Each note states the scientific question, interpretation, and analysis-specific limit.</p><div class="notice"><strong>Current boundary:</strong> The downstream 32,270-peptide template-attribution exploration used the superseded wildcard-bag mapping and is excluded here. The partial outer ring is the current outer-ring result.</div><div class="panel-toolbar"><input id="panel-search" placeholder="Filter question, result, title, or filename"><select id="panel-category"><option value="">All categories</option>__PANEL_CATEGORIES__</select><button id="panel-reset" type="button">Reset</button></div><p class="state" id="panel-state">__PANEL_COUNT__ candidate plots</p>__PANEL_GALLERY__</section>

__ARTIFACT_LINKS__
</main>
<dialog id="lightbox"><button class="close" onclick="this.parentElement.close()">Close</button><img alt="Expanded visualization"></dialog>
<script id="panel-data" type="application/json">__PANEL_DATA__</script>
<script id="default-collage" type="application/json">__DEFAULT_COLLAGE__</script>
<script>
const panelAssets=JSON.parse(document.getElementById('panel-data').textContent);
const defaultCollage=JSON.parse(document.getElementById('default-collage').textContent);
const panelByStem=new Map(panelAssets.map(asset=>[asset.stem,asset]));
const collageKey='plasma-personal-proteome-collage-v2';
let draggedStem='';
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const uniqueValidStems=stems=>[...new Set(stems)].filter(stem=>panelByStem.has(stem));
function loadCollage(){
  try{
    const saved=JSON.parse(localStorage.getItem(collageKey));
    if(saved&&Array.isArray(saved.stems)){
      return {stems:uniqueValidStems(saved.stems),columns:saved.columns===2?2:3};
    }
  }catch(error){}
  return {stems:uniqueValidStems(defaultCollage),columns:3};
}
let collage=loadCollage();
function saveCollage(){
  try{localStorage.setItem(collageKey,JSON.stringify(collage))}catch(error){}
}
function openLightbox(src){
  const box=document.getElementById('lightbox');
  box.querySelector('img').src=src;
  box.showModal();
}
function syncCollageControls(){
  const remaining=panelAssets.filter(asset=>!collage.stems.includes(asset.stem));
  const select=document.getElementById('collage-add-select');
  select.innerHTML=remaining.map(asset=>`<option value="${esc(asset.stem)}">${esc(asset.title)}</option>`).join('');
  select.disabled=remaining.length===0;
  document.getElementById('collage-add-button').disabled=remaining.length===0;
  document.getElementById('collage-columns').value=String(collage.columns);
  document.getElementById('collage-state').textContent=`${collage.stems.length} plots · ${collage.columns} columns`;
  document.querySelectorAll('.add-from-atlas').forEach(button=>{
    const added=collage.stems.includes(button.dataset.addStem);
    button.disabled=added;
    button.textContent=added?'In collage':'Add to collage';
  });
}
function renderCollage(){
  const grid=document.getElementById('collage-grid');
  grid.style.setProperty('--collage-columns',collage.columns);
  grid.innerHTML=collage.stems.map(stem=>{
    const asset=panelByStem.get(stem);
    const science=asset.science;
    return `<article class="collage-card" draggable="true" data-stem="${esc(stem)}">
      <img src="${esc(asset.png)}" alt="${esc(asset.title)}" data-lightbox>
      <div class="collage-copy"><h3>${esc(asset.title)}</h3>
      <p><strong>Question:</strong> ${esc(science.question)}</p>
      <p><strong>Interpretation:</strong> ${esc(science.takeaway)}</p>
      <p><strong>Limit:</strong> ${esc(science.caution)}</p>
      <div class="collage-actions"><span class="drag-hint" title="Drag to reorder">Drag</span>
      <button type="button" data-action="left" aria-label="Move ${esc(asset.title)} left">←</button>
      <button type="button" data-action="right" aria-label="Move ${esc(asset.title)} right">→</button>
      <button class="remove" type="button" data-action="remove">Remove</button></div></div>
    </article>`;
  }).join('');
  syncCollageControls();
}
function addToCollage(stem){
  if(!panelByStem.has(stem)||collage.stems.includes(stem))return;
  collage.stems.push(stem);
  saveCollage();
  renderCollage();
}
function moveCollage(stem,delta){
  const index=collage.stems.indexOf(stem);
  const destination=index+delta;
  if(index<0||destination<0||destination>=collage.stems.length)return;
  [collage.stems[index],collage.stems[destination]]=[collage.stems[destination],collage.stems[index]];
  saveCollage();
  renderCollage();
}
function filterPanels(){
  const query=document.getElementById('panel-search').value.trim().toLowerCase();
  const category=document.getElementById('panel-category').value;
  let visible=0;
  document.querySelectorAll('#panels .panel-card').forEach(card=>{
    const show=(!query||card.dataset.panelSearch.includes(query))&&(!category||card.dataset.panelCategory===category);
    card.hidden=!show;
    if(show)visible++;
  });
  document.querySelectorAll('#panels .panel-group').forEach(group=>{group.hidden=![...group.querySelectorAll('.panel-card')].some(card=>!card.hidden)});
  document.getElementById('panel-state').textContent=`${visible} candidate plots`;
}
document.getElementById('collage-add-button').onclick=()=>addToCollage(document.getElementById('collage-add-select').value);
document.getElementById('collage-columns').onchange=event=>{collage.columns=Number(event.target.value);saveCollage();renderCollage()};
document.getElementById('collage-reset').onclick=()=>{collage={stems:[...defaultCollage],columns:3};saveCollage();renderCollage()};
document.getElementById('collage-print').onclick=()=>window.print();
document.getElementById('collage-grid').addEventListener('click',event=>{
  const button=event.target.closest('button[data-action]');
  if(!button)return;
  const stem=button.closest('.collage-card').dataset.stem;
  if(button.dataset.action==='remove'){
    collage.stems=collage.stems.filter(value=>value!==stem);
    saveCollage();
    renderCollage();
  }else{
    moveCollage(stem,button.dataset.action==='left'?-1:1);
  }
});
document.getElementById('collage-grid').addEventListener('dragstart',event=>{
  const card=event.target.closest('.collage-card');
  if(!card)return;
  draggedStem=card.dataset.stem;
  event.dataTransfer.effectAllowed='move';
  event.dataTransfer.setData('text/plain',draggedStem);
  requestAnimationFrame(()=>card.classList.add('dragging'));
});
document.getElementById('collage-grid').addEventListener('dragover',event=>{
  event.preventDefault();
  document.querySelectorAll('.collage-card.drop-target').forEach(card=>card.classList.remove('drop-target'));
  const target=event.target.closest('.collage-card');
  if(target&&target.dataset.stem!==draggedStem)target.classList.add('drop-target');
});
document.getElementById('collage-grid').addEventListener('drop',event=>{
  event.preventDefault();
  const target=event.target.closest('.collage-card');
  const withoutDragged=collage.stems.filter(stem=>stem!==draggedStem);
  const destination=target?withoutDragged.indexOf(target.dataset.stem):withoutDragged.length;
  withoutDragged.splice(destination<0?withoutDragged.length:destination,0,draggedStem);
  collage.stems=uniqueValidStems(withoutDragged);
  draggedStem='';
  saveCollage();
  renderCollage();
});
document.getElementById('collage-grid').addEventListener('dragend',()=>{
  draggedStem='';
  document.querySelectorAll('.collage-card').forEach(card=>card.classList.remove('dragging','drop-target'));
});
document.addEventListener('click',event=>{
  const image=event.target.closest('img[data-lightbox]');
  if(image)openLightbox(image.src);
  const addButton=event.target.closest('.add-from-atlas');
  if(addButton)addToCollage(addButton.dataset.addStem);
});
document.getElementById('panel-search').addEventListener('input',filterPanels);
document.getElementById('panel-category').addEventListener('change',filterPanels);
document.getElementById('panel-reset').onclick=()=>{document.getElementById('panel-search').value='';document.getElementById('panel-category').value='';filterPanels()};
renderCollage();
</script>
</body></html>"""


def _write_html_atomic(output: Path, html: str) -> None:
    """Publish complete HTML or leave the prior report untouched."""
    temporary = output.with_name(f".{output.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"stale figure-room staging file: {temporary}")
    try:
        temporary.write_text(html, encoding="utf-8")
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


@app.command()
def render(
    panel_dir: Path = typer.Option(..., "--panel-dir", help="Generation-bound panel PNG/PDF directory."),
    science_path: Path = typer.Option(..., "--science-path", help="Per-panel science explanation JSON."),
    bundle_root: Path = typer.Option(..., "--bundle-root", help="Generation-bound source-data bundle."),
    output: Path = typer.Option(..., "--output", help="HTML destination."),
) -> None:
    """Build the current interactive plasma figure room."""
    if output.suffix.lower() != ".html":
        raise ValueError(f"figure-room output must be HTML: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_html_atomic(output, build_html(panel_dir, science_path, output, bundle_root))
    typer.echo(f"{output} ({output.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    app()
