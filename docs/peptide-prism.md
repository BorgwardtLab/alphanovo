# Peptide-PRISM — where to get it

Notes from investigating how to obtain Peptide-PRISM (2026-06-09).

## What it is

**Peptide-PRISM** = *Proteogenomic Identification using Stratified Mixture models*.
It combines de novo peptide sequencing, efficient string search, and mixture-model
based FDR estimation to comprehensively identify MHC-I immunopeptidomes from mass
spectrometry, including cryptic / non-canonical peptides.

Original paper: Erhard et al., *Identification of the Cryptic HLA-I Immunopeptidome*,
Cancer Immunology Research 8(8):1018, 2020. (Local copy: `../1018.pdf`.)

## Relationship to GEDI

Peptide-PRISM is **part of / a plugin to GEDI**, the Erhard Lab's general-purpose
Java framework for genomic data (sequencing reads, sequences, annotations, genome
browser, etc.). GEDI also hosts their other tools (PRICE, GRAND SLAM, …).

## Getting it online — two routes

1. **GEDI framework — open on GitHub:**
   - Repo: <https://github.com/erhard-lab/gedi>
   - Releases: <https://github.com/erhard-lab/gedi/releases> (latest: Gedi 1.0.6a)
   - Run: download a release, unpack, `java -jar gedi.jar` (or double-click the jar
     to configure). Requires Java.
   - Install/config wiki:
     <https://github.com/erhard-lab/gedi/wiki/Installing-and-configuring-Gedi>

2. **Peptide-PRISM itself — gated via Würzburg, not a public GitHub asset:**
   - Lab software page: <https://erhard-lab.de/software> routes the Peptide-PRISM
     download through the JMU Würzburg "software for scientific purposes" portal:
     <https://www.uni-wuerzburg.de/sft/erfindungen-patente-und-lizenzen-jmu-und-ukw/download-software-for-scientific-purposes/>
   - The method is patented (USPTO "Systems and methods for identifying
     HLA-associated tumor peptides"), and there is **no dedicated Peptide-PRISM wiki
     page** (unlike PRICE / GRAND SLAM). Expect to request/download it through the
     Würzburg portal, possibly under a license agreement.

**Bottom line:** the open GEDI jar gets the framework and several tools immediately;
the Peptide-PRISM component most likely has to be obtained through the Würzburg
portal.

## Local availability

Searched `pool-mann-projects` (`/fs/gpfs41/lv12/fileset02/pool/pool-mann-projects`,
full read access via group `p_rw_pool-mann-projects`) on 2026-06-09:

- **By name:** no `Peptide-PRISM` / `PeptidePRISM` directory, jar, or script. The
  many `*prism*` hits were all unrelated (GraphPad Prism plot folders, Prism.js
  syntax highlighter, FASTA files like `Prismane.faa`).
- **By GEDI:** no real hits (only substring false positives like `regedit`).
- Conclusion: not present on pool-mann-projects — obtain it online as above.
