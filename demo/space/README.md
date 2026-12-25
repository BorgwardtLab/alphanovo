# AlphaNovo discovery guides

[Try AlphaNovo in Colab](https://colab.research.google.com/github/MannLabs/alphanovo/blob/98d738ee3d028b18a046834fa12ba9ea451b8094/demo/AlphaNovo.ipynb) and choose **Runtime → Run all**.
The [notebook](../AlphaNovo.ipynb) installs AlphaNovo and sequences three measured spectra. Readers can choose another example or supply their own file.
The two guides use saved reports from one unlabeled Thermo acquisition and six muscle biopsies from two astronauts.

## Build the static Space

From the repository root, run

```bash
uv run --python 3.12 demo/space/build.py
```

Open `dist/space/index.html` or serve that folder with `uv run --no-project python -m http.server --bind 127.0.0.1 --directory dist/space`. The folder contains the files for a static Hugging Face Space. Building it never publishes anything.

**Example spectra** shows saved AlphaNovo predictions for 38 measured spectra. Readers can compare the observed fragment ions with AlphaPeptDeep predictions and download the spectra, prediction CSVs and fragment tables. The static Space runs no inference. The command under each example runs AlphaNovo locally on that file.

The notebook fetches just the selected HDF file for inference. **Follow the two studies** downloads the [study data](https://huggingface.co/spaces/MannLabs/alphanovo/resolve/7434f781380309031869530a3c5a0dc08825ca3d/AlphaNovo-examples.zip?download=true) (5 MB). You can download the ZIP once and keep it beside the notebook. It contains all four HDF files, the discovery reports and the spectra behind the figures.

The site build fetches the same ZIP and the [site assets](https://huggingface.co/spaces/MannLabs/alphanovo/resolve/7434f781380309031869530a3c5a0dc08825ca3d/AlphaNovo-assets.zip?download=true) (0.9 MB) from the Space. It runs the study cells in a temporary Jupyter kernel and renders their results into the pages. It skips model installation and inference. To check the downloaded data, run `uv run --extra dev pytest tests/unit/test_discovery_examples.py` after building.

To test the published Space in Chrome, set `ALPHANOVO_SPACE_URL` to its Hugging Face viewer URL and run

```bash
uv run --extra dev --with playwright pytest tests/integration/test_discovery_guides.py
```

## Run live inference in Docker

The Docker build adds CPU inference for the four example files and for uploaded MGF files with up to 16 spectra and 2 MiB. The server processes uploads in a temporary directory. It calls [the paper’s plotting script](../../docs/mirror_plot.md) in a separate Python environment.

```bash
uv run --python 3.12 demo/space/build.py --docker
docker build -t alphanovo-demo dist/space-docker
docker run --rm -p 127.0.0.1:7860:7860 alphanovo-demo
```

Open [the local app](http://127.0.0.1:7860/try.html). To compare its predictions and measured peaks with the saved examples, run

```bash
ALPHANOVO_TEST_URL=http://127.0.0.1:7860 uv run --extra dev pytest tests/integration/test_discovery_space.py
```

## Update the guides

Keep cell IDs stable when editing `demo/AlphaNovo.ipynb`. Clear all outputs before committing. The build reads the notebook source and regenerates tables and figures from the pinned reports.

After committing the notebook, set `COLAB_REVISION` to that commit and rebuild. Update the default in `walk.py` and the Colab links in the READMEs when publishing.

Each guide links directly to the complete predictions on the Space. Both archives include a locked AlphaNovo environment and `fetch.py` for downloading the original acquisitions from PRIDE. The muscle archive includes the [Bruker reader](https://github.com/MannLabs/alphanovo/pull/385) for sequencing the original `.d` folders. When updating the data, pin the same Space revision in `bundles.py`, the notebook and these download links.

The pages embed [Mona Sans and Mona Sans Mono](https://github.com/github/mona-sans) under the SIL Open Font License. The site assets include the licence in `space/fonts/OFL.txt`.
