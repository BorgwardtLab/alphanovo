# AlphaNovo discovery guides

[Try AlphaNovo in Colab](https://colab.research.google.com/github/MannLabs/alphanovo/blob/d3f4bd8cdff1caf6a30f8d6fa030fceb42ff7a08/demo/AlphaNovo.ipynb) and choose **Runtime → Run all**.
The [notebook](../AlphaNovo.ipynb) installs AlphaNovo and sequences three measured spectra. Readers can choose another example or supply their own file.
The two guides use saved reports from one unlabeled Thermo acquisition and six muscle biopsies from two astronauts.

## Build the static Space

From the repository root, run

```bash
uv run --python 3.12 demo/space/build.py
```

Open `dist/space/index.html` or serve that folder with `uv run --no-project python -m http.server --bind 127.0.0.1 --directory dist/space`. The folder contains the files for a static Hugging Face Space. Building it never publishes anything.

**Example spectra** shows saved AlphaNovo predictions for 38 measured spectra. Readers can compare the observed fragment ions with AlphaPeptDeep predictions and download the spectra, prediction CSVs and fragment tables. The static Space runs no inference. The command under each example runs AlphaNovo locally on that file.

The [study data](study/README.md) include all the peptide and acquisition counts used by the notebook. The notebook reads them from this checkout, an adjacent `AlphaNovo-examples.zip` or a pinned GitHub revision. To reproduce a report from your own predictions, replace the input paths in either guide.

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

Edit and run `demo/AlphaNovo.ipynb`. Clear the outputs above **Follow the two studies** so readers see their own predictions. Keep the study outputs and cell IDs so the build can place each command, paragraph and result without running the notebook.

After committing the notebook, set `COLAB_REVISION` to that commit and rebuild. Update the default in `walk.py` and the Colab links in the READMEs when publishing.

The complete prediction downloads are optional. Place both verified `AlphaNovo-HLA-inputs.zip` and `AlphaNovo-ISS-inputs.zip` in `dist/inputs/` to include them. Each archive contains predictions for full acquisitions, its own locked AlphaNovo environment and the data for the corresponding guide. The muscle archive includes the [Bruker reader](https://github.com/MannLabs/alphanovo/pull/385) for sequencing the original `.d` folders. The source checkout can analyze the saved prediction CSVs directly.

The pages embed [Mona Sans and Mona Sans Mono](https://github.com/github/mona-sans) under the [SIL Open Font License](fonts/OFL.txt).
