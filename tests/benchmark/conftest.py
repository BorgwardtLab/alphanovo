import pandas as pd
import pytest


@pytest.fixture
def labeled_references(tmp_path):
    def write(frame: pd.DataFrame) -> list[dict[str, str]]:
        entries = []
        for (dataset, species), spectra in frame.groupby(["dataset", "species"], sort=False):
            path = tmp_path / "references" / dataset / f"{species}.mgf"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w") as handle:
                for row in spectra.itertuples(index=False):
                    handle.write(
                        f"BEGIN IONS\nTITLE={row.source_spectrum_id}\n"
                        f"SOURCE_FILE={row.source_file}\nSOURCE_SPECTRUM_ID={row.source_spectrum_id}\n"
                        f"SEQ={row.sequence}\nPEPMASS=500.0\nCHARGE=2+\n100.0 1.0\nEND IONS\n"
                    )
            entries.append({"dataset": dataset, "species": species, "path": str(path)})
        return entries

    return write
