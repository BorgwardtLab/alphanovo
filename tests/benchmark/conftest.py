import pandas as pd
import pytest


@pytest.fixture
def prepared_hla_entries():
    def annotate(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(
            dataset="hla_test",
            species="hla_test",
            input_file=frame.rawbase + ".hdf",
            input_entry_id=frame.scan.astype(str),
            source_file=frame.rawbase + ".raw",
            source_spectrum_id=frame.scan.astype(str),
        )

    return annotate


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
            table = spectra.copy()
            table["mods"], table["mod_sites"] = "", ""
            path_table = path.with_suffix(".parquet")
            table.to_parquet(path_table, index=False)
            entries.append({"dataset": dataset, "species": species, "path": str(path_table)})
        return entries

    return write
