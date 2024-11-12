from pyprojroot import here
import h5py
import vaex
import pandas as pd
from pathlib import Path
from loguru import logger
# from tqdm.rich import tqdm
from tqdm import tqdm
from alphapeptseq.constants.constants import keys_required, dfs_required
from typing import Dict
def load_alphabase_hdf5(hdf5_path_in: Path) -> Dict[str, pd.DataFrame]:
    with h5py.File(hdf5_path_in, "r") as f:
        library = f["library"]
        # Create a vaex dataframe for each key in the hierarchy
        dfs = {}
        for key in dfs_required:
            logger.info(f"Building {key} df")
            datasets = list(library[key].keys())
            df = pd.DataFrame()
            for dataset in datasets:
                df[dataset] = library[key][dataset][:]
                if df[dataset].dtype == "object":
                    df[dataset] = df[dataset].astype(str)
                    df[dataset] = df[dataset].str.replace("b'", "'")
            dfs[key] = df
    return dfs

def alphabase2alphabase_vaex_worker(hdf5_path_in: Path, output_files_dir: Path):
    logger.info(f"hdf5_path_in: {hdf5_path_in}")
    dfs = load_alphabase_hdf5(hdf5_path_in)
    for key in dfs_required:
        logger.info(f"Exporting {key} df")
        df = dfs[key][list(set(keys_required) & set(dfs[key].columns))]
        # New file name with vaex, one per table
        vaex_path = Path(str(output_files_dir).replace('.hdf5', f'_{key}.hdf5'))
        hashed_filename = hash(str(hdf5_path_in.stem))
        df = df.assign(hashed_filename=pd.Series(hashed_filename, index=df.index))
        df_vaex = vaex.from_pandas(df)
        df_vaex.export(
            Path(str(vaex_path)) / hdf5_path_in.name.replace(".hdf", f"_{key}.hdf5")
        )
        logger.info(f"Exported {key} df")
    logger.info("Export complete for file")

def main():
    input_files_dir = here() / "data/metaptcm/v0.1"
    output_files_dir = here() / "data/metaptcm_mem_mapped/v0.1"

    input_files = list(input_files_dir.glob("*.hdf"))
    logger.info(f"Found {len(input_files)} input files")
    for input_file in tqdm(input_files, desc="Converting alphabase to vaex"):
        alphabase2alphabase_vaex_worker(input_file, output_files_dir)

if __name__ == "__main__":
    main()
