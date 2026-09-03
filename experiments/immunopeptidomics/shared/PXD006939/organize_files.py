import json
import shutil
from pathlib import Path

from loguru import logger
from pyprojroot import here
from tqdm import tqdm


def main() -> None:
    with open(here("scripts/misc/benchmarking/immunopeptidomics/file_mappings_exist.json")) as f:
        file_mappings = json.load(f)
    logger.success(f"Found {len(file_mappings)} keys in file_mappings_exist.json")

    relevant_files_dir = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/relevant_files/")
    relevant_files_dir.mkdir(parents=True, exist_ok=True)
    for hla_type, files in tqdm(file_mappings.items()):
        hla_type_dir = relevant_files_dir / hla_type
        hla_type_dir.mkdir(parents=True, exist_ok=True)
        for file_name in files:
            file = Path(file_name)
            if not file.exists():
                logger.error(f"File {file} does not exist")
            else:
                shutil.copy(file, hla_type_dir / file.name)
                logger.success(f"Copied {file} to {hla_type_dir / file.name}")


if __name__ == "__main__":
    main()
