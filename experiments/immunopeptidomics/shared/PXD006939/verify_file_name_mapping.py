import json
from pathlib import Path

from loguru import logger
from pyprojroot import here


def main() -> None:
    immunopeptidomics_folder_home = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/")

    file_mappings_path = Path("scripts/misc/immunopeptidomics/file_mappings.json")
    with file_mappings_path.open() as f:
        file_mappings = json.load(f)

    file_mappings_exist = {}
    for key, value in file_mappings.items():
        file_mappings_exist[key] = []
        for file_name in value:
            file_path = immunopeptidomics_folder_home / file_name
            file_path = file_path.with_suffix(".raw")
            if not file_path.exists():
                logger.error(f"File {file_path} does not exist for {key}")
            else:
                file_mappings_exist[key].append(str(file_path))

    file_mappings_exist_path = Path(here() / "scripts/misc/immunopeptidomics/file_mappings_exist.json")
    with file_mappings_exist_path.open("w") as f:
        json.dump(file_mappings_exist, f, indent=4)


if __name__ == "__main__":
    main()
