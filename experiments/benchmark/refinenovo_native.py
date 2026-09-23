"""Prepare RefineNovo's unchanged author CUDA imputer outside inference."""

import importlib
import importlib.util
import json
import os
import platform
import runpy
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

import torch
import typer
from torch.utils import cpp_extension

ARCHITECTURES = "7.5;8.0;8.6;8.9;9.0"
SOURCE_NAMES = ("imputer.cpp", "imputer.cu", "best_alignment.cu")
app = typer.Typer(help=__doc__, no_args_is_help=True, add_completion=False)


def file_identity(path: Path) -> dict:
    """Record a native artifact path and size without reading its contents."""
    path = path.resolve(strict=True)
    return {"path": str(path), "size": path.stat().st_size}


def _readonly(path: Path) -> None:
    if path.stat().st_mode & 0o222:
        raise ValueError(f"RefineNovo imputer artifact must be read-only: {path}")


def _library_path(path: str) -> Path:
    library = Path(path)
    if not library.is_absolute() or library.name != "imputer_fn.so":
        raise ValueError("REFINENOVO_IMPUTER_LIBRARY must be an absolute imputer_fn.so path")
    library = library.resolve(strict=True)
    _readonly(library)
    _readonly(library.parent)
    return library


def load_artifact(manifest: Path) -> dict:
    """Load a native build record and check architecture and library layout."""
    manifest = manifest.resolve(strict=True)
    _readonly(manifest)
    _readonly(manifest.parent)
    payload = json.loads(manifest.read_text())
    if payload["schema_version"] != 1 or payload["kind"] != "refinenovo_immutable_imputer":
        raise ValueError("Unsupported RefineNovo imputer manifest")
    library_identity = payload["library"]
    library = _library_path(library_identity["path"])
    if library.parent != manifest.parent:
        raise ValueError("RefineNovo imputer library must be in the artifact directory")
    build = payload["build"]
    if build["architectures"] != ARCHITECTURES:
        raise ValueError("RefineNovo imputer CUDA architecture set changed")
    return payload


def _fresh_imputer() -> None:
    if any(name in sys.modules for name in ("imputer_fn", "torch_imputer", "torch_imputer.imputer")):
        raise RuntimeError("RefineNovo imputer must be selected before its first import")


def _load_imputer(library: Path) -> ModuleType:
    _fresh_imputer()
    package = importlib.util.find_spec("torch_imputer")
    if package is None or not package.submodule_search_locations:
        raise ImportError("RefineNovo author torch_imputer package is missing")
    source_root = Path(next(iter(package.submodule_search_locations))).resolve(strict=True)
    expected_sources = [source_root / name for name in SOURCE_NAMES]
    extension_spec = importlib.util.spec_from_file_location("imputer_fn", library)
    if extension_spec is None or extension_spec.loader is None:
        raise ImportError(f"Cannot load RefineNovo imputer artifact: {library}")
    extension = importlib.util.module_from_spec(extension_spec)
    extension_spec.loader.exec_module(extension)

    def load_prepared(name: str, sources: list[str]) -> ModuleType:
        if name != "imputer_fn" or [Path(source).resolve(strict=True) for source in sources] != expected_sources:
            raise RuntimeError("Unexpected RefineNovo native compilation request")
        return extension

    original_load = cpp_extension.load
    try:
        # Only the author's eager import sees this interception. Inference never
        # invokes ninja or touches a torch_extensions lock or build directory.
        cpp_extension.load = load_prepared
        return importlib.import_module("torch_imputer.imputer")
    finally:
        cpp_extension.load = original_load


def _private_destination(path: Path, protected: list[Path]) -> Path:
    if os.path.lexists(path):
        raise FileExistsError(f"Native preparation destination already exists: {path}")
    path = path.resolve()
    if any(path == root or path.is_relative_to(root) for root in protected):
        raise ValueError(f"Native preparation must not write an author runtime or JIT cache: {path}")
    return path


@app.command()
def prepare(
    source_dir: Path = typer.Option(..., exists=True, file_okay=False),
    build_dir: Path = typer.Option(..., help="New private build directory; never an existing JIT cache."),
    artifact_dir: Path = typer.Option(..., help="New non-JIT artifact directory, sealed after copying."),
) -> None:
    """Compile the exact author sources in the currently activated CTC environment.

    Parameters
    ----------
    source_dir : pathlib.Path
        Author ``imputer-pytorch/torch_imputer`` source directory.
    build_dir : pathlib.Path
        New private build destination; retained for compiler evidence.
    artifact_dir : pathlib.Path
        Separate new directory for a copied library and sealed manifest.
    """
    if not sys.dont_write_bytecode:
        raise ValueError("Native preparation requires python -B or PYTHONDONTWRITEBYTECODE=1")
    _fresh_imputer()
    source_dir = source_dir.resolve(strict=True)
    sources = [str((source_dir / name).resolve(strict=True)) for name in SOURCE_NAMES]
    protected = [source_dir, Path(sys.prefix).resolve(), Path(torch.__file__).resolve().parent]
    protected.append(Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "torch_extensions")
    if "TORCH_EXTENSIONS_DIR" in os.environ:
        protected.append(Path(os.environ["TORCH_EXTENSIONS_DIR"]).resolve())
    build_dir = _private_destination(build_dir, protected)
    artifact_dir = _private_destination(artifact_dir, protected)
    if build_dir.is_relative_to(artifact_dir) or artifact_dir.is_relative_to(build_dir):
        raise ValueError("Build and immutable artifact directories must be separate")
    if cpp_extension.CUDA_HOME is None:
        raise ValueError("The activated CTC environment must expose CUDA_HOME and nvcc")
    build_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    artifact_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    previous = {key: os.environ.get(key) for key in ("TORCH_CUDA_ARCH_LIST", "TORCH_EXTENSIONS_DIR")}
    os.environ["TORCH_CUDA_ARCH_LIST"] = ARCHITECTURES
    os.environ["TORCH_EXTENSIONS_DIR"] = str(build_dir / "unused-jit-cache")
    try:
        cpp_extension.load(
            name="imputer_fn",
            sources=sources,
            build_directory=str(build_dir),
            with_cuda=True,
            verbose=True,
        )
        built = build_dir / "imputer_fn.so"
        library = artifact_dir / "imputer_fn.so"
        shutil.copyfile(built, library)
        library.chmod(0o444)
        payload = {
            "schema_version": 1,
            "kind": "refinenovo_immutable_imputer",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "library": file_identity(library),
            "build": {"architectures": ARCHITECTURES, "directory": str(build_dir)},
        }
        manifest = artifact_dir / "manifest.json"
        with manifest.open("x") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        manifest.chmod(0o444)
        artifact_dir.chmod(0o555)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    load_artifact(manifest)
    typer.echo(str(manifest))


def _prepared_author() -> tuple[Path, ModuleType]:
    library = _library_path(os.environ["REFINENOVO_IMPUTER_LIBRARY"])
    if not sys.dont_write_bytecode:
        raise ValueError("Native inference requires python -B or PYTHONDONTWRITEBYTECODE=1")
    return library, _load_imputer(library)


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def run(ctx: typer.Context) -> None:
    """Load the prepared imputer, then pass arguments unchanged to the author.

    Parameters
    ----------
    ctx : typer.Context
        Author arguments supplied after ``run --``.
    """
    _prepared_author()
    previous = sys.argv
    try:
        sys.argv = ["RefineNovo.RefineNovo", *ctx.args]
        runpy.run_module("RefineNovo.RefineNovo", run_name="__main__")
    finally:
        sys.argv = previous


@app.command()
def probe() -> None:
    """Exercise actual CUDA best_alignment and print deterministic native evidence."""
    library, author = _prepared_author()
    device = torch.device("cuda", torch.cuda.current_device())
    logits = torch.full((5, 1, 3), -20.0, device=device)
    logits[torch.arange(5, device=device), 0, torch.tensor([0, 1, 0, 2, 0], device=device)] = 20.0
    with torch.no_grad():
        alignment = author.best_alignment(
            logits.log_softmax(2),
            torch.tensor([[1, 2]], dtype=torch.long, device=device),
            torch.tensor([5], dtype=torch.long),
            torch.tensor([2], dtype=torch.long),
        )
        torch.cuda.synchronize(device)
    states = [[int(state) for state in row] for row in alignment]
    if states != [[0, 1, 2, 3, 4]]:
        raise RuntimeError(f"RefineNovo CUDA best_alignment returned unexpected states: {states}")
    typer.echo(
        json.dumps(
            {
                "library": file_identity(library),
                "states": states[0],
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "device": str(device),
                "device_name": torch.cuda.get_device_name(device),
                "capability": list(torch.cuda.get_device_capability(device)),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "hostname": platform.node(),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    app()
