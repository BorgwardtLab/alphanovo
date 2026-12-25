"""Serve the AlphaNovo examples and small, temporary de novo sequencing jobs."""

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from aiohttp import web
from engine import InvalidMGFError, controller, predict
from loguru import logger

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 2 * 1024**2
EXAMPLES = {p.stem: p for p in (ROOT / "examples").glob("*.hdf")}
PUBLIC = (
    "index.html",
    "sample.html",
    "digest.html",
    "try.html",
    "AlphaNovo.ipynb",
    "AlphaNovo-examples.zip",
    *(name for name in ("AlphaNovo-HLA-inputs.zip", "AlphaNovo-ISS-inputs.zip") if (ROOT / name).is_file()),
    *(p.relative_to(ROOT).as_posix() for p in EXAMPLES.values()),
)
SETTINGS = {"timsTOF": 30, "QE": 27, "Lumos": 30}


def response(data: dict, status: int = 200) -> web.Response:
    """Keep per-request spectra and predictions out of the web cache."""
    return web.json_response(data, status=status, headers={"Cache-Control": "no-store"})


class Renderer:
    """One local worker keeps the paper's separate figure dependencies out of the inference environment."""

    process: asyncio.subprocess.Process | None = None

    async def start(self) -> None:
        self.process = await asyncio.create_subprocess_exec(
            os.environ["MIRROR_PYTHON"],
            str(ROOT / "render.py"),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            env=dict(os.environ, PYTHONPATH=str(ROOT / "plotting"), MPLBACKEND="Agg"),
        )

    async def stop(self) -> None:
        if self.process is not None and self.process.returncode is None:
            self.process.kill()
            await self.process.wait()
        self.process = None

    async def plot(self, folder: Path, targets: pd.DataFrame, instrument: str, nce: float) -> dict:
        targets.to_json(folder / "targets.json", orient="records")
        job = json.dumps({"folder": str(folder), "instrument": instrument, "nce": nce})
        try:
            if self.process is None or self.process.returncode is not None:
                await self.start()
            assert self.process is not None
            assert self.process.stdin is not None
            assert self.process.stdout is not None
            self.process.stdin.write((job + "\n").encode())
            await self.process.stdin.drain()
            async with asyncio.timeout(90):
                while (result := await self.process.stdout.readline()) not in {b"", b"done\n", b"failed\n"}:
                    continue
            if result == b"done\n":
                return json.loads((folder / "plots.json").read_text())
        except (OSError, TimeoutError, ValueError):
            await self.stop()
        logger.warning("Figure worker unavailable. Returning the native predictions.")
        return {}


async def read_spectra(request: web.Request, name: str | None) -> bytes | Path | web.Response:
    name = request.query.get("example")
    if name is not None and name not in EXAMPLES:
        return response({"error": "Choose an available example."}, 404)
    if request.headers.get("Content-Encoding", "identity") != "identity":
        return response({"error": "Upload an uncompressed MGF file."}, 415)
    if request.content_length is not None and request.content_length > MAX_BYTES:
        return response({"error": "Use an MGF file no larger than 2 MiB."}, 413)
    try:
        payload = await request.read()
    except web.HTTPRequestEntityTooLarge:
        return response({"error": "Use an MGF file no larger than 2 MiB."}, 413)
    if name is not None and payload:
        return response({"error": "Choose either an example or an upload."}, 400)
    return EXAMPLES[name] if name is not None else payload


def plot_settings(request: web.Request, name: str | None) -> tuple[str, float]:
    instrument = request.query.get("instrument", "QE" if name == "unknown" else "timsTOF")
    if instrument not in SETTINGS:
        raise ValueError("Choose a listed instrument for the mirror plots.")
    try:
        nce = float(request.query.get("nce", SETTINGS[instrument]))
    except ValueError as exc:
        raise ValueError("Choose an NCE between 1 and 100 for the mirror plots.") from exc
    if not 1 <= nce <= 100:
        raise ValueError("Choose an NCE between 1 and 100 for the mirror plots.")
    return instrument, nce


def file_handler(path: Path) -> Callable[[web.Request], Awaitable[web.FileResponse]]:
    async def serve(request: web.Request) -> web.FileResponse:
        return web.FileResponse(path)

    return serve


def create_app() -> web.Application:
    """Expose the demo files and serialize inference on the shared model."""
    app = web.Application(client_max_size=MAX_BYTES + 1, handler_args={"auto_decompress": False})
    busy = asyncio.Lock()
    renderer = Renderer()

    async def runtime(app: web.Application) -> AsyncIterator[None]:
        await renderer.start()
        try:
            await asyncio.to_thread(controller, "window")
            yield
        finally:
            await renderer.stop()

    async def sequence(request: web.Request) -> web.Response:
        name = request.query.get("example")
        try:
            instrument, nce = plot_settings(request, name)
        except ValueError as error:
            return response({"error": str(error)}, 400)
        source = await read_spectra(request, name)
        if isinstance(source, web.Response):
            return source
        if busy.locked():
            return response({"error": "AlphaNovo is sequencing another file. Try again in a moment."}, 429)
        async with busy:
            with TemporaryDirectory(prefix="alphanovo-") as work:
                folder = Path(work)
                try:
                    predictions, plots = await asyncio.to_thread(predict, source, folder)
                except InvalidMGFError as error:
                    return response({"error": str(error)}, 422)
                except (RuntimeError, ValueError, OSError) as error:
                    logger.error("Sequencing failed ({})", type(error).__name__)
                    return response({"error": "Sequencing failed. Try the command shown below."}, 500)
                columns = ["spec_idx", "prec_mz", "prec_charge", "calibrated_score", "peptide_prediction_detokenized"]
                top = predictions.loc[predictions.beam_rank == 0, columns].sort_values("spec_idx")
                mirrors = await renderer.plot(folder, plots, instrument, nce)
                logger.info("Sequenced {} spectra and rendered {} mirrors", len(top), len(mirrors))
                return response(
                    {
                        "predictions": json.loads(top.to_json(orient="records")),
                        "csv": predictions.to_csv(index=False),
                        "plots": mirrors,
                        "instrument": instrument,
                        "nce": nce,
                    }
                )

    app.cleanup_ctx.append(runtime)
    app.router.add_post("/api/predict", sequence)
    app.router.add_get("/", file_handler(ROOT / "index.html"))
    for name in PUBLIC:
        app.router.add_get("/" + name, file_handler(ROOT / name))
    return app


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    logger.add("logs/space.log", rotation="5 MB", retention=2, level="INFO")
    web.run_app(
        create_app(),
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "7860")),
        access_log=None,
    )
