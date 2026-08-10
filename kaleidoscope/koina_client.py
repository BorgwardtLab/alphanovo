"""Bounded Koina transport and persistent prediction caches."""

import math
import sqlite3
import struct
import time
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Protocol, cast

import numpy as np
import pandas as pd
from koinapy import Koina

PROSIT_MODEL = "Prosit_2020_intensity_HCD"
DEEPLC_MODEL = "Deeplc_hela_hf"
KOINA_SERVER = "koina.wilhelmlab.org:443"

DEFAULT_BATCH_SIZE = 5000
DEFAULT_RETRY_ATTEMPTS = 4
DEFAULT_RETRY_DELAY_S = 2.0
DEFAULT_REQUEST_TIMEOUT_S = 300.0

_CACHE_FILENAME = "koina_predictions.sqlite3"
_SQLITE_BUSY_TIMEOUT_MS = 30_000
_SELECT_KEY_LIMIT = 200
_COLLISION_ENERGY = struct.Struct(">d")

KoinaAnswer = pd.DataFrame | dict[str, np.ndarray]
FragmentKey = tuple[str, int, float]
FragmentPrediction = tuple[np.ndarray, np.ndarray]


class KoinaUnreachableError(RuntimeError):
    """Koina could not complete a bounded setup or prediction request."""


class PredictionClient(Protocol):
    """Prediction operation required from a Koina model client."""

    def predict(self, inputs: pd.DataFrame) -> KoinaAnswer:
        """Predict every input row in order.

        Parameters
        ----------
        inputs
            Model inputs, one request item per row.

        Returns
        -------
        pd.DataFrame or dict[str, np.ndarray]
            Long-format predictions or the client's raw output arrays.
        """


class _MutableAsyncTransport(Protocol):
    """Assignable asynchronous inference operation exposed by koinapy."""

    async_infer: Callable[..., object]


@dataclass(frozen=True)
class KoinaClients:
    """Optional fragment and retention-time clients.

    Attributes
    ----------
    fragment
        Client for Prosit fragment-intensity requests. ``None`` constructs one
        only when an uncached request is needed.
    retention
        Client for DeepLC indexed-retention-time requests. ``None`` constructs
        one only when an uncached request is needed.
    """

    fragment: PredictionClient | None = None
    retention: PredictionClient | None = None


DEFAULT_KOINA_CLIENTS = KoinaClients()


@dataclass(frozen=True)
class _RetryPolicy:
    """Bound attempts, per-attempt duration, and retry delays."""

    attempts: int = DEFAULT_RETRY_ATTEMPTS
    base_delay: float = DEFAULT_RETRY_DELAY_S
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S
    sleep: Callable[[float], None] = time.sleep

    def __post_init__(self) -> None:
        if self.attempts < 1:
            raise ValueError("Koina retry attempts must be at least 1")
        if self.base_delay < 0.0:
            raise ValueError("Koina retry delay must be non-negative")
        if self.request_timeout_s <= 0.0:
            raise ValueError("Koina request timeout must be positive")


DEFAULT_RETRY_POLICY = _RetryPolicy()


class _CallDeadlineExceededError(TimeoutError):
    """A worker did not return before its caller-owned deadline."""


def _call_before_deadline(
    call: Callable[[], object],
    description: str,
    timeout_s: float,
) -> object:
    """Run one blocking operation without letting it hold the caller indefinitely."""
    responses: Queue[object | Exception] = Queue(maxsize=1)

    def invoke() -> None:
        try:
            response: object | Exception = call()
        except Exception as error:  # noqa: BLE001
            response = error
        responses.put_nowait(response)

    worker = Thread(target=invoke, name=f"koina:{description}", daemon=True)
    worker.start()
    try:
        response = responses.get(timeout=timeout_s)
    except Empty as error:
        raise _CallDeadlineExceededError(f"{description} exceeded its {timeout_s:g} second deadline") from error
    worker.join()
    if isinstance(response, BaseException):
        raise response
    return response


def _construct_client(model_name: str) -> PredictionClient:
    """Construct and configure one fully ready client."""
    client = Koina(model_name, server_url=KOINA_SERVER, ssl=True)
    transport = cast("_MutableAsyncTransport", client.client)
    infer_without_deadline = transport.async_infer

    def infer_with_deadline(*args: object, **kwargs: object) -> object:
        configured = kwargs.get("client_timeout")
        if configured is None or float(configured) > DEFAULT_REQUEST_TIMEOUT_S:
            kwargs["client_timeout"] = DEFAULT_REQUEST_TIMEOUT_S
        return infer_without_deadline(*args, **kwargs)

    transport.async_infer = infer_with_deadline
    return cast("PredictionClient", client)


def _build_client(
    model_name: str,
    *,
    retry: _RetryPolicy = DEFAULT_RETRY_POLICY,
) -> PredictionClient:
    """Construct a ready Koina client within the retry and deadline budget."""
    last_error: Exception | None = None
    for attempt in range(1, retry.attempts + 1):
        try:
            result = _call_before_deadline(
                lambda: _construct_client(model_name),
                f"{model_name} client setup",
                retry.request_timeout_s,
            )
        except Exception as error:  # noqa: BLE001
            last_error = error
            if attempt < retry.attempts:
                retry.sleep(retry.base_delay * 2.0 ** (attempt - 1))
        else:
            return cast("PredictionClient", result)
    raise KoinaUnreachableError(
        f"could not ready Koina model {model_name} at {KOINA_SERVER} after {retry.attempts} attempts: {last_error}"
    ) from last_error


def _require_long_frame(answer: KoinaAnswer, description: str) -> pd.DataFrame:
    """Require koinapy's filtered long-format response."""
    if isinstance(answer, pd.DataFrame):
        return answer
    # Rebuilding a frame from the raw dict would omit koinapy's min_intensity
    # filter and therefore change the spectral-angle feature contract.
    raise TypeError(
        f"{description} answered with a dict of {sorted(answer)}; this module reads koinapy's long frame "
        "(df_output=True), which is what the reported feature values were measured from"
    )


def _predict_with_retry(
    client: PredictionClient,
    frame: pd.DataFrame,
    description: str,
    *,
    retry: _RetryPolicy = DEFAULT_RETRY_POLICY,
) -> pd.DataFrame:
    """Predict within bounded attempts, failing loudly when Koina is unavailable."""
    last_error: Exception | None = None
    for attempt in range(1, retry.attempts + 1):
        try:
            answer = _call_before_deadline(
                lambda: client.predict(frame),
                description,
                retry.request_timeout_s,
            )
        except _CallDeadlineExceededError as error:
            # The timed-out call still owns this client. Retrying it would use
            # one gRPC client concurrently from an abandoned worker.
            last_error = error
            break
        except Exception as error:  # noqa: BLE001
            last_error = error
            if attempt < retry.attempts:
                retry.sleep(retry.base_delay * 2.0 ** (attempt - 1))
        else:
            return _require_long_frame(cast("KoinaAnswer", answer), description)
    raise KoinaUnreachableError(
        f"{description} failed after at most {retry.attempts} attempts: {last_error}"
    ) from last_error


def _cache_path(cache_dir: Path) -> Path:
    """Return the single transactional prediction-cache path."""
    return Path(cache_dir) / _CACHE_FILENAME


def _connect_cache(path: Path) -> sqlite3.Connection:
    """Open one bounded SQLite transaction endpoint and ensure its schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=_SQLITE_BUSY_TIMEOUT_MS / 1000.0)
    try:
        connection.execute(f"PRAGMA busy_timeout = {_SQLITE_BUSY_TIMEOUT_MS}")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS indexed_rt (sequence TEXT PRIMARY KEY, irt REAL NOT NULL) WITHOUT ROWID"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS fragments ("
            "sequence TEXT NOT NULL, precursor_charge INTEGER NOT NULL, collision_energy BLOB NOT NULL, "
            "mz BLOB NOT NULL, intensity BLOB NOT NULL, "
            "PRIMARY KEY (sequence, precursor_charge, collision_energy)) WITHOUT ROWID"
        )
        connection.commit()
    except Exception:
        connection.close()
        raise
    return connection


def _chunks[T](values: Sequence[T], size: int = _SELECT_KEY_LIMIT) -> Iterable[Sequence[T]]:
    """Yield bounded slices for SQLite's parameter limit."""
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _read_indexed_rt_cache(path: Path, sequences: Sequence[str]) -> dict[str, float]:
    """Read only requested retention-time keys."""
    if not sequences or not path.exists():
        return {}
    entries: dict[str, float] = {}
    with closing(_connect_cache(path)) as connection, connection:
        for chunk in _chunks(sequences):
            placeholders = ",".join("?" for _ in chunk)
            # Only the placeholder count is generated; every sequence remains
            # a separately bound SQLite parameter.
            query = f"SELECT sequence, irt FROM indexed_rt WHERE sequence IN ({placeholders})"  # noqa: S608
            rows = connection.execute(query, tuple(chunk))
            entries.update((str(sequence), float(irt)) for sequence, irt in rows)
    return entries


def _insert_indexed_rt_cache(path: Path, entries: dict[str, float]) -> None:
    """Insert newly predicted retention times in one transaction."""
    if not entries:
        return
    with closing(_connect_cache(path)) as connection, connection:
        connection.executemany(
            "INSERT INTO indexed_rt (sequence, irt) VALUES (?, ?) ON CONFLICT(sequence) DO NOTHING",
            sorted(entries.items()),
        )


def predict_indexed_rt(
    sequences: Iterable[str],
    *,
    client: PredictionClient | None = None,
    cache_dir: Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, float]:
    """Predict indexed retention time for each unique peptide.

    Parameters
    ----------
    sequences
        Peptide sequences. Duplicate values are predicted once.
    client
        DeepLC client, or ``None`` to construct one after cache lookup.
    cache_dir
        Directory for the transactional cache, or ``None`` to disable it.
    batch_size
        Maximum peptides in one Koina request.

    Returns
    -------
    dict[str, float]
        Indexed retention time keyed by peptide sequence.
    """
    unique = sorted(set(sequences))
    path = None if cache_dir is None else _cache_path(Path(cache_dir))
    cached = {} if path is None else _read_indexed_rt_cache(path, unique)
    wanted = [sequence for sequence in unique if sequence not in cached]
    predicted: dict[str, float] = {}

    if wanted:
        client = client or _build_client(DEEPLC_MODEL)
        for chunk in _chunks(wanted, batch_size):
            frame = pd.DataFrame({"peptide_sequences": chunk})
            answer = _predict_with_retry(client, frame, f"{DEEPLC_MODEL} batch")
            irt = np.asarray(answer["irt"], dtype=float)
            if irt.size != len(chunk):
                raise KoinaUnreachableError(f"{DEEPLC_MODEL} returned {irt.size} values for {len(chunk)} peptides")
            predicted.update(zip(chunk, irt.tolist(), strict=True))
        if path is not None:
            _insert_indexed_rt_cache(path, predicted)
        cached.update(predicted)

    return {sequence: cached[sequence] for sequence in unique}


def _finite_collision_energy(collision_energy: float) -> float:
    """Return the exact finite float sent to Koina."""
    energy = float(collision_energy)
    if not math.isfinite(energy):
        raise ValueError("Koina collision energy must be finite")
    return energy


def _collision_energy_payload(collision_energy: float) -> bytes:
    """Serialize one collision energy without numeric-key coercion."""
    return _COLLISION_ENERGY.pack(collision_energy)


def _collision_energy_from_payload(payload: bytes) -> float:
    """Deserialize one exact collision-energy cache key."""
    return _COLLISION_ENERGY.unpack(payload)[0]


def _array_payload(values: np.ndarray) -> bytes:
    """Serialize a float array as deterministic little-endian float64 bytes."""
    return np.asarray(values, dtype="<f8").tobytes(order="C")


def _array_from_payload(payload: bytes) -> np.ndarray:
    """Deserialize one independent native float64 array."""
    return np.frombuffer(payload, dtype="<f8").astype(float, copy=True)


def _read_fragment_cache(
    path: Path,
    keys: Sequence[FragmentKey],
) -> dict[FragmentKey, FragmentPrediction]:
    """Read only requested fragment-prediction keys."""
    if not keys or not path.exists():
        return {}
    entries: dict[FragmentKey, FragmentPrediction] = {}
    with closing(_connect_cache(path)) as connection, connection:
        for chunk in _chunks(keys):
            predicates = " OR ".join("(sequence = ? AND precursor_charge = ? AND collision_energy = ?)" for _ in chunk)
            parameters = tuple(
                value
                for sequence, charge, energy in chunk
                for value in (sequence, charge, _collision_energy_payload(energy))
            )
            # Only repeated placeholder clauses are generated; every key value
            # remains a separately bound SQLite parameter.
            query_prefix = "SELECT sequence, precursor_charge, collision_energy, mz, intensity FROM fragments WHERE "
            query = query_prefix + predicates
            rows = connection.execute(query, parameters)
            for sequence, charge, energy, mz, intensity in rows:
                entries[(str(sequence), int(charge), _collision_energy_from_payload(energy))] = (
                    _array_from_payload(mz),
                    _array_from_payload(intensity),
                )
    return entries


def _insert_fragment_cache(
    path: Path,
    entries: dict[FragmentKey, FragmentPrediction],
) -> None:
    """Insert newly predicted fragment arrays in one transaction."""
    if not entries:
        return
    rows = [
        (
            key[0],
            key[1],
            _collision_energy_payload(key[2]),
            _array_payload(value[0]),
            _array_payload(value[1]),
        )
        for key, value in sorted(entries.items())
    ]
    with closing(_connect_cache(path)) as connection, connection:
        connection.executemany(
            "INSERT INTO fragments "
            "(sequence, precursor_charge, collision_energy, mz, intensity) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(sequence, precursor_charge, collision_energy) DO NOTHING",
            rows,
        )


class FragmentCache:
    """Persistent Prosit predictions keyed by sequence, charge, and exact NCE.

    Parameters
    ----------
    cache_dir
        Directory for the transactional SQLite cache, or ``None`` for an
        in-memory cache scoped to this instance.
    """

    def __init__(self, cache_dir: Path | None) -> None:
        self.path = None if cache_dir is None else _cache_path(Path(cache_dir))
        self.entries: dict[FragmentKey, FragmentPrediction] = {}
        self._pending: dict[FragmentKey, FragmentPrediction] = {}

    def fetch(
        self,
        *,
        keys: Iterable[tuple[str, int]],
        collision_energy: float,
        client: PredictionClient | None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> tuple[dict[tuple[str, int], FragmentPrediction], int]:
        """Return fragment predictions, requesting only cache misses.

        Parameters
        ----------
        keys
            Iterable of ``(sequence, precursor charge)`` values.
        collision_energy
            Exact finite NCE sent to Koina and included in every cache key.
        client
            Prosit client, or ``None`` to construct one after cache lookup.
        batch_size
            Maximum peptide-charge pairs in one Koina request.

        Returns
        -------
        predictions, n_cached
            Predictions keyed by ``(sequence, charge)`` and the number served
            from memory or persistent storage.
        """
        energy = _finite_collision_energy(collision_energy)
        unique = sorted({(sequence, int(charge)) for sequence, charge in keys})
        full_keys = [(sequence, charge, energy) for sequence, charge in unique]
        missing_local = [key for key in full_keys if key not in self.entries]
        if self.path is not None and missing_local:
            self.entries.update(_read_fragment_cache(self.path, missing_local))
        hits = [key for key in full_keys if key in self.entries]
        wanted = [(key[0], key[1]) for key in full_keys if key not in self.entries]

        if wanted:
            client = client or _build_client(PROSIT_MODEL)
            for chunk in _chunks(wanted, batch_size):
                frame = pd.DataFrame(
                    {
                        "peptide_sequences": [key[0] for key in chunk],
                        "precursor_charges": [key[1] for key in chunk],
                        "collision_energies": [energy] * len(chunk),
                    }
                )
                answer = _predict_with_retry(client, frame, f"{PROSIT_MODEL} batch")
                self._absorb(chunk, energy, answer)

        return (
            {key: self.entries[(key[0], key[1], energy)] for key in unique},
            len(hits),
        )

    def _absorb(
        self,
        chunk: Sequence[tuple[str, int]],
        collision_energy: float,
        answer: pd.DataFrame,
    ) -> None:
        """Split a long-format response into sorted per-peptide arrays."""
        positions = np.asarray(answer.index, dtype=np.int64)
        if positions.size and np.any(np.diff(positions) < 0):
            raise KoinaUnreachableError(f"{PROSIT_MODEL} returned rows out of input order; cannot split them")
        mz = np.asarray(answer["mz"], dtype=float)
        intensity = np.asarray(answer["intensities"], dtype=float)
        bounds = np.searchsorted(positions, np.arange(len(chunk) + 1))
        for offset, key in enumerate(chunk):
            lo, hi = bounds[offset], bounds[offset + 1]
            block_mz, block_intensity = mz[lo:hi], intensity[lo:hi]
            keep = block_intensity > 0.0
            order = np.argsort(block_mz[keep])
            full_key = (key[0], key[1], collision_energy)
            prediction = (block_mz[keep][order], block_intensity[keep][order])
            self.entries[full_key] = prediction
            self._pending[full_key] = prediction

    def flush(self) -> None:
        """Persist only predictions added by this cache instance."""
        if self.path is None or not self._pending:
            return
        _insert_fragment_cache(self.path, self._pending)
        self._pending.clear()
