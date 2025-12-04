#!/usr/bin/env python3
"""
TUI app to monitor SLURM jobs with automatic refresh.
Shows jobs from past 24 hours, requeue counts, and current status.
"""

import getpass
import re
import shutil
import subprocess
from typing import ClassVar

from textual.app import App, ComposeResult
from textual.containers import Container, VerticalScroll
from textual.timer import Timer
from textual.widgets import DataTable, Footer, Header, Static


class JobStats(Static):
    """Widget to display job statistics."""

    def __init__(self) -> None:
        super().__init__()
        self.total_jobs: int = 0
        self.total_requeues: int = 0
        self.max_requeues: int = 0
        self.running_jobs: int = 0

    def update_stats(self, total_jobs: int, total_requeues: int, max_requeues: int, running_jobs: int) -> None:
        """Update the statistics display."""
        self.total_jobs = total_jobs
        self.total_requeues = total_requeues
        self.max_requeues = max_requeues
        self.running_jobs = running_jobs
        self.update(self._render_stats())

    def _render_stats(self) -> str:
        """Render the statistics as a string."""
        return (
            f"[bold]📊 Statistics (Last 24h)[/bold]\n"
            f"  Total Jobs: {self.total_jobs}  |  "
            f"Running/Pending: {self.running_jobs}  |  "
            f"Total Requeues: {self.total_requeues}  |  "
            f"Max Requeues: {self.max_requeues}"
        )


"""
All explicit coloring is removed to defer to terminal/Textual defaults.
We keep only structural styling (borders, spacing) for readability.
"""

MINIMAL_CSS = """
#stats-container {
    height: auto;
    padding: 1;
    border: heavy;
    margin-bottom: 1;
}

#running-table {
    height: 1fr;      /* flex: fills proportionally */
    border: heavy;
    margin-bottom: 1;
}

#history-table {
    height: 2fr;      /* larger than running to favor history */
    border: heavy;
}

DataTable {
    height: 1fr;
    width: 100%;
}

DataTable > .datatable--header {
    text-style: bold;
}
"""


_SAFE_USERNAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def _get_current_username() -> str:
    """Return a sanitized username suitable for CLI usage."""
    username = getpass.getuser()
    if not username:
        msg = "Unable to determine the current username."
        raise ValueError(msg)
    if not _SAFE_USERNAME.fullmatch(username):
        msg = f"Unsafe characters detected in username: {username!r}"
        raise ValueError(msg)
    return username


def _resolve_executable(executable: str) -> str:
    """Return the absolute path to an executable, raising if it is missing."""
    resolved = shutil.which(executable)
    if resolved is None:
        msg = f"Executable {executable!r} was not found on PATH."
        raise FileNotFoundError(msg)
    return resolved


class SlurmMonitor(App):
    """Textual TUI app for monitoring SLURM jobs."""

    # Disable command palette
    ENABLE_COMMAND_PALETTE = False
    CSS = MINIMAL_CSS
    BINDINGS: ClassVar[tuple[tuple[str, str, str], ...]] = (
        ("q", "quit", "Quit"),
        ("r", "refresh", "Refresh Now"),
    )

    def __init__(self) -> None:
        super().__init__()
        self.refresh_interval: float = 2.0
        self.auto_refresh_timer: Timer | None = None

    def compose(self) -> ComposeResult:
        """Create the UI layout."""
        yield Header(show_clock=True)

        with Container(id="stats-container"):
            yield JobStats()

        with VerticalScroll(id="running-table"):
            yield Static("[bold]🏃 Currently Running/Pending Jobs[/bold]")
            yield DataTable(id="running_jobs_table")

        with VerticalScroll(id="history-table"):
            yield Static("[bold]📜 Job History (Last 24 Hours)[/bold]")
            yield DataTable(id="history_jobs_table")

        yield Footer()

    def on_mount(self) -> None:
        """Initialize tables and start auto-refresh."""
        running_table = self.query_one("#running_jobs_table", DataTable)
        running_table.cursor_type = "row"
        running_table.add_columns("JobID", "JobName", "State", "Time", "Nodes", "NodeList")

        history_table = self.query_one("#history_jobs_table", DataTable)
        history_table.cursor_type = "row"
        history_table.add_columns("JobID", "JobName", "State", "Restarts", "Elapsed", "ExitCode", "Node")

        self.refresh_data()
        self.auto_refresh_timer = self.set_interval(self.refresh_interval, self.refresh_data)

    def get_running_jobs(self) -> list[tuple[str, ...]]:
        """Return running/pending jobs from squeue."""
        try:
            username = _get_current_username()
            squeue = _resolve_executable("squeue")
            command = [
                squeue,
                "-u",
                username,
                "-o",
                "%.10i|%.15j|%.8T|%.10M|%.4D|%.12R",
            ]
            # Command uses a sanitized username and an absolute executable path.
            result = subprocess.run(  # noqa: S603
                command,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            self.log(f"Error getting running jobs: {exc}")
            return []

        if result.returncode != 0:
            return []

        lines = result.stdout.strip().split("\n")
        if len(lines) <= 1:  # Only header or empty
            return []

        jobs: list[tuple[str, ...]] = []
        for line in lines[1:]:  # Skip header
            parts = line.split("|")
            if len(parts) >= 6:
                jobs.append(tuple(parts))

        return jobs

    def get_job_history(self) -> tuple[list[tuple[str, ...]], int, int, int]:
        """Return job history for the last 24 hours (sacct)."""
        try:
            username = _get_current_username()
            sacct = _resolve_executable("sacct")
            command = [
                sacct,
                "-u",
                username,
                "--format=JobID,JobName,State,Restart,Elapsed,ExitCode,NodeList",
                "-S",
                "today",
                "-X",
                "-P",
            ]
            # Command uses a sanitized username and an absolute executable path.
            result = subprocess.run(  # noqa: S603
                command,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            self.log(f"Error getting job history: {exc}")
            return [], 0, 0, 0

        if result.returncode != 0:
            return [], 0, 0, 0

        lines = result.stdout.strip().split("\n")
        if len(lines) <= 1:  # Only header or empty
            return [], 0, 0, 0

        jobs: list[tuple[str, ...]] = []
        total_requeues = 0
        max_requeues = 0

        for line in lines[1:]:  # Skip header
            parts = line.split("|")
            if len(parts) >= 7:
                jobs.append(tuple(parts))
                try:
                    restart_count = int(parts[3])
                    total_requeues += restart_count
                    max_requeues = max(max_requeues, restart_count)
                except (ValueError, IndexError):
                    pass

        total_jobs = len(jobs)

        # Sort by JobID descending (most recent first)
        # JobID may be "12345" or "12345_0" for array jobs; extract numeric prefix
        def job_sort_key(job: tuple[str, ...]) -> int:
            job_id = job[0].split("_")[0].strip()
            try:
                return int(job_id)
            except ValueError:
                return 0

        jobs.sort(key=job_sort_key, reverse=True)

        return jobs, total_jobs, total_requeues, max_requeues

    def refresh_data(self) -> None:
        """Refresh tables and summary statistics."""
        running_jobs = self.get_running_jobs()
        running_table = self.query_one("#running_jobs_table", DataTable)
        running_table.clear()

        for job in running_jobs:
            running_table.add_row(*job)

        # Get job history
        history_jobs, total_jobs, total_requeues, max_requeues = self.get_job_history()
        history_table = self.query_one("#history_jobs_table", DataTable)
        history_table.clear()

        for job in history_jobs:
            history_table.add_row(*job)

        # Update statistics
        stats_widget = self.query_one(JobStats)
        stats_widget.update_stats(total_jobs, total_requeues, max_requeues, len(running_jobs))

    def action_refresh(self) -> None:
        """Manual refresh action."""
        self.refresh_data()
        self.notify("Data refreshed!")

    def action_quit(self) -> None:
        """Quit the application."""
        if self.auto_refresh_timer:
            self.auto_refresh_timer.stop()
        self.exit()


def main() -> None:
    """Run the SLURM monitor TUI app."""
    app = SlurmMonitor()
    app.run()


if __name__ == "__main__":
    main()
