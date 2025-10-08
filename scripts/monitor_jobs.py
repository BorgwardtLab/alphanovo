#!/usr/bin/env python3
"""
TUI app to monitor SLURM jobs with automatic refresh.
Shows jobs from past 24 hours, requeue counts, and current status.
"""

import os
import subprocess
from datetime import datetime
from typing import List, Dict, Tuple
from textual.app import App, ComposeResult
from textual.widgets import Header, Footer, DataTable, Static
from textual.containers import Container, VerticalScroll
from textual import events


# Nord Theme - A beautiful arctic-inspired color palette
NORD_THEME = {
    # Polar Night - Dark backgrounds
    "nord0": "#2E3440",   # Base background
    "nord1": "#3B4252",   # Lighter background
    "nord2": "#434C5E",   # Selection background
    "nord3": "#4C566A",   # Comments, darker text
    
    # Snow Storm - Light foregrounds
    "nord4": "#D8DEE9",   # Base foreground
    "nord5": "#E5E9F0",   # Lighter foreground
    "nord6": "#ECEFF4",   # Brightest foreground
    
    # Frost - Blue/Cyan accents
    "nord7": "#8FBCBB",   # Cyan (secondary)
    "nord8": "#88C0D0",   # Bright cyan
    "nord9": "#81A1C1",   # Blue
    "nord10": "#5E81AC",  # Dark blue (primary)
    
    # Aurora - Colorful accents
    "nord11": "#BF616A",  # Red
    "nord12": "#D08770",  # Orange
    "nord13": "#EBCB8B",  # Yellow
    "nord14": "#A3BE8C",  # Green
    "nord15": "#B48EAD",  # Purple/Magenta
}


class JobStats(Static):
    """Widget to display job statistics."""

    def __init__(self) -> None:
        super().__init__()
        self.total_jobs = 0
        self.total_requeues = 0
        self.max_requeues = 0
        self.running_jobs = 0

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
            f"[bold cyan]📊 Statistics (Last 24h)[/bold cyan]\n"
            f"  Total Jobs: [green]{self.total_jobs}[/green]  |  "
            f"Running/Pending: [yellow]{self.running_jobs}[/yellow]  |  "
            f"Total Requeues: [magenta]{self.total_requeues}[/magenta]  |  "
            f"Max Requeues: [red]{self.max_requeues}[/red]"
        )


class SlurmMonitor(App):
    """Textual TUI app for monitoring SLURM jobs."""

    CSS = f"""
    Screen {{
        background: {NORD_THEME['nord0']};
    }}

    #stats-container {{
        height: auto;
        padding: 1;
        background: {NORD_THEME['nord1']};
        border: heavy {NORD_THEME['nord9']};
        margin-bottom: 1;
    }}

    #running-table {{
        height: 30%;
        border: heavy {NORD_THEME['nord14']};
        margin-bottom: 1;
    }}

    #history-table {{
        height: 60%;
        border: heavy {NORD_THEME['nord8']};
    }}

    DataTable {{
        background: {NORD_THEME['nord0']};
        color: {NORD_THEME['nord6']};
    }}

    DataTable > .datatable--header {{
        background: {NORD_THEME['nord3']};
        color: {NORD_THEME['nord6']};
        text-style: bold;
    }}

    DataTable > .datatable--cursor {{
        background: {NORD_THEME['nord10']};
        color: {NORD_THEME['nord6']};
    }}

    DataTable > .datatable--odd-row {{
        background: {NORD_THEME['nord0']};
        color: {NORD_THEME['nord6']};
    }}

    DataTable > .datatable--even-row {{
        background: {NORD_THEME['nord2']};
        color: {NORD_THEME['nord6']};
    }}

    Header {{
        background: {NORD_THEME['nord3']};
        color: {NORD_THEME['nord6']};
    }}

    Footer {{
        background: {NORD_THEME['nord3']};
        color: {NORD_THEME['nord6']};
    }}

    Footer > .footer--key {{
        background: {NORD_THEME['nord9']};
        color: {NORD_THEME['nord6']};
    }}

    Static {{
        background: transparent;
        color: {NORD_THEME['nord6']};
    }}
    """

    BINDINGS = [
        ("q", "quit", "Quit"),
        ("r", "refresh", "Refresh Now"),
    ]

    def __init__(self):
        super().__init__()
        self.refresh_interval = 2.0  # seconds
        self.auto_refresh_timer = None

    def compose(self) -> ComposeResult:
        """Create the UI layout."""
        yield Header(show_clock=True)
        
        with Container(id="stats-container"):
            yield JobStats()
        
        with VerticalScroll(id="running-table"):
            yield Static("[bold green]🏃 Currently Running/Pending Jobs[/bold green]")
            yield DataTable(id="running_jobs_table")
        
        with VerticalScroll(id="history-table"):
            yield Static("[bold cyan]📜 Job History (Last 24 Hours)[/bold cyan]")
            yield DataTable(id="history_jobs_table")
        
        yield Footer()

    def on_mount(self) -> None:
        """Set up the tables and start auto-refresh."""
        # Set up running jobs table
        running_table = self.query_one("#running_jobs_table", DataTable)
        running_table.cursor_type = "row"
        running_table.zebra_stripes = True
        running_table.add_columns("JobID", "JobName", "State", "Time", "Nodes", "NodeList")

        # Set up history jobs table
        history_table = self.query_one("#history_jobs_table", DataTable)
        history_table.cursor_type = "row"
        history_table.zebra_stripes = True
        history_table.add_columns("JobID", "JobName", "State", "Restarts", "Elapsed", "ExitCode", "Node")

        # Initial data load
        self.refresh_data()

        # Start auto-refresh
        self.auto_refresh_timer = self.set_interval(self.refresh_interval, self.refresh_data)

    def get_running_jobs(self) -> List[Tuple[str, ...]]:
        """Get currently running/pending jobs from squeue."""
        try:
            username = os.environ.get("USER", os.getlogin())
            result = subprocess.run(
                ["squeue", "-u", username, "-o", "%.10i|%.15j|%.8T|%.10M|%.4D|%.12R"],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if result.returncode != 0:
                return []

            lines = result.stdout.strip().split("\n")
            if len(lines) <= 1:  # Only header or empty
                return []

            jobs = []
            for line in lines[1:]:  # Skip header
                parts = line.split("|")
                if len(parts) >= 6:
                    jobs.append(tuple(parts))
            
            return jobs
        except Exception as e:
            self.log(f"Error getting running jobs: {e}")
            return []

    def get_job_history(self) -> Tuple[List[Tuple[str, ...]], int, int, int]:
        """Get job history from last 24 hours using sacct."""
        try:
            username = os.environ.get("USER", os.getlogin())
            result = subprocess.run(
                ["sacct", "-u", username, "--format=JobID,JobName,State,Restart,Elapsed,ExitCode,NodeList", 
                 "-S", "today", "-X", "-P"],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if result.returncode != 0:
                return [], 0, 0, 0

            lines = result.stdout.strip().split("\n")
            if len(lines) <= 1:  # Only header or empty
                return [], 0, 0, 0

            jobs = []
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
            
            return jobs, total_jobs, total_requeues, max_requeues
        except Exception as e:
            self.log(f"Error getting job history: {e}")
            return [], 0, 0, 0

    def refresh_data(self) -> None:
        """Refresh all job data."""
        # Get running jobs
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
            # Color code restarts
            try:
                restarts = int(job[3])
                if restarts > 5:
                    styled_job = list(job)
                    styled_job[3] = f"[red]{restarts}[/red]"
                    history_table.add_row(*styled_job)
                elif restarts > 0:
                    styled_job = list(job)
                    styled_job[3] = f"[yellow]{restarts}[/yellow]"
                    history_table.add_row(*styled_job)
                else:
                    history_table.add_row(*job)
            except (ValueError, IndexError):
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


def main():
    """Run the SLURM monitor TUI app."""
    app = SlurmMonitor()
    app.run()


if __name__ == "__main__":
    main()

