from pathlib import Path

import matplotlib.pyplot as plt
import torch

from alphanovo.model.schedulers import CosineWarmupScheduler


def test_plot_cosine_warmup_scheduler() -> None:
    """Test that visualizes the cosine warmup scheduler's learning rate schedule."""
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=5e-4)

    warmup_iters = 50
    cosine_period = 261
    scheduler = CosineWarmupScheduler(
        optimizer,
        warmup_iters=warmup_iters,
        decay_iters=cosine_period,
    )

    lrs = []
    for _ in range(cosine_period):
        optimizer.step()
        lrs.append(scheduler.get_lr()[0])
        scheduler.step()

    plt.figure(figsize=(10, 6))
    plt.plot(lrs, label="Learning Rate")
    plt.axvline(x=warmup_iters, color="r", linestyle="--", label="End of Warmup")
    plt.xlabel("Iteration")
    plt.ylabel("Learning Rate")
    plt.title("Cosine Warmup Scheduler")
    plt.legend()
    plt.grid(visible=True)
    out_path = Path("./logs/test_logs")
    out_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path / "cosine_warmup_schedule.pdf")
    plt.close()
