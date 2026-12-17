"""trainboard: log a training run to plain files, watch it live in a local dashboard.

    from trainboard import Run

    with Run("runs", name="decoder", experiment="my-experiment", config=cfg) as run:
        run.define_metric("loss", description="L1 reconstruction error", goal="min")
        run.start_stage("train", total_steps=10_000)
        for step in range(10_000):
            ...
            run.log({"loss": loss}, step=step)

Then `trainboard serve --logdir runs` and open http://127.0.0.1:6006.
The file format is documented in training-dashboard/README.md.
"""

from .logger import Run, list_runs, read_run

__all__ = ["Run", "list_runs", "read_run"]
__version__ = "0.1.0"
