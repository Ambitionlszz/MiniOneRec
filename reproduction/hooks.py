"""Optional local training telemetry."""
import json
import math
import os
import time
from pathlib import Path

from transformers import TrainerCallback

from reproduction.common import now, read_json, write_json


def emit(kind, **values):
    folder = os.environ.get("MINIONEREC_STAGE_DIR")
    if not folder:
        return
    folder = Path(folder)
    event = {"at": now(), "kind": kind, **values}
    with (folder / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
    progress = read_json(folder / "progress.json", {})
    progress.update(event)
    write_json(folder / "progress.json", progress)


class ProgressCallback(TrainerCallback):
    def __init__(self):
        self.started = time.monotonic()
        self.last_substep = 0.0
        self.substeps = 0

    def on_train_begin(self, args, state, control, **kwargs):
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        emit("training", step=state.global_step, total_steps=state.max_steps,
             epoch=state.epoch or 0, batch=args.per_device_train_batch_size,
             accumulation=args.gradient_accumulation_steps, optimizer_updates=0)

    def on_substep_end(self, args, state, control, **kwargs):
        self.substeps += 1
        if time.monotonic() - self.last_substep >= 10:
            emit("accumulating", step=state.global_step, micro_steps=self.substeps,
                 accumulation=args.gradient_accumulation_steps,
                 elapsed_seconds=round(time.monotonic() - self.started, 1))
            self.last_substep = time.monotonic()

    def on_log(self, args, state, control, logs=None, **kwargs):
        values = {}
        for key, value in (logs or {}).items():
            if isinstance(value, (int, float)):
                if not math.isfinite(value):
                    raise FloatingPointError(f"Nonfinite metric: {key}={value}")
                values[key] = value
        emit("metrics", step=state.global_step, epoch=state.epoch or 0, metrics=values)

    def on_step_end(self, args, state, control, **kwargs):
        import torch
        self.substeps = 0
        emit("optimizer_step", step=state.global_step, total_steps=state.max_steps,
             epoch=state.epoch or 0, optimizer_updates=state.global_step,
             elapsed_seconds=round(time.monotonic() - self.started, 1),
             peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 1024**3, 3))

    def on_save(self, args, state, control, **kwargs):
        emit("checkpoint", step=state.global_step,
             checkpoint=str(Path(args.output_dir) / f"checkpoint-{state.global_step}"))

    def on_train_end(self, args, state, control, **kwargs):
        emit("training_finished", step=state.global_step, epoch=state.epoch or 0)


def attach(trainer):
    if os.environ.get("MINIONEREC_STAGE_DIR"):
        trainer.add_callback(ProgressCallback())
