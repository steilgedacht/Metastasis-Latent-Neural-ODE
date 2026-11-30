"""Training compute bookkeeping: samples, query points and FLOPs seen in training.

FLOPs are measured with PyTorch's FLOP formulas (torch.utils.flop_counter) on a few
training steps (forward + loss + backward, including the second backward of
the TV loss). Like most FLOP counts in papers, only matrix multiplications /
convolutions are counted (1 multiply-add = 2 FLOPs), element-wise ops are
not. nn.LSTM (cuDNN) is invisible to the counter, so its FLOPs are added with
the standard formula (forward 2 * 4 * (in*h + h*h) per time step and layer,
backward = 2 x forward).

Measuring every step would slow training down, so steps are measured at the
start and then every `measure_every` steps; the other steps are estimated with
the mean FLOPs per sample of the measured steps.

Validation, plotting and the optimizer update are not counted.

Usage in a training loop:
    tracker = TrainingComputeTracker(model)
    for batch in loader:
        with tracker.measure():
            ...forward, loss, loss.backward()...
        tracker.update(n_samples=batch_size, n_points=labels.numel())
        mlflow.log_metrics(tracker.metrics(), step=global_step)
    tracker.log_estimate(samples_per_epoch, epochs)   # once, after the first step
"""
from contextlib import contextmanager

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import flop_registry


class _FlopCount(TorchDispatchMode):
    """Sum of the FLOPs of all matmul/conv/attention ops (PyTorch's own formulas,
    torch.utils.flop_counter.flop_registry). Unlike FlopCounterMode it tracks no
    modules, whose backward hooks break torch.autograd.grad (used by the TV loss)."""

    def __init__(self):
        super().__init__()
        self.total = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        formula = flop_registry.get(func._overloadpacket)
        if formula is not None:
            self.total += formula(*args, **kwargs, out_val=out)
        return out


def _lstm_forward_flops(module, inputs, output):
    x = inputs[0]
    if isinstance(x, nn.utils.rnn.PackedSequence):
        steps = int(x.data.shape[0])          # sum of sequence lengths over the batch
    else:
        steps = int(x.shape[0] * x.shape[1]) if x.dim() == 3 else int(x.shape[0])
    h = module.hidden_size
    directions = 2 if module.bidirectional else 1
    flops = 0
    for layer in range(module.num_layers):
        in_dim = module.input_size if layer == 0 else h * directions
        flops += 2 * 4 * (in_dim * h + h * h) * steps * directions
    return flops


class TrainingComputeTracker:
    def __init__(self, model, measure_first=3, measure_every=200):
        self.model = model
        self.measure_first = measure_first
        self.measure_every = measure_every
        self.steps = 0
        self.samples = 0
        self.points = 0
        self.flops = 0.0
        self._measured_flops = 0.0
        self._measured_samples = 0
        self._last_measurement = None
        self._lstm_flops = 0
        self._counting_lstm = False
        self._estimate_logged = False
        for module in model.modules():
            if isinstance(module, nn.LSTM):
                module.register_forward_hook(self._lstm_hook)

    def _lstm_hook(self, module, inputs, output):
        if self._counting_lstm:
            self._lstm_flops += _lstm_forward_flops(module, inputs, output)

    def _should_measure(self):
        return self.steps < self.measure_first or self.steps % self.measure_every == 0

    @contextmanager
    def measure(self):
        """Wrap forward + loss + backward of one training step."""
        if not self._should_measure():
            self._last_measurement = None
            yield
            return
        self._lstm_flops = 0
        self._counting_lstm = True
        counter = _FlopCount()
        try:
            with counter:
                yield
        finally:
            self._counting_lstm = False
        # LSTM: the forward was seen by the hook, backward ~ 2 x forward
        self._last_measurement = counter.total + 3 * self._lstm_flops

    def update(self, n_samples, n_points):
        if self._last_measurement is not None:
            step_flops = float(self._last_measurement)
            self._measured_flops += step_flops
            self._measured_samples += n_samples
        else:
            step_flops = self.flops_per_sample * n_samples
        self.flops += step_flops
        self.steps += 1
        self.samples += int(n_samples)
        self.points += int(n_points)
        self._last_measurement = None

    @property
    def flops_per_sample(self):
        return self._measured_flops / max(self._measured_samples, 1)

    def metrics(self):
        return {
            "train_steps_seen": self.steps,
            "train_samples_seen": self.samples,
            "train_points_seen": self.points,
            "train_flops": self.flops,
            "train_flops_per_sample": self.flops_per_sample,
        }

    def log_estimate(self, samples_per_epoch, epochs):
        """Projected total training compute, logged once as MLflow params."""
        if self._estimate_logged or self._measured_samples == 0:
            return
        import mlflow

        n_parameters = sum(p.numel() for p in self.model.parameters())
        total = self.flops_per_sample * samples_per_epoch * epochs
        mlflow.log_params({
            "n_parameters_counted": n_parameters,
            "flops_per_sample": f"{self.flops_per_sample:.4g}",
            "samples_per_epoch": int(samples_per_epoch),
            "estimated_total_train_samples": int(samples_per_epoch * epochs),
            "estimated_total_train_flops": f"{total:.4g}",
        })
        print(f"Compute estimate: {self.flops_per_sample:.3g} FLOPs/sample x "
              f"{samples_per_epoch} samples/epoch x {epochs} epochs = {total:.3g} FLOPs")
        self._estimate_logged = True


def samples_per_epoch(loader):
    if getattr(loader, "drop_last", False):
        return len(loader) * loader.batch_size
    return len(loader.dataset)
