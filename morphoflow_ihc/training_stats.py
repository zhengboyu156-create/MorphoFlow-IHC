"""Host-side training metrics."""

import torch


def scalar_metrics(metrics):
    """Transfer scalar tensors together. Preserve Python fallback values and field order."""
    keys = [k for k, v in metrics.items() if isinstance(v, torch.Tensor)]
    result = dict(metrics)
    if keys:
        values = torch.stack([metrics[k].detach() for k in keys]).tolist()
        result.update(zip(keys, values))
    return result
