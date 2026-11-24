"""Fixed-checkpoint inference shared by the expression and motif evaluations."""

import torch
from torch.utils.data import DataLoader
import numpy as np


def restore_parameters(model, checkpoint):
    expected = {name for name, param in model.named_parameters() if param.requires_grad}
    state, buffers = checkpoint["trainable_state_dict"], dict(model.named_buffers())
    if set(state) != expected or set(buffers) != set(checkpoint["buffers"]):
        raise ValueError("The model parameters or buffers differ from the checkpoint.")
    _, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected checkpoint parameters: {unexpected}")
    with torch.no_grad():
        for name, value in checkpoint["buffers"].items():
            buffers[name].copy_(value)
    return model.eval().requires_grad_(False)


def predict(model, dataset, batch_size=4):
    device = next(model.parameters()).device
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0,
        pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(42),
    )
    model.eval()
    with torch.inference_mode():
        values = [model(batch["seq"].to(device, non_blocking=True)).cpu().numpy() for batch in loader]
    return np.concatenate(values)
