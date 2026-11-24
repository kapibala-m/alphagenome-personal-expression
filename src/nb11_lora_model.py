import torch

from alphagenome_pytorch import AlphaGenome
from alphagenome_pytorch.config import DtypePolicy
from alphagenome_pytorch.extensions.finetuning.transfer import (
    TransferConfig, prepare_for_transfer,
)
from alphagenome_pytorch.extensions.finetuning.adapters import get_adapter_params
from .nb11_pairwise_model import PersonalExpressionHead, PersonalExpressionModel


def build_lora_model(weights_path, device, seed=42):
    backbone = AlphaGenome.from_pretrained(
        weights_path,
        dtype_policy=DtypePolicy.full_float32(),
        device=device,
    )

    torch.manual_seed(seed)
    backbone = prepare_for_transfer(
        backbone,
        TransferConfig(
            mode="lora",
            lora_rank=8,
            lora_alpha=16,
            lora_targets=["q_proj", "v_proj"],
            unfreeze_norm=False,
        ),
    )

    # Explicitly freeze everything except adapter parameters.
    adapter_ids = {id(p) for p in get_adapter_params(backbone)}
    for p in backbone.parameters():
        p.requires_grad_(id(p) in adapter_ids)

    # Newly inserted adapters initially reside on CPU.
    backbone.to(device)

    # Match the frozen-head experiment's initial head.
    torch.manual_seed(seed)
    head = PersonalExpressionHead(
        embedding_dim=3072, center_bins=10
    ).to(device)

    return PersonalExpressionModel(backbone, head)
