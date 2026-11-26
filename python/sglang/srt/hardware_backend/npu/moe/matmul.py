import os
from abc import ABC, abstractmethod
from typing import Tuple

import torch

from sglang.srt.hardware_backend.npu.op_diagnostics import (
    OP_DIAGNOSTICS_ENABLED,
    log_operator,
)


class BaseMatmul(ABC):
    @abstractmethod
    def forward(
        self,
        layer: torch.nn.Module,
        weight_prefix: str,
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        output_dtype: torch.dtype,
        group_list_type: int,
        transposed: bool,
        **scale_args,
    ) -> torch.Tensor:
        pass


class GroupedMatmul(BaseMatmul):
    def forward(
        self,
        layer: torch.nn.Module,
        weight_prefix: str,
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        output_dtype: torch.dtype,
        group_list_type: int,
        transposed: bool,
        **scale_args,
    ) -> torch.Tensor:
        # Access the weight attribute directly from the layer
        weight = getattr(layer, f"{weight_prefix}_weight", None)
        if weight is None:
            raise AttributeError(
                f"Weight attribute '{weight_prefix}_weight' not found in layer"
            )
        op_weight = weight if transposed else weight.transpose(1, 2)
        if OP_DIAGNOSTICS_ENABLED:
            log_operator(
                "npu_grouped_matmul",
                layer_id=getattr(layer, "layer_id", None),
                stage=weight_prefix,
                tensors={"group_list": expert_tokens},
                attributes={
                    "group_list_type": group_list_type,
                    "input_shape": tuple(hidden_states.shape),
                    "input_dtype": str(hidden_states.dtype),
                    "weight_shape": tuple(op_weight.shape),
                    "weight_dtype": str(op_weight.dtype),
                    "output_dtype": str(output_dtype),
                    "DEEP_USE_MODE": os.getenv("DEEP_USE_MODE", "default"),
                },
            )
        return torch.ops.npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=[op_weight],
            **scale_args,
            split_item=2,
            group_list_type=group_list_type,
            group_type=0,
            group_list=expert_tokens,
            output_dtype=output_dtype,
        )[0]


class GroupedMatmulSwigluQuant(BaseMatmul):
    """Grouped matmul with swiglu and requantisation fused into one kernel.

    Used for the gate/up projection (gmm1) of block-scaled MoE: the kernel emits
    activations already quantised for the following down projection, so the
    caller has no separate activation step. Unlike ``GroupedMatmul`` it returns
    ``(quantized_activations, block_scale)`` instead of a single tensor, and it
    takes no ``output_dtype`` — the output dtype is set through ``quant_dtype``
    in ``scale_args``.
    """

    def forward(
        self,
        layer: torch.nn.Module,
        weight_prefix: str,
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        output_dtype: torch.dtype = None,
        group_list_type: int = 1,
        transposed: bool = True,
        **scale_args,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        weight = getattr(layer, f"{weight_prefix}_weight", None)
        if weight is None:
            raise AttributeError(
                f"Weight attribute '{weight_prefix}_weight' not found in layer"
            )
        # This op wants a cumulative group_list while the plain grouped matmul
        # keeps the COUNT form the dispatcher produces (group_list_type=1). The
        # asymmetry is intentional.
        group_list = expert_tokens.cumsum(0) if group_list_type == 1 else expert_tokens
        op_weight = weight if transposed else weight.transpose(1, 2)
        if OP_DIAGNOSTICS_ENABLED:
            log_operator(
                "npu_grouped_matmul_swiglu_quant_v2",
                layer_id=getattr(layer, "layer_id", None),
                stage=weight_prefix,
                tensors={"group_list": group_list},
                attributes={
                    # The fused op takes cumulative boundaries implicitly.
                    "group_list_type": 0,
                    "source_group_list_type": group_list_type,
                    "input_shape": tuple(hidden_states.shape),
                    "input_dtype": str(hidden_states.dtype),
                    "weight_shape": tuple(op_weight.shape),
                    "weight_dtype": str(op_weight.dtype),
                    "output_dtype": str(scale_args.get("quant_dtype")),
                    "DEEP_USE_MODE": os.getenv("DEEP_USE_MODE", "default"),
                },
            )
        return torch.ops.npu.npu_grouped_matmul_swiglu_quant_v2(
            x=hidden_states,
            weight=[op_weight],
            group_list=group_list,
            **scale_args,
        )
