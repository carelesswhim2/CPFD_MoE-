"""
MoE-FFN core components.

Provides TopKRouter and MoEFFN for replacing a standard FFN with
Mixture-of-Experts.  This is a standalone module -- it does NOT
modify BERT internals directly.  Integration into BERT's last layer
FFN happens in src/model.py.

Current limitations (first version):
  - Soft top-k only (no hard routing / STE)
  - No load balancing loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKRouter(nn.Module):
    """
    Soft top-k router.

    Computes gate logits for all experts, selects top-k, masks the
    non-selected logits to -inf, then applies softmax.  Only the
    selected experts receive non-zero weights.

    Because the mask is applied before softmax, gradients flow through
    the selected path without requiring STE or hard one-hot selection.
    """

    def __init__(self, hidden_dim, num_experts, top_k=2):
        super(TopKRouter, self).__init__()
        assert top_k <= num_experts, "top_k must be <= num_experts"
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_dim, num_experts)

    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, hidden_dim)

        Returns:
            gate_weights:   (batch_size * seq_len, num_experts)
                            softmax over masked logits
            top_k_indices:  (batch_size * seq_len, top_k)
        """
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.reshape(-1, hidden_dim)
        gate_logits = self.gate(x_flat)  # (N, num_experts)

        # Select top-k
        top_k_values, top_k_indices = torch.topk(gate_logits, self.top_k, dim=-1)

        # Mask non-selected logits to -inf
        masked_logits = torch.full_like(gate_logits, float('-inf'))
        masked_logits.scatter_(-1, top_k_indices, top_k_values)

        # Softmax over masked logits: only top-k have weight > 0
        gate_weights = F.softmax(masked_logits, dim=-1)

        return gate_weights, top_k_indices


class MoEFFN(nn.Module):
    """
    Mixture of Experts FFN layer.

    Replaces a single FFN with multiple expert FFNs.
    Only top-k selected experts are computed; unselected experts
    do not participate in the forward pass.

    Each expert:
        Linear(hidden_dim, intermediate_size) -> GELU -> Dropout
        -> Linear(intermediate_size, hidden_dim) -> Dropout

    Combined output = sum_i( weight_i * expert_i(x) ) for i in top-k
    """

    def __init__(self, hidden_dim, intermediate_size, num_experts=4, top_k=2, dropout=0.1):
        super(MoEFFN, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, intermediate_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(intermediate_size, hidden_dim),
                nn.Dropout(dropout),
            )
            for _ in range(num_experts)
        ])

        self.router = TopKRouter(hidden_dim, num_experts, top_k)

    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, hidden_dim)

        Returns:
            output: (batch_size, seq_len, hidden_dim)
        """
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.reshape(-1, hidden_dim)
        n_tokens = x_flat.size(0)

        gate_weights, top_k_indices = self.router(x)

        output_flat = torch.zeros_like(x_flat)

        for k in range(self.top_k):
            expert_ids = top_k_indices[:, k]
            for eid in range(self.num_experts):
                token_mask = expert_ids == eid
                if not token_mask.any():
                    continue
                token_inputs = x_flat[token_mask]
                expert_out = self.experts[eid](token_inputs)
                weight = gate_weights[token_mask, eid].unsqueeze(-1)
                output_flat[token_mask] += expert_out * weight

        return output_flat.reshape(batch_size, seq_len, hidden_dim)
