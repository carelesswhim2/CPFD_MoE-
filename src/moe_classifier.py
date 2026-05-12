"""
MoE (Mixture of Experts) classifier for CPFD.
First-stage minimal implementation: dense gating only.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from src.base_classifiers import CosineLinear


class MoECosineLinear(nn.Module):
    """
    MoE version of CosineLinear with dense gating.

    Args:
        hidden_dim (int): Input feature dimension.
        output_dim (int): Output class dimension.
        num_experts (int): Number of experts (>=1). If 1, falls back to CosineLinear.
        sigma (bool): Whether to use learnable scaling parameter.
    """

    def __init__(self, hidden_dim, output_dim, num_experts=1, sigma=True):
        super(MoECosineLinear, self).__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_experts = num_experts
        self.use_sigma = sigma

        # Create experts: each is a CosineLinear with sigma=False
        # Sigma will be applied at the MoE level after weighted sum
        self.experts = nn.ModuleList([
            CosineLinear(hidden_dim, output_dim, sigma=False) for _ in range(num_experts)
        ])

        # Gate network: linear layer + softmax
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)

        # Learnable scaling parameter (sigma) at MoE level
        if self.use_sigma:
            self.sigma_param = Parameter(torch.Tensor(1))
        else:
            self.register_parameter('sigma_param', None)

        # Expert freezing for staged unfreezing
        # When frozen_experts_mask[i] = True, expert i is frozen (not trainable and not used in forward)
        # Registered as buffer for device compatibility and state_dict inclusion
        self.register_buffer('frozen_experts_mask', torch.zeros(num_experts, dtype=torch.bool))
        # Initialize available_experts_indices to all experts (none frozen initially)
        self.available_experts_indices = list(range(num_experts))  # Will be updated in set_frozen_experts

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize weights."""
        # Experts are initialized by their own reset_parameters
        for expert in self.experts:
            expert.reset_parameters()

        # Gate weights: initialize to zeros for uniform gating
        # This ensures initial expert selection is nearly uniform
        self.gate.weight.data.zero_()

        # Sigma initialization
        if self.sigma_param is not None:
            self.sigma_param.data.fill_(1)

    def copy_weight_to_all_experts(self, weight):
        """
        Copy weight tensor to all experts.

        Args:
            weight (Tensor): Weight tensor of shape (output_dim, hidden_dim)
        """
        for expert in self.experts:
            expert.weight.data = weight.data.clone() if hasattr(weight, 'data') else weight.clone()

    def copy_sigma_to_all_experts(self, sigma):
        """
        Copy sigma parameter to all experts (though experts have sigma=False).
        This is for compatibility with weight inheritance logic.
        If MoE was constructed with sigma=False (no sigma parameter), this is a no-op.

        Args:
            sigma (Tensor): Sigma scalar tensor
        """
        # If MoE was constructed without sigma, do nothing (no-op)
        if not self.use_sigma:
            return

        # Experts have sigma=False, so they don't have sigma parameter
        # We just store it at MoE level
        if self.sigma_param is not None:
            self.sigma_param.data = sigma.data.clone() if hasattr(sigma, 'data') else sigma.clone()
        else:
            # This shouldn't happen if use_sigma is True, but just in case
            self.sigma_param = Parameter(sigma.data.clone() if hasattr(sigma, 'data') else sigma.clone())

    @property
    def weight(self):
        """Weight property for compatibility with CosineLinear.
        Returns the weight of the first expert."""
        return self.experts[0].weight

    @weight.setter
    def weight(self, value):
        """Set weight of the first expert (and copy to all experts for consistency)."""
        self.copy_weight_to_all_experts(value)

    @property
    def sigma(self):
        """Sigma property for compatibility with CosineLinear."""
        return self.sigma_param

    @sigma.setter
    def sigma(self, value):
        """Set sigma parameter."""
        self.copy_sigma_to_all_experts(value)

    def forward(self, input, num_head=1):
        """
        Forward pass.

        Args:
            input (Tensor): Shape (batch_size, seq_len, hidden_dim) or (batch_size, hidden_dim)
            num_head (int): Number of heads for multi-head cosine similarity.

        Returns:
            Tensor: Shape (batch_size, seq_len, output_dim) or (batch_size, output_dim)
        """
        # Save original shape
        original_shape = input.shape
        if len(original_shape) == 3:
            batch_size, seq_len, hidden_dim = original_shape
            # Flatten for gate computation: (batch_size * seq_len, hidden_dim)
            input_flat = input.reshape(-1, hidden_dim)
        else:
            # Already 2D: (batch_size, hidden_dim)
            input_flat = input
            batch_size, hidden_dim = original_shape
            seq_len = 1

        # Compute gate weights: softmax over experts
        gate_logits = self.gate(input_flat)  # (batch_size * seq_len, num_experts)

        # Mask frozen experts in gate logits (set to -1e10)
        if self.frozen_experts_mask.any():
            gate_logits[:, self.frozen_experts_mask] = -1e10

        gate_weights = F.softmax(gate_logits, dim=-1)  # (batch_size * seq_len, num_experts)

        # Compute each available expert's output (without sigma, since experts have sigma=False)
        # Only compute outputs for available (non-frozen) experts
        available_indices = self.available_experts_indices
        expert_outputs = []
        for idx in available_indices:
            expert = self.experts[idx]
            expert_out = expert(input, num_head=num_head)  # (batch_size, seq_len, output_dim) or (batch_size, output_dim)
            expert_outputs.append(expert_out)

        # Weighted sum of expert outputs
        if len(available_indices) == 0:
            raise RuntimeError("No available experts for forward pass!")
        elif len(available_indices) == 1:
            # Only one expert available
            out = expert_outputs[0]
        else:
            # Get gate weights for available experts only
            gate_weights_available = gate_weights[:, available_indices]  # (batch_size * seq_len, num_available)

            # Reshape gate_weights_available to match expert_outputs shape
            if len(original_shape) == 3:
                # gate_weights_available: (batch_size * seq_len, num_available) -> (batch_size, seq_len, num_available)
                gate_weights_3d = gate_weights_available.view(batch_size, seq_len, len(available_indices))
                # Expand gate_weights to (batch_size, seq_len, num_available, output_dim)
                gate_weights_expanded = gate_weights_3d.unsqueeze(-1)  # (batch_size, seq_len, num_available, 1)

                # Stack expert outputs: (num_available, batch_size, seq_len, output_dim)
                expert_stacked = torch.stack(expert_outputs, dim=0)
                # Permute to (batch_size, seq_len, num_available, output_dim)
                expert_stacked = expert_stacked.permute(1, 2, 0, 3)
                # Weighted sum: sum over num_available dimension
                out = (expert_stacked * gate_weights_expanded).sum(dim=2)
            else:
                # gate_weights_available: (batch_size, num_available) -> (batch_size, num_available, output_dim)
                gate_weights_expanded = gate_weights_available.unsqueeze(-1)  # (batch_size, num_available, 1)

                # Stack expert outputs: (num_available, batch_size, output_dim)
                expert_stacked = torch.stack(expert_outputs, dim=0)
                # Permute to (batch_size, num_available, output_dim)
                expert_stacked = expert_stacked.permute(1, 0, 2)
                # Weighted sum: sum over num_available dimension
                out = (expert_stacked * gate_weights_expanded).sum(dim=1)

        # Apply MoE-level sigma scaling if enabled
        if self.sigma_param is not None:
            out = self.sigma_param * out

        return out

    def set_frozen_experts(self, mask):
        """
        Set which experts are frozen (for staged unfreezing).

        Args:
            mask: Boolean tensor of shape (num_experts,) where True means frozen.
                  Frozen experts will not be trainable and will be masked out in forward pass.
        """
        # 1. 安全检查：至少 1 个可用
        if mask.all():
            raise ValueError("All experts are frozen! At least 1 expert must be available.")

        # 2. 将 mask 转换到正确 device 和 dtype
        mask = mask.to(device=self.frozen_experts_mask.device, dtype=torch.bool)

        # 3. 更新 buffer（copy_ 保持 buffer 注册）
        self.frozen_experts_mask.copy_(mask)

        # 4. 同步计算并缓存 available_experts_indices
        self.available_experts_indices = torch.where(~self.frozen_experts_mask)[0].tolist()

        # 5. 设置 expert 参数的 requires_grad
        for idx, expert in enumerate(self.experts):
            for param in expert.parameters():
                param.requires_grad = not mask[idx]

    def collect_router_stats(self, input, labels=None, task_id=None):
        """
        收集router统计信息。

        Args:
            input (Tensor): 输入特征 (batch_size, seq_len, hidden_dim) 或 (batch_size, hidden_dim)
            labels (Tensor, optional): 标签张量，用于计算class-expert分布
            task_id (int, optional): 当前任务ID

        Returns:
            dict: 包含router统计信息的字典
        """
        import numpy as np

        # 保存原始形状
        original_shape = input.shape
        if len(original_shape) == 3:
            batch_size, seq_len, hidden_dim = original_shape
            input_flat = input.reshape(-1, hidden_dim)
        else:
            batch_size, hidden_dim = original_shape
            seq_len = 1
            input_flat = input

        with torch.no_grad():
            # 计算gate权重
            gate_logits = self.gate(input_flat)  # (batch_size * seq_len, num_experts)

            # Mask frozen experts
            if self.frozen_experts_mask.any():
                gate_logits[:, self.frozen_experts_mask] = -1e10

            gate_probs = F.softmax(gate_logits, dim=-1)  # (batch_size * seq_len, num_experts)

            # 获取选择的专家 (argmax)
            selected_experts = torch.argmax(gate_probs, dim=-1)

            # 计算专家负载 (每个专家的平均概率)
            expert_load = gate_probs.mean(dim=0).cpu().numpy()  # (num_experts,)

            stats = {
                'gate_probs': gate_probs.cpu().numpy(),
                'selected_experts': selected_experts.cpu().numpy(),
                'expert_load': expert_load,
                'num_tokens': batch_size * seq_len,
            }

            # 如果有标签，计算class-expert分布
            if labels is not None:
                labels_flat = labels.view(-1).cpu().numpy()
                selected_experts_flat = selected_experts.cpu().numpy()

                # 忽略pad标签 (假设pad_token_label_id = -100)
                valid_mask = labels_flat != -100
                if valid_mask.any():
                    valid_labels = labels_flat[valid_mask]
                    valid_selected_experts = selected_experts_flat[valid_mask]

                    # 计算每个class选择每个专家的频率
                    unique_classes = np.unique(valid_labels)
                    class_expert_dist = {}
                    for cls in unique_classes:
                        if cls >= 0:  # 忽略负标签
                            mask = valid_labels == cls
                            if mask.any():
                                cls_experts = valid_selected_experts[mask]
                                expert_counts = np.bincount(cls_experts, minlength=self.num_experts)
                                class_expert_dist[int(cls)] = expert_counts / mask.sum()

                    stats['class_expert_dist'] = class_expert_dist
                    stats['unique_classes'] = unique_classes.tolist()

            # 添加任务信息
            if task_id is not None:
                stats['task_id'] = task_id

            return stats


class MoESplitCosineLinear(nn.Module):
    """
    MoE version of SplitCosineLinear for continual learning.

    Args:
        hidden_dim (int): Input feature dimension.
        old_output_dim (int): Number of old classes (including O class).
        new_output_dim (int): Number of new classes.
        num_experts (int): Number of experts per component (fc0, fc1, fc2).
        sigma (bool): Whether to use learnable scaling parameter.
    """

    def __init__(self, hidden_dim, old_output_dim, new_output_dim, num_experts=1, sigma=True):
        super(MoESplitCosineLinear, self).__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = old_output_dim + new_output_dim  # O class + old classes + new classes

        # Three MoE components matching SplitCosineLinear structure
        # fc0: for "O" class (output_dim = 1)
        self.fc0 = MoECosineLinear(hidden_dim, 1, num_experts=num_experts, sigma=False)
        # fc1: for old classes (output_dim = old_output_dim - 1)
        # Note: old_output_dim includes O class, so old classes = old_output_dim - 1
        self.fc1 = MoECosineLinear(hidden_dim, old_output_dim - 1, num_experts=num_experts, sigma=False)
        # fc2: for new classes (output_dim = new_output_dim)
        self.fc2 = MoECosineLinear(hidden_dim, new_output_dim, num_experts=num_experts, sigma=False)

        # Global sigma parameter (optional)
        if sigma:
            self.sigma = Parameter(torch.Tensor(1))
            self.sigma.data.fill_(1)
        else:
            self.register_parameter('sigma', None)

        # Placeholder for expert freezing (for staged unfreezing)
        # Each component (fc0, fc1, fc2) has its own frozen_experts_mask
        # Currently not implemented, will be used in future staged unfreezing experiments
        self.num_experts = num_experts

    def forward(self, x, num_head=1):
        """
        Forward pass.

        Args:
            x (Tensor): Shape (batch_size, seq_len, hidden_dim)
            num_head (int): Number of heads for multi-head cosine similarity.

        Returns:
            Tensor: Shape (batch_size, seq_len, output_dim)
        """
        out0 = self.fc0(x, num_head=num_head)  # O class
        out1 = self.fc1(x, num_head=num_head)  # Old classes
        out2 = self.fc2(x, num_head=num_head)  # New classes

        # Concatenate along the class dimension
        out = torch.cat((out0, out1, out2), dim=-1)

        # Apply global sigma scaling if enabled
        if self.sigma is not None:
            out = self.sigma * out

        return out

    def set_frozen_experts(self, mask):
        """
        Set which experts are frozen for all components (fc0, fc1, fc2).

        Args:
            mask: Boolean tensor of shape (num_experts,) where True means frozen.
        """
        # Delegate to each component's set_frozen_experts
        self.fc0.set_frozen_experts(mask)
        self.fc1.set_frozen_experts(mask)
        self.fc2.set_frozen_experts(mask)

    def collect_router_stats(self, input, labels=None, task_id=None):
        """
        收集router统计信息 (MoESplitCosineLinear版本)。

        Args:
            input (Tensor): 输入特征 (batch_size, seq_len, hidden_dim)
            labels (Tensor, optional): 标签张量，用于计算class-expert分布
            task_id (int, optional): 当前任务ID

        Returns:
            dict: 包含三个组件统计信息的字典
        """
        # 收集每个组件的统计信息
        stats_fc0 = self.fc0.collect_router_stats(input, labels, task_id)
        stats_fc1 = self.fc1.collect_router_stats(input, labels, task_id)
        stats_fc2 = self.fc2.collect_router_stats(input, labels, task_id)

        # 合并统计信息
        stats = {
            'fc0': stats_fc0,
            'fc1': stats_fc1,
            'fc2': stats_fc2,
            'task_id': task_id,
            'num_experts': self.num_experts
        }

        return stats