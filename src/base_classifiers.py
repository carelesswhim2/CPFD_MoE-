"""
Base classifier classes for CPFD: CosineLinear and SplitCosineLinear.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter


class CosineLinear(nn.Module):
    def __init__(self, hidden_dim, output_dim, sigma=True):
        super(CosineLinear, self).__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.weight = Parameter(torch.Tensor(output_dim, hidden_dim))
        if sigma:
            self.sigma = Parameter(torch.Tensor(1))
        else:
            self.register_parameter('sigma', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.sigma is not None:
            self.sigma.data.fill_(1)  # for initialization of sigma

    def forward(self, input, num_head=1):
        if num_head > 1:
            out = []
            head_dim = input.size(1) // num_head
            input_list = torch.split(input, head_dim, dim=1)
            input_list = [F.normalize(input_item, p=2, dim=1) for input_item in input_list]
            weight_list = torch.split(self.weight, head_dim, dim=1)
            weight_list = [F.normalize(weight_item, p=2, dim=1) for weight_item in weight_list]
            for n_input, n_weight in zip(input_list, weight_list):
                out.append(F.linear(n_input, n_weight))
            # Note: original code has debug breakpoint here: import pdb; pdb.set_trace()
            out = sum(out)
        else:
            # (bs, seq_len, out_dim)
            out = F.linear(F.normalize(input, p=2, dim=1),
                          F.normalize(self.weight, p=2, dim=1))  # (bs, seq_len, hidden_dim) w: (out_dim, hidden_dim)

        if self.sigma is not None:
            out = self.sigma * out

        return out


class SplitCosineLinear(nn.Module):
    # consists of two fc layers and concatenate their outputs
    def __init__(self, hidden_dim, old_output_dim, new_output_dim, sigma=True):
        super(SplitCosineLinear, self).__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = old_output_dim + new_output_dim
        self.fc0 = CosineLinear(hidden_dim, 1, False)  # for "O" class
        self.fc1 = CosineLinear(hidden_dim, old_output_dim - 1, False)  # for old class
        self.fc2 = CosineLinear(hidden_dim, new_output_dim, False)  # for new class
        if sigma:
            self.sigma = Parameter(torch.Tensor(1))
            self.sigma.data.fill_(1)
        else:
            self.register_parameter('sigma', None)

    def forward(self, x, num_head=1):
        out0 = self.fc0(x, num_head=num_head)
        out1 = self.fc1(x, num_head=num_head)
        out2 = self.fc2(x, num_head=num_head)

        out = torch.cat((out0, out1, out2), dim=-1)  # concatenate along the channel

        if self.sigma is not None:
            out = self.sigma * out
        return out