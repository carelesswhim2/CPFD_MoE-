import math
import numpy as np
import torch
import torch.nn as nn
import logging
from torch.nn import functional as F
from torch.nn.parameter import Parameter
from transformers import AutoConfig
from transformers import AutoModelWithLMHead

from src.utils import *
from src.dataloader import *
from src.base_classifiers import CosineLinear, SplitCosineLinear
from src.moe_classifier import MoECosineLinear, MoESplitCosineLinear
from src.moe_router import MoEFFN

logger = logging.getLogger()


class MoEFFNReplacement(nn.Module):
    """
    Replaces BertOutput in the last encoder layer to use MoE-FFN.

    Matches BertOutput.forward(hidden_states, input_tensor) so that
    BertLayer.feed_forward_chunk (intermediate -> output) works as-is.
    """

    def __init__(self, config, num_experts, top_k, dropout):
        super(MoEFFNReplacement, self).__init__()
        self.moe_ffn = MoEFFN(
            hidden_dim=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_experts=num_experts,
            top_k=top_k,
            dropout=dropout,
        )
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        """
        Args:
            hidden_states: unused (originally BertIntermediate output)
            input_tensor:  attention output (MoEFFN input + residual skip)
        """
        moe_out = self.moe_ffn(input_tensor)
        moe_out = self.dropout(moe_out)
        return self.LayerNorm(moe_out + input_tensor)


class BertTagger(nn.Module):

    def __init__(self, output_dim, params):
        super(BertTagger, self).__init__()
        self.hidden_dim = params.hidden_dim # 768
        self.output_dim = output_dim # curr_entity*2 +1 
        config = AutoConfig.from_pretrained(params.model_name) # 加载配置
        config.output_hidden_states = True # 输出每个token的表示
        config.output_attentions = True # 输出每个token的attention map
        self.encoder = AutoModelWithLMHead.from_pretrained(params.model_name, config=config)
        if params.ckpt: # False
            logger.info("Reloading encoder from %s" % params.ckpt)
            encoder_ckpt = torch.load(params.ckpt)
            self.encoder.load_state_dict(encoder_ckpt)

        # MoE-FFN: replace BERT layer FFN(s) with MoE-FFN
        self.use_moe_ffn = getattr(params, 'use_moe_ffn', False)
        if self.use_moe_ffn:
            num_experts = getattr(params, 'moe_ffn_experts', 4)
            moe_top_k = getattr(params, 'moe_top_k', 2)
            moe_ffn_dropout = getattr(params, 'moe_ffn_dropout', 0.1)
            moe_ffn_target_layers = getattr(params, 'moe_ffn_target_layers', 'last1')

            logger.info(f"Replacing BERT {moe_ffn_target_layers} FFN with MoE-FFN: "
                        f"{num_experts} experts, top-{moe_top_k}")

            # Locate the BERT encoder
            bert_model = getattr(self.encoder, 'bert', None)
            if bert_model is None:
                raise AttributeError(
                    "MoE-FFN requires a BERT model with '.bert' attribute. "
                    f"Got {type(self.encoder).__name__}"
                )

            # Determine which layers to replace
            if moe_ffn_target_layers == 'last2':
                target_layer_indices = [-2, -1]
            else:
                target_layer_indices = [-1]

            # Replace internal FFN submodules in each target layer
            for layer_idx in target_layer_indices:
                layer = bert_model.encoder.layer[layer_idx]
                layer.intermediate = nn.Identity()
                layer.output = MoEFFNReplacement(
                    config, num_experts, moe_top_k, moe_ffn_dropout
                )
                logger.info(f"  Replaced bert.encoder.layer[{layer_idx}] FFN with MoE-FFN")

        # 分类器
        # Choose classifier type based on num_experts parameter
        num_experts = getattr(params, 'num_experts', 0)
        if num_experts > 0:
            # MoE classifier
            self.classifier = MoECosineLinear(self.hidden_dim, self.output_dim,
                                            num_experts=num_experts, sigma=True)
        else:
            # Original CosineLinear classifier
            self.classifier = CosineLinear(self.hidden_dim, self.output_dim)


    def forward(self, X, return_feat=False):
        features = self.forward_encoder(X)
        logits = self.forward_classifier(features)
        if return_feat:
            return logits, features
        return logits
        
    def forward_encoder(self, X):
        '''
        Returns full encoder output tuple:
        features[0]: hidden_states;
        features[1]: all_hidden_states(embedding layer + 12 layer output hidden, 13*(bsz, seq_len, hidden_dim));
        features[2]: all_self_attentions(12 layer attention map, 12*(bsz, att_heads=12, seq_len, seq_len))
        '''
        features = self.encoder(X)
        return features

    def _extract_last_hidden(self, features):
        '''
        Extract last hidden state from various encoder output formats.
        Supports:
        - MaskedLMOutput / ModelOutput objects (with hidden_states attribute)
        - Tuple format: (hidden_states, all_hidden_states, attentions)
        - Tensor (already last hidden state)
        '''
        # Case 1: ModelOutput objects (MaskedLMOutput, BaseModelOutput, etc.)
        if hasattr(features, 'hidden_states') and features.hidden_states is not None:
            # hidden_states is a tuple of (layer0, layer1, ..., layer12)
            hidden = features.hidden_states[-1]  # (bsz, seq_len, hidden_dim)
        # Case 2: Tuple format (old convention)
        elif isinstance(features, (tuple, list)) and len(features) >= 2:
            # features[0]: hidden_states, features[1]: all_hidden_states
            if isinstance(features[1], (tuple, list)) and len(features[1]) > 0:
                hidden = features[1][-1]
            else:
                hidden = features[0]  # fallback
        # Case 3: Already a tensor
        elif torch.is_tensor(features):
            hidden = features
        else:
            raise TypeError(f"Unsupported features type: {type(features)}. "
                          f"Expected ModelOutput, tuple, or tensor.")
        return hidden

    def forward_classifier(self, features):
        '''
        Input: encoder output (MaskedLMOutput, tuple, or tensor).
        Returns logits.
        '''
        hidden = self._extract_last_hidden(features)
        logits = self.classifier(hidden) # (bsz, seq_len, output_dim)
        return logits 




