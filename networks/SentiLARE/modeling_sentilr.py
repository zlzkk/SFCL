from __future__ import absolute_import, division, print_function, unicode_literals

import json
import logging
import math
import os
import sys
from io import open

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss, MSELoss, BCELoss
from pytorch_transformers import BertConfig
from pytorch_transformers.modeling_utils import PreTrainedModel, prune_linear_layer
from pytorch_transformers import BERT_PRETRAINED_MODEL_ARCHIVE_MAP

logger = logging.getLogger(__name__)


def load_tf_weights_in_bert(model, config, tf_checkpoint_path):
    """ Load tf checkpoints in a pytorch model. """
    try:
        import re
        import numpy as np
        import tensorflow as tf
    except ImportError:
        raise
    tf_path = os.path.abspath(tf_checkpoint_path)
    logger.info("Converting TensorFlow checkpoint from {}".format(tf_path))
    init_vars = tf.train.list_variables(tf_path)
    names, arrays = [], []
    for name, shape in init_vars:
        logger.info("Loading TF weight {} with shape {}".format(name, shape))
        array = tf.train.load_variable(tf_path, name)
        names.append(name); arrays.append(array)

    for name, array in zip(names, arrays):
        name = name.split('/')
        if any(n in ["adam_v", "adam_m", "global_step"] for n in name):
            logger.info("Skipping {}".format("/".join(name)))
            continue
        pointer = model
        for m_name in name:
            if re.fullmatch(r'[A-Za-z]+_\d+', m_name):
                l = re.split(r'_(\d+)', m_name)
            else:
                l = [m_name]
            if l[0] == 'kernel' or l[0] == 'gamma':
                pointer = getattr(pointer, 'weight')
            elif l[0] == 'output_bias' or l[0] == 'beta':
                pointer = getattr(pointer, 'bias')
            elif l[0] == 'output_weights':
                pointer = getattr(pointer, 'weight')
            elif l[0] == 'squad':
                pointer = getattr(pointer, 'classifier')
            else:
                try:
                    pointer = getattr(pointer, l[0])
                except AttributeError:
                    logger.info("Skipping {}".format("/".join(name)))
                    continue
            if len(l) >= 2:
                num = int(l[1])
                pointer = pointer[num]
        if m_name[-11:] == '_embeddings':
            pointer = getattr(pointer, 'weight')
        elif m_name == 'kernel':
            array = np.transpose(array)
        try:
            assert pointer.shape == array.shape
        except AssertionError as e:
            e.args += (pointer.shape, array.shape)
            raise
        logger.info("Initialize PyTorch weight {}".format(name))
        pointer.data = torch.from_numpy(array)
    return model


def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def swish(x):
    return x * torch.sigmoid(x)


ACT2FN = {"gelu": gelu, "relu": torch.nn.functional.relu, "swish": swish}


try:
    from apex.normalization.fused_layer_norm import FusedLayerNorm as BertLayerNorm
except (ImportError, AttributeError) as e:
    BertLayerNorm = torch.nn.LayerNorm


class BertEmbeddings(nn.Module):
    """Construct the embeddings from word, position, token_type, POS, word-level and sentence-level sentiment embeddings."""
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super(BertEmbeddings, self).__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)

        if senti_embedding:
            self.senti_embeddings = nn.Embedding(3, config.hidden_size, padding_idx=2)
        else:
            self.register_parameter('senti_embeddings', None)
        if pos_tag_embedding:
            self.pos_tag_embeddings = nn.Embedding(5, config.hidden_size, padding_idx=4)
        else:
            self.register_parameter('pos_tag_embeddings', None)
        if polarity_embedding:
            self.polarity_embeddings = nn.Embedding(6, config.hidden_size, padding_idx=5)
        else:
            self.register_parameter('polarity_embeddings', None)

        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids, token_type_ids=None, position_ids=None, pos_tag_ids=None, senti_word_ids=None, polarity_ids=None):
        seq_length = input_ids.size(1)
        if position_ids is None:
            position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        if senti_word_ids is not None and self.senti_embeddings is not None:
            senti_word_embeddings = self.senti_embeddings(senti_word_ids)
        else:
            senti_word_embeddings = 0

        if pos_tag_ids is not None and self.pos_tag_embeddings is not None:
            pos_tag_embeddings = self.pos_tag_embeddings(pos_tag_ids)
        else:
            pos_tag_embeddings = 0

        if polarity_ids is not None and self.polarity_embeddings is not None:
            polarity_embeddings = self.polarity_embeddings(polarity_ids)
        else:
            polarity_embeddings = 0

        words_embeddings = self.word_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)

        embeddings = words_embeddings + position_embeddings + token_type_embeddings + senti_word_embeddings + pos_tag_embeddings + polarity_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings


class BertSelfAttention(nn.Module):
    def __init__(self, config):
        super(BertSelfAttention, self).__init__()
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError("hidden size (%d) not multiple of heads (%d)" % (config.hidden_size, config.num_attention_heads))
        self.output_attentions = config.output_attentions

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key   = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states, attention_mask, head_mask=None):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer   = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer   = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_scores = attention_scores + attention_mask

        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.dropout(attention_probs)

        if head_mask is not None:
            attention_probs = attention_probs * head_mask

        context_layer = torch.matmul(attention_probs, value_layer)

        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        outputs = (context_layer, attention_probs) if self.output_attentions else (context_layer,)
        return outputs


class BertSelfOutput(nn.Module):
    def __init__(self, config):
        super(BertSelfOutput, self).__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class BertAttention(nn.Module):
    def __init__(self, config):
        super(BertAttention, self).__init__()
        self.self = BertSelfAttention(config)
        self.output = BertSelfOutput(config)
        self.pruned_heads = set()

    def prune_heads(self, heads):
        if len(heads) == 0:
            return
        mask = torch.ones(self.self.num_attention_heads, self.self.attention_head_size)
        heads = set(heads) - self.pruned_heads
        for head in heads:
            head = head - sum(1 if h < head else 0 for h in self.pruned_heads)
            mask[head] = 0
        mask = mask.view(-1).contiguous().eq(1)
        index = torch.arange(len(mask))[mask].long()

        self.self.query = prune_linear_layer(self.self.query, index)
        self.self.key   = prune_linear_layer(self.self.key, index)
        self.self.value = prune_linear_layer(self.self.value, index)
        self.output.dense = prune_linear_layer(self.output.dense, index, dim=1)

        self.self.num_attention_heads = self.self.num_attention_heads - len(heads)
        self.self.all_head_size = self.self.attention_head_size * self.self.num_attention_heads
        self.pruned_heads = self.pruned_heads.union(heads)

    def forward(self, input_tensor, attention_mask, head_mask=None):
        self_outputs = self.self(input_tensor, attention_mask, head_mask)
        attention_output = self.output(self_outputs[0], input_tensor)
        outputs = (attention_output,) + self_outputs[1:]
        return outputs


class BertIntermediate(nn.Module):
    def __init__(self, config):
        super(BertIntermediate, self).__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        if isinstance(config.hidden_act, str) or (sys.version_info[0] == 2 and isinstance(config.hidden_act, unicode)):
            self.intermediate_act_fn = ACT2FN[config.hidden_act]
        else:
            self.intermediate_act_fn = config.hidden_act

    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states


class BertOutput(nn.Module):
    def __init__(self, config):
        super(BertOutput, self).__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class BertLayer(nn.Module):
    def __init__(self, config):
        super(BertLayer, self).__init__()
        self.attention   = BertAttention(config)
        self.intermediate = BertIntermediate(config)
        self.output      = BertOutput(config)

    def forward(self, hidden_states, attention_mask, head_mask=None):
        attention_outputs = self.attention(hidden_states, attention_mask, head_mask)
        attention_output  = attention_outputs[0]
        intermediate_output = self.intermediate(attention_output)
        layer_output      = self.output(intermediate_output, attention_output)
        outputs = (layer_output,) + attention_outputs[1:]
        return outputs


class BertEncoder(nn.Module):
    """
    NOTE: 已完全移除 CE。依然保留 visual/acoustic 参数以保持接口兼容，但不会在 Encoder 内部使用。
    """
    def __init__(self, config):
        super(BertEncoder, self).__init__()
        self.output_attentions = config.output_attentions
        self.output_hidden_states = config.output_hidden_states
        self.layer = nn.ModuleList([BertLayer(config) for _ in range(config.num_hidden_layers)])

    def forward(self, hidden_states, visual=None, acoustic=None, visual_ids=None, acoustic_ids=None,
                attention_mask=None, head_mask=None):
        all_hidden_states = ()
        all_attentions = ()
        for i, layer_module in enumerate(self.layer):
            if self.output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            # —— 不再注入 CE ——
            layer_outputs = layer_module(hidden_states, attention_mask, head_mask[i])
            hidden_states = layer_outputs[0]

            if self.output_attentions:
                all_attentions = all_attentions + (layer_outputs[1],)

        if self.output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        outputs = (hidden_states,)
        if self.output_hidden_states:
            outputs = outputs + (all_hidden_states,)
        if self.output_attentions:
            outputs = outputs + (all_attentions,)
        return outputs


class BertPooler(nn.Module):
    def __init__(self, config):
        super(BertPooler, self).__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, hidden_states):
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output


class BertPredictionHeadTransform(nn.Module):
    def __init__(self, config):
        super(BertPredictionHeadTransform, self).__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        if isinstance(config.hidden_act, str) or (sys.version_info[0] == 2 and isinstance(config.hidden_act, unicode)):
            self.transform_act_fn = ACT2FN[config.hidden_act]
        else:
            self.transform_act_fn = config.hidden_act
        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.transform_act_fn(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        return hidden_states


class BertLMPredictionHead(nn.Module):
    def __init__(self, config):
        super(BertLMPredictionHead, self).__init__()
        self.transform = BertPredictionHeadTransform(config)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, hidden_states):
        hidden_states = self.transform(hidden_states)
        hidden_states = self.decoder(hidden_states) + self.bias
        return hidden_states


class BertPreTrainingHeads(nn.Module):
    def __init__(self, config):
        super(BertPreTrainingHeads, self).__init__()
        self.predictions = BertLMPredictionHead(config)
        self.seq_relationship = nn.Linear(config.hidden_size, 2)

    def forward(self, sequence_output, pooled_output):
        prediction_scores = self.predictions(sequence_output)
        seq_relationship_score = self.seq_relationship(pooled_output)
        return prediction_scores, seq_relationship_score


class BertPreTrainedModel(PreTrainedModel):
    config_class = BertConfig
    pretrained_model_archive_map = BERT_PRETRAINED_MODEL_ARCHIVE_MAP
    load_tf_weights = load_tf_weights_in_bert
    base_model_prefix = "bert"

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, BertLayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()


class BertModel(BertPreTrainedModel):
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super(BertModel, self).__init__(config)
        self.embeddings = BertEmbeddings(config,
                                         pos_tag_embedding=pos_tag_embedding,
                                         senti_embedding=senti_embedding,
                                         polarity_embedding=polarity_embedding)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config)
        self.init_weights()

    def _resize_token_embeddings(self, new_num_tokens):
        old_embeddings = self.embeddings.word_embeddings
        new_embeddings = self._get_resized_embeddings(old_embeddings, new_num_tokens)
        self.embeddings.word_embeddings = new_embeddings
        return self.embeddings.word_embeddings

    def _prune_heads(self, heads_to_prune):
        for layer, heads in heads_to_prune.items():
            self.encoder.layer[layer].attention.prune_heads(heads)

    def forward(self, input_ids, visual=None, acoustic=None, visual_ids=None, acoustic_ids=None,
                pos_ids=None, senti_word_ids=None, polarity_ids=None,
                attention_mask=None, token_type_ids=None, position_ids=None, head_mask=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        if head_mask is not None:
            if head_mask.dim() == 1:
                head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                head_mask = head_mask.expand(self.config.num_hidden_layers, -1, -1, -1, -1)
            elif head_mask.dim() == 2:
                head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            head_mask = head_mask.to(dtype=next(self.parameters()).dtype)
        else:
            head_mask = [None] * self.config.num_hidden_layers

        embedding_output = self.embeddings(
            input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            pos_tag_ids=pos_ids,
            senti_word_ids=senti_word_ids,
            polarity_ids=polarity_ids
        )

        # visual/acoustic 只透传，Encoder 内不使用（CE 已移除）
        encoder_outputs = self.encoder(
            embedding_output, visual, acoustic, visual_ids, acoustic_ids,
            attention_mask=extended_attention_mask, head_mask=head_mask
        )
        sequence_output = encoder_outputs[0]
        pooled_output   = self.pooler(sequence_output)

        outputs = (sequence_output, pooled_output,) + encoder_outputs[1:]
        return outputs


class _LazyLinear(nn.Module):
    def __init__(self, out_features, bias=True):
        super().__init__()
        self.out_features = out_features
        self.bias = bias
        self.linear = None

    def forward(self, x):
        if x is None:
            return None
        if x.dim() == 4 and x.size(1) == 1:
            x = x.squeeze(1)
        orig = x.shape
        if x.dim() == 2:
            x_2d = x
        elif x.dim() == 3:
            x_2d = x.reshape(-1, x.size(-1))
        else:
            raise ValueError(f"_LazyLinear expects [B,F] or [B,T,F] (or [B,1,T,F]), got {orig}")
        in_features = x_2d.size(-1)
        if self.linear is None:
            self.linear = nn.Linear(in_features, self.out_features, bias=self.bias).to(x_2d.device)
        y = self.linear(x_2d)
        if len(orig) == 2:
            return y
        return y.view(*orig[:-1], self.out_features)


# =========================
# 任务头（与 roberta 文件保持一致的分类方法）
# =========================

class BertForSequenceClassification(BertPreTrainedModel):
    config_class = BertConfig
    pretrained_model_archive_map = BERT_PRETRAINED_MODEL_ARCHIVE_MAP
    base_model_prefix = "bert"

    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super(BertForSequenceClassification, self).__init__(config)
        self.num_labels = config.num_labels
        H = config.hidden_size
        p = getattr(config, "hidden_dropout_prob", 0.1)
        self._eps = 1e-6
        self.bert = BertModel(config,
                              pos_tag_embedding=pos_tag_embedding,
                              senti_embedding=senti_embedding,
                              polarity_embedding=polarity_embedding)

        # —— 延迟导入，避免循环引用；使用 roberta 的 RobertaClassificationHead —— #
        prior_size = int(getattr(config, "field_prior_size", 16))
        self.field_prior_scale = float(getattr(config, "field_prior_scale", 0.6))
        self.field_context_scale = float(getattr(config, "field_context_scale", 0.4))
        self.field_charge_temp = float(getattr(config, "field_charge_temp", 1.0))
        signed_prior = torch.zeros(prior_size, 1)
        if prior_size > 0:
            signed_prior[0, 0] = -1.0
        if prior_size > 2:
            signed_prior[2, 0] = 1.0
        self.senti_prior = nn.Embedding(prior_size, 1)
        self.senti_prior.weight.requires_grad = False
        self.register_buffer("_signed_prior", signed_prior)
        self.field_value = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, H), nn.GELU(), nn.Dropout(p), nn.Linear(H, H))
        self.field_charge = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, max(H // 2, 1)), nn.GELU(), nn.Dropout(p), nn.Linear(max(H // 2, 1), 1))
        self.field_builder = nn.Sequential(nn.LayerNorm(4 * H + 4), nn.Linear(4 * H + 4, H), nn.GELU(), nn.Dropout(p), nn.Linear(H, H))
        self.a_proj = _LazyLinear(H)
        self.v_proj = _LazyLinear(H)
        self.a_frame = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, H), nn.GELU(), nn.Dropout(p), nn.Linear(H, H))
        self.v_frame = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, H), nn.GELU(), nn.Dropout(p), nn.Linear(H, H))
        def _reliability_bank():
            return nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(3 * H + 4),
                    nn.Linear(3 * H + 4, H), nn.GELU(),
                    nn.Dropout(p),
                    nn.Linear(H, 1), nn.Sigmoid()
                )
                for _ in range(3)
            ])
        self.a_reliability = _reliability_bank()
        self.v_reliability = _reliability_bank()
        self.pre_ln = nn.LayerNorm(H)
        self.fc1 = nn.Linear(H, 2 * H)
        self.fc2 = nn.Linear(2 * H, H)
        self.dropout = nn.Dropout(p)
        self.out_proj = nn.Linear(H, self.num_labels)
        self.msd = int(getattr(config, "head_msd", 4))
        self.field_sep_w = float(getattr(config, "field_sep_w", 0.03))
        self.field_token_w = float(getattr(config, "field_token_w", 0.05))
        self.field_sentence_w = float(getattr(config, "field_sentence_w", 0.1))
        self.field_neutral_w = float(getattr(config, "field_neutral_w", 0.08))
        self.field_margin = float(getattr(config, "field_margin", 0.2))
        self.field_label_temp = float(getattr(config, "field_label_temp", 3.0))
        self.residual_orth_w = float(getattr(config, "residual_orth_w", 0.05))
        zero = torch.tensor(0.0)
        self.last_field_losses = {"sep": zero, "token": zero, "sentence": zero, "res_orth": zero}
        self.last_qi = None
        self.last_qi_mask = None
        self.last_z_pos = None
        self.last_z_neg = None
        self.last_z_neu = None
        self.last_stats = None
        self.last_input_ids = None
        self.last_senti_word_ids = None

        self.init_weights()

    @staticmethod
    def _normalize_seq(x):
        if x is None:
            return None
        if x.dim() == 4 and x.size(1) == 1:
            x = x.squeeze(1)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return x if x.dim() == 3 else None

    def _mask_from_attention(self, features, attention_mask):
        if attention_mask is None:
            return torch.ones(features.size(0), features.size(1), device=features.device, dtype=features.dtype)
        return attention_mask.to(device=features.device, dtype=features.dtype)

    def _safe_prior(self, emb, ids, ref):
        if ids is None:
            return ref.new_zeros(ref.size(0), ref.size(1), 1)
        ids = ids.to(device=ref.device)
        ids = ids.clamp(min=0, max=emb.num_embeddings - 1).long()
        if ids.size(1) != ref.size(1):
            ids = ids[:, :ref.size(1)] if ids.size(1) > ref.size(1) else F.pad(ids, (0, ref.size(1) - ids.size(1)))
        prior_table = self._signed_prior.to(device=ref.device, dtype=ref.dtype)
        return F.embedding(ids, prior_table.to(device=ref.device, dtype=ref.dtype))

    def _weighted_mean(self, x, weight, mask):
        weight = weight * mask
        denom = weight.sum(dim=1, keepdim=True).clamp_min(self._eps)
        return (x * weight.unsqueeze(-1)).sum(dim=1) / denom

    def _charge_alignment_loss(self, charge, stats, senti_word_ids, attention_mask, labels):
        if senti_word_ids is None:
            zero = charge.new_tensor(0.0)
            return zero, zero
        mask = self._mask_from_attention(charge.unsqueeze(-1), attention_mask)
        ids = senti_word_ids.to(device=charge.device)
        ids = ids.clamp(min=0, max=self.senti_prior.num_embeddings - 1).long()
        if ids.size(1) != charge.size(1):
            ids = ids[:, :charge.size(1)] if ids.size(1) > charge.size(1) else F.pad(ids, (0, charge.size(1) - ids.size(1)), value=1)
        target = F.embedding(ids, self._signed_prior.to(device=charge.device, dtype=charge.dtype)).squeeze(-1)
        polar_mask = (target.abs() > 0).to(dtype=charge.dtype) * mask
        neutral_mask = (target.abs() <= 0).to(dtype=charge.dtype) * mask
        polar_loss = F.relu(self.field_margin - target * charge)
        polar_loss = (polar_loss * polar_mask).sum() / polar_mask.sum().clamp_min(self._eps)
        neutral_loss = (charge.abs() * neutral_mask).sum() / neutral_mask.sum().clamp_min(self._eps)
        token_loss = polar_loss + self.field_neutral_w * neutral_loss
        sentence_loss = charge.new_tensor(0.0)
        if labels is not None:
            field_score = stats[:, 0] - stats[:, 1]
            label_target = torch.tanh(labels.view(-1).to(device=charge.device, dtype=charge.dtype) / self.field_label_temp)
            sentence_loss = F.smooth_l1_loss(field_score, label_target)
        return token_loss, sentence_loss

    def _sentiment_field(self, features, attention_mask=None, senti_word_ids=None, polarity_ids=None):
        mask = self._mask_from_attention(features, attention_mask)
        value = self.field_value(features)
        raw_charge = self.field_charge(features).squeeze(-1)
        prior = self._safe_prior(self.senti_prior, senti_word_ids, features)
        prior = prior.squeeze(-1) * self.field_prior_scale
        context = self.field_context_scale * torch.tanh(raw_charge / max(self.field_charge_temp, self._eps))
        charge = torch.tanh(prior + context) * mask
        self.last_qi = charge.detach()
        self.last_qi_mask = mask.detach()
        pos_mass = F.relu(charge)
        neg_mass = F.relu(-charge)
        neu_mass = (1.0 - charge.abs()).clamp_min(0.0) * mask
        fallback = mask / mask.sum(dim=1, keepdim=True).clamp_min(self._eps)
        z_pos = self._weighted_mean(value, pos_mass + self._eps * fallback, mask)
        z_neg = self._weighted_mean(value, neg_mass + self._eps * fallback, mask)
        z_neu = self._weighted_mean(value, neu_mass + self._eps * fallback, mask)
        self.last_z_pos = z_pos.detach()
        self.last_z_neg = z_neg.detach()
        self.last_z_neu = z_neu.detach()
        denom = mask.sum(dim=1, keepdim=True).clamp_min(self._eps)
        pos_strength = pos_mass.sum(dim=1, keepdim=True) / denom
        neg_strength = neg_mass.sum(dim=1, keepdim=True) / denom
        intensity = charge.abs().sum(dim=1, keepdim=True) / denom
        conflict = 2.0 * torch.minimum(pos_strength, neg_strength)
        stats = torch.cat([pos_strength, neg_strength, intensity, conflict], dim=-1)
        self.last_stats = stats.detach()
        cls = features[:, 0, :]
        signed = (pos_strength - neg_strength) * (z_pos - z_neg)
        field_in = torch.cat([cls, z_neu, z_pos, z_neg, stats], dim=-1)
        z_base = cls + self.field_builder(field_in) + signed
        return z_base, z_pos, z_neu, z_neg, stats, charge

    def _modality_mask(self, x, ids):
        B, T = x.size(0), x.size(1)
        if ids is not None:
            ids = ids.to(device=x.device)
            if ids.dim() == 1:
                ids = ids.unsqueeze(1)
            ids = ids[:, :T] if ids.size(1) >= T else F.pad(ids, (0, T - ids.size(1)), value=-1)
            return (ids >= 0).to(dtype=x.dtype)
        mask = (x.abs().sum(dim=-1) > self._eps).to(dtype=x.dtype)
        empty = mask.sum(dim=1, keepdim=True) <= 0
        return torch.where(empty, torch.ones_like(mask), mask)

    def _entropy(self, weight, mask):
        denom = weight.sum(dim=1, keepdim=True).clamp_min(self._eps)
        prob = weight / denom
        ent = -(prob * (prob + self._eps).log()).sum(dim=1, keepdim=True)
        norm = mask.sum(dim=1, keepdim=True).clamp_min(2.0).log()
        return ent / norm

    @staticmethod
    def _cos(a, b, eps=1e-8):
        return F.cosine_similarity(a, b, dim=-1, eps=eps)

    def _remove_projection(self, x, base):
        den = (base * base).sum(dim=-1, keepdim=True).clamp_min(self._eps)
        return x - ((x * base).sum(dim=-1, keepdim=True) / den) * base

    def _nontext_calibration(self, x, ids, proj, frame_net, reliability_nets, z_base, z_pos, z_neu, z_neg, stats):
        x = self._normalize_seq(x)
        B, H = z_base.shape
        zero = z_base.new_zeros(B, H)
        if x is None:
            return zero, z_base.new_tensor(0.0)
        xH = frame_net(F.gelu(proj(x)))
        mask = self._modality_mask(xH, ids)
        text_proto = torch.stack([z_pos, z_neu, z_neg], dim=1)
        sim = torch.stack([
            self._cos(xH, z_pos.unsqueeze(1)),
            self._cos(xH, z_neu.unsqueeze(1)),
            self._cos(xH, z_neg.unsqueeze(1)),
        ], dim=-1)
        support = F.softmax(sim, dim=-1) * mask.unsqueeze(-1)
        support_sum = support.sum(dim=1).clamp_min(self._eps)
        evidence = torch.einsum("btr,bth->brh", support, xH) / support_sum.unsqueeze(-1)
        evidence_perp = self._remove_projection(evidence, z_base.unsqueeze(1))

        alphas = []
        for idx, net in enumerate(reliability_nets):
            rel_in = torch.cat([
                z_base,
                evidence_perp[:, idx, :],
                text_proto[:, idx, :],
                stats,
            ], dim=-1)
            alpha = net(rel_in)
            alphas.append(alpha)
        alpha = torch.stack(alphas, dim=1)
        delta = (alpha * evidence_perp).sum(dim=1)
        base = z_base.unsqueeze(1).expand_as(evidence_perp)
        orth = self._cos(evidence_perp.reshape(-1, H).float(), base.reshape(-1, H).float()).pow(2).mean()
        return delta, orth

    def forward(self, input_ids, visual=None, acoustic=None, visual_ids=None, acoustic_ids=None, pos_tag_ids=None,
                senti_word_ids=None, polarity_ids=None, attention_mask=None, token_type_ids=None,
                position_ids=None, head_mask=None, labels=None):
        outputs = self.bert(
            input_ids,
            visual=visual, acoustic=acoustic,
            visual_ids=visual_ids, acoustic_ids=acoustic_ids,
            pos_ids=pos_tag_ids,
            senti_word_ids=senti_word_ids, polarity_ids=polarity_ids,
            attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, head_mask=head_mask,
        )
        sequence_output = outputs[0]
        self.last_input_ids = input_ids.detach() if input_ids is not None else None
        self.last_senti_word_ids = senti_word_ids.detach() if senti_word_ids is not None else None

        z_base, z_pos, z_neu, z_neg, stats, charge = self._sentiment_field(
            sequence_output,
            attention_mask=attention_mask,
            senti_word_ids=senti_word_ids,
            polarity_ids=polarity_ids
        )
        delta_a, orth_a = self._nontext_calibration(
            acoustic, acoustic_ids, self.a_proj, self.a_frame, self.a_reliability,
            z_base, z_pos, z_neu, z_neg, stats
        )
        delta_v, orth_v = self._nontext_calibration(
            visual, visual_ids, self.v_proj, self.v_frame, self.v_reliability,
            z_base, z_pos, z_neu, z_neg, stats
        )
        z = z_base + delta_a + delta_v
        h = self.pre_ln(z)
        h2 = self.fc2(self.dropout(F.gelu(self.fc1(h))))
        h = z + self.dropout(h2)
        if self.training and self.msd > 1:
            logits = 0.0
            for _ in range(self.msd):
                logits = logits + self.out_proj(self.dropout(h))
            logits = logits / float(self.msd)
        else:
            logits = self.out_proj(self.dropout(h))

        sep = self._cos(z_pos.float(), z_neg.float()).pow(2).mean()
        res_orth = 0.5 * (orth_a + orth_v)
        token_align, sentence_align = self._charge_alignment_loss(
            charge, stats, senti_word_ids, attention_mask, labels
        )
        self.last_field_losses = {
            "sep": sep, "token": token_align, "sentence": sentence_align,
            "res_orth": res_orth
        }

        total_loss = None
        if labels is not None:
            if self.num_labels == 1:
                total_loss = MSELoss()(logits.view(-1), labels.view(-1))
            else:
                total_loss = CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))

        # —— 与 roberta 一致：加入 Shared/Private 正则 —— #
        reg = (
            self.field_sep_w * sep +
            self.field_token_w * token_align +
            self.field_sentence_w * sentence_align +
            self.residual_orth_w * res_orth
        )

        if total_loss is None:
            return (logits,) + outputs[2:]
        else:
            return (total_loss + reg, logits) + outputs[2:]


class BertForMultilabelClassification(BertPreTrainedModel):
    """
    多标签也复用 roberta 的融合头，然后接 Sigmoid；同样叠加 SP 正则。
    """
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.bert = BertModel(config,
                              pos_tag_embedding=pos_tag_embedding,
                              senti_embedding=senti_embedding,
                              polarity_embedding=polarity_embedding)
        from importlib import import_module
        RobertaMod = import_module('.modeling_sentilr_robertanew', package=__package__)
        RobertaClassificationHead = getattr(RobertaMod, 'RobertaClassificationHead')
        self.classifier = RobertaClassificationHead(config)
        self.sigmoid = nn.Sigmoid()
        self.init_weights()

    def forward(self, input_ids, pos_tag_ids=None, senti_word_ids=None, polarity_ids=None,
                attention_mask=None, token_type_ids=None, position_ids=None, head_mask=None,
                visual=None, acoustic=None, visual_ids=None, acoustic_ids=None, labels=None):
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, head_mask=head_mask,
            pos_ids=pos_tag_ids, senti_word_ids=senti_word_ids, polarity_ids=polarity_ids,
            visual=visual, acoustic=acoustic, visual_ids=visual_ids, acoustic_ids=acoustic_ids
        )
        sequence_output = outputs[0]
        logits = self.classifier(
            sequence_output,
            visual=visual, visual_ids=visual_ids,
            acoustic=acoustic, acoustic_ids=acoustic_ids,
            attention_mask=attention_mask
        )
        logits = self.sigmoid(logits)

        total_loss = None
        if labels is not None:
            if self.num_labels == 1:
                total_loss = MSELoss()(logits.view(-1), labels.view(-1))
            else:
                total_loss = BCELoss()(logits.view(-1), labels.view(-1))

        sp = getattr(self.classifier, 'last_sp_losses', {"align": torch.tensor(0.0), "orth": torch.tensor(0.0), "privsep": torch.tensor(0.0), "adv": torch.tensor(0.0)})
        sp_align_w   = float(getattr(self.classifier, "sp_align_w",   0.1))
        sp_orth_w    = float(getattr(self.classifier, "sp_orth_w",    0.1))
        sp_privsep_w = float(getattr(self.classifier, "sp_privsep_w", 0.05))
        sp_adv_w     = float(getattr(self.classifier, "sp_adv_w",     0.05))
        use_adv      = bool(getattr(self.classifier, "use_sp_adv", False))
        reg = sp_align_w * sp["align"] + sp_orth_w * sp["orth"] + sp_privsep_w * sp["privsep"] + (sp_adv_w * sp["adv"] if use_adv else 0.0)

        if total_loss is None:
            return (logits,) + outputs[2:]
        else:
            return (total_loss + reg, logits) + outputs[2:]


class BertForMultipleChoice(BertPreTrainedModel):
    """
    Multiple-Choice 任务不引入 A/V 融合头，保持标准做法（与 roberta MC 实现一致的头部：CLS->Dropout->Linear）。
    """
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super().__init__(config)
        self.bert = BertModel(config,
                              pos_tag_embedding=pos_tag_embedding,
                              senti_embedding=senti_embedding,
                              polarity_embedding=polarity_embedding)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.init_weights()

    def forward(self, input_ids, pos_tag_ids=None, senti_word_ids=None, polarity_ids=None,
                token_type_ids=None, attention_mask=None, labels=None,
                position_ids=None, head_mask=None):
        num_choices = input_ids.shape[1]

        flat_input_ids   = input_ids.view(-1, input_ids.size(-1))
        flat_pos_ids     = pos_tag_ids.view(-1, pos_tag_ids.size(-1)) if pos_tag_ids is not None else None
        flat_senti_ids   = senti_word_ids.view(-1, senti_word_ids.size(-1)) if senti_word_ids is not None else None
        flat_polarity_ids= polarity_ids.view(-1, polarity_ids.size(-1)) if polarity_ids is not None else None
        flat_position_ids= position_ids.view(-1, position_ids.size(-1)) if position_ids is not None else None
        flat_token_types = token_type_ids.view(-1, token_type_ids.size(-1)) if token_type_ids is not None else None
        flat_attn_mask   = attention_mask.view(-1, attention_mask.size(-1)) if attention_mask is not None else None

        outputs = self.bert(
            flat_input_ids,
            position_ids=flat_position_ids,
            token_type_ids=flat_token_types,
            attention_mask=flat_attn_mask,
            head_mask=head_mask,
            pos_ids=flat_pos_ids,
            senti_word_ids=flat_senti_ids,
            polarity_ids=flat_polarity_ids
        )
        pooled_output = outputs[1]
        logits = self.classifier(self.dropout(pooled_output))
        reshaped_logits = logits.view(-1, num_choices)

        out = (reshaped_logits,) + outputs[2:]
        if labels is not None:
            loss = CrossEntropyLoss()(reshaped_logits, labels)
            out = (loss,) + out
        return out


class BertForTokenClassification(BertPreTrainedModel):
    """逐 token 任务保持标准做法：不引入 A/V 融合，避免维度不匹配。"""
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.bert = BertModel(config,
                              pos_tag_embedding=pos_tag_embedding,
                              senti_embedding=senti_embedding,
                              polarity_embedding=polarity_embedding)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.init_weights()

    def forward(self, input_ids, pos_tag_ids=None, senti_word_ids=None, polarity_ids=None,
                attention_mask=None, token_type_ids=None, position_ids=None, head_mask=None, labels=None):
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            pos_ids=pos_tag_ids,
            senti_word_ids=senti_word_ids,
            polarity_ids=polarity_ids
        )
        sequence_output = outputs[0]
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)

        out = (logits,) + outputs[2:]
        if labels is not None:
            loss_fct = CrossEntropyLoss(ignore_index=-1)
            if attention_mask is not None:
                active_loss = attention_mask.view(-1) == 1
                active_logits = logits.view(-1, self.num_labels)[active_loss]
                active_labels = labels.view(-1)[active_loss]
                loss = loss_fct(active_logits, active_labels)
            else:
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            out = (loss,) + out
        return out
