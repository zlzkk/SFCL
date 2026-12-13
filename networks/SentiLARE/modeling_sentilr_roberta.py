from __future__ import absolute_import, division, print_function, unicode_literals

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss, MSELoss

from .modeling_sentilr import BertEmbeddings, BertModel, BertPreTrainedModel
from pytorch_transformers import RobertaConfig
from pytorch_transformers.modeling_roberta import ROBERTA_PRETRAINED_MODEL_ARCHIVE_MAP

logger = logging.getLogger(__name__)


class RobertaEmbeddings(BertEmbeddings):
    """Same as BertEmbeddings with a tiny tweak for positional embeddings indexing."""
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super(RobertaEmbeddings, self).__init__(config,
                                                pos_tag_embedding=pos_tag_embedding,
                                                senti_embedding=senti_embedding,
                                                polarity_embedding=polarity_embedding)
        self.padding_idx = 1

    def forward(self, input_ids, token_type_ids=None, position_ids=None,
                pos_tag_ids=None, senti_word_ids=None, polarity_ids=None):
        seq_length = input_ids.size(1)
        if position_ids is None:
            position_ids = torch.arange(self.padding_idx + 1,
                                        seq_length + self.padding_idx + 1,
                                        dtype=torch.long, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        return super(RobertaEmbeddings, self).forward(
            input_ids,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            pos_tag_ids=pos_tag_ids,
            senti_word_ids=senti_word_ids,
            polarity_ids=polarity_ids
        )


class RobertaModel(BertModel):
    config_class = RobertaConfig
    pretrained_model_archive_map = ROBERTA_PRETRAINED_MODEL_ARCHIVE_MAP
    base_model_prefix = "roberta"

    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super(RobertaModel, self).__init__(config,
                                           pos_tag_embedding=pos_tag_embedding,
                                           senti_embedding=senti_embedding,
                                           polarity_embedding=polarity_embedding)
        self.embeddings = RobertaEmbeddings(config,
                                            pos_tag_embedding=pos_tag_embedding,
                                            senti_embedding=senti_embedding,
                                            polarity_embedding=polarity_embedding)
        self.init_weights()

    def forward(self, input_ids, visual=None, acoustic=None, visual_ids=None, acoustic_ids=None,
                pos_ids=None, senti_word_ids=None, polarity_ids=None, attention_mask=None,
                token_type_ids=None, position_ids=None, head_mask=None):
        if input_ids[:, 0].sum().item() != 0:
            logger.warning("A sequence with no special tokens has been passed to the RoBERTa model. "
                           "This model requires special tokens in order to work. "
                           "Please specify add_special_tokens=True in your encoding.")
        return super(RobertaModel, self).forward(
            input_ids,
            visual=visual, acoustic=acoustic,
            visual_ids=visual_ids, acoustic_ids=acoustic_ids,
            pos_ids=pos_ids,
            senti_word_ids=senti_word_ids,
            polarity_ids=polarity_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
        )


class _LazyLinear(nn.Module):
    """
    首次前向时按输入维度构建 Linear，便于自适应原始 A/V 特征维度。
    支持 [B,F] / [B,T,F] / [B,1,T,F]
    """
    def __init__(self, out_features, bias=True):
        super().__init__()
        self.out_features = out_features
        self.bias = bias
        self.linear = None

    def forward(self, x):
        if x is None:
            return None
        # 规整到 [*, F]
        if x.dim() == 4 and x.size(1) == 1:
            x = x.squeeze(1)                 # [B,T,F]
        orig = x.shape
        if x.dim() == 2:
            x_2d = x
        elif x.dim() == 3:
            x_2d = x.reshape(-1, x.size(-1)) # [B*T, F]
        else:
            raise ValueError(f"_LazyLinear expects [B,F] or [B,T,F] (or [B,1,T,F]), got {orig}")
        in_features = x_2d.size(-1)
        if self.linear is None:
            self.linear = nn.Linear(in_features, self.out_features, bias=self.bias).to(x_2d.device)
        y = self.linear(x_2d)
        if len(orig) == 2:
            return y
        else:
            return y.view(*orig[:-1], self.out_features)


class RobertaForSequenceClassification(BertPreTrainedModel):
    config_class = RobertaConfig
    pretrained_model_archive_map = ROBERTA_PRETRAINED_MODEL_ARCHIVE_MAP
    base_model_prefix = "roberta"

    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super(RobertaForSequenceClassification, self).__init__(config)
        self.num_labels = config.num_labels
        H = config.hidden_size
        p = getattr(config, "hidden_dropout_prob", 0.1)
        self._eps = 1e-6

        self.roberta = RobertaModel(config,
                                    pos_tag_embedding=pos_tag_embedding,
                                    senti_embedding=senti_embedding,
                                    polarity_embedding=polarity_embedding)

        # LCSF: Lexical-Context Sentiment Field Estimator.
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
        self.field_value = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, H), nn.GELU(),
            nn.Dropout(p),
            nn.Linear(H, H)
        )
        self.field_charge = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, max(H // 2, 1)), nn.GELU(),
            nn.Dropout(p),
            nn.Linear(max(H // 2, 1), 1)
        )
        self.field_builder = nn.Sequential(
            nn.LayerNorm(4 * H + 4),
            nn.Linear(4 * H + 4, H), nn.GELU(),
            nn.Dropout(p),
            nn.Linear(H, H)
        )

        # CRRO: Cross-modal Residual Response Operator.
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
        self.last_field_losses = {
            "sep": zero, "token": zero, "sentence": zero,
            "res_orth": zero
        }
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
        charge = torch.tanh(prior + context)
        charge = charge * mask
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
        outputs = self.roberta(
            input_ids,
            visual=visual,
            acoustic=acoustic,
            visual_ids=visual_ids,
            acoustic_ids=acoustic_ids,
            pos_ids=pos_tag_ids,
            senti_word_ids=senti_word_ids,
            polarity_ids=polarity_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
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

        reg = (
            self.field_sep_w * sep +
            self.field_token_w * token_align +
            self.field_sentence_w * sentence_align +
            self.residual_orth_w * res_orth
        )
        if total_loss is None:
            outputs = (logits,) + outputs[2:]
        else:
            total_loss = total_loss + reg
            outputs = (total_loss, logits) + outputs[2:]

        return outputs  # (loss), logits, (hidden_states), (attentions)
