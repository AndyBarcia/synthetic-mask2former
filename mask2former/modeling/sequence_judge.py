"""Permutation-invariant PQ judge over the final visible panoptic segments."""
import torch
from torch import nn
from torch.nn import functional as F

from .panoptic_paint import paint_panoptic_masks


class SequenceJudge(nn.Module):
    def __init__(self, feature_dim, num_classes, hidden_dim=256, heads=8, layers=2, image_attention=False):
        super().__init__()
        self.classes = nn.Embedding(num_classes + 1, hidden_dim)
        self.tokens = nn.Linear(feature_dim + 3, hidden_dim)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(hidden_dim, heads, hidden_dim * 4,
                                       dropout=0.0, batch_first=True), layers)
        self.image_attention = image_attention
        if image_attention:
            self.image_cross_attention = nn.ModuleList([
                nn.MultiheadAttention(hidden_dim, heads, dropout=0.0, batch_first=True)
                for _ in range(layers)])
            self.image_cross_norm = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(layers)])
        self.score = nn.Linear(hidden_dim, 1)
        self.num_classes = num_classes

    def forward(self, features, masks, class_logits, orders, thing_class_ids,
                selection_confidence=None, reverse=False, image_features=None):
        """Score sample-major orders, preserving gradients through pixel features.

        Token metadata: visible area fraction, class probability, selection
        confidence (conditional policy probability, or zero if unavailable).
        ID zero pools all uncovered pixels and has a dedicated class embedding.
        """
        masks = masks.detach()
        probabilities = class_logits.detach().float().softmax(-1)
        confidence, labels = probabilities[..., :-1].max(-1)
        things = torch.zeros(self.num_classes, device=masks.device, dtype=torch.bool)
        things[list(thing_class_ids)] = True
        tokens, padding = [], []
        capacity = max(map(len, orders)) + 1
        for index, order in enumerate(orders):
            image = index % masks.shape[0]
            ids = torch.as_tensor(order, device=masks.device, dtype=torch.long)
            painted, table = paint_panoptic_masks(
                masks[image:image + 1, ids], labels[image:image + 1, ids],
                torch.ones((1, len(order)), device=masks.device, dtype=torch.bool),
                things, reverse=reverse)
            regions = F.one_hot(painted[0].long(), len(order) + 1).permute(2, 0, 1).float()
            regions = F.interpolate(regions[None], size=features.shape[-2:], mode='area')[0]
            area = regions.sum((1, 2))
            # AMP autocasts einsum even when its operands are explicitly float().
            # A large segment's sum can exceed float16's 65504 limit before
            # division, although its mean is small. Accumulate in float32;
            # gradients still flow through the cast into the pixel features.
            with torch.autocast(device_type=features.device.type, enabled=False):
                pooled = (torch.einsum('shw,chw->sc', regions, features[image].float())
                          / area[:, None].clamp_min(1e-6))
            # Average confidence of contributing queries, weighted by visible pixels.
            metadata = pooled.new_zeros((len(order) + 1, 2))
            if len(order):
                # Painting the query IDs separately preserves confidence for merged stuff.
                paint_ids = ids.flip(0) if reverse else ids
                binary = masks[image, paint_ids] > 0
                foreground, winner = binary.flip(0).to(torch.uint8).max(0)
                winner = paint_ids.flip(0)[winner]
                selected = (selection_confidence[index].detach() if selection_confidence is not None
                            else confidence[image].new_zeros(confidence.shape[1]))
                for column, values in enumerate((confidence[image], selected)):
                    weighted = values[winner] * foreground
                    sums = torch.zeros(len(order) + 1, device=masks.device).scatter_add_(
                        0, painted[0].long().flatten(), weighted.flatten())
                    counts = torch.bincount(painted[0].long().flatten(), minlength=len(order) + 1)
                    metadata[:, column] = sums / counts.clamp_min(1)
            token = self.tokens(torch.cat((pooled, (area / area.sum().clamp_min(1))[:, None], metadata), -1))
            token = token + self.classes(table[0].long().masked_fill(table[0] < 0, self.num_classes))
            valid = area > 0
            # Keep a token even for degenerate empty spatial inputs.
            valid[0] |= ~valid.any()
            tokens.append(F.pad(token, (0, 0, 0, capacity - token.shape[0])))
            padding.append(F.pad(~valid, (0, capacity - valid.shape[0]), value=True))
        padding = torch.stack(padding)
        encoded = torch.stack(tokens)
        if self.image_attention:
            if image_features is None or not len(image_features):
                raise ValueError('Image-attention judge requires multi-scale image features')
            repeats = len(orders) // features.shape[0]
            for index, layer in enumerate(self.encoder.layers):
                # Reuse the pixel decoder's projected features plus 2-D positions,
                # cycling through feature scales as in the Mask2Former decoder.
                memory = image_features[index % len(image_features)].repeat(repeats, 1, 1)
                attended = self.image_cross_attention[index](
                    encoded, memory, memory, need_weights=False)[0]
                encoded = self.image_cross_norm[index](encoded + attended)
                encoded = layer(encoded, src_key_padding_mask=padding)
        else:
            encoded = self.encoder(encoded, src_key_padding_mask=padding)
        pooled = encoded.masked_fill(padding[..., None], 0).sum(1) / (~padding).sum(1)[:, None]
        return self.score(pooled).squeeze(-1)


def judge_loss(scores, pq):
    """Calibrate PQ and rank all tied maxima equally; tensors are [K, B]."""
    pq = pq.detach()
    best = (pq == pq.max(0, keepdim=True).values).to(scores)
    best = best / best.sum(0, keepdim=True)
    return F.mse_loss(scores.sigmoid(), pq) - (best * scores.log_softmax(0)).sum(0).mean()
