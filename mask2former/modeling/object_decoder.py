"""Autoregressive pointer decoder over the mask query embeddings."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .mask_groups import mask_compatibility, group_logits, SampledTrajectory


def nucleus_next_token(logits, p):
    """Sample the smallest descending-probability prefix with mass at least p."""
    if not 0 < p <= 1:
        raise ValueError("Nucleus p must be in (0, 1]")
    sorted_logits, indices = logits.float().sort(dim=-1, descending=True, stable=True)
    probabilities = sorted_logits.softmax(-1)
    # Keep the token that first reaches p, including when it overshoots p.
    removed = probabilities.cumsum(-1) - probabilities >= p
    removed[..., 0] = False
    sampled = torch.distributions.Categorical(
        logits=sorted_logits.masked_fill(removed, -torch.inf)).sample()
    return indices.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)


def greedy_next_token(logits, eof_probability_threshold=None):
    """Choose a mask unless EOF strictly exceeds its probability threshold.

    Logits must already mask unavailable queries. With no legal mask, EOF is
    mandatory. None preserves the original joint mask/EOF argmax behavior.
    """
    if eof_probability_threshold is None:
        return logits.argmax(-1)
    if not 0 <= eof_probability_threshold <= 1:
        raise ValueError('EOF probability threshold must be between zero and one')
    mask = logits[..., :-1].argmax(-1)
    stop = logits.float().softmax(-1)[..., -1] > eof_probability_threshold
    stop |= ~torch.isfinite(logits[..., :-1]).any(-1)
    return torch.where(stop, logits.shape[-1] - 1, mask)


@torch.no_grad()
def mask_iou_groups(mask_logits, threshold=0.8):
    """Connected components of the class-agnostic IoU graph; empty masks stay separate."""
    if not 0 <= threshold <= 1:
        raise ValueError('Grouping IoU threshold must be between zero and one')
    masks = (mask_logits.flatten(2) > 0).float()
    intersection = masks @ masks.transpose(1, 2)
    area = masks.sum(-1)
    union = area[:, :, None] + area[:, None, :] - intersection
    adjacent = (intersection / union.clamp_min(1) >= threshold) & (union > 0)
    identity = torch.eye(masks.shape[1], device=masks.device, dtype=torch.bool)
    adjacent |= identity
    labels = torch.arange(masks.shape[1], device=masks.device)[None].expand(masks.shape[0], -1)
    for _ in range(masks.shape[1]):
        updated = labels[:, None, :].expand_as(adjacent).masked_fill(~adjacent, masks.shape[1]).amin(-1)
        if torch.equal(labels, updated):
            break
        labels = updated
    return labels


def grouped_action_logits(logits, groups):
    """Sum mask probability mass using stable log-sum-exp; EOF stays separate."""
    mask_logits = logits[..., :-1].float()
    maxima = torch.full_like(mask_logits, -torch.inf).scatter_reduce(
        1, groups, mask_logits, reduce='amax', include_self=True)
    shifted = mask_logits - maxima.gather(1, groups)
    terms = torch.where(torch.isfinite(mask_logits), shifted.exp(), 0.)
    sums = torch.zeros_like(mask_logits).scatter_add(1, groups, terms)
    merged = maxima + sums.clamp_min(torch.finfo(sums.dtype).tiny).log()
    return torch.cat((merged, logits[..., -1:].float()), -1)


@torch.no_grad()
def embedding_agreement_kernel(embeddings, temperature):
    if temperature <= 0:
        raise ValueError('Embedding MBR temperature must be positive')
    normalized = F.normalize(embeddings.float(), dim=-1)
    cosine = (normalized @ normalized.transpose(1, 2)).clamp(-1, 1)
    kernel = ((cosine - 1) / temperature).exp()
    kernel.diagonal(dim1=-2, dim2=-1).fill_(1.)
    return kernel


def embedding_mbr_next_token(logits, kernel, eof_probability_threshold=None):
    """Expected mask agreement; EOF has self-utility only, with no renormalization."""
    probabilities = logits.float().softmax(-1)
    utilities = (kernel @ probabilities[:, :-1, None]).squeeze(-1)
    available = torch.isfinite(logits[:, :-1])
    utilities = utilities.masked_fill(~available, -torch.inf)
    best_utility, mask = utilities.max(-1)
    stop = (probabilities[:, -1] > best_utility if eof_probability_threshold is None
            else probabilities[:, -1] > eof_probability_threshold)
    stop |= ~available.any(-1)
    # Match ordinary argmax's mask preference on a mask/EOF tie.
    return torch.where(stop, logits.shape[-1] - 1, mask)


def apply_rotary_positions(x, positions):
    """Rotate adjacent head-dimension pairs; x has shape [B, H, T, D]."""
    frequency = 10000.0 ** (-torch.arange(0, x.shape[-1], 2, device=x.device).float() / x.shape[-1])
    angles = positions.float()[..., None] * frequency
    cosine = angles.cos()[:, None].to(x.dtype)
    sine = angles.sin()[:, None].to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1).flatten(-2)


class RotaryDecoderLayer(nn.TransformerDecoderLayer):
    """Post-norm decoder layer with RoPE on projected self-attention Q/K."""

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None, *, positions):
        batch, steps, width = tgt.shape
        heads = self.self_attn.num_heads
        query, key, value = F.linear(
            tgt, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias
        ).chunk(3, dim=-1)
        query, key, value = [
            tensor.reshape(batch, steps, heads, width // heads).transpose(1, 2)
            for tensor in (query, key, value)
        ]
        query = apply_rotary_positions(query, positions)
        key = apply_rotary_positions(key, positions)
        # MultiheadAttention bool masks mark blocked entries; SDPA marks allowed.
        allowed = None
        if tgt_mask is not None:
            allowed = ~tgt_mask
            if allowed.ndim == 3:
                allowed = allowed.reshape(batch, heads, steps, steps)
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=allowed)
        attended = attended.transpose(1, 2).reshape(batch, steps, width)
        attended = self.self_attn.out_proj(attended)
        decoded = self.norm1(tgt + self.dropout1(attended))
        decoded = self.norm2(decoded + self._mha_block(decoded, memory, memory_mask, None))
        return self.norm3(decoded + self._ff_block(decoded))


class ObjectDecoder(nn.Module):
    def __init__(self, mask_dim, hidden_dim, num_queries, num_layers, num_heads,
                 dim_feedforward, mask_iou_threshold=0.8, prefix_tree_branches=4,
                 position_encoding=False, rope=False, eof_threshold=.5,
                 collapse_masks=False, collapse_iou_threshold=.8, independent_eof=False):
        super().__init__()
        if not 0 <= mask_iou_threshold <= 1:
            raise ValueError("mask_iou_threshold must be between 0 and 1")
        if prefix_tree_branches < 1:
            raise ValueError("prefix_tree_branches must be positive")
        self.prefix_tree_branches = prefix_tree_branches
        self.num_queries = num_queries
        self.independent_eof = independent_eof
        if independent_eof:
            self.eof_head = nn.Linear(hidden_dim, 1)
        self.num_heads = num_heads
        if not 0 <= eof_threshold < 1:
            raise ValueError("EOF threshold must be in [0, 1); zero restores argmax")
        if not 0 < collapse_iou_threshold < 1:
            raise ValueError("Collapse IoU threshold must be in (0, 1)")
        self.collapse_masks = collapse_masks
        self.collapse_iou_threshold = collapse_iou_threshold
        self.eof_threshold = eof_threshold
        self.mask_iou_threshold = mask_iou_threshold
        self.input_mask_projection = nn.Linear(mask_dim, hidden_dim)
        self.output_mask_projection = nn.Linear(mask_dim, hidden_dim)
        self.bos = nn.Parameter(torch.zeros(hidden_dim))
        self.eof = nn.Parameter(torch.zeros(hidden_dim))
        # This key remains available if previous masks cover an entire feature map.
        self.null_image_token = nn.Parameter(torch.zeros(3, hidden_dim))
        nn.init.normal_(self.null_image_token, std=0.02)
        self.position = nn.Embedding(num_queries + 1, hidden_dim)
        self.position_encoding = position_encoding
        self.rope = rope
        if rope and (hidden_dim // num_heads) % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        self.position.requires_grad_(position_encoding and not rope)
        layer_type = RotaryDecoderLayer if rope else nn.TransformerDecoderLayer
        layer = layer_type(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=dim_feedforward,
            dropout=0.0, batch_first=True,
        )
        self.layers = nn.TransformerDecoder(layer, num_layers=num_layers)
        # TransformerDecoder deep-copies its prototype, including initial weights.
        # Construct the remaining layers independently. Preserve the outer RNG
        # stream so this fix does not change initialization of other modules.
        with torch.random.fork_rng(devices=[]):
            for index in range(1, num_layers):
                self.layers.layers[index] = layer_type(
                    d_model=hidden_dim, nhead=num_heads,
                    dim_feedforward=dim_feedforward, dropout=0.0, batch_first=True,
                )
        self.vocabulary_attention = nn.ModuleList([
            nn.MultiheadAttention(hidden_dim, num_heads, dropout=0.0, batch_first=True)
            for _ in range(num_layers)
        ])
        self.vocabulary_norm = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
        self.scale = hidden_dim ** -0.5

    @staticmethod
    def pack_prefix_trees(sequences, num_queries, device, path_weights=None):
        """Pack paths into context tries; edge counts preserve expanded-path CE.

        Each node represents a prefix (root is BOS). Targets are outgoing edge
        labels, including EOF. Shared nodes accumulate one count per path.
        Padding attends only to itself and has no loss weight.
        """
        trees = []
        for image, paths in enumerate(sequences):
            tokens, parents, depths, counts = [-1], [-1], [0], [{}]
            children = {}
            for path_index, path in enumerate(paths):
                path_weight = 1.0 if path_weights is None else float(path_weights[image][path_index])
                node = 0
                for token in list(path) + [num_queries]:
                    token = int(token)
                    counts[node][token] = counts[node].get(token, 0) + path_weight
                    if token == num_queries:
                        break
                    key = (node, token)
                    if key not in children:
                        children[key] = len(tokens)
                        tokens.append(token)
                        parents.append(node)
                        depths.append(depths[node] + 1)
                        counts.append({})
                    node = children[key]
            trees.append((tokens, parents, depths, counts))
        size = max(len(tree[0]) for tree in trees)
        previous = torch.full((len(trees), size), -1, device=device, dtype=torch.long)
        positions = torch.zeros_like(previous)
        ancestors = torch.eye(size, device=device, dtype=torch.bool).expand(len(trees), -1, -1).clone()
        weights = torch.zeros(len(trees), size, num_queries + 1, device=device)
        for batch, (tokens, parents, depths, counts) in enumerate(trees):
            previous[batch, :len(tokens)] = torch.tensor(tokens, device=device)
            positions[batch, :len(tokens)] = torch.tensor(depths, device=device)
            for node, parent in enumerate(parents):
                if parent >= 0:
                    ancestors[batch, node] |= ancestors[batch, parent]
                for token, count in counts[node].items():
                    weights[batch, node, token] = count
        return previous, positions, ancestors, weights

    @staticmethod
    def _accumulate_prior(prior, valid, ancestors=None):
        prior = prior & valid.unsqueeze(-1)
        if ancestors is None:
            return prior.cumsum(dim=1) > 0
        return torch.bmm(ancestors.float(), prior.float()) > 0

    @staticmethod
    def prepare_regions(mask_logits, image_sizes):
        """Threshold final query masks at each cross-attention feature scale."""
        with torch.no_grad():
            return [
                (F.interpolate(mask_logits.float(), size=size, mode="bilinear", align_corners=False)
                 .flatten(2) > 0)
                for size in image_sizes
            ]

    def prepare_vocabulary_exclusions(self, mask_logits):
        """Find masks to exclude after selecting each query, including the query itself."""
        with torch.no_grad():
            masks = (mask_logits.detach().flatten(2) > 0).float()
            intersection = torch.bmm(masks, masks.transpose(1, 2))
            area = masks.sum(-1)
            union = area[:, :, None] + area[:, None, :] - intersection
            exclusions = intersection / union.clamp_min(1) > self.mask_iou_threshold
            identity = torch.eye(masks.shape[1], dtype=torch.bool, device=masks.device)
            return exclusions | identity

    @staticmethod
    def _vocabulary_mask(exclusions, previous_tokens, ancestors=None):
        """Exclude selected masks and their IoU neighbors from later positions."""
        batch_size, num_queries, _ = exclusions.shape
        indices = previous_tokens.clamp(0, num_queries - 1)
        prior = exclusions.gather(1, indices.unsqueeze(-1).expand(-1, -1, num_queries))
        valid = (previous_tokens >= 0) & (previous_tokens < num_queries)
        blocked = ObjectDecoder._accumulate_prior(prior, valid, ancestors)
        # EOF remains available even when every mask has been excluded.
        return F.pad(blocked, (0, 1), value=False)

    def _memory_mask(self, regions, previous_tokens, ancestors=None):
        """Block the union of masks emitted up to each autoregressive position."""
        batch_size, num_queries, spatial_tokens = regions.shape
        indices = previous_tokens.clamp(0, num_queries - 1)
        prior_regions = regions.gather(
            1, indices.unsqueeze(-1).expand(-1, -1, spatial_tokens)
        )
        valid = (previous_tokens >= 0) & (previous_tokens < num_queries)
        covered = self._accumulate_prior(prior_regions, valid, ancestors)
        # The learned null image key must never be masked, including at full coverage.
        covered = F.pad(covered, (0, 1), value=False)
        return covered[:, None].expand(-1, self.num_heads, -1, -1).reshape(
            batch_size * self.num_heads, previous_tokens.shape[1], spatial_tokens + 1
        )

    def forward(self, mask_embeddings, image_features, image_regions, previous_tokens,
                vocabulary_exclusions, *, positions=None, ancestors=None):
        """Return next-token logits with causal image and vocabulary attention."""
        if len(image_features) != 3 or len(image_regions) != 3:
            raise ValueError("Object decoder requires three image feature levels")
        mask_tokens = self.input_mask_projection(mask_embeddings)
        vocabulary = torch.cat((mask_tokens, self.eof.expand(mask_tokens.shape[0], 1, -1)), dim=1)
        previous = vocabulary.gather(
            1, previous_tokens.clamp_min(0).unsqueeze(-1).expand(-1, -1, vocabulary.shape[-1])
        )
        previous = torch.where(
            (previous_tokens < 0).unsqueeze(-1), self.bos, previous
        )
        steps = previous.shape[1]
        if self.position_encoding and not self.rope:
            previous = previous + (self.position.weight[:steps] if positions is None else self.position(positions))
        causal_mask = torch.ones(steps, steps, dtype=torch.bool, device=previous.device).triu(1)
        if ancestors is not None:
            causal_mask = (~ancestors)[:, None].expand(-1, self.num_heads, -1, -1).reshape(
                mask_tokens.shape[0] * self.num_heads, steps, steps
            )
        vocabulary_mask = self._vocabulary_mask(vocabulary_exclusions, previous_tokens, ancestors)
        vocabulary_mask = vocabulary_mask[:, None].expand(-1, self.num_heads, -1, -1).reshape(
            mask_tokens.shape[0] * self.num_heads, steps, mask_tokens.shape[1] + 1
        )
        decoded = previous
        for layer_index, layer in enumerate(self.layers.layers):
            level_index = layer_index % len(image_features)
            image_memory = torch.cat((
                image_features[level_index],
                self.null_image_token[level_index].expand(mask_tokens.shape[0], 1, -1),
            ), dim=1)
            decoded = layer(
                decoded, image_memory,
                tgt_mask=causal_mask,
                memory_mask=self._memory_mask(image_regions[level_index], previous_tokens, ancestors),
                **({"positions": positions if positions is not None else
                    torch.arange(steps, device=decoded.device)[None].expand(decoded.shape[0], -1)}
                   if self.rope else {}),
            )
            attended = self.vocabulary_attention[layer_index](
                decoded, vocabulary, vocabulary, attn_mask=vocabulary_mask,
                need_weights=False,
            )[0]
            decoded = self.vocabulary_norm[layer_index](decoded + attended)
        decoded = self.norm(decoded)
        output_mask_tokens = self.output_mask_projection(mask_embeddings)
        output_vocabulary = torch.cat((
            output_mask_tokens, self.eof.expand(output_mask_tokens.shape[0], 1, -1),
        ), dim=1)
        logits = torch.matmul(decoded, output_vocabulary.transpose(1, 2)) * self.scale
        if self.independent_eof:
            logits = torch.cat((logits[..., :-1], self.eof_head(decoded)), -1)
        return logits

    @staticmethod
    def _attention_heads(tensor, num_heads):
        batch, steps, width = tensor.shape
        return tensor.reshape(batch, steps, num_heads, width // num_heads).transpose(1, 2)

    def _project_attention_kv(self, attention, memory):
        width = attention.embed_dim
        bias = attention.in_proj_bias
        key, value = F.linear(memory, attention.in_proj_weight[width:],
                              bias[width:] if bias is not None else None).chunk(2, dim=-1)
        return (self._attention_heads(key, attention.num_heads),
                self._attention_heads(value, attention.num_heads))

    def _cached_cross_attention(self, attention, query, kv, blocked):
        width = attention.embed_dim
        bias = attention.in_proj_bias
        query = F.linear(query, attention.in_proj_weight[:width],
                         bias[:width] if bias is not None else None)
        query = self._attention_heads(query, attention.num_heads)
        # SDPA uses True for allowed keys, unlike MultiheadAttention.
        attended = F.scaled_dot_product_attention(
            query, *kv, attn_mask=(~blocked)[:, None, None, :],
        )
        attended = attended.transpose(1, 2).reshape(query.shape[0], 1, width)
        return attention.out_proj(attended)

    def _prepare_decode_cache(self, mask_embeddings, image_features, regions,
                              exclusions, max_steps):
        """Cache fixed projections and allocate incremental, rollout-local state.

        Only use under no_grad: sampled trajectories are scored separately in a
        full causal pass with gradients. No cache survives a rollout or update.
        """
        if torch.is_grad_enabled():
            raise RuntimeError("Incremental decoding caches require no_grad")
        if len(image_features) != 3 or len(regions) != 3:
            raise ValueError("Object decoder requires three image feature levels")
        batch_size = mask_embeddings.shape[0]
        vocabulary = torch.cat((self.input_mask_projection(mask_embeddings),
                                self.eof.expand(batch_size, 1, -1)), dim=1)
        output_vocabulary = torch.cat((self.output_mask_projection(mask_embeddings),
                                       self.eof.expand(batch_size, 1, -1)), dim=1)
        image_memory = [torch.cat((feature, self.null_image_token[level].expand(batch_size, 1, -1)), 1)
                        for level, feature in enumerate(image_features)]
        return {
            "vocabulary": vocabulary,
            "output_vocabulary": output_vocabulary,
            "image_kv": [self._project_attention_kv(layer.multihead_attn, image_memory[index % 3])
                         for index, layer in enumerate(self.layers.layers)],
            "vocabulary_kv": [self._project_attention_kv(attention, vocabulary)
                              for attention in self.vocabulary_attention],
            "self_kv": [None for _ in self.layers.layers],
            "regions": regions,
            "exclusions": exclusions,
            "covered": [region.new_zeros(batch_size, region.shape[-1] + 1) for region in regions],
            "blocked": exclusions.new_zeros(batch_size, mask_embeddings.shape[1] + 1),
            "max_steps": max_steps,
            "step": 0,
        }

    def _decode_step(self, previous_token, cache):
        """Consume one token (BOS=-1), returning logits for the next action."""
        if torch.is_grad_enabled():
            raise RuntimeError("Incremental decoding caches require no_grad")
        step = cache["step"]
        if step >= cache["max_steps"]:
            raise ValueError("Decode cache capacity exceeded")
        vocabulary = cache["vocabulary"]
        batch_size, _, width = vocabulary.shape
        rows = torch.arange(batch_size, device=previous_token.device)
        num_queries = vocabulary.shape[1] - 1
        valid = (previous_token >= 0) & (previous_token < num_queries)
        query_index = previous_token.clamp(0, num_queries - 1)
        cache["blocked"][:, :-1] |= cache["exclusions"][rows, query_index] & valid[:, None]
        for covered, regions in zip(cache["covered"], cache["regions"]):
            covered[:, :-1] |= regions[rows, query_index] & valid[:, None]
        decoded = vocabulary[rows, previous_token.clamp_min(0)][:, None]
        decoded = torch.where((previous_token < 0)[:, None, None], self.bos, decoded)
        if self.position_encoding and not self.rope:
            decoded = decoded + self.position.weight[step]
        positions = torch.full((batch_size, 1), step, device=decoded.device, dtype=torch.long)
        for index, layer in enumerate(self.layers.layers):
            query, key, value = F.linear(
                decoded, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias,
            ).chunk(3, dim=-1)
            query, key, value = [self._attention_heads(tensor, self.num_heads)
                                 for tensor in (query, key, value)]
            if self.rope:
                query = apply_rotary_positions(query, positions)
                key = apply_rotary_positions(key, positions)
            if cache["self_kv"][index] is None:
                shape = (batch_size, self.num_heads, cache["max_steps"], width // self.num_heads)
                cache["self_kv"][index] = (key.new_empty(shape), value.new_empty(shape))
            keys, values = cache["self_kv"][index]
            keys[:, :, step:step + 1] = key
            values[:, :, step:step + 1] = value
            # The current query may attend to every cached token, including itself.
            # is_causal=True would incorrectly align a length-one query to BOS.
            attended = F.scaled_dot_product_attention(query, keys[:, :, :step + 1],
                                                      values[:, :, :step + 1])
            attended = attended.transpose(1, 2).reshape(batch_size, 1, width)
            decoded = layer.norm1(decoded + layer.dropout1(layer.self_attn.out_proj(attended)))
            attended = self._cached_cross_attention(layer.multihead_attn, decoded,
                                                     cache["image_kv"][index], cache["covered"][index % 3])
            decoded = layer.norm2(decoded + layer.dropout2(attended))
            decoded = layer.norm3(decoded + layer._ff_block(decoded))
            attended = self._cached_cross_attention(self.vocabulary_attention[index], decoded,
                                                     cache["vocabulary_kv"][index], cache["blocked"])
            decoded = self.vocabulary_norm[index](decoded + attended)
        cache["step"] += 1
        decoded = self.norm(decoded)
        logits = (decoded @ cache["output_vocabulary"].transpose(1, 2)) * self.scale
        if self.independent_eof:
            logits = torch.cat((logits[..., :-1], self.eof_head(decoded)), -1)
        return logits[:, 0]

    def _rollout_cache(self, use_cache, mask_embeddings, image_features, regions,
                       exclusions, max_steps):
        # Preserve differentiable rollouts and custom forward implementations.
        if (use_cache and not torch.is_grad_enabled()
                and getattr(self.forward, "__func__", None) is ObjectDecoder.forward):
            return self._prepare_decode_cache(mask_embeddings, image_features, regions,
                                              exclusions, max_steps)
        return None

    def _greedy_action(self, logits, threshold=None):
        """Strict majority EOF for greedy decoding; sampling stays categorical."""
        threshold = self.eof_threshold if threshold is None else threshold
        if not 0 <= threshold < 1:
            raise ValueError("EOF threshold must be in [0, 1)")
        if threshold == 0:
            return logits.argmax(-1)
        stop = logits.float().softmax(-1)[..., -1] > threshold
        mask = logits[..., :-1].argmax(-1)
        return torch.where(stop, torch.full_like(mask, logits.shape[-1] - 1), mask)

    @torch.no_grad()
    def generate(self, mask_embeddings, image_features, mask_logits, image_sizes, *, use_cache=True, image_regions=None,
                 eof_probability_threshold=None, group_iou_threshold=None,
                 embedding_mbr_temperature=None, similarity_kernel=None, query_classes=None, nucleus_p=None):
        """Return ordered queries, mask-versus-EOF logits, and probabilities."""
        batch_size, num_queries, _ = mask_embeddings.shape
        if nucleus_p is not None:
            if not 0 < nucleus_p <= 1:
                raise ValueError("Nucleus p must be in (0, 1]")
            if (self.collapse_masks or self.independent_eof or group_iou_threshold is not None
                    or embedding_mbr_temperature is not None or similarity_kernel is not None
                    or eof_probability_threshold is not None):
                raise ValueError("Nucleus sampling requires an ungrouped softmax policy without EOF gating")
        if self.independent_eof and group_iou_threshold is not None:
            raise ValueError('Probability grouping is defined for softmax policies only')
        if similarity_kernel is not None and (self.independent_eof or group_iou_threshold is not None or embedding_mbr_temperature is not None):
            raise ValueError('Learned kernel requires a softmax policy without other grouping kernels')
        if embedding_mbr_temperature is not None and (self.independent_eof or group_iou_threshold is not None):
            raise ValueError('Embedding MBR requires a softmax policy without hard grouping')
        kernel = (similarity_kernel if embedding_mbr_temperature is None else
                  embedding_agreement_kernel(mask_embeddings, embedding_mbr_temperature))
        if image_regions is None:
            image_regions = self.prepare_regions(mask_logits, image_sizes)
        exclusions = self.prepare_vocabulary_exclusions(mask_logits)
        groups = None if group_iou_threshold is None else mask_iou_groups(mask_logits, group_iou_threshold)
        if groups is not None:
            exclusions = exclusions | (groups[:, :, None] == groups[:, None, :])
        compatibility = (mask_compatibility(mask_logits, query_classes, self.collapse_iou_threshold)
                         if self.collapse_masks and groups is None and kernel is None and not self.independent_eof else None)
        unavailable = torch.zeros(batch_size, num_queries, dtype=torch.bool, device=mask_embeddings.device)
        order = torch.full((batch_size, num_queries), -1, dtype=torch.long, device=mask_embeddings.device)
        log_odds = torch.zeros(batch_size, num_queries, dtype=mask_embeddings.dtype, device=mask_embeddings.device)
        probabilities = torch.zeros(batch_size, num_queries, dtype=mask_embeddings.dtype, device=mask_embeddings.device)
        lengths = torch.zeros(batch_size, dtype=torch.long, device=mask_embeddings.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=mask_embeddings.device)
        tokens = torch.full((batch_size, 1), -1, dtype=torch.long, device=mask_embeddings.device)
        cache = self._rollout_cache(use_cache, mask_embeddings, image_features, image_regions, exclusions, num_queries)
        for _ in range(num_queries):
            logits = (self._decode_step(tokens[:, -1], cache) if cache is not None else
                      self(mask_embeddings, image_features, image_regions, tokens, exclusions)[:, -1])
            logits[:, :num_queries].masked_fill_(unavailable, -torch.inf)
            action_logits = (group_logits(logits.float(), compatibility) if compatibility is not None else
                             logits if groups is None else grouped_action_logits(logits, groups))
            if nucleus_p is not None:
                next_token = nucleus_next_token(logits, nucleus_p)
            elif kernel is not None:
                next_token = embedding_mbr_next_token(logits, kernel, eof_probability_threshold)
            elif self.independent_eof:
                threshold = .5 if eof_probability_threshold is None else eof_probability_threshold
                stop = logits[:, -1].float().sigmoid() > threshold
                stop |= ~torch.isfinite(logits[:, :-1]).any(-1)
                next_token = torch.where(stop, num_queries, logits[:, :-1].argmax(-1))
            else:
                next_token = (self._greedy_action(action_logits) if eof_probability_threshold is None
                              else greedy_next_token(action_logits, eof_probability_threshold))
            group_token = next_token
            if groups is not None:
                member_logits = logits[:, :num_queries].masked_fill(groups != next_token[:, None], -torch.inf)
                next_token = torch.where(next_token == num_queries, next_token, member_logits.argmax(-1))
            active = ~finished & (next_token != num_queries)
            active_batch = torch.arange(batch_size, device=unavailable.device)[active]
            unavailable[active_batch] |= exclusions[active_batch, next_token[active]]
            order[active_batch, lengths[active]] = next_token[active]
            relative_logits = (action_logits[active_batch, group_token[active]]
                               - action_logits[active_batch, num_queries])
            if self.independent_eof:
                relative_logits = logits[active_batch, next_token[active]]
            log_odds[active_batch, lengths[active]] = relative_logits.to(log_odds.dtype)
            probabilities[active_batch, lengths[active]] = relative_logits.sigmoid().to(probabilities.dtype)
            lengths += active.long()
            finished |= next_token == num_queries
            if finished.all():
                break
            next_input = torch.where(finished, num_queries, next_token)[:, None]
            tokens = next_input if cache is not None else torch.cat((tokens, next_input), dim=1)
        return [
            (order[batch_index, :lengths[batch_index]],
             log_odds[batch_index, :lengths[batch_index]],
             probabilities[batch_index, :lengths[batch_index]])
            for batch_index in range(batch_size)
        ]

    def rollout(self, mask_embeddings, image_features, mask_logits, image_sizes,
                sample=True, max_steps=32, return_diagnostics=False,
                return_actions=False, query_bias_logits=None, *, use_cache=True, greedy_eof_threshold=None,
                query_classes=None):
        """Generate query orders and sequence log probabilities for policy gradients.

        A capped rollout is treated as an implicit EOF after the last selected query.
        """
        batch_size, num_queries = mask_embeddings.shape[:2]
        max_steps = min(max_steps, num_queries + 1)
        regions = self.prepare_regions(mask_logits, image_sizes)
        exclusions = self.prepare_vocabulary_exclusions(mask_logits)
        compatibility = (mask_compatibility(mask_logits, query_classes, self.collapse_iou_threshold)
                         if self.collapse_masks else None)
        unavailable = torch.zeros(batch_size, num_queries, dtype=torch.bool, device=mask_embeddings.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=mask_embeddings.device)
        previous = torch.full((batch_size, 1), -1, dtype=torch.long, device=mask_embeddings.device)
        action_steps = []
        sampled_groups = []
        log_probability = mask_embeddings.new_zeros(batch_size)
        diagnostics = {
            key: torch.zeros(batch_size, device=mask_embeddings.device)
            for key in ("actions", "entropy", "top1_probability", "eof_probability", "available_masks")
        } if return_diagnostics else None
        cache = self._rollout_cache(use_cache, mask_embeddings, image_features, regions, exclusions, max_steps)
        for _ in range(max_steps):
            logits = (self._decode_step(previous[:, -1], cache) if cache is not None else
                      self(mask_embeddings, image_features, regions, previous, exclusions)[:, -1]).clone()
            logits[:, :num_queries].masked_fill_(unavailable.clone(), -torch.inf)
            if compatibility is not None:
                if return_actions:
                    logits, groups = group_logits(logits.float(), compatibility, return_indices=True)
                    sampled_groups.append(groups)
                else:
                    logits = group_logits(logits.float(), compatibility)
            distribution = torch.distributions.Categorical(logits=logits)
            token = distribution.sample() if sample else self._greedy_action(logits, greedy_eof_threshold)
            active = ~finished
            if diagnostics is not None:
                with torch.no_grad():
                    probabilities = distribution.probs.detach()
                    diagnostics["actions"] += active.float()
                    diagnostics["entropy"] += torch.where(active, distribution.entropy().detach(), 0)
                    diagnostics["top1_probability"] += torch.where(active, probabilities.max(-1).values, 0)
                    diagnostics["eof_probability"] += torch.where(active, probabilities[:, -1], 0)
                    diagnostics["available_masks"] += torch.where(active, (~unavailable).sum(-1), 0)
            if sample:
                log_probability = log_probability + torch.where(
                    active, distribution.log_prob(token), 0.0
                )
            action_steps.append(torch.where(active, token, -1).detach())
            chosen = active & (token != num_queries)
            chosen_batch = torch.arange(batch_size, device=unavailable.device)[chosen]
            unavailable[chosen_batch] |= exclusions[chosen_batch, token[chosen]]
            finished = finished | (token == num_queries)
            if finished.all():
                break
            next_input = torch.where(finished, num_queries, token)[:, None]
            previous = next_input if cache is not None else torch.cat((previous, next_input), dim=1)
        # Transfer the complete ragged trajectories once, rather than each token.
        rows = torch.stack(action_steps, 1).tolist() if action_steps else [[] for _ in range(batch_size)]
        actions = [[token for token in row if token >= 0] for row in rows]
        if sampled_groups:
            groups = np.stack(sampled_groups, axis=1)
            actions = [SampledTrajectory(row, groups[index, :len(row)].copy())
                       for index, row in enumerate(actions)]
        orders = [[token for token in row if token != num_queries] for row in actions]
        if diagnostics is not None:
            diagnostics["length"] = torch.tensor([len(order) for order in orders], device=finished.device).float()
            diagnostics["truncated"] = (~finished).float()
            if return_actions:
                return orders, log_probability, diagnostics, actions
            return orders, log_probability, diagnostics
        if return_actions:
            return orders, log_probability, actions
        return orders, log_probability

    def autoregressive_log_probability(self, mask_embeddings, image_features,
                                       mask_logits, image_sizes, trajectories,
                                       query_bias_logits=None, return_token_probabilities=False,
                                       return_token_log_odds=False, *, query_classes=None):
        """Score sampled mask and EOF actions in one causal decoder pass."""
        batch_size, num_queries = mask_embeddings.shape[:2]
        steps = max(map(len, trajectories))
        actions = torch.full(
            (batch_size, steps), num_queries, dtype=torch.long, device=mask_embeddings.device
        )
        lengths = torch.tensor(
            [len(trajectory) for trajectory in trajectories], device=actions.device
        )
        for index, trajectory in enumerate(trajectories):
            if not trajectory or trajectory[-1] != num_queries:
                raise ValueError("Every trajectory must end with an EOF action")
            actions[index, :len(trajectory)] = torch.as_tensor(trajectory, device=actions.device)
        previous = torch.cat((
            torch.full((batch_size, 1), -1, dtype=torch.long, device=actions.device),
            actions[:, :-1],
        ), dim=1)
        exclusions = self.prepare_vocabulary_exclusions(mask_logits)
        unavailable = torch.zeros(
            batch_size, num_queries, dtype=torch.bool, device=actions.device
        )
        allowed = []
        for step in range(steps):
            active = lengths > step
            allowed.append(torch.cat((~unavailable & active[:, None],
                                      torch.ones(batch_size, 1, dtype=torch.bool,
                                                 device=actions.device)), dim=-1))
            chosen = active & (actions[:, step] != num_queries)
            chosen_batch = chosen.nonzero(as_tuple=True)[0]
            unavailable[chosen_batch] |= exclusions[chosen_batch, actions[chosen_batch, step]]
        regions = self.prepare_regions(mask_logits, image_sizes)
        logits = self(mask_embeddings, image_features, regions, previous, exclusions)
        logits = logits.float().masked_fill(~torch.stack(allowed, dim=1), -torch.inf)
        if self.collapse_masks:
            # Cached incremental decoding and batched rescoring can round nearly
            # tied logits differently. Replay the sampled complete-link topology,
            # including its representative, so the sampled event retains support.
            saved_groups = [getattr(path, "group_indices", None) for path in trajectories]
            group_indices = None
            if any(group is not None for group in saved_groups):
                if not all(group is not None for group in saved_groups):
                    raise ValueError("Cannot mix grouped sampled and plain trajectories")
                group_indices = np.broadcast_to(
                    np.arange(num_queries + 1), (batch_size, steps, num_queries + 1)).copy()
                for index, group in enumerate(saved_groups):
                    group_indices[index, :len(group)] = group
            logits = group_logits(logits, mask_compatibility(
                mask_logits, query_classes, self.collapse_iou_threshold),
                group_indices=group_indices)
        log_probabilities = F.log_softmax(logits, dim=-1).gather(
            -1, actions.unsqueeze(-1)
        ).squeeze(-1)
        if return_token_log_odds:
            chosen = logits.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            return log_probabilities.exp(), chosen - logits[..., -1]
        if return_token_probabilities:
            return log_probabilities.exp()
        return torch.where(
            torch.arange(steps, device=actions.device)[None, :] < lengths[:, None],
            log_probabilities, 0.0,
        ).sum(-1)

    def set_imitation_loss(self, mask_embeddings, image_features, mask_logits,
                           image_sizes, target_sets, *, use_cache=True):
        """Imitate an unordered query set using constrained greedy roll-in.

        The roll-in chooses its own order among target queries under no_grad.
        At each prefix, the supervised event is *any* remaining target query;
        after the set is complete, the supervised event is EOF.
        """
        batch_size, num_queries = mask_embeddings.shape[:2]
        if len(target_sets) != batch_size:
            raise ValueError("target_sets must contain one set per image")
        device = mask_embeddings.device
        target = torch.zeros(batch_size, num_queries, dtype=torch.bool, device=device)
        for image, queries in enumerate(target_sets):
            if len(set(queries)) != len(queries) or any(
                query < 0 or query >= num_queries for query in queries
            ):
                raise ValueError("target queries must be unique and in range")
            target[image, queries] = True
        exclusions = self.prepare_vocabulary_exclusions(mask_logits)
        regions = self.prepare_regions(mask_logits, image_sizes)

        # Choose prefixes from the current policy, constrained to the target
        # set. The sampled best trajectory contributes only its selected set.
        with torch.no_grad():
            remaining = target.clone()
            unavailable = torch.zeros_like(target)
            previous = torch.full((batch_size, 1), -1, dtype=torch.long, device=device)
            rollin = [[] for _ in range(batch_size)]
            max_steps = int(target.sum(-1).max().item())
            cache = self._rollout_cache(use_cache, mask_embeddings, image_features, regions, exclusions, max_steps)
            for _ in range(max_steps):
                active = remaining.any(-1)
                eligible = remaining & ~unavailable
                if (active & ~eligible.any(-1)).any():
                    raise ValueError("Target set contains mutually excluded queries")
                logits = (self._decode_step(previous[:, -1], cache) if cache is not None else
                          self(mask_embeddings, image_features, regions, previous, exclusions)[:, -1]).float()
                logits[:, :num_queries].masked_fill_(~eligible, -torch.inf)
                logits[active, num_queries] = -torch.inf
                logits[~active, num_queries] = 0
                chosen = logits.argmax(-1)
                for image in range(batch_size):
                    if active[image]:
                        rollin[image].append(int(chosen[image]))
                active_rows = active.nonzero(as_tuple=True)[0]
                remaining[active_rows, chosen[active_rows]] = False
                unavailable[active_rows] |= exclusions[active_rows, chosen[active_rows]]
                previous = chosen[:, None] if cache is not None else torch.cat((previous, chosen[:, None]), dim=1)

        steps = max(map(len, rollin)) + 1
        actions = torch.full((batch_size, steps), num_queries, dtype=torch.long, device=device)
        lengths = torch.tensor([len(order) for order in rollin], device=device)
        for image, order in enumerate(rollin):
            if order:
                actions[image, :len(order)] = torch.as_tensor(order, device=device)
        previous = torch.cat((
            torch.full((batch_size, 1), -1, dtype=torch.long, device=device),
            actions[:, :-1],
        ), dim=1)
        logits = self(mask_embeddings, image_features, regions, previous,
                      exclusions).float()
        remaining = target.clone()
        unavailable = torch.zeros_like(target)
        mask_loss_sum = logits.new_zeros(())
        eof_loss_sum = logits.new_zeros(())
        for step in range(steps):
            active = lengths > step
            at_eof = lengths == step
            allowed_logits = logits[:, step].masked_fill(
                torch.cat((unavailable, unavailable.new_zeros(batch_size, 1)), dim=1),
                -torch.inf,
            )
            log_probabilities = F.log_softmax(allowed_logits, dim=-1)
            # Inactive rows use EOF as a finite dummy target; their loss is ignored.
            target_actions = torch.cat((remaining, ~active[:, None]), dim=1)
            log_target_mass = torch.logsumexp(
                log_probabilities.masked_fill(~target_actions, -torch.inf), dim=-1
            )
            mask_loss_sum = mask_loss_sum - log_target_mass[active].sum()
            eof_loss_sum = eof_loss_sum - log_target_mass[at_eof].sum()
            chosen_rows = active.nonzero(as_tuple=True)[0]
            chosen = actions[chosen_rows, step]
            remaining[chosen_rows, chosen] = False
            unavailable[chosen_rows] |= exclusions[chosen_rows, chosen]
        mask_count = int(lengths.sum().item())
        token_count = mask_count + batch_size
        loss = (mask_loss_sum + eof_loss_sum) / token_count
        return loss, mask_loss_sum.detach(), eof_loss_sum.detach(), token_count, mask_count

    def rollout_permutation(self, mask_embeddings, image_features, mask_logits,
                            image_sizes, proposal_mask, sample=True, *, use_cache=True):
        """Select every allowed proposal once; EOF is forced after the last mask."""
        batch_size, num_queries = mask_embeddings.shape[:2]
        if proposal_mask.shape != (batch_size, num_queries):
            raise ValueError("proposal_mask must have shape [batch, num_queries]")
        if proposal_mask.dtype != torch.bool:
            raise ValueError("proposal_mask must be boolean")
        regions = self.prepare_regions(mask_logits, image_sizes)
        exclusions = self.prepare_vocabulary_exclusions(mask_logits)
        selected = torch.zeros_like(proposal_mask)
        excluded_neighbors = torch.zeros_like(proposal_mask)
        counts = proposal_mask.sum(-1)
        previous = torch.full((batch_size, 1), -1, dtype=torch.long, device=mask_embeddings.device)
        action_steps = []
        log_probability = mask_embeddings.new_zeros(batch_size)
        max_steps = int(counts.max().item())
        cache = self._rollout_cache(use_cache, mask_embeddings, image_features, regions, exclusions, max_steps)
        for step in range(max_steps):
            active = counts > step
            logits = (self._decode_step(previous[:, -1], cache) if cache is not None else
                      self(mask_embeddings, image_features, regions, previous, exclusions)[:, -1]).clone()
            remaining = proposal_mask & ~selected
            eligible = remaining & ~excluded_neighbors
            # IoU exclusions defer overlapping proposals. Once every remaining
            # proposal is deferred, restore them to finish the permutation.
            eligible = torch.where(eligible.any(-1, keepdim=True), eligible, remaining)
            logits[:, :num_queries].masked_fill_(~eligible, -torch.inf)
            logits[active, num_queries] = -torch.inf
            # Inactive rows still need a valid distribution for batched decoding.
            logits[~active, num_queries] = 0
            distribution = torch.distributions.Categorical(logits=logits)
            token = distribution.sample() if sample else logits.argmax(-1)
            if sample:
                log_probability = log_probability + torch.where(
                    active, distribution.log_prob(token), 0.0
                )
            action_steps.append(torch.where(active, token, -1).detach())
            chosen = active.nonzero(as_tuple=True)[0]
            selected[chosen, token[chosen]] = True
            excluded_neighbors[chosen] |= exclusions[chosen, token[chosen]]
            previous = token[:, None] if cache is not None else torch.cat((previous, token[:, None]), dim=1)
        rows = torch.stack(action_steps, 1).tolist() if action_steps else [[] for _ in range(batch_size)]
        orders = [[token for token in row if token >= 0] for row in rows]
        return orders, log_probability

    def permutation_log_probability(self, mask_embeddings, image_features, mask_logits,
                                    image_sizes, proposal_mask, orders):
        """Score fixed permutations in one causal decoder pass per batch."""
        batch_size, num_queries = proposal_mask.shape
        counts = proposal_mask.sum(-1)
        steps = int(counts.max().item())
        if not steps:
            return self.bos.sum().expand(batch_size) * 0.0
        actions = torch.full(
            (batch_size, steps), num_queries, dtype=torch.long, device=proposal_mask.device
        )
        for index, order in enumerate(orders):
            if len(order) != int(counts[index]):
                raise ValueError("permutation length must equal the proposal count")
            actions[index, :len(order)] = torch.as_tensor(order, device=actions.device)
        previous = torch.cat((
            torch.full((batch_size, 1), -1, dtype=torch.long, device=actions.device),
            actions[:, :-1],
        ), dim=1)
        exclusions = self.prepare_vocabulary_exclusions(mask_logits)
        selected = torch.zeros_like(proposal_mask)
        excluded_neighbors = torch.zeros_like(proposal_mask)
        allowed = []
        for step in range(steps):
            active = counts > step
            remaining = proposal_mask & ~selected
            eligible = remaining & ~excluded_neighbors
            eligible = torch.where(eligible.any(-1, keepdim=True), eligible, remaining)
            allowed.append(torch.cat((eligible, (~active)[:, None]), dim=-1))
            chosen = active.nonzero(as_tuple=True)[0]
            selected[chosen, actions[chosen, step]] = True
            excluded_neighbors[chosen] |= exclusions[chosen, actions[chosen, step]]
        regions = self.prepare_regions(mask_logits, image_sizes)
        logits = self(mask_embeddings, image_features, regions, previous, exclusions)
        logits = logits.float().masked_fill(~torch.stack(allowed, dim=1), -torch.inf)
        log_probabilities = F.log_softmax(logits, dim=-1).gather(
            -1, actions.unsqueeze(-1)
        ).squeeze(-1)
        return torch.where(
            torch.arange(steps, device=actions.device)[None, :] < counts[:, None],
            log_probabilities, 0.0,
        ).sum(-1)
