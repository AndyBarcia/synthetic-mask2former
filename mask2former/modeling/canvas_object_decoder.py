"""5-layer pre-norm vocab-only CanvasAwareObjectDecoder + GT-Imputed DAG v2 supervision."""

import math
import torch
from torch import nn
from torch.nn import functional as F

from .object_decoder import greedy_next_token


def _topo_from_dag_weights(w, min_w=1e-4):
    """Project nonnegative pairwise edge weights onto a DAG (greedy heaviest-edge-first)."""
    n = w.shape[0]
    w_cpu = w.detach().cpu()
    dag = torch.zeros_like(w_cpu)
    edges = [(float(w_cpu[i, j]), i, j) for i in range(n) for j in range(n) if w_cpu[i, j] > min_w]
    edges.sort(reverse=True)
    reach = [[i == j for j in range(n)] for i in range(n)]
    for wt, u, v in edges:
        if reach[v][u]:
            continue
        dag[u, v] = wt
        for x in range(n):
            if reach[x][u]:
                for y in range(n):
                    if reach[v][y]:
                        reach[x][y] = True
    return dag


def _pair_geom_feats(ga, gb, c_ab, c_ba):
    d_area = ga[..., 0:1] - gb[..., 0:1]
    d_cx = ga[..., 5:6] - gb[..., 5:6]
    d_cy = ga[..., 6:7] - gb[..., 6:7]
    ix1 = torch.maximum(ga[..., 1:2], gb[..., 1:2])
    iy1 = torch.maximum(ga[..., 2:3], gb[..., 2:3])
    ix2 = torch.minimum(ga[..., 3:4], gb[..., 3:4])
    iy2 = torch.minimum(ga[..., 4:5], gb[..., 4:5])
    b_inter = (ix2 - ix1).clamp_min(0.0) * (iy2 - iy1).clamp_min(0.0)
    ba = (ga[..., 3:4] - ga[..., 1:2]).clamp_min(1e-4) * (ga[..., 4:5] - ga[..., 2:3]).clamp_min(1e-4)
    bb = (gb[..., 3:4] - gb[..., 1:2]).clamp_min(1e-4) * (gb[..., 4:5] - gb[..., 2:3]).clamp_min(1e-4)
    return torch.cat([d_area, d_cx, d_cy, b_inter / bb, b_inter / ba, c_ab[..., None], c_ba[..., None]], dim=-1)


class PairwiseDAGPredictorV2(nn.Module):
    def __init__(self, use_vis=False, num_classes=133, vis_dim=256, cls_dim=32, hidden=128):
        super().__init__()
        self.use_vis = use_vis
        self.cls_emb = nn.Embedding(num_classes, cls_dim)
        node_dim = 8 + cls_dim + (64 if use_vis else 0)
        if use_vis:
            self.vis_proj = nn.Sequential(nn.LayerNorm(vis_dim), nn.Linear(vis_dim, 64), nn.GELU())
        self.mlp = nn.Sequential(
            nn.Linear(2 * node_dim + 7, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def _node(self, geom, cls_id, vis):
        parts = [geom, self.cls_emb(cls_id)]
        if self.use_vis:
            parts.append(self.vis_proj(vis))
        return torch.cat(parts, dim=-1)

    def forward(self, ga, ca, va, gb, cb, vb, c_ab, c_ba):
        na = self._node(ga, ca, va)
        nb = self._node(gb, cb, vb)
        p_ab = _pair_geom_feats(ga, gb, c_ab, c_ba)
        p_ba = _pair_geom_feats(gb, ga, c_ba, c_ab)
        s_ab = self.mlp(torch.cat([na, nb, p_ab], dim=-1)).squeeze(-1)
        s_ba = self.mlp(torch.cat([nb, na, p_ba], dim=-1)).squeeze(-1)
        return s_ab - s_ba


class FrozenGTDAGPredictor:
    """Non-nn.Module wrapper so the frozen GT-DAG predictor stays out of DDP/optimizer/checkpoints."""

    def __init__(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model = PairwiseDAGPredictorV2(use_vis=bool(ckpt["use_vis"]))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._device = torch.device("cpu")

    def to(self, device):
        if self._device != device:
            self.model.to(device)
            self._device = device
        return self

    @torch.no_grad()
    def build_dag(self, gt_masks, gt_labels, pred_masks_ord, thing_ids, min_w=0.20):
        """Build [n, n] GT-imputed DAG for n matched queries."""
        device = pred_masks_ord.device
        self.to(device)
        n = pred_masks_ord.shape[0]
        if n < 2:
            return torch.zeros((n, n), device=device, dtype=torch.float32)

        m_size = pred_masks_ord.shape[-2:]
        H, W = m_size
        gm_ord = (F.interpolate(gt_masks[:, None].float(), size=m_size, mode="nearest")[:, 0] > 0)  # [n, H, W]

        # Dilated 5x5 boundary contact on 64x64
        gm_64 = (F.interpolate(gt_masks[:, None].float(), size=(64, 64), mode="nearest")[:, 0] > 0).float()
        dil_64 = F.max_pool2d(gm_64[:, None], kernel_size=5, stride=1, padding=2)[:, 0]
        area_64 = gm_64.flatten(1).sum(1).clamp_min(1.0)
        c_mat = (dil_64.flatten(1) @ gm_64.flatten(1).T) / area_64[None, :]
        c_mat.fill_diagonal_(0.0)

        # Exact GT geometry [n, 8]
        area_frac = gm_ord.flatten(1).float().mean(1)
        any_y = gm_ord.any(2)
        any_x = gm_ord.any(1)
        ne = any_y.any(1)
        y_idx = torch.arange(H, device=device)[None]
        x_idx = torch.arange(W, device=device)[None]
        y1 = torch.where(ne, torch.where(any_y, y_idx, H - 1).amin(1).float() / max(H - 1, 1), 0.0)
        y2 = torch.where(ne, torch.where(any_y, y_idx, 0).amax(1).float() / max(H - 1, 1), 0.0)
        x1 = torch.where(ne, torch.where(any_x, x_idx, W - 1).amin(1).float() / max(W - 1, 1), 0.0)
        x2 = torch.where(ne, torch.where(any_x, x_idx, 0).amax(1).float() / max(W - 1, 1), 0.0)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        is_th = torch.tensor([1.0 if int(c) in thing_ids else 0.0 for c in gt_labels.tolist()], device=device)
        g8 = torch.stack([torch.log(area_frac + 1e-5), x1, y1, x2, y2, cx, cy, is_th], dim=-1)

        pm = (pred_masks_ord > 0).flatten(1).float()
        inter = (pm @ pm.T) > 0
        is_stuff = is_th < 0.5
        same_stuff = is_stuff[:, None] & is_stuff[None, :] & (gt_labels[:, None] == gt_labels[None, :])

        ga = g8[:, None, :].expand(n, n, 8).reshape(-1, 8)
        gb = g8[None, :, :].expand(n, n, 8).reshape(-1, 8)
        ca = gt_labels[:, None].expand(n, n).reshape(-1)
        cb = gt_labels[None, :].expand(n, n).reshape(-1)
        va = torch.zeros((n * n, 1), device=device)
        cab = c_mat.reshape(-1)
        cba = c_mat.T.reshape(-1)

        probs = torch.sigmoid(self.model(ga, ca, va, gb, cb, va, cab, cba)).reshape(n, n)
        w = (2.0 * probs - 1.0).clamp_min(0.0)
        w = w.masked_fill(~inter | same_stuff | (w < min_w), 0.0)
        w.fill_diagonal_(0.0)
        return _topo_from_dag_weights(w, min_w=1e-4).to(device)


class CanvasAwareObjectDecoder(nn.Module):
    """5-layer pre-norm vocab-only AR pointer decoder with dynamic canvas-overlap features."""

    def __init__(
        self,
        mask_dim=256,
        hidden_dim=256,
        num_queries=100,
        num_layers=5,
        num_heads=8,
        dim_feedforward=2048,
        mask_iou_threshold=0.8,
        eof_threshold=0.5,
        collapse_masks=False,
        collapse_iou_threshold=0.8,
        expected_num_objects=10.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.mask_iou_threshold = mask_iou_threshold
        self.eof_threshold = None
        self.collapse_masks = collapse_masks
        self.collapse_iou_threshold = collapse_iou_threshold
        self.scale = hidden_dim ** -0.5

        in_dim = mask_dim + 6  # [emb (256), log(area), x1, y1, x2, y2, fg_prob]
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim))
        self.out_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim))
        self.bos = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.eof_in = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.eof_out = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.eof_bias = nn.Parameter(
            torch.tensor(math.log(max(num_queries, 1) / max(float(expected_num_objects), 1e-3)))
        )

        # Independent pre-norm TransformerDecoderLayers (no deep-copy init bug)
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=dim_feedforward,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)

        # Dynamic canvas-overlap feature projection (zero-init for clean start)
        self.canvas_proj = nn.Linear(2, hidden_dim)
        nn.init.zeros_(self.canvas_proj.weight)
        nn.init.zeros_(self.canvas_proj.bias)

    @torch.no_grad()
    def prepare_vocabulary_exclusions(self, mask_logits):
        """[B, Q, Q] bool matrix where [b, i, j] is True if selecting i excludes j."""
        batch_size, num_queries = mask_logits.shape[:2]
        masks = (mask_logits.detach() > 0).flatten(2).float()
        intersection = torch.bmm(masks, masks.transpose(1, 2))
        area = masks.sum(-1)
        union = area[:, :, None] + area[:, None, :] - intersection
        iou = intersection / union.clamp_min(1.0)
        exclusions = iou >= self.mask_iou_threshold
        eye = torch.eye(num_queries, dtype=torch.bool, device=mask_logits.device)[None]
        return exclusions | eye

    @staticmethod
    def _build_query_features(mask_embeddings, pred_logits, mask_logits):
        """Returns x [B, Q, D+6], masks_64 [B, Q, 4096], masks_64_area [B, Q]."""
        B, Q, H, W = mask_logits.shape
        device = mask_embeddings.device
        with torch.no_grad():
            m_bin = mask_logits.detach() > 0  # [B, Q, H, W]
            area_all = m_bin.flatten(2).float().mean(2)  # [B, Q]
            any_y = m_bin.any(3)  # [B, Q, H]
            any_x = m_bin.any(2)  # [B, Q, W]
            ne = any_y.any(2)     # [B, Q]
            y_idx = torch.arange(H, device=device)[None, None, :]
            x_idx = torch.arange(W, device=device)[None, None, :]
            y1 = torch.where(ne, torch.where(any_y, y_idx, H - 1).amin(2).float() / max(H - 1, 1), 0.0)
            y2 = torch.where(ne, torch.where(any_y, y_idx, 0).amax(2).float() / max(H - 1, 1), 0.0)
            x1 = torch.where(ne, torch.where(any_x, x_idx, W - 1).amin(2).float() / max(W - 1, 1), 0.0)
            x2 = torch.where(ne, torch.where(any_x, x_idx, 0).amax(2).float() / max(W - 1, 1), 0.0)
            geom = torch.stack([torch.log(area_all + 1e-5), x1, y1, x2, y2], dim=-1)  # [B, Q, 5]
            if pred_logits is not None:
                fg = (1.0 - F.softmax(pred_logits.detach().float(), dim=-1)[..., -1]).unsqueeze(-1)
            else:
                fg = torch.full((B, Q, 1), 0.5, device=device)
            geom_fg = torch.cat([geom, fg], dim=-1).to(mask_embeddings.dtype)

            m64 = (F.interpolate(m_bin.float(), size=(64, 64), mode="nearest") > 0.5).flatten(2).float()
            m64_area = m64.sum(2).clamp_min(1.0)
        x = torch.cat([mask_embeddings, geom_fg], dim=-1)
        return x, m64, m64_area

    @torch.no_grad()
    def _prepare_kv_cache(self, x_all, m64_all, area64_all, max_steps):
        """Precompute vocab projections, cross-attn K/V, self-attn KV cache, and canvas."""
        B, Q = x_all.shape[:2]
        D = self.hidden_dim
        H = self.num_heads
        Dh = D // H
        device = x_all.device
        dtype = x_all.dtype

        eof_in = self.eof_in[None, None].expand(B, 1, -1).to(dtype)
        eof_out = self.eof_out[None, None].expand(B, 1, -1).to(dtype)
        vocab_in = torch.cat([self.in_proj(x_all), eof_in], dim=1)    # [B, Q+1, D]
        vocab_out = torch.cat([self.out_proj(x_all), eof_out], dim=1) # [B, Q+1, D]

        mem_k, mem_v = [], []
        for layer in self.layers:
            mha = layer.multihead_attn
            w_k, w_v = mha.in_proj_weight[D:2*D], mha.in_proj_weight[2*D:]
            b_k = mha.in_proj_bias[D:2*D] if mha.in_proj_bias is not None else None
            b_v = mha.in_proj_bias[2*D:] if mha.in_proj_bias is not None else None
            k = F.linear(vocab_in, w_k, b_k).view(B, Q + 1, H, Dh).transpose(1, 2)  # [B, H, Q+1, Dh]
            v = F.linear(vocab_in, w_v, b_v).view(B, Q + 1, H, Dh).transpose(1, 2)
            mem_k.append(k)
            mem_v.append(v)

        cap = max(max_steps + 2, 2)
        self_k = [torch.empty((B, H, cap, Dh), device=device, dtype=dtype) for _ in range(self.num_layers)]
        self_v = [torch.empty((B, H, cap, Dh), device=device, dtype=dtype) for _ in range(self.num_layers)]
        return {
            "step": 0,
            "vocab_in": vocab_in,
            "vocab_out": vocab_out.float(),
            "mem_k": mem_k,
            "mem_v": mem_v,
            "self_k": self_k,
            "self_v": self_v,
            "m64": m64_all,
            "area64": area64_all,
            "canvas": torch.zeros((B, m64_all.shape[2]), device=device, dtype=torch.float32),
        }

    @torch.no_grad()
    def _decode_step_kv(self, prev_tok, unavail, cache):
        """One O(1) incremental KV-cached decode step.
        prev_tok: [B] (in [-1, Q]), unavail: [B, Q] bool. Returns float32 logits [B, Q+1].
        """
        B, Q = unavail.shape
        D = self.hidden_dim
        H = self.num_heads
        Dh = D // H
        step = cache["step"]
        vocab_in = cache["vocab_in"]
        device = prev_tok.device

        # Input token embedding [B, 1, D]
        idx = prev_tok.clamp(0, Q)
        x = vocab_in.gather(1, idx[:, None, None].expand(B, 1, D))
        bos = self.bos[None, None].to(x.dtype)
        x = torch.where((prev_tok < 0)[:, None, None], bos, x)

        # Update canvas incrementally
        rows = torch.arange(B, device=device)
        valid = (prev_tok >= 0) & (prev_tok < Q)
        if valid.any():
            v_rows = rows[valid]
            cache["canvas"][v_rows] = torch.maximum(cache["canvas"][v_rows], cache["m64"][v_rows, prev_tok[valid]])

        # Memory attention mask: True = allowed in SDPA bool mask
        mem_allow = ~F.pad(unavail, (0, 1), value=False)  # [B, Q+1]
        mem_allow = mem_allow[:, None, None, :]           # [B, 1, 1, Q+1]

        for li, layer in enumerate(self.layers):
            # 1. Pre-norm causal self-attention with KV cache
            xn = layer.norm1(x)
            sa = layer.self_attn
            qkv = F.linear(xn, sa.in_proj_weight, sa.in_proj_bias).chunk(3, dim=-1)
            q_s = qkv[0].view(B, 1, H, Dh).transpose(1, 2)
            k_s = qkv[1].view(B, 1, H, Dh).transpose(1, 2)
            v_s = qkv[2].view(B, 1, H, Dh).transpose(1, 2)
            cache["self_k"][li][:, :, step:step+1] = k_s
            cache["self_v"][li][:, :, step:step+1] = v_s
            attn_s = F.scaled_dot_product_attention(
                q_s, cache["self_k"][li][:, :, :step+1], cache["self_v"][li][:, :, :step+1]
            ).transpose(1, 2).reshape(B, 1, D)
            x = x + F.linear(attn_s, sa.out_proj.weight, sa.out_proj.bias)

            # 2. Pre-norm vocabulary cross-attention using precomputed mem K/V
            xn = layer.norm2(x)
            mha = layer.multihead_attn
            w_q = mha.in_proj_weight[:D]
            b_q = mha.in_proj_bias[:D] if mha.in_proj_bias is not None else None
            q_m = F.linear(xn, w_q, b_q).view(B, 1, H, Dh).transpose(1, 2)
            attn_m = F.scaled_dot_product_attention(
                q_m, cache["mem_k"][li], cache["mem_v"][li], attn_mask=mem_allow
            ).transpose(1, 2).reshape(B, 1, D)
            x = x + F.linear(attn_m, mha.out_proj.weight, mha.out_proj.bias)

            # 3. Pre-norm FFN
            xn = layer.norm3(x)
            x = x + layer.linear2(layer.activation(layer.linear1(xn)))

        cache["step"] = step + 1
        h = self.norm(x)[:, 0]  # [B, D]

        # Dynamic canvas overlap features [B, Q, 2]
        c_area = cache["canvas"].sum(dim=1)  # [B]
        inter = torch.bmm(cache["m64"], cache["canvas"][:, :, None]).squeeze(-1)  # [B, Q]
        has_c = (c_area > 0)[:, None]
        frac_uncov = torch.where(has_c, 1.0 - (inter / cache["area64"]), torch.ones_like(inter))
        frac_over = torch.where(has_c, inter / c_area[:, None].clamp_min(1.0), torch.zeros_like(inter))
        c_feats = torch.stack([frac_uncov, frac_over], dim=-1).to(h.dtype)
        c_emb = self.canvas_proj(c_feats).float()  # [B, Q, D]

        h_f = h.float()
        base_logits = torch.bmm(h_f[:, None, :], cache["vocab_out"].transpose(1, 2)).squeeze(1) * self.scale
        dyn_delta = (h_f[:, None, :] * c_emb).sum(-1) * self.scale
        logits = base_logits.clone()
        logits[:, :Q] = logits[:, :Q] + dyn_delta
        logits[:, Q] = logits[:, Q] + self.eof_bias.float()
        return logits

    def forward_seq_batch(self, x_all, m64_all, area64_all, prev_tokens, unavail_steps):
        """Batched causal forward pass.
        x_all: [B, Q, D+6], m64_all: [B, Q, 4096], area64_all: [B, Q],
        prev_tokens: [B, T] (in [-1, Q-1] or Q for pad/EOF), unavail_steps: [B, T, Q].
        Returns float32 logits [B, T, Q+1].
        """
        B, Q = x_all.shape[:2]
        T = prev_tokens.shape[1]
        device = x_all.device
        eof_in = self.eof_in[None, None].expand(B, 1, -1).to(x_all.dtype)
        eof_out = self.eof_out[None, None].expand(B, 1, -1).to(x_all.dtype)
        vocab_in = torch.cat([self.in_proj(x_all), eof_in], dim=1)    # [B, Q+1, D]
        vocab_out = torch.cat([self.out_proj(x_all), eof_out], dim=1) # [B, Q+1, D]

        idx = prev_tokens.clamp(0, Q)  # [B, T]
        tgt = vocab_in.gather(1, idx[:, :, None].expand(B, T, self.hidden_dim))
        bos = self.bos[None, None].to(tgt.dtype)
        tgt = torch.where((prev_tokens < 0)[:, :, None], bos, tgt)    # [B, T, D]

        causal = torch.ones((T, T), dtype=torch.bool, device=device).triu(1)
        mem_mask = F.pad(unavail_steps, (0, 1), value=False)          # [B, T, Q+1]
        mem_mask = mem_mask[:, None, :, :].expand(B, self.num_heads, T, Q + 1).reshape(B * self.num_heads, T, Q + 1)

        h = tgt
        for layer in self.layers:
            h = layer(h, vocab_in, tgt_mask=causal, memory_mask=mem_mask)
        h = self.norm(h)  # [B, T, D]

        # Batched dynamic per-step canvas overlap features [B, T, Q, 2]
        with torch.no_grad():
            canvas = torch.zeros((B, m64_all.shape[2]), device=device, dtype=torch.float32)
            rows = torch.arange(B, device=device)
            c_feats = []
            for t in range(T):
                tok = prev_tokens[:, t]
                valid = (tok >= 0) & (tok < Q)
                if valid.any():
                    v_rows = rows[valid]
                    canvas[v_rows] = torch.maximum(canvas[v_rows], m64_all[v_rows, tok[valid]])
                c_area = canvas.sum(dim=1)  # [B]
                inter = torch.bmm(m64_all, canvas[:, :, None]).squeeze(-1)  # [B, Q]
                has_c = (c_area > 0)[:, None]
                frac_uncov = torch.where(has_c, 1.0 - (inter / area64_all), torch.ones_like(inter))
                frac_over = torch.where(has_c, inter / c_area[:, None].clamp_min(1.0), torch.zeros_like(inter))
                c_feats.append(torch.stack([frac_uncov, frac_over], dim=-1))
            c_feats = torch.stack(c_feats, dim=1).to(h.dtype)  # [B, T, Q, 2]

        c_emb = self.canvas_proj(c_feats)  # [B, T, Q, D]
        h_f = h.float()
        base_logits = torch.bmm(h_f, vocab_out.float().transpose(1, 2)) * self.scale  # [B, T, Q+1]
        dyn_delta = (h_f[:, :, None, :] * c_emb.float()).sum(-1) * self.scale         # [B, T, Q]
        logits = base_logits.clone()
        logits[:, :, :Q] = logits[:, :, :Q] + dyn_delta
        logits[:, :, Q] = logits[:, :, Q] + self.eof_bias.float()
        return logits

    def forward_seq(self, x_img, m64, m64_area, prev_tokens, unavail_steps):
        return self.forward_seq_batch(
            x_img[None], m64[None], m64_area[None], prev_tokens[None], unavail_steps[None]
        )[0]

    def constrained_rollin_dag_loss(
        self,
        mask_embeddings,
        pred_logits,
        pred_masks,
        indices,
        targets,
        gt_dag_predictor,
        thing_ids,
        beta=4.0,
        fp_pen=0.25,
        min_w=0.20,
        ent_c=0.05,
    ):
        """Batched constrained roll-in + GT-Imputed DAG v2 supervision."""
        device = mask_embeddings.device
        B, Q = mask_embeddings.shape[:2]
        x_all, m64_all, area64_all = self._build_query_features(mask_embeddings, pred_logits, pred_masks)
        excl_all = self.prepare_vocabulary_exclusions(pred_masks)
        classes_all = pred_logits.detach()[..., :-1].argmax(-1)
        m_size = pred_masks.shape[-2:]

        target_qs_list = []
        dags_list = []
        is_tp_list = []
        has_any_tp_list = []
        in_target_all = torch.zeros((B, Q), dtype=torch.bool, device=device)

        with torch.no_grad():
            for i in range(B):
                src_i, tgt_i = indices[i]
                src_i = src_i.to(device)
                tgt_i = tgt_i.to(device)
                if len(src_i) > 0:
                    keep = (pred_masks[i, src_i].detach() > 0).flatten(1).any(1)
                    qs = src_i[keep]
                    gs = tgt_i[keep]
                else:
                    qs = src_i
                    gs = tgt_i
                target_qs_list.append(qs.tolist())
                n = len(qs)
                if n > 0:
                    in_target_all[i, qs] = True
                    gt_masks_ord = targets[i]["masks"][gs]
                    gt_labels_ord = targets[i]["labels"][gs]
                    pm_ord = (pred_masks[i, qs].detach() > 0).flatten(1).float()
                    gm_ord = (F.interpolate(gt_masks_ord[:, None].float(), size=m_size, mode="nearest")[:, 0] > 0).flatten(1).float()
                    pg = (pm_ord * gm_ord).sum(1)
                    iou0 = pg / (pm_ord.sum(1) + gm_ord.sum(1) - pg).clamp_min(1.0)
                    is_tp = (classes_all[i, qs] == gt_labels_ord) & (iou0 > 0.5)
                    is_tp_list.append(is_tp)
                    has_any_tp_list.append(bool(is_tp.any().item()))
                    dags_list.append(
                        gt_dag_predictor.build_dag(gt_masks_ord, gt_labels_ord, pred_masks[i, qs].detach(), thing_ids, min_w=min_w)
                    )
                else:
                    is_tp_list.append(torch.zeros(0, dtype=torch.bool, device=device))
                    has_any_tp_list.append(False)
                    dags_list.append(torch.zeros((0, 0), device=device))

            # 1. Batched KV-cached constrained roll-in across all B images simultaneously
            max_n = max((len(q) for q in target_qs_list), default=0)
            u_r = torch.zeros((B, Q), dtype=torch.bool, device=device)
            cur_tok = torch.full((B,), -1, dtype=torch.long, device=device)
            prev_cols = [cur_tok]
            u_cols = [u_r.clone()]
            seq_lens = torch.zeros(B, dtype=torch.long, device=device)
            rows = torch.arange(B, device=device)

            if max_n > 0:
                cache = self._prepare_kv_cache(x_all, m64_all, area64_all, max_n)
                for _ in range(max_n):
                    lg_r = self._decode_step_kv(cur_tok, u_r, cache)  # [B, Q+1]
                    ql_r = lg_r[:, :Q].masked_fill(u_r | (~in_target_all), -torch.inf)
                    active = torch.isfinite(ql_r).any(dim=-1)
                    if not active.any():
                        break
                    next_tok = torch.full((B,), Q, dtype=torch.long, device=device)
                    a_rows = rows[active]
                    sampled = torch.distributions.Categorical(logits=ql_r[a_rows]).sample()
                    next_tok[a_rows] = sampled
                    u_r = u_r.clone()
                    u_r[a_rows] = u_r[a_rows] | excl_all[a_rows, sampled]
                    seq_lens[a_rows] += 1
                    cur_tok = next_tok
                    prev_cols.append(cur_tok)
                    u_cols.append(u_r.clone())

            prev_full = torch.stack(prev_cols, dim=1)  # [B, T_max + 1]
            u_full = torch.stack(u_cols, dim=1)        # [B, T_max + 1, Q]

        # 2. Single batched causal forward pass with gradients
        logits_all = self.forward_seq_batch(x_all, m64_all, area64_all, prev_full, u_full)  # [B, T_max+1, Q+1]

        # 3. Step-wise DAG + decoupled EOF supervision per image
        img_losses = []
        for i in range(B):
            T = int(seq_lens[i].item())
            target_qs = target_qs_list[i]
            dag = dags_list[i]
            is_tp = is_tp_list[i]
            has_any_tp = has_any_tp_list[i]
            step_losses = []
            for t in range(T + 1):
                sl = logits_all[i, t].clone()
                u_it = u_full[i, t]
                sl[:Q].masked_fill_(u_it, -torch.inf)
                l_q = torch.logsumexp(sl[:Q], dim=0)

                rem_local = [idx for idx, q in enumerate(target_qs) if not bool(u_it[q])]
                if not rem_local:
                    if torch.isfinite(l_q):
                        l_step = F.binary_cross_entropy_with_logits(sl[Q] - l_q, torch.tensor(1.0, device=device))
                    else:
                        l_step = torch.logsumexp(sl, dim=0) - sl[Q]
                else:
                    rem_idx = torch.tensor(rem_local, dtype=torch.long, device=device)
                    rem_qs = torch.tensor([target_qs[idx] for idx in rem_local], dtype=torch.long, device=device)
                    cost = dag[rem_idx][:, rem_idx].sum(0)
                    rem_tp = is_tp[rem_idx]
                    if fp_pen > 0 and rem_tp.any():
                        cost = cost + (~rem_tp).float() * fp_pen
                    cost = cost - cost.min()
                    ord_l = l_q - torch.logsumexp(sl[rem_qs] - beta * cost, dim=0)
                    stop_tgt = 0.0 if (rem_tp.any() or not has_any_tp) else 1.0
                    stop_l = F.binary_cross_entropy_with_logits(sl[Q] - l_q.detach(), torch.tensor(stop_tgt, device=device))
                    l_step = ord_l + stop_l

                if ent_c > 0:
                    lp = F.log_softmax(sl, dim=-1)
                    l_step = l_step - ent_c * (-(lp.exp() * lp.nan_to_num(0.0)).sum())
                step_losses.append(l_step)

            img_losses.append(torch.stack(step_losses).mean())

        return torch.stack(img_losses).mean()

    @torch.no_grad()
    def generate(
        self,
        mask_embeddings,
        image_features,
        mask_logits,
        image_sizes,
        max_steps=None,
        eof_probability_threshold=None,
        pred_logits=None,
        **kwargs,
    ):
        """Greedy autoregressive generation matching ObjectDecoder.generate return format."""
        device = mask_embeddings.device
        B, Q = mask_embeddings.shape[:2]
        if max_steps is None:
            max_steps = min(Q, 35)
        thresh = self.eof_threshold if eof_probability_threshold is None else eof_probability_threshold
        x_all, m64_all, area64_all = self._build_query_features(mask_embeddings, pred_logits, mask_logits)
        excl_all = self.prepare_vocabulary_exclusions(mask_logits)
        cache = self._prepare_kv_cache(x_all, m64_all, area64_all, max_steps)

        u = torch.zeros((B, Q), dtype=torch.bool, device=device)
        cur_tok = torch.full((B,), -1, dtype=torch.long, device=device)
        done = torch.zeros(B, dtype=torch.bool, device=device)
        orders = [[] for _ in range(B)]
        log_odds_list = [[] for _ in range(B)]
        probs_list = [[] for _ in range(B)]
        rows = torch.arange(B, device=device)

        for _ in range(max_steps):
            lg = self._decode_step_kv(cur_tok, u, cache)  # [B, Q+1]
            sl = lg.clone()
            sl[:, :Q].masked_fill_(u, -torch.inf)
            no_valid = ~torch.isfinite(sl[:, :Q]).any(dim=-1)
            toks = greedy_next_token(sl, eof_probability_threshold=thresh)
            toks = torch.where(done | no_valid, torch.full_like(toks, Q), toks)
            step_done = toks == Q
            done = done | step_done
            if done.all():
                break
            active = ~done
            a_rows = rows[active]
            a_toks = toks[active]
            u = u.clone()
            u[a_rows] = u[a_rows] | excl_all[a_rows, a_toks]
            for bi in a_rows.tolist():
                tok = int(toks[bi].item())
                lo = sl[bi, tok] - sl[bi, Q]
                orders[bi].append(tok)
                log_odds_list[bi].append(lo)
                probs_list[bi].append(torch.sigmoid(lo))
            cur_tok = toks

        return [
            (
                torch.tensor(orders[i], dtype=torch.long, device=device),
                torch.stack(log_odds_list[i]) if log_odds_list[i] else torch.empty(0, device=device),
                torch.stack(probs_list[i]) if probs_list[i] else torch.empty(0, device=device),
            )
            for i in range(B)
        ]

    def batch_pq_rl_loss(self, outputs, targets, criterion, k=4, max_steps=30, detach_inputs=False):
        """Batched KV-cached RLOO with distributed batch_pq counterfactual rewards."""
        with torch.amp.autocast("cuda", enabled=False):
            return self._batch_pq_rl_loss_fp32(outputs, targets, criterion, k=k, max_steps=max_steps, detach_inputs=detach_inputs)

    def _batch_pq_rl_loss_fp32(self, outputs, targets, criterion, k=4, max_steps=30, detach_inputs=False):
        from .criterion import batch_pq_counterfactual_rewards, rloo_self_critical_loss
        from ..utils.rl_logging import record_rl_diagnostics, record_batch_pq_diagnostics

        device = outputs["mask_embeddings"].device
        mask_embeddings = (outputs["mask_embeddings"].detach() if detach_inputs else outputs["mask_embeddings"]).float()
        pred_logits = outputs["pred_logits"].float()
        pred_masks = outputs["pred_masks"].float()
        B, Q = mask_embeddings.shape[:2]

        x_all, m64_all, area64_all = self._build_query_features(mask_embeddings, pred_logits, pred_masks)
        excl_all = self.prepare_vocabulary_exclusions(pred_masks)

        with torch.no_grad():
            x_rep = x_all.detach().repeat(k + 1, 1, 1)
            m64_rep = m64_all.repeat(k + 1, 1, 1)
            a64_rep = area64_all.repeat(k + 1, 1)
            excl_rep = excl_all.repeat(k + 1, 1, 1)
            cache = self._prepare_kv_cache(x_rep, m64_rep, a64_rep, max_steps)

            u = torch.zeros(((k + 1) * B, Q), dtype=torch.bool, device=device)
            cur_tok = torch.full(((k + 1) * B,), -1, dtype=torch.long, device=device)
            done = torch.zeros((k + 1) * B, dtype=torch.bool, device=device)
            is_greedy = torch.arange((k + 1) * B, device=device) >= k * B
            rows_kb = torch.arange((k + 1) * B, device=device)

            prev_cols = [cur_tok]
            u_cols = [u.clone()]
            act_cols = []
            for _ in range(max_steps):
                lg = self._decode_step_kv(cur_tok, u, cache)
                sl = lg.clone()
                sl[:, :Q].masked_fill_(u, -torch.inf)
                no_valid = ~torch.isfinite(sl[:, :Q]).any(dim=-1)
                sampled_tok = torch.distributions.Categorical(logits=sl).sample()
                greedy_tok = greedy_next_token(sl, eof_probability_threshold=self.eof_threshold)
                toks = torch.where(is_greedy, greedy_tok, sampled_tok)
                toks = torch.where(done | no_valid, torch.full_like(toks, Q), toks)
                act_cols.append(toks)
                done = done | (toks == Q)
                if done.all():
                    break
                active = ~done
                a_rows = rows_kb[active]
                u = u.clone()
                u[a_rows] = u[a_rows] | excl_rep[a_rows, toks[active]]
                cur_tok = toks
                prev_cols.append(cur_tok)
                u_cols.append(u.clone())

            acts_mat = torch.stack(act_cols, dim=1)  # [(k+1)*B, T_act]
            orders = [[t for t in row if t != Q] for row in acts_mat.cpu().tolist()]
            stats = criterion.object_reward(orders, outputs, targets, return_stats=True)
            record_batch_pq_diagnostics(stats, B)
            metric = "rq" if getattr(criterion, "object_rl_reward", "batch_pq") == "batch_rq" else "pq"
            s_rew, g_rew = batch_pq_counterfactual_rewards(stats, B, metric=metric)

        # Single batched causal forward pass with gradients for the k*B sampled trajectories
        T_act = acts_mat.shape[1]
        prev_s = torch.stack(prev_cols[:T_act], dim=1)[:k * B]
        u_s = torch.stack(u_cols[:T_act], dim=1)[:k * B]
        acts_s = acts_mat[:k * B]

        is_eof = (acts_s == Q)
        valid_step = ~(is_eof.cumsum(dim=1) > 1)

        lg_s = self.forward_seq_batch(
            x_all.repeat(k, 1, 1), m64_all.repeat(k, 1, 1), area64_all.repeat(k, 1), prev_s, u_s
        )
        lg_s = lg_s.masked_fill(F.pad(u_s, (0, 1), value=False), -torch.inf)
        lp_s = F.log_softmax(lg_s, dim=-1)
        tok_lp = lp_s.gather(2, acts_s[:, :, None]).squeeze(-1)
        traj_lp = torch.where(valid_step, tok_lp, torch.zeros_like(tok_lp)).sum(dim=1).reshape(k, B)

        rl_loss, advantage = rloo_self_critical_loss(s_rew, g_rew, traj_lp)
        rl_loss = rl_loss + self.bos.sum() * 0.0
        sampled_lengths = s_rew.new_tensor([len(o) for o in orders[:k * B]]).reshape(k, B)
        greedy_lengths = g_rew.new_tensor([len(o) for o in orders[k * B:]])
        record_rl_diagnostics(
            s_rew, g_rew, advantage, traj_lp, rl_loss,
            sampled_lengths=sampled_lengths, greedy_lengths=greedy_lengths,
            reward_mode=getattr(criterion, "object_rl_reward", "batch_pq"),
        )
        return rl_loss
