"""5-layer pre-norm vocab-only CanvasAwareObjectDecoder."""

import math
import torch
from torch import nn
from torch.nn import functional as F

from .object_decoder import greedy_next_token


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
