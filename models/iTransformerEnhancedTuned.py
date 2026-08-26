import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt


# =====================================================================
# 1. Tuned Multi-Scale Temporal Tokenizer   [Idea B: reduced capacity]
#
#    Changes vs. the original MultiScaleTemporalTokenizer:
#      - Fewer kernel branches by default ([3, 15] instead of [3, 7, 15])
#      - Fusion is a lightweight, *content-adaptive softmax mixture*
#        over branches instead of a full Linear(d_model*num_sources, d_model).
#        This drops the fusion layer from d_model*num_sources*d_model
#        params down to d_model*num_sources params (the mixing-logit head)
#        -- the single biggest parameter sink in the original tokenizer.
#      - Its own dropout, separate from the base encoder's dropout,
#        so tokenizer regularization strength can be tuned independently.
#        [Idea A: regularization matched to capacity]
# =====================================================================

class MultiScaleTemporalTokenizerTuned(nn.Module):
    def __init__(self, seq_len, d_model, kernel_sizes=(3, 15), pool_size=8,
                 hidden_channels=None, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.pool_size = pool_size
        self.hidden_channels = max(8, d_model // 16) if hidden_channels is None else hidden_channels

        self.linear_proj = nn.Linear(seq_len, d_model)

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, self.hidden_channels, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(self.hidden_channels),
                nn.GELU(),
                nn.Conv1d(self.hidden_channels, self.hidden_channels, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(self.hidden_channels),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(self.pool_size),
                nn.Flatten(start_dim=1),
                nn.Linear(self.hidden_channels * self.pool_size, d_model),
            ) for k in kernel_sizes
        ])

        self.num_sources = len(kernel_sizes) + 1  # +1 for linear_proj branch

        # Lightweight content-adaptive mixture head: d_model -> num_sources
        # (replaces the old d_model*num_sources -> d_model fusion Linear)
        self.mix_head = nn.Linear(d_model, self.num_sources)

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        B, L, N = x.shape
        x_flat = x.permute(0, 2, 1).reshape(B * N, 1, L)

        features = [self.linear_proj(x_flat.squeeze(1))]
        for branch in self.branches:
            features.append(branch(x_flat))

        # [B*N, num_sources, d_model]
        stacked = torch.stack(features, dim=1)

        # Mixture weights conditioned on the mean feature across sources
        pooled = stacked.mean(dim=1)                      # [B*N, d_model]
        mix_logits = self.mix_head(pooled)                 # [B*N, num_sources]
        mix_weights = torch.softmax(mix_logits, dim=-1)     # [B*N, num_sources]

        fused = (stacked * mix_weights.unsqueeze(-1)).sum(dim=1)  # [B*N, d_model]
        fused = fused.view(B, N, -1)
        return self.dropout(fused)


# =====================================================================
# 2. Tuned Adaptive Variable Gate   [Idea D: bounded, residual, stochastic]
#
#    Changes vs. the original AdaptiveVariableGating (context_rescaling):
#      - Residual + bounded correction: x + tanh(logits) * gate_scale,
#        instead of x * 2*sigmoid(logits). The multiplicative (0,2) gate
#        could double a channel's scale; this caps the correction to
#        +/- gate_scale and defaults to a no-op (tanh(0) = 0) unless the
#        data justifies deviating.
#      - Stochastic gate bypass: with probability gate_bypass_prob during
#        training, the gate is skipped entirely for a batch (identity
#        passthrough). This prevents the tokenizer and gate from
#        co-adapting to training-set-specific patterns together. Always
#        applied (never bypassed) at eval time.
#      - Returns the pre-activation logits so the training loop can add
#        a gate-deviation penalty: mean(tanh(logits)**2).
#        [Idea A: regularization matched to capacity]
# =====================================================================

class AdaptiveVariableGatingTuned(nn.Module):
    def __init__(self, d_model, num_variates, reduction=8, gate_scale=0.5,
                 gate_bypass_prob=0.1, dropout=0.1):
        super().__init__()
        assert num_variates is not None, "num_variates must be specified."
        hidden = max(8, num_variates // reduction)  # reduction default raised 4 -> 8: smaller bottleneck

        self.gate = nn.Sequential(
            nn.Linear(num_variates, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_variates),
        )
        self.gate_scale = gate_scale
        self.gate_bypass_prob = gate_bypass_prob

    def forward(self, x):
        # x: [B, N, d_model]
        if self.training and torch.rand(1).item() < self.gate_bypass_prob:
            # Stochastic bypass: skip the gate this batch, but still return
            # zero logits so the deviation penalty is well-defined (no-op).
            zeros = x.new_zeros(x.shape[0], x.shape[1])
            return x, zeros

        context = x.mean(dim=-1)          # [B, N]
        logits = self.gate(context)        # [B, N]  (pre-activation, used for penalty)
        correction = torch.tanh(logits) * self.gate_scale  # bounded in (-gate_scale, gate_scale)

        x_gated = x + correction.unsqueeze(-1)  # residual, not multiplicative
        return x_gated, logits


# =====================================================================
# 3. Attention / Encoder backbone (unchanged from iTransformerEnhanced,
#    dropout left independently configurable per layer)
# =====================================================================

class FullAttention(nn.Module):
    def __init__(self, scale=None, attention_dropout=0.1):
        super().__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)
        return V.contiguous(), A


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads):
        super().__init__()
        d_keys = d_model // n_heads
        d_values = d_model // n_heads
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        out, attn = self.inner_attention(queries, keys, values)
        out = out.view(B, L, -1)
        return self.out_projection(out), attn


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        new_x, attn = self.attention(x, x, x)
        x = x + self.dropout(new_x)
        y = x = self.norm1(x)
        y = self.dropout(F.gelu(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attn


# =====================================================================
# 4. iTransformerEnhancedTuned
# =====================================================================

class iTransformerEnhancedTuned(nn.Module):
    """
    iTransformerEnhanced + moderation package:
      A. Regularization matched to capacity (separate tokenizer/gate dropout;
         weight_decay is applied at the optimizer level in train_and_evaluate_tuned)
      B. Reduced-capacity tokenizer (fewer branches, lightweight adaptive-mixture fusion)
      LR warmup + cosine decay (handled in train_and_evaluate_tuned)
      D. Bounded residual gate + stochastic gate bypass
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        self.enc_embedding = MultiScaleTemporalTokenizerTuned(
            seq_len=configs.seq_len,
            d_model=configs.d_model,
            kernel_sizes=getattr(configs, 'kernel_sizes', (3, 15)),
            pool_size=getattr(configs, 'pool_size', 8),
            dropout=getattr(configs, 'dropout_tokenizer', configs.dropout),
        )

        num_variates = getattr(configs, 'num_variates', getattr(configs, 'enc_in', None))
        self.variable_gate = AdaptiveVariableGatingTuned(
            d_model=configs.d_model,
            num_variates=num_variates,
            reduction=getattr(configs, 'gate_reduction', 8),
            gate_scale=getattr(configs, 'gate_scale', 0.5),
            gate_bypass_prob=getattr(configs, 'gate_bypass_prob', 0.1),
            dropout=getattr(configs, 'dropout_gate', configs.dropout),
        )

        self.encoder = nn.ModuleList([
            EncoderLayer(
                AttentionLayer(
                    FullAttention(attention_dropout=configs.dropout),
                    configs.d_model,
                    configs.n_heads,
                ),
                configs.d_model,
                configs.d_ff,
                dropout=configs.dropout,
            ) for _ in range(configs.e_layers)
        ])

        self.norm = nn.LayerNorm(configs.d_model)
        self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        B, _, N = x_enc.shape

        enc_out = self.enc_embedding(x_enc)
        enc_out, gate_logits = self.variable_gate(enc_out)

        attns = []
        for layer in self.encoder:
            enc_out, attn = layer(enc_out)
            attns.append(attn)

        enc_out = self.norm(enc_out)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        dec_out = dec_out * stdev + means

        return dec_out, gate_logits, attns

    def forward(self, x_enc):
        dec_out, gate_logits, _ = self.forecast(x_enc)
        return dec_out, gate_logits


# =====================================================================
# 5. Config
# =====================================================================

class Config_EnhancedTuned:
    def __init__(self, seq_len=96, pred_len=96, d_model=128, num_variates=21,
                 n_heads=8, e_layers=2, d_ff=256,
                 # base dropout (attention/FFN) vs. tokenizer/gate dropout kept separate  [A]
                 dropout=0.1, dropout_tokenizer=0.15, dropout_gate=0.15,
                 # tokenizer capacity  [B]
                 kernel_sizes=(3, 15), pool_size=8, hidden_channels=None,
                 # gate behavior  [D]
                 gate_reduction=8, gate_scale=0.5, gate_bypass_prob=0.1,
                 # optimizer / regularization  [A]
                 weight_decay=1e-2, gate_penalty_weight=1e-3,
                 # LR schedule
                 lr=1e-3, warmup_epochs=3, min_lr_ratio=0.05):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.d_model = d_model
        self.num_variates = num_variates
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.d_ff = d_ff

        self.dropout = dropout
        self.dropout_tokenizer = dropout_tokenizer
        self.dropout_gate = dropout_gate

        self.kernel_sizes = kernel_sizes
        self.pool_size = pool_size
        self.hidden_channels = hidden_channels

        self.gate_reduction = gate_reduction
        self.gate_scale = gate_scale
        self.gate_bypass_prob = gate_bypass_prob

        self.weight_decay = weight_decay
        self.gate_penalty_weight = gate_penalty_weight

        self.lr = lr
        self.warmup_epochs = warmup_epochs
        self.min_lr_ratio = min_lr_ratio


# =====================================================================
# 6. LR schedule: linear warmup -> cosine decay   [LR warmup + cosine decay]
# =====================================================================

def make_warmup_cosine_schedule(optimizer, warmup_epochs, total_epochs, min_lr_ratio=0.05):
    """
    Epochs 0..warmup_epochs-1: linear ramp from 0 -> base_lr.
    Epochs warmup_epochs..total_epochs-1: cosine decay from base_lr -> base_lr*min_lr_ratio.
    Call scheduler.step() once per epoch (after each epoch's training).
    """
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = (epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        progress = min(1.0, progress)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


# =====================================================================
# 7. Training & evaluation loop
# =====================================================================

def train_and_evaluate_tuned(model, train_loader, val_loader, device,
                              epochs=10, configs=None):
    """
    Drop-in replacement for train_and_evaluate(), but wired for
    iTransformerEnhancedTuned specifically:
      - AdamW with weight_decay                              [A]
      - gate-deviation penalty added to the training loss     [A]
      - LR warmup + cosine decay, stepped once per epoch       [LR]
      - stochastic gate bypass happens automatically inside
        the model (only active in .train() mode)               [D]
    """
    if configs is None:
        raise ValueError("Pass the Config_EnhancedTuned instance used to build the model "
                          "so weight_decay / lr / warmup_epochs / gate_penalty_weight are available.")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=configs.lr, weight_decay=configs.weight_decay
    )
    scheduler = make_warmup_cosine_schedule(
        optimizer, warmup_epochs=configs.warmup_epochs,
        total_epochs=epochs, min_lr_ratio=configs.min_lr_ratio
    )
    criterion = nn.MSELoss()
    model.to(device)

    history = []

    for epoch in range(epochs):
        model.train()
        running_loss, running_task_loss, running_gate_pen, n_batches = 0.0, 0.0, 0.0, 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            pred, gate_logits = model(x)
            task_loss = criterion(pred, y)

            # Gate-deviation penalty: discourage large corrections unless justified. [A]
            gate_penalty = torch.tanh(gate_logits).pow(2).mean()

            loss = task_loss + configs.gate_penalty_weight * gate_penalty
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_task_loss += task_loss.item()
            running_gate_pen += gate_penalty.item()
            n_batches += 1

        scheduler.step()

        # Quick validation pass each epoch, for tracking train/val curves
        model.eval()
        val_mse, val_count = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred, _ = model(x)
                val_mse += F.mse_loss(pred, y, reduction='sum').item()
                val_count += y.numel()

        train_mse = running_task_loss / max(1, n_batches)
        test_mse = val_mse / max(1, val_count)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch [{epoch+1:02d}/{epochs}] | Train MSE: {train_mse:.6f} | "
              f"Test MSE: {test_mse:.6f} | Gate Penalty: {running_gate_pen/max(1,n_batches):.6f} | "
              f"LR: {current_lr:.6f}")

        history.append({
            "epoch": epoch + 1, "train_mse": train_mse, "test_mse": test_mse,
            "gate_penalty": running_gate_pen / max(1, n_batches), "lr": current_lr,
        })

    # Final full evaluation (MSE + MAE + gate matrix), matching the
    # original train_and_evaluate() return signature for drop-in use.
    model.eval()
    total_mse, total_mae, count = 0.0, 0.0, 0
    all_gate_logits = []
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            pred, gate_logits = model(x)
            total_mse += F.mse_loss(pred, y, reduction='sum').item()
            total_mae += F.l1_loss(pred, y, reduction='sum').item()
            count += y.numel()
            all_gate_logits.append(gate_logits.cpu())

    avg_gate_matrix = torch.cat(all_gate_logits, dim=0).mean(dim=0).numpy()

    return total_mse / max(1, count), total_mae / max(1, count), avg_gate_matrix, history


# =====================================================================
# 8. Smoke test (run this file directly to sanity-check shapes/wiring
#    on your own machine, since torch isn't available in this sandbox)
# =====================================================================

if __name__ == "__main__":
    from torch.utils.data import TensorDataset, DataLoader

    seq_len, pred_len, N = 96, 96, 7
    X = torch.randn(64, seq_len, N)
    Y = torch.randn(64, pred_len, N)
    loader = DataLoader(TensorDataset(X, Y), batch_size=16)

    cfg = Config_EnhancedTuned(
        seq_len=seq_len, pred_len=pred_len, num_variates=N,
        d_model=32, n_heads=4, e_layers=1, d_ff=64,
    )
    model = iTransformerEnhancedTuned(cfg)

    mse, mae, gate_matrix, history = train_and_evaluate_tuned(
        model, loader, loader, device="cpu", epochs=4, configs=cfg
    )
    print("Final MSE:", mse, "MAE:", mae)
    print("Gate matrix shape:", gate_matrix.shape)