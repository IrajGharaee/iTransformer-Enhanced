import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import pandas as pd
from math import sqrt
from sklearn.preprocessing import StandardScaler

# =====================================================================
# 1. Adaptive Variable Gating Module
# =====================================================================

class AdaptiveVariableGating(nn.Module):
    """
    Dual-mode Variable Gating Mechanism.

    Modes:
      - 'context_rescaling': Context-aware variable rescaling gate.
        Pools information across d_model per variate to compute a global variable descriptor [B, N],
        applies an MLP, and maps outputs to (0, 2) via 2.0 * Sigmoid(logits).
        Allows simultaneous variable suppression (<1.0) and amplification (>1.0).
        Output weights shape: [B, N, 1].

      - 'feature_sigmoid': Feature-wise independent recalibration gate.
        Applies a bottleneck MLP independently per variate embedding [B, N, d_model]
        with Sigmoid activations in (0, 1) to scale individual channels.
        Output weights shape: [B, N, d_model].
    """
    def __init__(self, d_model, num_variates=None, reduction=4, gate_type="context_rescaling"):
        super().__init__()
        self.gate_type = gate_type.lower()

        if self.gate_type in ("context_rescaling", "context_softmax"):
            assert num_variates is not None, "num_variates must be specified for context-aware gating."
            hidden = max(8, num_variates // reduction)

            # Maps [B, N] -> [B, N]
            self.gate = nn.Sequential(
                nn.Linear(num_variates, hidden),
                nn.GELU(),
                nn.Linear(hidden, num_variates)
            )

        elif self.gate_type == "feature_sigmoid":
            hidden = max(8, d_model // reduction)

            # Maps [B, N, d_model] -> [B, N, d_model]
            self.gate = nn.Sequential(
                nn.Linear(d_model, hidden),
                nn.GELU(),
                nn.Linear(hidden, d_model),
                nn.Sigmoid()
            )
        else:
            raise ValueError(f"Unknown gate_type: {gate_type}. Use 'context_rescaling' or 'feature_sigmoid'.")

    def forward(self, x):
        # x: [B, N, d_model]
        if self.gate_type in ("context_rescaling", "context_softmax"):
            # 1. Global variable descriptor by pooling across d_model
            context = x.mean(dim=-1)  # [B, N]

            # 2. Context MLP
            logits = self.gate(context)  # [B, N]

            # 3. Rescaling activation range (0, 2)
            gate_weights = 2.0 * torch.sigmoid(logits)  # [B, N]

            # 4. Expand and apply scale factor
            gates = gate_weights.unsqueeze(-1)  # [B, N, 1]
            x_gated = x * gates  # [B, N, d_model]

            return x_gated, gate_weights

        elif self.gate_type == "feature_sigmoid":
            gate_weights = self.gate(x)  # [B, N, d_model]
            x_gated = x * gate_weights   # [B, N, d_model]

            return x_gated, gate_weights

# =====================================================================
# 2. Embedding & Attention Backbone
# =====================================================================

class MultiScaleTemporalTokenizer(nn.Module):
    def __init__(self, seq_len, d_model, kernel_sizes=[3, 7, 15], pool_size=8, hidden_channels=None, dropout=0.1):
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
                nn.Linear(self.hidden_channels * self.pool_size, d_model)
            ) for k in kernel_sizes
        ])

        num_sources = len(kernel_sizes) + 1
        self.fusion = nn.Linear(d_model * num_sources, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        B, L, N = x.shape
        x_flat = x.permute(0, 2, 1).reshape(B * N, 1, L)

        features = [self.linear_proj(x_flat.squeeze(1))]
        for branch in self.branches:
            features.append(branch(x_flat))

        fused = self.fusion(torch.cat(features, dim=-1))
        fused = fused.view(B, N, -1)
        return self.dropout(fused)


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
# 3. Enhanced iTransformer Architecture
# =====================================================================

class iTransformerEnhanced(nn.Module):
    """
    iTransformer with Adaptive Variable Rescaling Gate and MultiScale Tokenization.
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        # 1. Multi-scale Variate Tokenizer
        self.enc_embedding = MultiScaleTemporalTokenizer(
            seq_len=configs.seq_len,
            d_model=configs.d_model,
            kernel_sizes=getattr(configs, 'kernel_sizes', [3, 7, 15]),
            pool_size=getattr(configs, 'pool_size', 8),
            dropout=configs.dropout
        )

        # 2. Variable Gate (Context-Aware Rescaling or Feature-wise Sigmoid)
        num_variates = getattr(configs, 'num_variates', getattr(configs, 'enc_in', None))
        self.variable_gate = AdaptiveVariableGating(
            d_model=configs.d_model,
            num_variates=num_variates,
            reduction=getattr(configs, 'gate_reduction', 4),
            gate_type=getattr(configs, 'gate_type', 'context_rescaling')
        )

        # 3. Encoder Stack
        self.encoder = nn.ModuleList([
            EncoderLayer(
                AttentionLayer(
                    FullAttention(attention_dropout=configs.dropout),
                    configs.d_model,
                    configs.n_heads
                ),
                configs.d_model,
                configs.d_ff,
                dropout=configs.dropout
            ) for _ in range(configs.e_layers)
        ])

        self.norm = nn.LayerNorm(configs.d_model)
        self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc):
        # RevIN Normalization
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        B, _, N = x_enc.shape

        # Tokenization -> [B, N, d_model]
        enc_out = self.enc_embedding(x_enc)

        # Adaptive Variable Gating -> [B, N, d_model] & Gate Weights [B, N]
        enc_out, gate_weights = self.variable_gate(enc_out)

        # Variate Cross-Attention
        attns = []
        for layer in self.encoder:
            enc_out, attn = layer(enc_out)
            attns.append(attn)

        enc_out = self.norm(enc_out)

        # Projection -> [B, pred_len, N]
        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]

        # Denormalization
        dec_out = dec_out * stdev + means

        return dec_out, gate_weights, attns

    def forward(self, x_enc):
        dec_out, gate_weights, _ = self.forecast(x_enc)
        return dec_out, gate_weights


# =====================================================================
# 4. Data Loaders & Execution Pipeline
# =====================================================================



class Config_Enhanced:
    def __init__(self, seq_len=96, pred_len=96, d_model=128, num_variates=21,
                 n_heads=8, e_layers=2, d_ff=256, dropout=0.1,
                 gate_reduction=4, gate_type="context_rescaling"):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.d_model = d_model
        self.num_variates = num_variates
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.d_ff = d_ff
        self.dropout = dropout
        self.gate_reduction = gate_reduction
        self.gate_type = gate_type


def train_and_evaluate(model, train_loader, val_loader, device, epochs=3, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    model.to(device)

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred, _ = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()

    model.eval()
    total_mse, total_mae, count = 0.0, 0.0, 0
    all_gate_weights = []

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            pred, gate_weights = model(x)

            mse = F.mse_loss(pred, y, reduction='sum').item()
            mae = F.l1_loss(pred, y, reduction='sum').item()

            total_mse += mse
            total_mae += mae
            count += y.numel()
            all_gate_weights.append(gate_weights.cpu())

    # Aggregate gate values over the dataset for heatmap analysis: [N, d_model]
    avg_gate_matrix = torch.cat(all_gate_weights, dim=0).mean(dim=0).numpy()

    return total_mse / max(1, count), total_mae / max(1, count), avg_gate_matrix


# =====================================================================
# 5. Visualization Helper for Gate Weights
# =====================================================================

def plot_gate_heatmap(gate_matrix, dataset_name, save_path="gate_heatmap.png"):
    """
    Utility function to plot learned gating activations [N, d_model].
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(10, 6))
    sns.heatmap(gate_matrix, cmap="viridis", cbar_kws={'label': 'Gate Activation Weight'})
    plt.title(f"Learned Adaptive Variable Gate Heatmap ({dataset_name})")
    plt.xlabel("Embedding Dimensions (d_model)")
    plt.ylabel("Variates / Variables (N)")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved gate heatmap to {save_path}")
