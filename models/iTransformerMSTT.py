import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from math import sqrt


# =====================================================================
# 1. Dual Conv1D Multi-Scale Tokenizer Architecture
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


class iTransformerMSTT(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        self.enc_embedding = MultiScaleTemporalTokenizer(
            seq_len=configs.seq_len,
            d_model=configs.d_model,
            kernel_sizes=getattr(configs, 'kernel_sizes', [3, 7, 15]),
            pool_size=getattr(configs, 'pool_size', 8),
            dropout=configs.dropout
        )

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

    def forward(self, x_enc):
        # RevIN Instance Normalization
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        B, _, N = x_enc.shape

        enc_out = self.enc_embedding(x_enc)
        for layer in self.encoder:
            enc_out, _ = layer(enc_out)
        enc_out = self.norm(enc_out)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        dec_out = dec_out * stdev + means
        return dec_out


# =====================================================================
# 2. Training & Evaluation Engine
# =====================================================================

class Config_iTransformerMSTT:
    def __init__(self, seq_len=96, pred_len=96, d_model=128, n_heads=8, e_layers=2, d_ff=256, dropout=0.1):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.d_ff = d_ff
        self.dropout = dropout


def train_and_evaluate(model, train_loader, val_loader, device, epochs=5, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    model.to(device)

    for epoch in range(epochs):
        epoch_iterator = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} (Train)")
        model.train()
        for x, y in epoch_iterator:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            epoch_iterator.set_postfix(loss=loss.item())

    model.eval()
    total_mse, total_mae, count = 0.0, 0.0, 0
    with torch.no_grad():
        val_iterator = tqdm(val_loader, desc="Evaluation")
        for x, y in val_iterator:
            x, y = x.to(device), y.to(device)
            pred = model(x)

            mse = F.mse_loss(pred, y, reduction='sum').item()
            mae = F.l1_loss(pred, y, reduction='sum').item()

            total_mse += mse
            total_mae += mae
            count += y.numel()

    return total_mse / count, total_mae / count