import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt


class AdaptiveVariableGating(nn.Module):
    """Context-Aware Variable Rescaling Gate (AVG).

    Maps pooled variable descriptors [B, N] through an MLP to continuous
    scaling factors in (0, 2) via 2.0 * Sigmoid.
    """

    def __init__(self, num_variates, reduction=4):
        super().__init__()
        # Ensure hidden feature size is valid regardless of small N
        hidden = max(1, num_variates // reduction)
        self.gate = nn.Sequential(
            nn.Linear(num_variates, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_variates),
        )

    def forward(self, x):
        # x: [B, N, d_model]
        context = x.mean(dim=-1)  # [B, N]
        logits = self.gate(context)  # [B, N]
        gate_weights = 2.0 * torch.sigmoid(logits)  # [B, N]

        x_gated = x * gate_weights.unsqueeze(-1)  # [B, N, d_model]
        return x_gated, gate_weights


class FullAttention(nn.Module):

    def __init__(self, scale=None, attention_dropout=0.1):
        super().__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1.0 / sqrt(E)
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
        self.conv1 = nn.Conv1d(
            in_channels=d_model, out_channels=d_ff, kernel_size=1
        )
        self.conv2 = nn.Conv1d(
            in_channels=d_ff, out_channels=d_model, kernel_size=1
        )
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


class iTransformer_AVG(nn.Module):

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        # Linear embedding of time series length into d_model per variable
        self.enc_embedding = nn.Linear(configs.seq_len, configs.d_model)

        # Dynamic variable identification
        num_variates = getattr(
            configs, "num_variates", getattr(configs, "enc_in", 7)
        )

        self.variable_gate = AdaptiveVariableGating(
            num_variates=num_variates,
            reduction=getattr(configs, "gate_reduction", 4),
        )

        self.encoder = nn.ModuleList(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(attention_dropout=configs.dropout),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                )
                for _ in range(configs.e_layers)
            ]
        )

        self.norm = nn.LayerNorm(configs.d_model)
        self.projection = nn.Linear(
            configs.d_model, configs.pred_len, bias=True
        )

    def forward(self, x_enc):
        # x_enc: [B, L, N]
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
        )
        x_enc /= stdev

        B, _, N = x_enc.shape

        # Transpose & Linear Embedding -> [B, N, d_model]
        enc_out = self.enc_embedding(x_enc.permute(0, 2, 1))

        # Adaptive Variable Gating -> [B, N, d_model]
        enc_out, gate_weights = self.variable_gate(enc_out)

        # Variate Self-Attention Encoder
        for layer in self.encoder:
            enc_out, _ = layer(enc_out)

        enc_out = self.norm(enc_out)

        # Inverted Temporal Projection -> [B, pred_len, N]
        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]

        # RevIN Denormalization
        dec_out = dec_out * stdev + means

        return dec_out

class Config_AVG:
    seq_len = 96
    pred_len = 96
    d_model = 128
    num_variates = 21
    enc_in = 21
    n_heads = 8
    e_layers = 2
    d_ff = 256
    dropout = 0.1
    gate_reduction = 4

