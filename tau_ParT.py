import torch
import torch.nn as nn
import math

def delta_phi(phi1, phi2):
    dphi = phi1 - phi2
    return torch.atan2(torch.sin(dphi), torch.cos(dphi))

def delta_r(eta1, phi1, eta2, phi2):
    dphi = delta_phi(phi1, phi2)
    deta = eta1 - eta2
    return torch.sqrt(deta**2 + dphi**2)

def log_pt_ratio(pt_i, pt_j, eps=1e-8):
    return torch.log((pt_i + eps) / (pt_j + eps))


def pt_fraction(pt, pt_sum, eps=1e-8):
    return pt / (pt_sum + eps)


def same_charge(q1, q2):
    return (q1 * q2 > 0).float()

class PairwiseEmbedding(nn.Module):
    # def __init__(self, out_dim):
    #     super().__init__()

    #     # Δη, Δφ, ΔR, log(z), log(m_ij^2)
    #     self.num_pairwise_features = 5

    #     self.net = nn.Sequential(
    #         nn.Linear(self.num_pairwise_features, out_dim),
    #         nn.GELU(),
    #         nn.Linear(out_dim, out_dim),
    #         nn.GELU(),
    #         nn.Linear(out_dim, out_dim),
    #     )

    # def forward(self, x, particle_mask=None):
    #     """
    #     x: (B, N, F) with F >= 3 (pt, eta, phi)
    #     particle_mask: (B, N)
    #     """
    #     pt  = x[..., 0]
    #     eta = x[..., 1]
    #     phi = x[..., 2]
    #     q   = x[..., 3]

    #     deta = eta.unsqueeze(2) - eta.unsqueeze(1)
    #     dphi = (phi.unsqueeze(2) - phi.unsqueeze(1) + math.pi) % (2 * math.pi) - math.pi
    #     dr   = torch.sqrt(deta**2 + dphi**2 + 1e-8)

    #     pt_i = pt.unsqueeze(2)
    #     pt_j = pt.unsqueeze(1)
    #     z = torch.minimum(pt_i, pt_j) / (pt_i + pt_j + 1e-8)

    #     same_q = (q.unsqueeze(2) * q.unsqueeze(1) > 0).float()

    #     u = torch.stack([
    #         deta,
    #         dphi,
    #         torch.log(dr + 1e-8),
    #         torch.log(z + 1e-8),
    #         same_q
    #     ], dim=-1)

    #     if particle_mask is not None:
    #         mask = particle_mask.unsqueeze(1) & particle_mask.unsqueeze(2)
    #         u = u * mask.unsqueeze(-1)

    #     return self.net(u) 
    def __init__(self, num_heads):
        super().__init__()

        # Δη, Δφ, log(ΔR), log(z), same-charge
        self.num_pairwise_features = 5
        self.proj = nn.Linear(self.num_pairwise_features, num_heads)

    def forward(self, x, particle_mask=None):
        """
        x: (B, N, F)
        expects:
            x[...,0] = pt
            x[...,1] = eta
            x[...,2] = phi
            x[...,3] = charge
        """
        pt  = x[..., 0]
        eta = x[..., 1]
        phi = x[..., 2]
        q   = x[..., 3]

        deta = eta.unsqueeze(2) - eta.unsqueeze(1)
        dphi = (phi.unsqueeze(2) - phi.unsqueeze(1) + math.pi) % (2 * math.pi) - math.pi
        dr   = torch.sqrt(deta**2 + dphi**2 + 1e-8)

        pt_i = pt.unsqueeze(2)
        pt_j = pt.unsqueeze(1)
        z = torch.minimum(pt_i, pt_j) / (pt_i + pt_j + 1e-8)

        same_q = (q.unsqueeze(2) * q.unsqueeze(1) > 0).float()

        u = torch.stack(
            [
                deta,
                dphi,
                torch.log(dr + 1e-8),
                torch.log(z + 1e-8),
                same_q,
            ],
            dim=-1,
        )

        if particle_mask is not None:
            mask = particle_mask.unsqueeze(1) & particle_mask.unsqueeze(2)
            u = u * mask.unsqueeze(-1)

        # → (B, N, N, num_heads)
        return self.proj(u)


class ParticleAttentionBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (embed_dim // num_heads) ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

        # Project tau-specific pairwise embedding to attention heads
        self.pair_proj = nn.Linear(5, num_heads)  # 5 = number of tau pairwise features

    def forward(self, x, pair_bias=None, particle_mask=None):
        B, N, C = x.shape
        residual = x
        x = self.norm1(x)

        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if particle_mask is not None:
            mask_q = particle_mask.unsqueeze(1).unsqueeze(-1)
            mask_k = particle_mask.unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(~(mask_q & mask_k), -1e9)

        if pair_bias is not None:
            attn = attn + pair_bias.permute(0, 3, 1, 2)

        # if u_ij is not None:
        #     pair_bias = self.pair_proj(u_ij).permute(0, 3, 1, 2)
        #     attn = attn + pair_bias

        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.attn_drop(x)
        x = x + residual

        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = x + residual
        return x
    
class ClassAttentionBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (embed_dim // num_heads) ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, particle_mask=None):
        B, N_plus_1, C = x.shape
        N = N_plus_1 - 1

        residual = x
        x = self.norm1(x)

        qkv = (
            self.qkv(x)
            .reshape(B, N_plus_1, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        # CLS attends to particles
        q_cls = q[:, :, 0:1, :]
        attn = (q_cls @ k.transpose(-2, -1)) * self.scale

        if particle_mask is not None:
            attn_mask = torch.cat([
                torch.ones((B, 1, 1, 1), device=x.device, dtype=torch.bool),
                particle_mask.unsqueeze(1).unsqueeze(2)
            ], dim=-1)
            attn = attn.masked_fill(~attn_mask, float("-inf"))

        attn = attn.softmax(dim=-1)
        x_cls = (attn @ v).transpose(1, 2).reshape(B, 1, C)
        x_cls = self.proj(x_cls)
        x_cls = self.attn_drop(x_cls)

        x = torch.cat([x_cls, x[:, 1:, :]], dim=1)
        x = x + residual

        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = x + residual
        return x
    
class ParticleTransformer(nn.Module):
    def __init__(self, input_dim,
        embed_dim=96,
        num_heads=6,
        num_layers=5,
        num_cls_layers=2,
        dropout=0.1,
        num_classes=1,
    ):
        super().__init__()

        self.input_ln = nn.LayerNorm(input_dim)
        self.embed = nn.Linear(input_dim, embed_dim)

        self.pair_embed = PairwiseEmbedding(num_heads)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.part_blocks = nn.ModuleList([
            ParticleAttentionBlock(embed_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.cls_blocks = nn.ModuleList([
            ClassAttentionBlock(embed_dim, num_heads, dropout)
            for _ in range(num_cls_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x, particle_mask=None):
        B, N, _ = x.shape

        x_raw = x
        x = self.input_ln(x)
        x = self.embed(x)

        pair_bias = self.pair_embed(x_raw, particle_mask)

        for blk in self.part_blocks:
            x = blk(x, pair_bias, particle_mask)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        for blk in self.cls_blocks:
            x = blk(x, particle_mask)

        x = self.norm(x)
        return self.head(x[:, 0])