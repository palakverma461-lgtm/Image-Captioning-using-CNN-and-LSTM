import torch
import torch.nn as nn

def pool_vit_output(h):
    """h: (B, 197, 768) from ViT -> (B, 50, 768): CLS token + 7x7 pooled patches"""
    cls = h[:, :1]
    patches = h[:, 1:].reshape(-1, 14, 14, 768).permute(0, 3, 1, 2)   # (B, 768, 14, 14)
    patches = torch.nn.functional.avg_pool2d(patches, 2)               # (B, 768, 7, 7)
    patches = patches.flatten(2).transpose(1, 2)                       # (B, 49, 768)
    return torch.cat([cls, patches], dim=1)

class CaptionModel(nn.Module):
    def __init__(self, vocab_size, max_len, d_model=512, heads=8,
                 layers=3, ff=1024, drop=0.3):
        super().__init__()
        self.img_proj = nn.Sequential(nn.Linear(768, d_model),
                                      nn.LayerNorm(d_model), nn.Dropout(drop))
        self.img_pos = nn.Parameter(torch.zeros(1, 50, d_model))
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        layer = nn.TransformerDecoderLayer(d_model, heads, ff, drop,
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.out = nn.Linear(d_model, vocab_size)
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.img_pos, std=0.02)

    def encode(self, feats):
        return self.img_proj(feats) + self.img_pos

    def decode(self, memory, tokens):
        L = tokens.size(1)
        x = self.embed(tokens) + self.pos[:, :L]
        causal = torch.triu(torch.ones(L, L, device=tokens.device, dtype=torch.bool),
                            diagonal=1)
        return self.out(self.decoder(x, memory, tgt_mask=causal))

@torch.no_grad()
def greedy_decode(model, feats, start_idx, end_idx, max_len):
    model.eval()
    memory = model.encode(feats)
    tokens = torch.full((feats.size(0), 1), start_idx, device=feats.device)
    for _ in range(max_len - 1):
        nxt = model.decode(memory, tokens)[:, -1].argmax(-1, keepdim=True)
        tokens = torch.cat([tokens, nxt], dim=1)
        if (nxt == end_idx).all():
            break
    return tokens[:, 1:].tolist()