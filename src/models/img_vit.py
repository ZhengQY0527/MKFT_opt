import torch
import torch.nn as nn
class ImageToPatchEmbeddings(nn.Module):
    def __init__(self, in_channels, patch_size, emb_size):
        super(ImageToPatchEmbeddings, self).__init__()
        self.patch_size = patch_size
        self.emb_size = emb_size
        self.proj = nn.Conv2d(in_channels, emb_size, kernel_size=patch_size, stride=patch_size)
    def forward(self, x):
        B, C, H, W = x.shape
        assert H % self.patch_size == 0 and W % self.patch_size == 0, "Height and Width must be divisible by the patch size."
        x = self.proj(x)   
        num_patches = (H // self.patch_size) * (W // self.patch_size)
        x = x.flatten(2).transpose(1, 2)   
        return x
class PositionEmbedding(nn.Module):
    def __init__(self, num_patches, emb_size):
        super(PositionEmbedding, self).__init__()
        self.position_embeddings = nn.Parameter(torch.zeros(1, num_patches + 1, emb_size))   
    def forward(self, x):
        return x + self.position_embeddings
class TransformerEncoder(nn.Module):
    def __init__(self, emb_size, num_heads, num_layers, dropout=0.1):
        super(TransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=emb_size,
                nhead=num_heads,
                dropout=dropout,
                dim_feedforward=emb_size * 4
            ) for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
class ViT(nn.Module):
    def __init__(self, in_channels, patch_size, emb_size, num_heads, num_layers, num_classes):
        super(ViT, self).__init__()
        self.patch_embeddings = ImageToPatchEmbeddings(in_channels, patch_size, emb_size)
        num_patches = (64// patch_size) * (64// patch_size)
        self.position_embeddings = PositionEmbedding(num_patches, emb_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_size))
        self.transformer = TransformerEncoder(emb_size, num_heads, num_layers)
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(emb_size),
            nn.Linear(emb_size, num_classes)
        )
    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embeddings(x)   
        cls_tokens = self.cls_token.expand(B, -1, -1)   
        x = torch.cat((cls_tokens, x), dim=1)   
        x = self.position_embeddings(x)
        x = self.transformer(x)  
        return x[:,1:,:]  
import timm
class timm_ViT(nn.Module):
    def __init__(self, input_img_size,vis_dim):
        super(timm_ViT, self).__init__()
        self.vit=timm.create_model('vit_base_patch16_224', img_size=input_img_size, pretrained=True,
                                              num_classes=0)
        self.mlp=nn.Linear(768, vis_dim)
    def _pos_embed(self, x):
        x = torch.cat((self.vit.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = x + self.vit.pos_embed
        return self.vit.pos_drop(x)
    def forward(self, x):
        x = self.vit.patch_embed(x)   
        x = self._pos_embed(x)
        x = self.vit.blocks(x)
        x = self.vit.norm(x)
        x=self.mlp(x)
        return x[:, 1:, :]  
