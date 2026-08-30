"""
Time Series Encoder
"""
import math
import torch
import torch.nn.functional as F
from torch import nn
from timm.layers import Mlp, DropPath
from timm.layers.helpers import to_2tuple
from transformers.modeling_outputs import CausalLMOutputWithPast


def has_nan(tensor):
    """检查tensor是否包含NaN值"""
    return torch.isnan(tensor).any().item()


def calculate_unfold_output_length(input_length, size, step):
    # Calculate the number of windows
    num_windows = (input_length - size) // step + 1
    return num_windows


def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, scale=None):
    
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    attn_weight = torch.matmul(query, key.transpose(-2, -1)) * scale_factor
    
    if attn_mask is not None:
        attn_weight = attn_weight.masked_fill(attn_mask == 0, torch.finfo(query.dtype).min)

    attn_weight = nn.functional.softmax(attn_weight, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    
    return torch.matmul(attn_weight, value)


class FeedFoward(nn.Module):
    def __init__(
            self,
            dim,
            hidden_features=None,
            out_features=None,
            act_layer=nn.GELU,
            norm_layer=None,
            bias=True,
            drop=0.,
            prefix_token_length=None,
            group=1,
    ):
        super().__init__()
        dim = dim
        hidden_features = hidden_features or 4*dim
        out_features = out_features or dim
        bias = to_2tuple(bias)
        drop_probs = to_2tuple(drop)

        self.fc1 = nn.Linear(dim, hidden_features,
                              bias=bias[0])
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])

        self.norm = norm_layer(dim) if norm_layer is not None else nn.Identity()
 
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias[1])
        self.drop2 = nn.Dropout(drop_probs[1])
        self.hidden_features = hidden_features
        self.prefix_token_length = prefix_token_length

    def forward(self, x):
        n, var, l, d = x.shape
        # x = x.view(-1, d) # (n*var, l, c)
        # x = x.transpose(-1, -2) # (n*var, c, l)
        
        residual = x
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x) + residual
        return x


class SeqAttention(nn.Module):

    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            qk_norm=False,
            attn_drop=0.,
            proj_drop=0.,
            norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, attn_mask):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads,
                                  self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        x = scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask.reshape(B, 1, 1, N),
            dropout_p=self.attn_drop.p if self.training else 0.,
        )

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SeqAttBlock(nn.Module):

    def __init__(
            self,
            dim,
            num_heads,
            qkv_bias=False,
            qk_norm=False,
            proj_drop=0.,
            attn_drop=0.,
            init_values=None,
            drop_path=0.,
            norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn_seq = SeqAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
        )

        self.drop_path1 = DropPath(
            drop_path) if drop_path > 0. else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, attn_mask):
        x_input = x
        x = self.norm1(x)
        n_vars, n_seqs = x.shape[1], x.shape[2]
        x = torch.reshape(
            x, (-1, x.shape[-2], x.shape[-1]))
        x = self.attn_seq(x, attn_mask)
        x = torch.reshape(
            x, (-1, n_vars, n_seqs, x.shape[-1]))
        x = x_input + self.drop_path1(x)
        x = self.proj(x)
        return x


class BasicBlock(nn.Module):
    def __init__(
            self,
            dim,
            num_heads,
            mlp_ratio=8.,
            qkv_bias=False,
            qk_norm=False,
            proj_drop=0.,
            attn_drop=0.,
            init_values=None,
            drop_path=0.,
            act_layer=nn.GELU,
            norm_layer=nn.LayerNorm,
            prefix_token_length=0,
    ):
        super().__init__()
        self.seq_att_block = SeqAttBlock(dim=dim, num_heads=num_heads,
                                         qkv_bias=qkv_bias, qk_norm=qk_norm,
                                         attn_drop=attn_drop, init_values=init_values, proj_drop=proj_drop,
                                         drop_path=drop_path, norm_layer=norm_layer)

        self.feed_forward = FeedFoward(dim=dim, hidden_features=dim*4, act_layer=act_layer, drop=proj_drop, norm_layer=norm_layer)

    def forward(self, x, prefix_seq_len, attn_mask):
        x = self.seq_att_block(x, attn_mask)
        x = self.feed_forward(x)
        return x


# class Patchfy(nn.Module):
#     def __init__(self, patch_len, stride):
#         super(Patchfy, self).__init__()
#         self.patch_len = patch_len
#         self.stride = stride
#         assert self.patch_len == self.stride, "non-overlap"
#     def forward(self, x):
#         x = x.transpose(1, 2)
#         x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
#         # x = x.transpose(1, 2)
#         return x


# class PatchTST(nn.Module):
#     def __init__(self, config):
#         super(PatchTST, self).__init__()
        
#         self.layers = nn.ModuleList([
#             BasicBlock(
#                 dim=config['hidden_size'],
#                 num_heads=args.n_heads,
#                 mlp_ratio=4.,
#                 qkv_bias=True,
#                 qk_norm=False,
#                 proj_drop=args.dropout,
#                 attn_drop=args.dropout,
#                 init_values=None,
#                 drop_path=0.,
#                 act_layer=nn.GELU,
#                 norm_layer=nn.LayerNorm,
#                 prefix_token_length=0
#             ) for _ in range(config['num_layers'])
#         ])
#         self.norm = nn.LayerNorm(config['hidden_size'])
#         self.patch_embedding = nn.Sequential(
#             nn.Linear(config['patch_size'], config['hidden_size'], bias=False),
#             nn.Dropout(args.dropout)
#         )
#         self.proj_head = nn.Linear(config['hidden_size'], config['patch_size'])
    
#     def encode(self, x, attn_mask):
#         B,n_vars,N,C = x.shape
#         for layer in self.layers:
#             x = layer(x, prefix_seq_len=None, attn_mask=attn_mask)
#         x = self.norm(x)
#         return x

#     def forward(self, x, patch_cnt, ts_pad_cnt):

#         x = self._pad_to_batch(x, patch_cnt, patch_cnt.max().item()) # B, L, P
#         attn_mask = self._create_attention_mask(patch_cnt, patch_cnt.max().item(), x.device)  # (B, L)
#         x = x.unsqueeze(-1).permute(0, 3, 1, 2) # B, 1, L, P
#         x = self.patch_embedding(x) # B, 1, L, D
#         x = self.encode(x, attn_mask) # B, 1, L, D
#         x = self._unpad_to_tokens(x.squeeze(1), patch_cnt)
    
#         return x
    
#     def _create_attention_mask(self, num_tokens_per_sample, max_len, device):

#         batch_size = num_tokens_per_sample.shape[0]
#         attention_mask = torch.zeros(batch_size, max_len, device=device)
        
#         for i in range(batch_size):
#             seq_len = num_tokens_per_sample[i]
#             attention_mask[i, :seq_len] = 1
        
#         return attention_mask.bool()

#     def _pad_to_batch(self, tensor, num_tokens_per_sample, max_len):

#         batch_size = num_tokens_per_sample.shape[0]
#         padded_tensor = torch.zeros(batch_size, max_len, tensor.shape[-1], 
#                                   device=tensor.device, dtype=tensor.dtype)
#         # batch_tensor = []
        
#         start_idx = 0
#         for i, num_tokens in enumerate(num_tokens_per_sample):
#             end_idx = start_idx + num_tokens
#             # batch_tensor.append(tensor[start_idx:end_idx])
#             padded_tensor[i, :num_tokens] = tensor[start_idx:end_idx]
#             start_idx = end_idx
        
#         return padded_tensor

#     def _unpad_to_tokens(self, x, num_tokens_per_sample):

#         batch_size, max_len, d_model = x.shape
#         total_tokens = num_tokens_per_sample.sum().item()
        
#         unpadded_tensor = torch.zeros(total_tokens, d_model, 
#                                     device=x.device, dtype=x.dtype)
        
#         start_idx = 0
#         for i in range(batch_size):
#             num_tokens = num_tokens_per_sample[i]
#             valid_slice = x[i, :num_tokens]
#             end_idx = start_idx + num_tokens
#             unpadded_tensor[start_idx:end_idx] = valid_slice
#             start_idx = end_idx
        
#         return unpadded_tensor



def test_model():
    import yaml
    import argparse


    #读取args
    parser = argparse.ArgumentParser(description='TsEncoder Pretrain')
    parser.add_argument('--fix_seed', type=int, default=None, help='seed')

    # model settings
    parser.add_argument('--d_model', type=int, default=512,
                        help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=4,
                        help='num of encoder layers')
    parser.add_argument("--patch_len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--input_len", type=int, default=600)
    parser.add_argument('--dropout', type=float, default=0.0, help='dropout')
    parser.add_argument('--pretrain', type=bool, default=True, help='pretrain mode')
    parser.add_argument('--min_mask_ratio', type=float, default=0.1, help='minimum mask ratio')
    parser.add_argument('--max_mask_ratio', type=float, default=0.3, help='maximum mask ratio')

    args = parser.parse_args()
    # 创建一个PatchTST实例

    model = PatchTST(args)

    # 创建一些假的输入数据
    x_enc = torch.randn(320, 8)  # 假设有10个样本，每个样本有50个时间步，每个时间步有100个特征

    # 调用forward方法
    x = model.forward(x_enc, torch.ones(10).long() * 32, None)
    
    print(x.shape)

if __name__ == '__main__':
    test_model()