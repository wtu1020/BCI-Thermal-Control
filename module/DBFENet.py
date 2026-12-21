"""DBFENet 单文件模型，对应 AutoTransformerMain.py 的第 6 项 Linformer+DCT+CNN。

仅依赖 torch 和 torch_dct。输入形状为 (batch, 通道数, 1, 采样点数)，输出为未归一化的类别分数。
默认配置使用 6 个通道、420 个采样点和 6 个类别。旧模型的 state_dict 可直接严格加载。

    from DBFENet import DBFENet
    model = DBFENet()
    logits = model(x)
"""

import torch
from torch import nn
import torch.nn.functional as F
import torch_dct as dct

__all__ = ["DBFENet", "DualBranchNetwork"]


# 1. 投影注意力，与 model/AttTransformer/AttTransformer_before.py 保持一致。
def route_args(router, args, depth):
    routed_args = [(dict(), dict()) for _ in range(depth)]
    matched_keys = [key for key in args.keys() if key in router]

    for key in matched_keys:
        val = args[key]
        for depth, ((f_args, g_args), routes) in enumerate(zip(routed_args, router[key])):
            new_f_args, new_g_args = map(lambda route: ({key: val} if route else {}), routes)
            routed_args[depth] = ({**f_args, **new_f_args}, {**g_args, **new_g_args})
    return routed_args


def layer_drop(layers, prob):
    to_drop = torch.empty(len(layers)).uniform_(0, 1) < prob
    blocks = [block for block, drop in zip(layers, to_drop) if not drop]
    blocks = layers[:1] if len(blocks) == 0 else blocks
    return blocks


class SequentialSequence(nn.Module):
    def __init__(self, layers, args_route={}, layer_dropout=0.0):
        super().__init__()
        assert all(
            len(route) == len(layers) for route in args_route.values()
        ), "each argument route map must have the same depth as the number of sequential layers"
        self.layers = layers
        self.args_route = args_route
        self.layer_dropout = layer_dropout
        self.residual_scales = nn.Parameter(torch.ones(len(layers)))  # 增加可学习的α参数

    def forward(self, x, **kwargs):
        args = route_args(self.args_route, kwargs, len(self.layers))
        layers_and_args = list(zip(self.layers, args))

        if self.training and self.layer_dropout > 0:
            layers_and_args = layer_drop(layers_and_args, self.layer_dropout)

        for idx, ((f, g), (f_args, g_args)) in enumerate(layers_and_args):
            x = x + self.residual_scales[idx] * f(x, **f_args)  # 添加可学习权重
            x = x + g(x, **g_args)
        return x


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.norm(x)
        return self.fn(x)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        self.layer_scale = nn.Parameter(torch.ones(dim) * 0.1)  # LayerScale 初始化为0.1
        activation = nn.GELU

        self.w1 = nn.Linear(dim, dim * mult)
        self.act = activation()
        self.dropout = nn.Dropout(dropout)
        self.w2 = nn.Linear(dim * mult, dim)

    def forward(self, x, **kwargs):
        x = self.w1(x)
        x = self.act(x)

        x = self.dropout(x)
        x = self.w2(x)

        return self.layer_scale * x


class SelfAttention(nn.Module):
    def __init__(self, dim, seq_len, k=256, heads=8, dropout=0.0, head_dropout=0.1):
        super().__init__()
        assert (dim % heads) == 0, "dimension must be divisible by the number of heads"

        self.seq_len = seq_len
        self.k = k
        self.head_dropout = head_dropout

        self.heads = heads

        dim_head = dim // heads
        self.dim_head = dim_head

        self.to_q = nn.Linear(dim, dim_head * heads, bias=False)

        kv_dim = dim_head * heads
        self.to_k = nn.Linear(dim, kv_dim, bias=False)
        self.proj_k = nn.Parameter(torch.randn(seq_len, k))
        nn.init.xavier_uniform_(self.proj_k)

        self.to_v = nn.Linear(dim, kv_dim, bias=False)
        self.proj_v = nn.Parameter(torch.randn(seq_len, k))
        nn.init.xavier_uniform_(self.proj_v)

        self.dropout = nn.Dropout(dropout)
        self.to_out = nn.Linear(dim_head * heads, dim)

    def forward(self, x, context=None, **kwargs):
        b, n, d, d_h, h, k = *x.shape, self.dim_head, self.heads, self.k

        kv_len = n if context is None else context.shape[1]
        assert (
            kv_len <= self.seq_len
        ), f"the sequence length of the key / values must be {self.seq_len} - {kv_len} given"

        queries = self.to_q(x)

        proj_seq_len = lambda args: torch.einsum("bnd,nk->bkd", *args)

        kv_input = x if context is None else context

        keys = self.to_k(kv_input)
        values = self.to_v(kv_input)

        kv_projs = self.proj_k, self.proj_v

        # allow for variable sequence lengths (less than maximum sequence length) by slicing projections

        if kv_len < self.seq_len:
            kv_projs = map(lambda t: t[:kv_len], kv_projs)

        # project keys and values along the sequence length dimension to k

        keys, values = map(proj_seq_len, zip((keys, values), kv_projs))

        # 将多头维度放在批次维度之后

        queries = queries.reshape(b, n, h, -1).transpose(1, 2)

        merge_key_values = (
            lambda t: t.reshape(b, k, -1, d_h).transpose(1, 2).expand(-1, h, -1, -1)
        )
        keys, values = map(merge_key_values, (keys, values))

        # 训练时随机屏蔽注意力头
        if self.training and self.head_dropout > 0:
            head_mask = (torch.rand(h, device=x.device) > self.head_dropout).float()
            # [h] -> [1,h,1,1]便于广播
            head_mask = head_mask.reshape(1, h, 1, 1)
        else:
            head_mask = torch.ones((1, h, 1, 1), device=x.device)

        # attention
        dots = torch.einsum("bhnd,bhkd->bhnk", queries, keys) * (d_h**-0.5)
        attn = dots.softmax(dim=-1)
        attn = self.dropout(attn)

        # 同一批次共用注意力头掩码
        attn = attn * head_mask

        out = torch.einsum("bhnk,bhkd->bhnd", attn, values)
        out = out.transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)


class AttTransformer(nn.Module):
    def __init__(self, dim, seq_len, depth, k=256, heads=8, dropout=0.0):
        super().__init__()
        layers = nn.ModuleList([])
        for _ in range(depth):
            attn = SelfAttention(dim, seq_len, k=k, heads=heads, dropout=dropout)
            ff = FeedForward(dim, dropout=dropout)

            layers.append(nn.ModuleList([PreNorm(dim, attn), PreNorm(dim, ff)]))

        self.net = SequentialSequence(layers)

    def forward(self, x):
        return self.net(x)


# 2. Transformer 分支。沿用原实现，先做通道嵌入，再在最后一维做 DCT 和能量归一化。
class TransformerMain(nn.Module):
    def __init__(
        self,
        hidden_dim,
        num_channels,
        num_classes,
        num_layers,
        num_heads,
        seq_len,
        dct_enabled=True,
    ):
        super(TransformerMain, self).__init__()
        self.embedding = nn.Linear(num_channels, hidden_dim)
        self.dct_enabled = dct_enabled
        self.transformer = AttTransformer(
            dim=hidden_dim,
            seq_len=seq_len,
            depth=num_layers,
            heads=num_heads,
            k=256,  # 低秩近似的维度
            dropout=0.2,
        )

        self.flatten = nn.Flatten()
        self.fc = nn.Linear(hidden_dim * seq_len, num_classes)

    def dct_transform(self, x):
        """使用 torch_dct 进行批量 DCT 变换"""
        x_dct = dct.dct(x, norm="ortho")
        x_energy = torch.sqrt(torch.sum(x_dct**2, dim=-1, keepdim=True))  # 计算能量
        x_dct = x_dct / (x_energy + 1e-8)  # 进行归一化
        return x_dct

    def forward(self, x):
        x = self.embedding(x.squeeze(2).permute(0, 2, 1))  # 调整维度顺序以适应Transformer模型
        if self.dct_enabled:
            x = self.dct_transform(x)

        x = self.transformer(x)

        x = self.flatten(x)
        x = self.fc(x)
        return x


# 3. 时域卷积分支。保留原先注册的第四层和分类头以兼容旧权重及初始化顺序。
CONV1_CHS = 32
CONV2_CHS = 64
CONV3_CHS = 128
CONV4_CHS = 128


class SimpleCNN(nn.Module):
    def __init__(self, num_channels, num_classes, seq_len, dropout=0.3, Classify=True):
        super(SimpleCNN, self).__init__()

        self.Classify = Classify

        # STCB
        self.conv1 = nn.Conv2d(num_channels, CONV1_CHS, kernel_size=(1, 8), padding=(0, 4))
        self.bn1 = nn.BatchNorm2d(CONV1_CHS)
        self.dropout1 = nn.Dropout(dropout)

        # STCB
        self.conv2 = nn.Conv2d(CONV1_CHS, CONV2_CHS, kernel_size=(1, 16), padding=(0, 8))
        self.bn2 = nn.BatchNorm2d(CONV2_CHS)
        self.dropout2 = nn.Dropout(dropout)

        # STCB
        self.conv3 = nn.Conv2d(CONV2_CHS, CONV3_CHS, kernel_size=(1, 32), padding=(0, 16))
        self.bn3 = nn.BatchNorm2d(CONV3_CHS)
        self.dropout3 = nn.Dropout(dropout)

        self.conv4 = nn.Conv2d(CONV3_CHS, CONV4_CHS, kernel_size=(1, 32), padding=(0, 16))
        self.bn4 = nn.BatchNorm2d(CONV4_CHS)
        self.dropout4 = nn.Dropout(dropout)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * (seq_len + 3), 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.elu(self.bn1(self.conv1(x)))
        x = self.dropout1(x)

        x = F.elu(self.bn2(self.conv2(x)))
        x = self.dropout2(x)

        x = F.elu(self.bn3(self.conv3(x)))
        x = self.dropout3(x)

        x = self.flatten(x)
        x = F.elu(self.fc1(x))
        if self.Classify == True:
            x = self.fc2(x)
        return x


# 4. 双分支融合及分类。
class DBFENet(nn.Module):
    """两个 128 维分支分别归一化，拼接后映射到类别分数。"""

    def __init__(
        self,
        num_channels=6,
        num_classes=6,
        hidden_dim=128,
        num_layers=2,
        num_heads=4,
        seq_len=420,
        dct_enabled=True,
    ):
        super(DBFENet, self).__init__()
        self.norm_cnn = nn.BatchNorm1d(128)
        self.norm_transformer = nn.BatchNorm1d(128)

        self.cnn_branch = SimpleCNN(num_channels, num_classes, seq_len, Classify=False)
        self.transformer_branch = TransformerMain(
            hidden_dim,
            num_channels,
            128,
            num_layers,
            num_heads,
            seq_len,
            dct_enabled=dct_enabled,
        )
        self.fc_combined = nn.Linear(128, num_classes)

        # 将拼接后的 256 维特征映射到 128 维。
        self.fusion_fc = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 128))

    def forward(self, x):

        cnn_out = self.cnn_branch(x)
        transformer_out = self.transformer_branch(x)
        cnn_out = self.norm_cnn(cnn_out)
        transformer_out = self.norm_transformer(transformer_out)

        combined = torch.cat((cnn_out, transformer_out), dim=1)
        out = self.fusion_fc(combined)

        out = self.fc_combined(out)
        return out


# 兼容旧训练代码使用的类名。
DualBranchNetwork = DBFENet
