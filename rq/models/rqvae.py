import numpy as np  # 这里主要用于与其他组件保持接口一致（当前文件未直接使用）
import torch  # 张量与设备管理
from torch import nn  # 神经网络基础模块
from torch.nn import functional as F  # 常见损失与激活函数

from .layers import MLPLayers  # 多层感知机编码器/解码器
from .rq import ResidualVectorQuantizer  # 残差向量量化器


class RQVAE(nn.Module):
    """
    Residual Quantized VAE (RQVAE)
    --------------------------------
    结构：
      输入 x (in_dim) → Encoder(MLP) → e (e_dim)
      e → ResidualVectorQuantizer → x_q（量化后的表示）、rq_loss、indices
      x_q → Decoder(MLP) → out（重构向量）

    用于：
      - 将连续嵌入向量离散化为多级 code（indices）
      - 同时学习一个可重构的自编码器，以保证量化后的表示不丢失太多信息
    """

    def __init__(self,
                 in_dim=768,              # 输入维度（例如 PLM 的 embedding 维度）
                 # num_emb_list=[256,256,256,256],
                 num_emb_list=None,       # 每一层 VQ 的 codebook 大小列表
                 e_dim=64,                # 编码后的隐变量维度
                 # layers=[512,256,128],
                 layers=None,             # 编码器/解码器 MLP 的中间层结构
                 dropout_prob=0.0,        # MLP 内部 dropout 概率
                 bn=False,                # 是否在 MLP 中使用 BatchNorm
                 loss_type="mse",         # 重构损失类型：'mse' 或 'l1'
                 quant_loss_weight=1.0,   # 量化损失在总损失中的权重
                 beta=0.25,               # VQ 中 commitment loss 的权重
                 kmeans_init=False,       # 是否用 k-means 初始化 codebook
                 kmeans_iters=100,        # k-means 迭代次数
                 # sk_epsilons=[0,0,0.003,0.01]],
                 sk_epsilons=None,        # 每层 VQ 对应的 Sinkhorn 温度
                 sk_iters=100,            # Sinkhorn 迭代次数
        ):
        super(RQVAE, self).__init__()

        # 基本超参数记录
        self.in_dim = in_dim
        self.num_emb_list = num_emb_list
        self.e_dim = e_dim

        self.layers = layers
        self.dropout_prob = dropout_prob
        self.bn = bn
        self.loss_type = loss_type
        self.quant_loss_weight=quant_loss_weight
        self.beta = beta
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilons = sk_epsilons
        self.sk_iters = sk_iters

        # Encoder 结构：in_dim -> ... -> e_dim
        self.encode_layer_dims = [self.in_dim] + self.layers + [self.e_dim]
        self.encoder = MLPLayers(
            layers=self.encode_layer_dims,
            dropout=self.dropout_prob,
            bn=self.bn
        )

        # 残差向量量化器：多级 codebook 对 e 进行量化
        self.rq = ResidualVectorQuantizer(
            num_emb_list,
            e_dim,
            beta=self.beta,
            kmeans_init=self.kmeans_init,
            kmeans_iters=self.kmeans_iters,
            sk_epsilons=self.sk_epsilons,
            sk_iters=self.sk_iters,
        )

        # Decoder 结构：e_dim -> ... -> in_dim，与 encoder 对称
        self.decode_layer_dims = self.encode_layer_dims[::-1]
        self.decoder = MLPLayers(
            layers=self.decode_layer_dims,
            dropout=self.dropout_prob,
            bn=self.bn
        )

    def forward(self, x, use_sk=True):
        """
        前向过程：
          1. x → encoder 得到 连续隐变量 e
          2. e → RQ 得到 量化后的 x_q、量化损失 rq_loss、离散 code indices
          3. x_q → decoder 重构出 out
        """
        x = self.encoder(x)  # [B, in_dim] -> [B, e_dim]
        x_q, rq_loss, indices = self.rq(x, use_sk=use_sk)  # 量化
        out = self.decoder(x_q)  # [B, e_dim] -> [B, in_dim]

        return out, rq_loss, indices

    @torch.no_grad()
    def get_indices(self, xs, use_sk=False):
        """
        仅获取量化 code 的索引（不需要重构输出），用于离线生成 SID。
        """
        x_e = self.encoder(xs)  # 连续隐变量
        _, _, indices = self.rq(x_e, use_sk=use_sk)
        return indices

    def compute_loss(self, out, quant_loss, xs=None):
        """
        计算总损失：
          total = recon_loss(x, out) + quant_loss_weight * quant_loss
        recon_loss 可选 MSE 或 L1。
        """

        if self.loss_type == 'mse':
            loss_recon = F.mse_loss(out, xs, reduction='mean')
        elif self.loss_type == 'l1':
            loss_recon = F.l1_loss(out, xs, reduction='mean')
        else:
            raise ValueError('incompatible loss type')

        loss_total = loss_recon + self.quant_loss_weight * quant_loss

        return loss_total, loss_recon