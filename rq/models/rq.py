import torch  # 张量运算
import torch.nn as nn  # 神经网络模块

from .vq import VectorQuantizer  # 单层向量量化器


class ResidualVectorQuantizer(nn.Module):
    """ 
    Residual Vector Quantizer (残差向量量化器)
    -----------------------------------------
    参考：
      - SoundStream: An End-to-End Neural Audio Codec
        https://arxiv.org/pdf/2107.03312.pdf

    思路：
      给定连续向量 x，依次应用多层 VectorQuantizer：
        residual_0 = x
        第 1 层：vq_1(residual_0) → x_res_1，残差 residual_1 = residual_0 - x_res_1
        第 2 层：vq_2(residual_1) → x_res_2，残差 residual_2 = residual_1 - x_res_2
        ...
      最终量化向量 x_q = Σ_l x_res_l，indices 为每层的 code index 堆叠结果。
    """

    def __init__(self, n_e_list, e_dim, sk_epsilons, beta = 0.25,
                 kmeans_init = False, kmeans_iters = 100, sk_iters=100,):
        """
        参数：
          - n_e_list: 每一层 VQ 的 codebook 大小列表，例如 [256, 256, 256, 256]
          - e_dim: 每个 code 向量的维度
          - sk_epsilons: 每层 Sinkhorn 的 epsilon 参数列表
          - beta: commitment loss 权重
          - kmeans_init: 是否使用 k-means 初始化 codebook
          - kmeans_iters: k-means 迭代轮数
          - sk_iters: Sinkhorn 迭代轮数
        """
        super().__init__()
        self.n_e_list = n_e_list  # 每层 codebook 大小
        self.e_dim = e_dim  # 嵌入维度
        self.num_quantizers = len(n_e_list)  # VQ 层数
        self.beta = beta
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilons = sk_epsilons
        self.sk_iters = sk_iters

        # 为每一层构造一个 VectorQuantizer，配上对应的 sk_epsilon
        self.vq_layers = nn.ModuleList([
            VectorQuantizer(
                n_e,
                e_dim,
                beta=self.beta,
                kmeans_init=self.kmeans_init,
                kmeans_iters=self.kmeans_iters,
                sk_epsilon=sk_epsilon,
                sk_iters=sk_iters
            )
            for n_e, sk_epsilon in zip(n_e_list, sk_epsilons)
        ])

    def get_codebook(self):
        """
        返回所有层的 codebook 堆叠结果，形状 [num_levels, n_e, e_dim]。
        """
        all_codebook = []
        for quantizer in self.vq_layers:
            codebook = quantizer.get_codebook()
            all_codebook.append(codebook)
        return torch.stack(all_codebook)

    def forward(self, x, use_sk=True):
        """
        前向过程：
          输入：x [B, e_dim]
          输出：
            - x_q: 量化后的向量（多级重构和）
            - mean_losses: 各层 VQ 损失的平均值
            - all_indices: 每个样本在各层的 code index，形状 [B, num_levels]
        """
        all_losses = []   # 记录每层的 VQ 损失
        all_indices = []  # 记录每层的 code index

        x_q = 0           # 累积重构向量，从 0 开始
        residual = x      # 初始残差为原始输入

        for quantizer in self.vq_layers:
            # 对当前残差做量化，得到本层的重构 x_res、损失 loss 和索引 indices
            x_res, loss, indices = quantizer(residual, use_sk=use_sk)
            # 更新残差：减去本层重构
            residual = residual - x_res
            # 累加本层重构，形成总量化向量
            x_q = x_q + x_res

            all_losses.append(loss)
            all_indices.append(indices)

        # 将各层损失堆叠后取平均，得到整体量化损失
        mean_losses = torch.stack(all_losses, dim=0).mean()
        # 将各层 index 在最后一维堆叠，得到 [B, num_levels]
        all_indices = torch.stack(all_indices, dim=-1)

        return x_q, mean_losses, all_indices