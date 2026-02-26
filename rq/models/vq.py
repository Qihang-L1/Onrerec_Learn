import torch  # 张量与线性代数
import torch.nn as nn  # 神经网络模块
import torch.nn.functional as F  # 损失函数等
from .layers import kmeans, sinkhorn_algorithm  # KMeans 初始化与 Sinkhorn 分配


class VectorQuantizer(nn.Module):
    """
    单层向量量化器（VQ）
    -------------------
    给定连续隐变量 x，学习一个 codebook（embedding），
    将 x 映射为最近的 code 向量 z_q，同时计算 VQ 损失。
    """

    def __init__(self, n_e, e_dim,
                 beta = 0.25, kmeans_init = False, kmeans_iters = 10,
                 sk_epsilon=0.003, sk_iters=100,):
        """
        参数：
          - n_e: codebook 中嵌入向量个数（码本大小）
          - e_dim: 每个嵌入向量的维度
          - beta: commitment_loss 的权重
          - kmeans_init: 是否在训练早期用 k-means 初始化 codebook
          - kmeans_iters: k-means 迭代次数
          - sk_epsilon: Sinkhorn 算法的温度参数，>0 时启用约束分配
          - sk_iters: Sinkhorn 迭代轮数
        """
        super().__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.beta = beta
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilon = sk_epsilon
        self.sk_iters = sk_iters

        # VQ codebook：形状 [n_e, e_dim]
        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        if not kmeans_init:
            # 直接随机初始化并标记为“已初始化”
            self.initted = True
            self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)
        else:
            # 使用 k-means 时，先全部置零，并等待首轮 init_emb
            self.initted = False
            self.embedding.weight.data.zero_()

    def get_codebook(self):
        """
        返回当前的 codebook（Embedding 权重）。
        """
        return self.embedding.weight

    def get_codebook_entry(self, indices, shape=None):
        """
        根据索引获取 codebook 中的向量条目，并可选 reshape 为指定形状。
        """
        # 先查表得到离散 code 对应的向量
        z_q = self.embedding(indices)
        if shape is not None:
            z_q = z_q.view(shape)

        return z_q

    def init_emb(self, data):
        """
        使用 k-means 对 embedding 做一次初始化，使 codebook 更贴近数据分布。
        data: [N, e_dim] 的样本张量。
        """

        centers = kmeans(
            data,
            self.n_e,
            self.kmeans_iters,
        )

        self.embedding.weight.data.copy_(centers)
        self.initted = True

    @staticmethod
    def center_distance_for_constraint(distances):
        """
        对距离进行中心化与缩放，使其数值范围较稳定，有利于 Sinkhorn。
        输入：
          - distances: [B, K] 距离矩阵
        """
        # distances: B, K
        max_distance = distances.max()
        min_distance = distances.min()

        # 中心点与振幅（确保 > 0）
        middle = (max_distance + min_distance) / 2
        amplitude = max_distance - middle + 1e-5
        assert amplitude > 0
        # 将距离线性映射到 [-1, 1] 左右的范围
        centered_distances = (distances - middle) / amplitude
        return centered_distances

    def forward(self, x, use_sk=True):
        """
        前向量化：
          输入：
            - x: [..., e_dim] 连续隐变量
          输出：
            - x_q: 量化后的隐变量，形状与 x 一致
            - loss: VQ 损失（codebook_loss + beta * commitment_loss）
            - indices: 各位置选择的 code index，形状为 x.shape[:-1]
        """
        # Flatten input 到 [N, e_dim] 便于做矩阵运算
        latent = x.view(-1, self.e_dim)

        # 若开启 k-means 初始化且尚未初始化，则在训练过程中用首批数据初始化
        if not self.initted and self.training:
            self.init_emb(latent)

        # 计算 latent 与每个 code 向量的 L2 距离：
        #  d_ij = ||z_i||^2 + ||e_j||^2 - 2 z_i·e_j
        d = torch.sum(latent**2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight**2, dim=1, keepdim=True).t() - \
            2 * torch.matmul(latent, self.embedding.weight.t())

        if not use_sk or self.sk_epsilon <= 0:
            # 直接选取最近的 code（最小距离）
            indices = torch.argmin(d, dim=-1)
        else:
            # 使用 Sinkhorn 算法在约束条件下做“软分配”
            d = self.center_distance_for_constraint(d)
            d = d.double()
            Q = sinkhorn_algorithm(d, self.sk_epsilon, self.sk_iters)

            if torch.isnan(Q).any() or torch.isinf(Q).any():
                print(f"Sinkhorn Algorithm returns nan/inf values.")
            # 将分配矩阵 Q 转为 index：每个样本取概率最大的 code
            indices = torch.argmax(Q, dim=-1)

        # 查表得到量化后的向量，并恢复为与 x 相同形状
        x_q = self.embedding(indices).view(x.shape)

        # ====== 计算 VQ 损失 ======
        # commitment_loss 约束 encoder 输出靠近 embedding（对 encoder 更新）
        commitment_loss = F.mse_loss(x_q.detach(), x)
        # codebook_loss 约束 embedding 靠近 encoder 输出（对 codebook 更新）
        codebook_loss = F.mse_loss(x_q, x.detach())
        loss = codebook_loss + self.beta * commitment_loss

        # 通过 “直通梯度” 技巧保持对 x 的梯度：前向用量化后的 x_q，反向时梯度直接回传给 x
        x_q = x + (x_q - x).detach()

        # indices 形状调整为去掉最后一维（特征维）
        indices = indices.view(x.shape[:-1])

        return x_q, loss, indices

