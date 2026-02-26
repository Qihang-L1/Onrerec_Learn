import torch  # 张量运算与自动求导
import torch.nn as nn  # 神经网络模块
from torch.nn.init import xavier_normal_  # Xavier 正态初始化
from sklearn.cluster import KMeans  # sklearn 中的 KMeans 聚类


class MLPLayers(nn.Module):
    """
    通用多层感知机（MLP）模块：
      - layers: 维度列表，如 [in_dim, h1, h2, out_dim]
      - dropout: 每层线性层前的 dropout 概率
      - activation: 激活函数名称（除最后一层外）
      - bn: 是否在中间层加入 BatchNorm1d
    """

    def __init__(
        self, layers, dropout=0.0, activation="relu", bn=False
    ):
        super(MLPLayers, self).__init__()
        self.layers = layers  # 每层维度定义
        self.dropout = dropout  # dropout 概率
        self.activation = activation  # 激活函数名称
        self.use_bn = bn  # 是否使用 BatchNorm

        mlp_modules = []  # 顺序堆叠的子模块列表
        for idx, (input_size, output_size) in enumerate(
            zip(self.layers[:-1], self.layers[1:])
        ):
            # 先做一次 dropout
            mlp_modules.append(nn.Dropout(p=self.dropout))
            # 线性层：input_size -> output_size
            mlp_modules.append(nn.Linear(input_size, output_size))

            # 中间层可以加 BatchNorm，最后一层一般不加
            if self.use_bn and idx != (len(self.layers)-2):
                mlp_modules.append(nn.BatchNorm1d(num_features=output_size))

            # 激活函数：除最后一层外均加上
            activation_func = activation_layer(self.activation, output_size)
            if activation_func is not None and idx != (len(self.layers)-2):
                mlp_modules.append(activation_func)

        # 使用 nn.Sequential 将所有子模块串联起来
        self.mlp_layers = nn.Sequential(*mlp_modules)
        # 对网络中的线性层做权重初始化
        self.apply(self.init_weights)

    def init_weights(self, module):
        """
        对线性层使用 Xavier 正态初始化，偏置置零。
        """
        if isinstance(module, nn.Linear):
            xavier_normal_(module.weight.data)
            if module.bias is not None:
                module.bias.data.fill_(0.0)

    def forward(self, input_feature):
        """
        前向计算：输入特征经过顺序的 MLP 层。
        """
        return self.mlp_layers(input_feature)


def activation_layer(activation_name="relu", emb_dim=None):
    """
    根据字符串名称或 nn.Module 类型返回对应的激活层实例。
      - None 或 'none'：不使用激活
      - 'relu' / 'tanh' / 'sigmoid' / 'leakyrelu'
    """

    if activation_name is None:
        activation = None
    elif isinstance(activation_name, str):
        # 将名称转为小写统一比较
        if activation_name.lower() == "sigmoid":
            activation = nn.Sigmoid()
        elif activation_name.lower() == "tanh":
            activation = nn.Tanh()
        elif activation_name.lower() == "relu":
            activation = nn.ReLU()
        elif activation_name.lower() == "leakyrelu":
            activation = nn.LeakyReLU()
        elif activation_name.lower() == "none":
            activation = None
        else:
            # 未知字符串时抛出异常，避免静默错误
            raise NotImplementedError(
                f"activation function {activation_name} is not implemented"
            )
    elif issubclass(activation_name, nn.Module):
        # 若直接传入的是子类类型，则实例化
        activation = activation_name()
    else:
        raise NotImplementedError(
            "activation function {} is not implemented".format(activation_name)
        )

    return activation


def kmeans(
    samples,
    num_clusters,
    num_iters = 10,
):
    """
    使用 sklearn 的 KMeans 对样本进行聚类，并返回聚类中心（torch tensor）。
      - samples: [B, dim] 的张量
      - num_clusters: 聚类中心数量
      - num_iters: 最大迭代次数
    """
    # B: 样本数；dim: 特征维度；dtype/device 记录以便之后还原到原设备
    B, dim, dtype, device = samples.shape[0], samples.shape[-1], samples.dtype, samples.device
    # 将张量搬到 CPU 并转为 numpy 以供 sklearn 使用
    x = samples.cpu().detach().numpy()

    # 在 numpy 数组上运行 KMeans
    cluster = KMeans(n_clusters = num_clusters, max_iter = num_iters).fit(x)

    centers = cluster.cluster_centers_  # 得到 [num_clusters, dim] 的中心
    tensor_centers = torch.from_numpy(centers).to(device)  # 转回原设备

    return tensor_centers


@torch.no_grad()
def sinkhorn_algorithm(distances, epsilon, sinkhorn_iterations):
    """
    Sinkhorn-Knopp 算法，将距离矩阵转为接近双随机（行列归一）的分布矩阵 Q。
      - distances: [B, K] 的距离矩阵（越大越远）
      - epsilon: 温度参数，控制软化程度
      - sinkhorn_iterations: Sinkhorn 迭代轮数
    输出 Q 的每列近似表示一个样本在 K 个原型上的概率分布。
    """
    # 先根据负距离做 softmax 之前的 exponent，得到未归一的相似度
    Q = torch.exp(- distances / epsilon)

    B = Q.shape[0]  # 样本数（列归一目标：每列和为 1）
    K = Q.shape[1]  # 原型数（行归一目标：每行和为 1）

    # 先整体归一，避免数值溢出，并得到一个初始双随机矩阵近似
    sum_Q = Q.sum(-1, keepdim=True).sum(-2, keepdim=True)
    Q /= sum_Q

    for it in range(sinkhorn_iterations):

        # 步骤 1：按列归一，使每一列的总和为 1/B
        Q /= torch.sum(Q, dim=1, keepdim=True)
        Q /= B

        # 步骤 2：按行归一，使每一行的总和为 1/K
        Q /= torch.sum(Q, dim=0, keepdim=True)
        Q /= K

    # 最后将列和缩放回 1（而不是 1/B），得到一个列和为 1 的 assignment 矩阵
    Q *= B  # 列和为 1，Q 可视作样本到原型的软分配
    return Q