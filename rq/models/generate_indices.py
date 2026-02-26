import collections  # 统计重复次数等
import json  # 将索引写出为 .json
import logging  # 若需要，可扩展日志记录（当前未显式使用）

import numpy as np  # 数组与向量化操作
import torch  # 模型与张量
from time import time  # 可能用于扩展计时（当前未显式使用）
from torch import optim  # 这里未使用，保留是为了兼容可能的训练脚本
from tqdm import tqdm  # 进度条

from torch.utils.data import DataLoader  # 批量加载 EmbDataset

from datasets import EmbDataset  # 嵌入数据集封装
from models.rqvae import RQVAE  # 训练好的 RQVAE 模型

import os  # 路径与文件操作


def check_collision(all_indices_str):
    """
    检查是否仍存在 SID 冲突：
      all_indices_str: 所有 item 的 SID 字符串列表
      返回：True 表示无冲突（全部唯一），False 表示仍有冲突。
    """
    tot_item = len(all_indices_str)  # item 总数
    tot_indice = len(set(all_indices_str.tolist()))  # 不同 SID 串的数量
    return tot_item == tot_indice


def get_indices_count(all_indices_str):
    """
    统计每种 SID 串出现的次数，用于分析最大冲突规模。
    """
    indices_count = collections.defaultdict(int)
    for index in all_indices_str:
        indices_count[index] += 1
    return indices_count


def get_collision_item(all_indices_str):
    """
    找出所有存在冲突的 item 组：
      - 输入：all_indices_str（每个 item 的 SID 串）
      - 输出：collision_item_groups（列表，每个元素是一个有相同 SID 的 item 索引列表）
    """
    index2id = {}
    for i, index in enumerate(all_indices_str):
        if index not in index2id:
            index2id[index] = []
        index2id[index].append(i)  # 将该 item id 挂到对应 SID 下

    collision_item_groups = []

    for index in index2id:
        # 出现次数 > 1 的 SID 对应一组冲突 items
        if len(index2id[index]) > 1:
            collision_item_groups.append(index2id[index])

    return collision_item_groups


# ====== 下面是脚本主体部分，用于离线生成 SID 索引 ======

dataset = "Office_Products"  # 当前处理的数据集名称
ckpt_path = ""  # 训练好的 RQVAE 模型 ckpt 路径（需用户填入）
output_dir = f"../data/{dataset}/"  # 输出目录
output_file = f"{dataset}.index.json"  # 输出文件名
output_file = os.path.join(output_dir, output_file)  # 完整输出路径
device = torch.device("cuda:0")  # 默认使用第一块 GPU

# 加载 RQVAE 的 checkpoint（包含超参数 args 与 state_dict）
ckpt = torch.load(ckpt_path, map_location=torch.device('cpu'))
args = ckpt["args"]
state_dict = ckpt["state_dict"]


# 构造嵌入数据集：每个样本是一条原始连续 embedding
data = EmbDataset(args.data_path)

# 根据 checkpoint 中的配置重建模型结构
model = RQVAE(
    in_dim=data.dim,
    num_emb_list=args.num_emb_list,
    e_dim=args.e_dim,
    layers=args.layers,
    dropout_prob=args.dropout_prob,
    bn=args.bn,
    loss_type=args.loss_type,
    quant_loss_weight=args.quant_loss_weight,
    kmeans_init=args.kmeans_init,
    kmeans_iters=args.kmeans_iters,
    sk_epsilons=args.sk_epsilons,
    sk_iters=args.sk_iters,
)

# 加载权重并切换到 eval 模式
model.load_state_dict(state_dict)
model = model.to(device)
model.eval()
print(model)

# DataLoader 用于按 batch 生成 embedding（此处不打乱顺序以保持 item 顺序）
data_loader = DataLoader(
    data,
    num_workers=args.num_workers,
    batch_size=64,
    shuffle=False,
    pin_memory=True
)

all_indices = []      # 保存每个 item 的多级 SID 列表（如 ["<a_1>", "<b_2>", ...]）
all_indices_str = []  # 保存其字符串形式，用于碰撞检测
# 每一层 codebook 对应一个前缀，便于区分层级（a/b/c/d/e）
prefix = ["<a_{}>", "<b_{}>", "<c_{}>", "<d_{}>", "<e_{}>"]

# ====== 第一步：先用 use_sk=False（硬分配）生成一次 SID ======
for d in tqdm(data_loader):
    d = d.to(device)
    # 得到每个样本在每一层的 code 索引，形状 [B, num_levels]
    indices = model.get_indices(d, use_sk=False)
    indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
    for index in indices:
        code = []
        # 为每一层添加不同前缀并格式化为字符串 token
        for i, ind in enumerate(index):
            code.append(prefix[i].format(int(ind)))

        all_indices.append(code)
        all_indices_str.append(str(code))
    # 若只想调试一小部分样本，可在此处 break（当前注释掉）

all_indices = np.array(all_indices)
all_indices_str = np.array(all_indices_str)

# ====== 第二步：逐层调节 Sinkhorn，缓解 SID 冲突 ======

# 先关闭除最后一层外所有 VQ 的 Sinkhorn（直接使用最近邻）
for vq in model.rq.vq_layers[:-1]:
    vq.sk_epsilon = 0.0
# 若最后一层 epsilon 尚未设置，则设一个缺省值
if model.rq.vq_layers[-1].sk_epsilon == 0.0:
    model.rq.vq_layers[-1].sk_epsilon = 0.003

tt = 0  # 记录迭代次数
# 备注：数据中常有“重复物品”，这些本身可以共享 SID，因此后续不再强制区分
while True:
    # 若已达到最大迭代次数，或已经没有 SID 冲突，则退出
    if tt >= 20 or check_collision(all_indices_str):
        break

    # 找出所有冲突组，每一组是一批具有相同 SID 的 item 索引
    collision_item_groups = get_collision_item(all_indices_str)
    print(collision_item_groups)
    print(len(collision_item_groups))

    # 对每一组冲突 items，重新在 use_sk=True（有 Sinkhorn 约束）下生成 SID
    for collision_items in collision_item_groups:
        d = data[collision_items].to(device)

        indices = model.get_indices(d, use_sk=True)
        indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
        for item, index in zip(collision_items, indices):
            code = []
            for i, ind in enumerate(index):
                code.append(prefix[i].format(int(ind)))

            # 用新的 SID 覆盖原来的结果
            all_indices[item] = code
            all_indices_str[item] = str(code)
    tt += 1


print("All indices number: ", len(all_indices))
print("Max number of conflicts: ", max(get_indices_count(all_indices_str).values()))

tot_item = len(all_indices_str)
tot_indice = len(set(all_indices_str.tolist()))
print("Collision Rate", (tot_item - tot_indice) / tot_item)

# 将结果整理成字典：item_id -> [sid_token_1, sid_token_2, ...]
all_indices_dict = {}
for item, indices in enumerate(all_indices.tolist()):
    all_indices_dict[item] = list(indices)

# 写出为 {dataset}.index.json，供后续 convert_dataset / 训练使用
with open(output_file, 'w') as fp:
    json.dump(all_indices_dict, fp)
