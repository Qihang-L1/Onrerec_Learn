import argparse  # 解析命令行参数
import collections  # 这里暂时未使用，保留以兼容可能的扩展
import json  # 处理 JSON 数据（间接通过 utils 中的函数使用）
import os  # 路径拼接、文件保存
import random  # 词丢弃时的随机数
import torch  # 深度学习张量与计算
from tqdm import tqdm  # 进度条
import numpy as np  # 数值计算与向量保存
from utils import *  # 工具函数，如 load_json、clean_text 等
from transformers import AutoTokenizer, AutoModel  # 加载 PLM 的分词器和模型
from accelerate import Accelerator  # 多卡 / 分布式加速器
from accelerate.utils import gather_object  # 跨进程收集 Python 对象

def load_data(args):
    """
    从指定根目录下加载 {dataset}.item.json，得到 item_id -> 特征字典 的映射。
    """
    if args.root:
        print("args.root: ", args.root)  # 打印当前数据根目录，便于调试
    # 构造物品特征文件路径，如 root/Industrial_and_Scientific.item.json
    item2feature_path = os.path.join(args.root, f'{args.dataset}.item.json')
    # 使用 utils 中的 load_json 读取到内存
    item2feature = load_json(item2feature_path)
    return item2feature  # 返回 {item_id: {title:..., description:...}} 结构

def generate_text(item2feature, features):
    """
    将每个 item 的多字段特征（如 title / description）拼成一条文本，用于送入 PLM。
    返回列表 [(item_id, text), ...]。
    """
    item_text_list = []  # 收集 (item_id, 拼接后的文本)
    for item in item2feature:
        data = item2feature[item]  # 当前 item 的元数据字典
        text = []  # 当前 item 的所有文本片段
        for meta_key in features:  # 例如 ['title', 'description']
            if meta_key in data:  # 如果该字段存在
                meta_value = clean_text(data[meta_key])  # 文本清洗（去除特殊符号等）
                cleaned = meta_value.strip()  # 去首尾空白
                if cleaned != "":  # 非空才保留
                    text.append(cleaned)

        if len(text) == 0:
            # 若所有指定字段都缺失或为空，则用占位符，避免空文本导致编码崩溃
            text = ["unknown item"]
        
        # item 通常是字符串形式的 id，这里尝试转成 int，便于后续排序
        try:
            item_id = int(item)
        except:
            # 若无法转为 int（例如包含非数字），则保持原样
            item_id = item
            
        # 将所有片段用空格连接成一句完整文本
        item_text_list.append((item_id, " ".join(text)))

    return item_text_list

def preprocess_text(args):
    """
    文本预处理入口：加载 item 特征，并将 title + description 拼成文本。
    """
    print('Process text data: ')
    print('Dataset: ', args.dataset)  # 打印当前处理的数据集名称
    item2feature = load_data(args)  # 读取 {dataset}.item.json
    # 默认使用 title 和 description 两个字段生成文本
    item_text_list = generate_text(item2feature, ['title', 'description'])
    return item_text_list

def generate_item_embedding(args, item_text_list, tokenizer, model, accelerator, word_drop_ratio=-1):
    """
    使用给定的 PLM 对每个 item 文本编码，生成 item 向量并保存为 .npy 文件。
    通过 accelerate 在多进程/多 GPU 上并行处理。
    """
    # 将 [(item_id, text), ...] 解包为两个元组
    all_ids, all_texts = zip(*item_text_list)
    
    total_items = len(all_texts)  # item 总数
    
    # 多进程信息：进程总数与当前进程索引
    num_processes = accelerator.num_processes
    process_index = accelerator.process_index
    
    # 为每个进程切分一个连续的子区间
    chunk_size = int(np.ceil(total_items / num_processes))
    start_idx = process_index * chunk_size
    end_idx = min(start_idx + chunk_size, total_items)
    
    # 当前进程负责的 item id 与文本切片
    local_ids = all_ids[start_idx:end_idx]
    local_texts = all_texts[start_idx:end_idx]

    if accelerator.is_main_process:
        print(f"Total items: {total_items}")
        print(f"Start generating embeddings with {num_processes} processes...")

    local_results = []  # 当前进程内生成的 (item_id, embedding) 列表
    batch_size = 1024  # 文本 batch 大小
    
    # 每个进程各自维护一个进度条；非 local main 进程关闭显示
    pbar = tqdm(total=len(local_texts), desc=f"Proc {process_index}", disable=not accelerator.is_local_main_process)

    # 右侧补齐以适配常见 PLM
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        # 若模型没有定义 pad_token，则复用 eos_token 作为 pad token
        tokenizer.pad_token = tokenizer.eos_token

    # 推理阶段不需要梯度，降低显存开销
    with torch.no_grad():
        for i in range(0, len(local_texts), batch_size):
            # 当前 batch 的文本和 id
            batch_texts = list(local_texts[i : i + batch_size])
            batch_ids = local_ids[i : i + batch_size]

            # 批级别的随机词丢弃，用于数据增强（可选）
            if word_drop_ratio > 0:
                processed_batch = []
                for text in batch_texts:
                    sent = text.split(' ')  # 简单按空格分词
                    # 以 word_drop_ratio 的概率丢弃每个词
                    new_sent = [wd for wd in sent if random.random() > word_drop_ratio]
                    processed_batch.append(' '.join(new_sent))
                batch_texts = processed_batch  # 用增强后的句子替换原句

            # 文本批量编码为 token id，限制最大长度并做补齐
            encoded_sentences = tokenizer(
                batch_texts, 
                max_length=args.max_sent_len,
                truncation=True, 
                return_tensors='pt', 
                padding=True
            ).to(accelerator.device)  # 直接搬到当前设备（GPU/CPU）

            input_ids = encoded_sentences.input_ids  # [batch, seq_len]
            attention_mask = encoded_sentences.attention_mask  # [batch, seq_len]

            # 前向计算，获取每个 token 的隐藏表示
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            # ====== 掩码平均池化（mean pooling with mask） ======
            # last_hidden_state 形状: [batch, seq_len, hidden_dim]
            last_hidden = outputs.last_hidden_state
            
            # 将 [batch, seq_len] 的 mask 扩展为 [batch, seq_len, hidden_dim]
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            
            # 只对非 pad 的位置做加权求和
            sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)  # [batch, hidden_dim]
            # 统计每个样本实际参与平均的 token 数，避免除以 0
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)  # [batch, hidden_dim]
            
            # 得到句向量（每个样本一个向量）
            mean_output = sum_embeddings / sum_mask  # [batch, hidden_dim]
            
            # 将结果搬回 CPU 并转为 numpy 便于后续堆叠 & 保存
            mean_output = mean_output.cpu().numpy()

            # 逐个样本绑定 item_id 与向量
            for idx, emb in zip(batch_ids, mean_output):
                local_results.append((idx, emb))

            # 更新进度条
            pbar.update(len(batch_texts))
    
    pbar.close()

    # 等待所有进程完成当前阶段
    accelerator.wait_for_everyone()
    
    # 使用 accelerator.gather_object 收集所有进程的 (id, emb) 结果到主进程
    all_results_flat = gather_object(local_results)

    if accelerator.is_main_process:
        print("Gathering finished. Sorting and saving...")
        
        # 为了保持 item 顺序稳定，按 id 排序
        all_results_flat.sort(key=lambda x: x[0])
        final_embeddings = np.stack([x[1] for x in all_results_flat], axis=0)
        
        print('Final Embeddings shape: ', final_embeddings.shape)
        
        # 输出文件名形如 dataset.emb-qwen-td.npy
        file_path = os.path.join(args.root, f"{args.dataset}.emb-{args.plm_name}-td.npy")
        np.save(file_path, final_embeddings)
        print(f"Saved to {file_path}")

def load_qwen_model(model_path):
    """
    从给定路径加载 Qwen 模型及其分词器。
    """
    print("Loading Qwen Model:", model_path)
    # 使用 trust_remote_code 以支持 Qwen 的自定义代码实现
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_path, 
        trust_remote_code=True,
        torch_dtype=torch.float16,  # 半精度节省显存
        low_cpu_mem_usage=True  # 降低加载时的 CPU 内存占用
    )
    return tokenizer, model

def parse_args():
    """
    命令行参数解析：
      --dataset: 数据集名称，如 Beauty / Sports / Toys
      --root: 数据根目录，包含 {dataset}.item.json
      --plm_name: PLM 名称，仅用于输出文件名中的标记
      --plm_checkpoint: Qwen 模型的实际路径
      --max_sent_len: 文本编码的最大长度
      --word_drop_ratio: 词丢弃比例，>0 时启用数据增强
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='Beauty', help='Beauty / Sports / Toys')
    parser.add_argument('--root', type=str, default="")
    # parser.add_argument('--gpu_id', type=int, default=0)  # 现有代码通过 accelerate 管理设备，不再直接使用 gpu_id
    parser.add_argument('--plm_name', type=str, default='qwen')
    parser.add_argument('--plm_checkpoint', type=str, default='xxx', help='Qwen model path')
    parser.add_argument('--max_sent_len', type=int, default=2048)
    parser.add_argument('--word_drop_ratio', type=float, default=-1, help='word drop ratio')
    return parser.parse_args()


if __name__ == '__main__':
    # 解析命令行参数
    args = parse_args()

    # 初始化 accelerate 的 Accelerator，用于多进程/多 GPU 推理
    accelerator = Accelerator()
    
    if accelerator.is_main_process:
        print(f"Running with {accelerator.num_processes} processes.")

    # 1. 文本预处理：把 item 元数据整理成 (item_id, 文本) 列表
    item_text_list = preprocess_text(args)

    # 2. 加载 Qwen 模型及分词器
    plm_tokenizer, plm_model = load_qwen_model(args.plm_checkpoint)
    
    # 3. 将模型放到加速器对应的设备上，并设置为 eval 模式
    plm_model = plm_model.to(accelerator.device)
    plm_model.eval()

    # 4. 批量生成 item 的语义向量并保存到磁盘
    generate_item_embedding(
        args, 
        item_text_list, 
        plm_tokenizer, 
        plm_model, 
        accelerator, 
        word_drop_ratio=args.word_drop_ratio
    )
