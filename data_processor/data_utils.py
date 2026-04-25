"""
data_utils.py

描述:   数据预处理工具集。读取 CSV 文件，通过滑动窗口提取 thigh/shank 特征和
       knee_moment 标签，生成并保存训练/测试 PyTorch 张量。
作者:   Minghui Zhang
创建:   2025-03
最后修改: 2026-04-25
"""

import pandas as pd
import numpy as np
import torch
from pathlib import Path

def process_single_csv(csv_path, seq_len=20):
    """
    处理单个 CSV 文件，提取滑动窗口特征和标签。
    返回当前文件提取出的 X_local 和 y_local。
    """
    # 读取 CSV 文件
    df = pd.read_csv(csv_path)
    
    # ==========================================
    # 核心修改点：直接通过列名锁定数据
    # ==========================================
    # 提取 'thigh' 和 'shank' 列作为输入特征，并转换为纯数字矩阵
    features = df[['thigh', 'shank']].values
    
    # 提取 'knee_moment' 列作为预测目标，转换为纯数字数组
    targets = df['knee_moment'].values

    X_local = []
    y_local = []

    # 防止越界，i代表能输出多少个时间窗口
    # 注意这里把原来的 len(data) 改成了 len(features)
    for i in range(len(features) - seq_len + 1):
        X_local.append(features[i : i + seq_len])
        y_local.append(targets[i + seq_len - 1])
        
    return X_local, y_local

def build_dataset_from_directory(root_dir, exclude_subject="A25", seq_len=20):
    """
    遍历整个数据集文件夹，过滤掉指定受试者，将所有数据拼接为一个大型数据集。
    """
    root_path = Path(root_dir)
    all_X = []
    all_y = []
    
    # 使用 rglob 递归查找根目录下所有的 .csv 文件
    csv_files = list(root_path.rglob("*.csv"))
    print(f"[*] 在目录 '{root_dir}' 下共扫描到 {len(csv_files)} 个 CSV 文件。")
    
    valid_files_count = 0
    skipped_files_count = 0
    
    for csv_file in csv_files:
        # 获取该文件所在的直接父文件夹名称 (例如 "datasetA-level_walking-A01")
        parent_folder_name = csv_file.parent.name
        
        # 核心过滤逻辑：如果文件夹名包含我们要剔除的对象，直接跳过
        if exclude_subject in parent_folder_name:
            skipped_files_count += 1
            continue
            
        # 如果是需要保留的数据，调用单个文件处理函数
        X_local, y_local = process_single_csv(csv_file, seq_len)
        
        # 注意这里用的是 extend 而不是 append！
        # extend 会把列表里的元素平铺开塞进总列表，保证最终维度正确
        all_X.extend(X_local)
        all_y.extend(y_local)
        
        valid_files_count += 1
        
    print(f"[*] 提取完毕！处理了 {valid_files_count} 个文件，跳过了 {skipped_files_count} 个包含 '{exclude_subject}' 的文件。")
    
    # 最终将所有拼合好的 Python 列表转换为统一的 PyTorch 张量
    print("[*] 正在将海量数据拼合为 PyTorch Tensor，请稍候...")
    X_tensor = torch.tensor(np.array(all_X), dtype=torch.float32)
    y_tensor = torch.tensor(np.array(all_y), dtype=torch.float32).unsqueeze(1)
    
    return X_tensor, y_tensor

# ==========================================
# 3. 高层调度接口：业务逻辑分发
# ==========================================
def generate_training_tensor(dataset_name, action, seq_len=20, base_dir="original_dataset"):
    """
    根据数据集和动作，自动路由对应的路径和排除规则，并固化保存张量。
    
    参数:
        dataset_name (str): 数据集名称，例如 "datasetA" 或 "datasetB"
        action (str): 动作类别，例如 "level_walking", "stair_ascent", "stair_descent"
        seq_len (int): 时间窗口长度
        base_dir (str): 数据集根目录名称
    """
    # 1. 自动路由：根据数据集匹配排除规则
    if dataset_name == "datasetA":
        exclude_subject = "AB25"
    elif dataset_name == "datasetB":
        exclude_subject = "AB02"
    else:
        raise ValueError(f"未知的数据集: {dataset_name}。目前仅支持 datasetA 或 datasetB")

    # 2. 构造目标文件夹路径 (例如: original_dataset/datasetA/level_walking)
    target_dir = Path(base_dir) / dataset_name / action
    
    if not target_dir.exists():
        raise FileNotFoundError(f"找不到指定的目录: {target_dir}，请检查文件夹结构。")

    print("\n" + "="*50)
    print(f"[*] 任务启动: {dataset_name} | 动作: {action}")
    print(f"[*] 工作路径: {target_dir}")
    print(f"[*] 排除规则: 剔除受试者 {exclude_subject}")
    print("="*50)

    # 3. 调用底层流水线
    X_train, y_train = build_dataset_from_directory(
        root_dir=target_dir,
        exclude_subject=exclude_subject,
        seq_len=seq_len
    )
    
    print(f"[*] 张量维度: X shape: {X_train.shape}, y shape: {y_train.shape}")

    # 4. 自动生成保存文件名并固化张量
    # 动态命名，例如: tensor_datasetA_level_walking.pt
    save_filename = Path("tensor_input")/f"tensor_{dataset_name}__{action}.pt"
    torch.save({"X_data": X_train, "y_label": y_train}, save_filename)
    
    print(f"[*] 恭喜！专属数据包已保存至: {save_filename}\n")
    return save_filename


# ==========================================
# 5. 测试集提取底层：交互式选择
# ==========================================
def build_test_dataset_interactive(root_dir, target_subject, seq_len=20):
    """
    专门查找目标受试者的文件夹，列出所有 CSV 文件，并在终端等待用户选择。
    """
    root_path = Path(root_dir)
    
    # 1. 递归扫描所有 CSV 文件
    all_csv_files = list(root_path.rglob("*.csv"))
    
    # 2. 筛选出仅仅属于目标受试者（例如 A25）的文件
    target_files = []
    for f in all_csv_files:
        if target_subject in f.parent.name:
            target_files.append(f)
            
    if len(target_files) == 0:
        raise ValueError(f"[!] 没有找到属于受试者 '{target_subject}' 的 CSV 文件！请检查目录。")

    # 3. 在终端打印出带编号的文件列表
    print(f"\n[*] 发现目标受试者 {target_subject} 的以下测试数据：")
    for idx, f in enumerate(target_files):
        # 打印格式： [0] trial_01.csv (位于: datasetA-level_walking-A25)
        print(f"    [{idx}] {f.name}  (目录: {f.parent.name})")

    # 4. 开启无限循环，直到用户输入正确的编号
    while True:
        try:
            user_input = input(f"\n[*] 请输入你要构建测试集的 CSV 文件编号 (0 - {len(target_files)-1}): ")
            choice_idx = int(user_input)
            
            if 0 <= choice_idx < len(target_files):
                selected_file = target_files[choice_idx]
                break # 输入正确，打破循环
            else:
                print(f"[!] 编号越界，请重新输入 0 到 {len(target_files)-1} 之间的数字。")
        except ValueError:
            print("[!] 格式错误，请输入纯数字编号。")

    print(f"\n[*] 你选择了: {selected_file.name}，正在提取滑动窗口数据...")
    
    # 5. 调用之前写好的单文件处理函数
    X_local, y_local = process_single_csv(selected_file, seq_len)
    
    print("[*] 正在转换为 PyTorch Tensor...")
    X_test_tensor = torch.tensor(np.array(X_local), dtype=torch.float32)
    y_test_tensor = torch.tensor(np.array(y_local), dtype=torch.float32).unsqueeze(1)
    
    return X_test_tensor, y_test_tensor, selected_file.stem

# ==========================================
# 6. 测试集高层调度接口
# ==========================================
def generate_test_tensor(dataset_name, action, seq_len=20, base_dir="original_dataset", output_dir="tensor_input"):
    """
    测试集路由器：定位留出受试者，调用交互选择，并保存测试集张量。
    """
    # 1. 自动路由测试受试者 (和训练集正好相反，这里我们要找的就是他们)
    if dataset_name == "datasetA":
        target_subject = "AB25"
    elif dataset_name == "datasetB":
        target_subject = "AB02"
    else:
        raise ValueError(f"未知的数据集: {dataset_name}")

    target_dir = Path(base_dir) / dataset_name / action
    if not target_dir.exists():
        raise FileNotFoundError(f"找不到指定的目录: {target_dir}")

    print("\n" + "="*50)
    print(f"[*] 【测试集构建】任务启动: {dataset_name} | 动作: {action}")
    print(f"[*] 目标受试者: {target_subject}")
    print("="*50)

    # 2. 调用交互式提取流水线
    X_test, y_test, selected_csv_name = build_test_dataset_interactive(
        root_dir=target_dir,
        target_subject=target_subject,
        seq_len=seq_len
    )
    
    print(f"[*] 测试集张量维度: X shape: {X_test.shape}, y shape: {y_test.shape}")

    # 3. 创建输出文件夹并保存 (文件名加上了 _test 后缀以作区分)
    out_path = Path(output_dir)
    
    
    save_filepath = out_path / f"tensor_{dataset_name}__{action}__{selected_csv_name}_test.pt"
    
    torch.save({"X_data": X_test, "y_label": y_test}, save_filepath)
    print(f"[*] 恭喜！测试集数据包已安全保存至: {save_filepath}\n")
    
    return str(save_filepath)

