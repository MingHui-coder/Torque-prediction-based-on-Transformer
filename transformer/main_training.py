"""
main_training.py

描述:   交互式 Transformer 模型训练流水线。用户选择数据集和动作后，加载预处理
       张量，调用 TimeSeriesPredictor.fit() 训练模型，并将权重保存至磁盘。
作者:   Minghui Zhang
创建:   2025-03
最后修改: 2026-04-25
"""

import torch
import os
import sys
# 导入你的 Transformer 预测器类
from transformer_utils import TimeSeriesPredictor

# ==========================================
# 1. 用户交互模块
# ==========================================
def interactive_selection():
    """
    通过终端交互，让用户选择要训练的数据集和动作。
    """
    print("="*50)
    print("🚀 欢迎使用 Transformer 模型训练流水线")
    print("="*50)

    # 选择数据集
    while True:
        print("\n[*] 请选择目标数据集:")
        print("    [1] datasetA")
        print("    [2] datasetB")
        choice_d = input("👉 请输入编号 (1/2): ").strip()
        
        if choice_d == '1':
            dataset_name = "datasetA"
            break
        elif choice_d == '2':
            dataset_name = "datasetB"
            break
        else:
            print("[!] 输入无效，请重新输入 1 或 2。")

    # 选择动作
    while True:
        print("\n[*] 请选择目标动作:")
        print("    [1] level_walking (平地行走)")
        print("    [2] stair_ascent  (上楼梯)")
        print("    [3] stair_descent (下楼梯)")
        choice_a = input("👉 请输入编号 (1/2/3): ").strip()
        
        if choice_a == '1':
            action = "level_walking"
            break
        elif choice_a == '2':
            action = "stair_ascent"
            break
        elif choice_a == '3':
            action = "stair_descent"
            break
        else:
            print("[!] 输入无效，请重新输入 1, 2 或 3。")

    return dataset_name, action

# ==========================================
# 2. 核心训练模块
# ==========================================
def run_training_pipeline(dataset_name, action, input_dim=2, seq_len=20, batch_size=1024, epochs=50, lr=0.001):
    """
    全自动训练流水线：自动拼接路径 -> 寻址加载 -> 训练 -> 保存
    """
    print("\n" + "="*50)
    print(f"[*] 🏃 开始训练任务 | 数据集: {dataset_name} | 动作: {action}")
    print("="*50)

    # --- 1. 自动生成路径 ---
    # 假设你之前生成数据时的命名规则是: tensor_datasetA__level_walking.pt
    train_data_path = f"tensor_input/tensor_{dataset_name}__{action}.pt"
    
    # 模型保存路径
    model_save_dir = "transformer/saved_models"
    model_save_path = f"{model_save_dir}/transformer_{dataset_name}__{action}.pth"

    # --- 2. 检查数据文件是否存在 ---
    if not os.path.exists(train_data_path):
        print(f"\n[!] 🚨 致命错误: 找不到训练数据文件！")
        print(f"    预期的路径为: {train_data_path}")
        print(f"    请先运行数据预处理脚本生成该数据。")
        sys.exit(1)

    # --- 3. 加载训练集数据 ---
    print(f"[*] 正在从 {train_data_path} 加载数据...")
    train_data = torch.load(train_data_path)
    X_train = train_data["X_data"]
    y_train = train_data["y_label"]
    
    print(f"    ✅ 训练集 X 维度: {X_train.shape}")
    print(f"    ✅ 训练集 y 维度: {y_train.shape}\n")

    # --- 4. 初始化并启动模型训练 ---
    print(f"[*] 正在初始化 Transformer 回归器 (LR={lr}, Batch={batch_size}, Epochs={epochs})...")
    predictor = TimeSeriesPredictor(input_dim=input_dim, lr=lr)
    
    predictor.fit(X_train=X_train, y_train=y_train, batch_size=batch_size, epochs=epochs)
    
    # --- 5. 提取权重并固化保存 ---
    os.makedirs(model_save_dir, exist_ok=True) # 自动创建保存文件夹
    
    torch.save(predictor.model.state_dict(), model_save_path)
    print(f"\n[*] 🎉 训练圆满完成！")
    print(f"[*] 🧠 模型的记忆（权重）已安全保存至: {model_save_path}")
    print("="*50 + "\n")


# ==========================================
# 3. 主函数 (极简入口)
# ==========================================
if __name__ == "__main__":
    # 1. 启动交互，获取用户意图
    target_dataset, target_action = interactive_selection()
    
    # 2. 将意图传递给流水线，一键启动
    run_training_pipeline(
        dataset_name=target_dataset, 
        action=target_action,
        epochs=50 # 如果你想临时修改超参数，直接在这里传参覆盖即可
    )