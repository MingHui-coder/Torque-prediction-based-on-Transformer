"""
main_test.py

描述:   交互式 Transformer 模型测试与推理流水线。加载已保存的 .pth 权重，
       对测试数据进行预测，计算 MSE，并导出真实值、预测值、绝对误差至 CSV。
作者:   Minghui Zhang
创建:   2025-03
最后修改: 2026-04-25
"""

import torch
import os
import sys
import pandas as pd
from pathlib import Path
from transformer_utils import TimeSeriesPredictor

# ==========================================
# 1. 用户交互模块：选择数据集与动作
# ==========================================
def interactive_target_selection():
    """
    通过终端交互，让用户选择要测试的数据集和动作。
    """
    print("="*60)
    print("🎯 欢迎使用 Transformer 模型测试与推理流水线")
    print("="*60)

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
# 2. 用户交互模块：智能扫描并选择测试集
# ==========================================
def interactive_testfile_selection(dataset_name, action, input_dir="tensor_input"):
    """
    根据选定的数据集和动作，自动在文件夹中找出对应的测试集 .pt 文件让用户挑选。
    """
    target_dir = Path(input_dir)
    if not target_dir.exists():
        print(f"[!] 找不到文件夹 {input_dir}，请确认数据是否已生成。")
        sys.exit(1)

    # 利用通配符智能搜索匹配的测试文件，例如: tensor_datasetA__level_walking*test.pt
    search_pattern = f"tensor_{dataset_name}__{action}*test*.pt"
    test_files = list(target_dir.glob(search_pattern))

    if len(test_files) == 0:
        print(f"\n[!] 🚨 没有找到匹配的测试集！")
        print(f"    搜索规则: {search_pattern}")
        print(f"    请先运行数据预处理脚本提取该动作的测试集。")
        sys.exit(1)

    print(f"\n[*] 扫描到以下符合 {dataset_name} - {action} 的测试集:")
    for idx, f in enumerate(test_files):
        print(f"    [{idx}] {f.name}")

    while True:
        try:
            choice_idx = int(input(f"\n👉 请输入你要加载的测试集编号 (0 - {len(test_files)-1}): ").strip())
            if 0 <= choice_idx < len(test_files):
                selected_file = test_files[choice_idx]
                break
            else:
                print(f"[!] 编号越界，请输入有效数字。")
        except ValueError:
            print(f"[!] 格式错误，请输入纯数字编号。")

    return selected_file

# ==========================================
# 3. 核心测试与导出模块
# ==========================================
def run_testing_pipeline(dataset_name, action, test_file_path, input_dim=2):
    """
    全自动测试流水线：加载模型 -> 执行预测 -> 验证误差 -> 导出 CSV
    """
    print("\n" + "="*60)
    print(f"[*] 🔍 开始测试评估 | 测试集文件: {test_file_path.name}")
    print("="*60)

    # --- 1. 定位训练好的模型权重 ---
    # 路径要和你 main_training.py 中保存的一致
    model_load_path = f"transformer/saved_models/transformer_{dataset_name}__{action}.pth"
    
    if not os.path.exists(model_load_path):
        print(f"\n[!] 🚨 找不到训练好的模型！路径: {model_load_path}")
        print("    请先运行 main_training.py 完成对应动作的训练任务。")
        sys.exit(1)

    # --- 2. 加载测试集数据 ---
    print(f"[*] 正在读取测试数据...")
    test_data = torch.load(test_file_path)
    X_test = test_data["X_data"]
    y_test = test_data["y_label"]
    print(f"    ✅ 测试集 X 维度: {X_test.shape}")
    print(f"    ✅ 测试集 y 维度: {y_test.shape}")

    # --- 3. 唤醒模型 ---
    print(f"[*] 正在唤醒模型权重: {model_load_path}")
    predictor = TimeSeriesPredictor(input_dim=input_dim)
    weights = torch.load(model_load_path, map_location=predictor.device)
    predictor.model.load_state_dict(weights)
    
    # --- 4. 执行推理 ---
    print("[*] 模型正在火力全开进行推理计算...")
    predictions = predictor.predict(X_test=X_test)
    
    # --- 5. 误差核算 ---
    criterion = torch.nn.MSELoss()
    test_mse = criterion(predictions, y_test.cpu())
    print(f"\n🎯 测试集整体评估 MSE (均方误差): {test_mse.item():.4f}")

    # --- 6. 整理预测结果并导出到 CSV ---
    print("\n[*] 正在将预测结果与真实力矩打包导出为 CSV 文件...")
    
    # 将 PyTorch 的张量拉平为一维数组，并转换为 NumPy 格式，方便存入表格
    y_true_np = y_test.cpu().numpy().flatten()
    y_pred_np = predictions.numpy().flatten()
    abs_error_np = abs(y_true_np - y_pred_np)

    # 构建 Pandas 数据表
    df_results = pd.DataFrame({
        "Truth": y_true_np,
        "Predicted": y_pred_np,
        "Absolute_Error": abs_error_np
    })

    # 创建保存目录
    results_dir = Path("transformer/test_results")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # 动态命名 CSV: "results_ + 测试集原文件名(去掉了.pt后缀) + .csv"
    csv_save_path = results_dir / f"results_{test_file_path.stem}.csv"
    
    # 保存为 CSV
    df_results.to_csv(csv_save_path, index=False)
    
    print(f"[*] 恭喜！详细数据比对报告已成功保存至: {csv_save_path}")
    print("="*60 + "\n")

# ==========================================
# 4. 主函数 (极简入口)
# ==========================================
if __name__ == "__main__":
    # 1. 询问用户要测哪个数据集和动作
    target_dataset, target_action = interactive_target_selection()
    
    # 2. 自动检索，让用户具体挑选要跑哪一次的数据文件
    selected_test_file = interactive_testfile_selection(
        dataset_name=target_dataset, 
        action=target_action
    )
    
    # 3. 将任务交由流水线一键打通
    run_testing_pipeline(
        dataset_name=target_dataset, 
        action=target_action, 
        test_file_path=selected_test_file
    )