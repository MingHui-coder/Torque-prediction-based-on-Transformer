"""
check_tensor.py

描述:   加载 .pt 张量文件，提供交互式界面按样本逐个查看输入特征 (thigh, shank)
       和回归目标 (knee_moment)，用于数据校验和可视化检查。
作者:   Minghui Zhang
创建:   2025-03
最后修改: 2026-04-25
"""

import torch
import sys

def inspect_tensor_sample_by_sample(file_path):
    """
    加载 .pt 文件，并按样本逐个打印其对应的输入 X 和输出 y。
    """
    print(f"[*] 正在读取文件: {file_path}")
    
    try:
        data_cache = torch.load(file_path)
    except FileNotFoundError:
        print(f"[!] 找不到文件，请检查路径是否正确: {file_path}")
        sys.exit(1) 

    # 提取张量
    X = data_cache["X_data"]
    y = data_cache["y_label"]
    
    # 获取总样本数量 (即第 0 个维度的大小)
    num_samples = X.shape[0]

    # 解除打印限制，并关闭科学计数法(sci_mode=False)让数值更易读
    torch.set_printoptions(threshold=torch.inf, linewidth=120, sci_mode=False)

    print("\n" + "="*60)
    print(f"📦 数据包解析报告 | 总样本数: {num_samples}")
    print(f"    总体 X 维度: {X.shape}")
    print(f"    总体 y 维度: {y.shape}")
    print("="*60 + "\n")

    # ==========================================
    # 核心修改点：加入交互式 while 循环
    # ==========================================
    while True:
        # 1. 提示用户输入
        user_input = input(f"\n[*] 请输入你想查看的样本编号 (范围: 0 ~ {num_samples - 1})，或输入 'q' 退出查询: ").strip().lower()
        
        # 2. 检查是否需要退出
        if user_input in ['q', 'quit', 'exit']:
            print("\n[*] 已结束查询，祝你炼丹顺利！")
            break
            
        # 3. 校验输入并打印指定样本
        try:
            idx = int(user_input)
            
            # 判断编号是否在合法范围内
            if 0 <= idx < num_samples:
                print(f"\n========================================")
                print(f"             第 {idx} 个样本")
                print(f"========================================")
                
                print(f"▶ 输入特征 X (thigh, shank) [当前形状: {list(X[idx].shape)}]:")
                print(X[idx])
                
                print(f"\n▶ 对应回归目标 y (knee_moment) [当前形状: {list(y[idx].shape)}]:")
                print(y[idx])
                print(f"========================================\n")
            else:
                print(f"[!] 编号越界！请输入 0 到 {num_samples - 1} 之间的有效整数。")
                
        except ValueError:
            print("[!] 格式错误！请输入纯数字编号，或者输入 'q' 退出程序。")

    # 恢复默认打印设置
    torch.set_printoptions(profile="default")


if __name__ == "__main__":
    # ==========================================
    # 1. 在这里配置你要查看的 .pt 文件路径
    # ==========================================
    TARGET_FILE = "tensor_input/tensor_datasetA__level_walking__LevelGround_ccw_fast_01_01_L_test.pt"

    # ==========================================
    # 2. 调用核心函数
    # ==========================================
    inspect_tensor_sample_by_sample(file_path=TARGET_FILE)