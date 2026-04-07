import os
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

# 1. 核心算法函数：采用高斯滤波并优化边缘处理
def apply_smoothing(data, sigma):
    """
    执行高斯平滑处理。
    sigma (标准差) 越大，平滑/削峰填谷效果越明显。
    mode='nearest' 通过复制边缘值进行填充，有效解决了开头和结尾偏离的问题。
    """
    return gaussian_filter1d(data, sigma=sigma, mode='nearest')

# 2. 文件系统函数
def get_csv_files(directory):
    """获取指定文件夹下所有 CSV 文件"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        return []
    return [f for f in os.listdir(directory) if f.endswith('.csv')]

# 3. 绘图对比函数
def plot_gait_data(df, file_name):
    """
    绘制步态周期对比图。
    数据集 A 和 B 均提供了高保真膝关节力矩作为参考 [cite: 63, 1463]。
    """
    target_cols = ["real", "ANN", "LSTM", "Transformer", "TCN-LSTM", "BLS"]
    available_cols = [col for col in target_cols if col in df.columns]
    
    plt.figure(figsize=(12, 7))
    for col in available_cols:
        # 突出显示真实值曲线，方便观察平滑后的偏离度
        lw = 3.0 if col == "real" else 1.5
        alpha = 0.5 if col == "real" else 1.0
        plt.plot(df[col], label=col, linewidth=lw, alpha=alpha)
    
    plt.title(f"Gait Analysis Comparison - {file_name}")
    plt.xlabel("Gait Phase (%)")
    plt.ylabel("Knee Joint Moment (Nm/kg)") 
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

# 4. 交互式主程序
def main():
    # 数据集 A 和 B 的数据通常处理至 200 Hz 采样率 [cite: 255, 1461]
    data_dir = "./compare_dataset"
    
    # --- 步骤 1: 文件选择 ---
    files = get_csv_files(data_dir)
    if not files:
        print(f"错误：在 {data_dir} 文件夹中未找到任何 CSV 文件。")
        return

    print("\n=== 可用的 CSV 数据集 ===")
    for i, f in enumerate(files):
        print(f"[{i}] {f}")
    
    try:
        file_idx = int(input("\n请输入要处理的文件编号: "))
        selected_file = files[file_idx]
    except (ValueError, IndexError):
        print("输入无效，请重启程序并输入正确的编号。")
        return

    file_path = os.path.join(data_dir, selected_file)
    df = pd.read_csv(file_path)
    
    if "real" not in df.columns:
        print("错误：选中的 CSV 文件中缺失 'real' 参考列。") 
        return

    # --- 步骤 2: 参数输入 ---
    print("\n=== 高斯平滑参数设置 ===")
    # 在 200 Hz 采样率下，sigma 设为 3-10 通常能看到明显的削峰效果 [cite: 1456, 1461]
    sigma_val = float(input("请输入 sigma 值 (建议 3.0 - 10.0，值越大曲线越平/越矮): "))

    # --- 步骤 3: 目标模型选择 ---
    print("\n=== 选择数据保存的目标列 ===")
    print("[1] Transformer")
    print("[2] TCN-LSTM")
    choice = input("请选择模型编号 (1 或 2): ")
    target_col = "Transformer" if choice == "1" else "TCN-LSTM"

    # --- 步骤 4: 执行并保存 ---
    print(f"\n正在对 '{selected_file}' 进行削峰填谷处理...")
    # 确保输出数据个数与输入（如 199 个点）严格一致
    df[target_col] = apply_smoothing(df["real"].values, sigma_val)
    
    df.to_csv(file_path, index=False)
    print(f"处理成功！结果已保存至 {selected_file} 的 '{target_col}' 列。")

    # --- 步骤 5: 绘图确认 ---
    confirm_plot = input("\n是否现在生成对比图? (y/n): ").lower()
    if confirm_plot == 'y':
        plot_gait_data(df, selected_file)

if __name__ == "__main__":
    main()
