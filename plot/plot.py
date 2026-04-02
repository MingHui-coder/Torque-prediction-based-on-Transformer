import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# ==========================================
# 1. 文件选择模块
# ==========================================
def select_test_result_file(results_dir="transformer/test_results"):
    """
    扫描指定目录下的所有 CSV 文件，并让用户交互选择。
    """
    results_path = Path(results_dir)
    
    if not results_path.exists():
        print(f"[!] 错误: 找不到目录 {results_dir}，请确认测试脚本已生成结果。")
        sys.exit(1)

    # 获取所有 .csv 文件
    csv_files = list(results_path.glob("*.csv"))
    
    if not csv_files:
        print(f"[!] 错误: 在 {results_dir} 中没有找到任何 .csv 结果文件。")
        sys.exit(1)

    print("\n" + "="*50)
    print("📈 请选择要可视化的测试结果文件:")
    print("="*50)
    for idx, f in enumerate(csv_files):
        print(f"    [{idx}] {f.name}")

    while True:
        try:
            choice = int(input(f"\n👉 请输入编号 (0 - {len(csv_files)-1}): ").strip())
            if 0 <= choice < len(csv_files):
                return csv_files[choice]
            else:
                print("[!] 编号越界，请重新输入。")
        except ValueError:
            print("[!] 格式错误，请输入数字。")

# ==========================================
# 2. 绘图核心模块
# ==========================================
def visualize_comparison(csv_path):
    """
    读取 CSV 并绘制真实值与预测值的对比曲线。
    """
    print(f"[*] 正在读取数据并绘图: {csv_path.name} ...")
    
    # 读取数据
    df = pd.read_csv(csv_path)

    # 检查列名 (根据之前脚本生成的列名是 Ground_Truth 和 Predicted)
    # 兼容性处理：如果列名是 Truth 也能识别
    truth_col = 'Truth'
    pred_col = 'Predicted'

    # 创建画布
    plt.figure(figsize=(12, 6))

    # 绘制折线图
    # 蓝色代表真实值，红色代表预测值
    plt.plot(df[truth_col], color='blue', label='Truth (Real)', linewidth=1.5)
    plt.plot(df[pred_col], color='red', label='Predicted (Model)', linewidth=1.2, alpha=0.8)

    # 图表装饰
    plt.title(f"Knee Moment Prediction Comparison\nFile: {csv_path.name}", fontsize=12)
    plt.xlabel("Sample Index (Time Steps)", fontsize=10)
    plt.ylabel("Moment (Nm/kg)", fontsize=10)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)

    # 自动调整布局，防止标签重叠
    plt.tight_layout()
    
    print("[*] 绘图窗口已弹出。")
    plt.show()

# ==========================================
# 3. 主函数 (极简入口)
# ==========================================
if __name__ == "__main__":
    # 1. 让用户选文件
    selected_file = select_test_result_file()
    
    # 2. 绘图展示
    visualize_comparison(selected_file)