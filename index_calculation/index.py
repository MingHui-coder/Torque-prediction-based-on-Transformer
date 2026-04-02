import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from pathlib import Path
import sys

# ==========================================
# 1. 核心指标函数 (原子化拆分)
# ==========================================

def get_rmse(y_true, y_pred):
    """
    计算均方根误差 (RMSE)
    公式: $RMSE = \sqrt{MSE}$
    """
    mse = mean_squared_error(y_true, y_pred)
    return np.sqrt(mse)

def get_r2_score(y_true, y_pred):
    """
    计算决定系数 (R²)
    反映模型对数据变动的解释程度，越接近 1 越好。
    """
    return r2_score(y_true, y_pred)

# ==========================================
# 2. 文件选择模块 (保持不变)
# ==========================================

def select_test_result_file(results_dir="transformer/test_results"):
    """
    扫描结果目录并让用户选择一个 CSV 文件进行指标计算。
    """
    results_path = Path(results_dir)
    if not results_path.exists():
        print(f"[!] 错误: 找不到目录 {results_dir}")
        sys.exit(1)

    csv_files = list(results_path.glob("*.csv"))
    if not csv_files:
        print(f"[!] 错误: 未发现 CSV 结果文件。")
        sys.exit(1)

    print("\n" + "="*50)
    print("📊 请选择要计算指标的测试结果文件:")
    print("="*50)
    for idx, f in enumerate(csv_files):
        print(f"    [{idx}] {f.name}")

    while True:
        try:
            choice = int(input(f"\n👉 请输入编号 (0 - {len(csv_files)-1}): ").strip())
            if 0 <= choice < len(csv_files):
                return csv_files[choice]
            else:
                print("[!] 编号越界。")
        except ValueError:
            print("[!] 请输入数字。")

# ==========================================
# 3. 业务逻辑封装
# ==========================================

def run_evaluation_pipeline(csv_path):
    """
    读取数据并依次调用拆分好的指标函数。
    """
    # 读取数据
    df = pd.read_csv(csv_path)

    # 自动识别列名 (Ground_Truth vs Predicted)
    truth_col = 'Ground_Truth' if 'Ground_Truth' in df.columns else 'Truth'
    pred_col = 'Predicted'

    y_true = df[truth_col].values
    y_pred = df[pred_col].values

    # --- 分别调用拆分后的函数 ---
    rmse_val = get_rmse(y_true, y_pred)
    r2_val = get_r2_score(y_true, y_pred)

    # --- 打印格式化报告 ---
    print("\n" + "*"*50)
    print(f"📜 模型性能评估报告 | {csv_path.name}")
    print("*"*50)
    print(f"{'指标名称':<20} | {'数值':<10} | {'单位/参考'}")
    print("-" * 50)
    print(f"{'RMSE (均方根误差)':<15} | {rmse_val:<10.4f} | Nm/kg (越小越好)")
    print(f"{'R² (决定系数)':<15} | {r2_val:<10.4f} | 无单位 (越接近1越好)")
    print("*"*50 + "\n")

# ==========================================
# 4. 主函数 (保持极简)
# ==========================================

if __name__ == "__main__":
    # 1. 交互选择目标文件
    selected_file = select_test_result_file()
    
    # 2. 运行评估流水线
    run_evaluation_pipeline(selected_file)