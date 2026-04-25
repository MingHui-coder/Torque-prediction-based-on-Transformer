"""
generate_train.py

描述:   训练集生成存根脚本，调用 data_utils.generate_training_tensor() 为指定数据集
       和动作生成训练集张量并保存至 tensor_input/。
作者:   Minghui Zhang
创建:   2025-03
最后修改: 2026-04-25
"""

from data_utils import generate_training_tensor

if __name__ == "__main__":
    # 配置业务参数
    TARGET_DATASET = "datasetA"      # 可选: "datasetA" 或 "datasetB"
    TARGET_ACTION = "level_walking"  # 可选: "level_walking", "stair_ascent", "stair_descent"
    
    # 调用函数，一键生成庞大的训练集 Tensor
    generate_training_tensor(
        dataset_name=TARGET_DATASET,
        action=TARGET_ACTION,
        seq_len=20,
        base_dir="original_dataset" 
    )