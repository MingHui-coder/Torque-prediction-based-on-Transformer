# 文件名: generate_train.py

# 从你的工具库文件中导入生成训练集的函数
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