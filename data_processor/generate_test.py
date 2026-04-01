# 文件名: generate_test.py

# 从你的工具库文件中导入生成测试集的函数
from data_utils import generate_test_tensor

if __name__ == "__main__":
    # 配置业务参数
    TARGET_DATASET = "datasetA"      
    TARGET_ACTION = "level_walking"  
    
    # 启动交互式的测试集生成流程
    generate_test_tensor(
        dataset_name=TARGET_DATASET,
        action=TARGET_ACTION,
        seq_len=20,
        base_dir="original_dataset",
        output_dir="tensor_input"
    )