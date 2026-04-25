"""
generate_test.py

描述:   测试集生成存根脚本，调用 data_utils.generate_test_tensor() 为指定数据集
       和动作生成测试集张量并保存至 tensor_input/。
作者:   Minghui Zhang
创建:   2025-03
最后修改: 2026-04-25
"""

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