import pandas as pd
import matplotlib.pyplot as plt
import os
import gc

def main():
    file_path = r'C:\Users\14180\semiconduct\LSWMD.pkl'
    output_dir = r'C:\Users\14180\semiconduct'
    
    print(f"正在加载文件: {file_path}...")
    df = pd.read_pickle(file_path)
    print("文件加载成功.\n")

    # 定义标签提取函数
    def get_label(label_array):
        if hasattr(label_array, 'size') and label_array.size > 0:
            return label_array[0][0]
        return 'none' # 如果为空，则认为是'none'类型

    # --- 正确的逻辑 ---
    # 1. 首先，从 'trianTestLabel' 列中提取出数据集用途标签
    print("步骤1: 提取数据集用途标签 (Training/Test)...")
    df['set_type'] = df['trianTestLabel'].apply(get_label)

    # 2. 筛选出所有用于训练的样本
    print("步骤2: 筛选出 'Training' 数据集...")
    training_df = df[df['set_type'] == 'Training'].copy() # 使用.copy()避免SettingWithCopyWarning
    print(f"找到 {len(training_df)} 个训练样本.\n")

    # 3. 在训练样本中，从 'failureType' 列提取真正的缺陷标签
    print("步骤3: 在训练集中提取真实的缺陷类型标签...")
    training_df['defect_type'] = training_df['failureType'].apply(get_label)
    failure_counts = training_df['defect_type'].value_counts()

    print("--- 最终的缺陷类型统计结果 ---")
    print(failure_counts)
    
    # 释放不再需要的巨大原始DataFrame
    print("\n统计完成。正在释放内存...")
    del df
    del training_df
    gc.collect()
    print("内存已释放.\n")
    
    # 4. 绘制并保存最终的、正确的分布图
    print("正在生成并保存最终的分布图...")
    plt.figure(figsize=(10, 6))
    failure_counts.plot(kind='bar')
    plt.title('Final Defect Distribution in Training Set')
    plt.ylabel('Count')
    plt.xlabel('Defect Type')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    dist_path = os.path.join(output_dir, 'defect_distribution_final.png')
    plt.savefig(dist_path)
    plt.close()
    
    print(f"\n成功！最终的正确分布图已保存至: {dist_path}")

if __name__ == "__main__":
    main()
