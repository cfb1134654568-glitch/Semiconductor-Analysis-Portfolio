import pandas as pd

def debug_label():
    # 使用 r'' 来创建原始字符串，避免转义字符问题
    file_path = r'C:\Users\14180\semiconduct\LSWMD.pkl'
    
    print(f"正在加载文件: {file_path}...")
    try:
        df = pd.read_pickle(file_path)
        print("文件加载成功。\n")
    except Exception as e:
        print(f"加载文件时出错: {e}")
        return

    print("--- 正在检查标签数据结构 ---")
    
    # 检查一个已知是 'none' 的样本 (第0行)
    label_sample_none = df['failureType'].iloc[0]
    print(f"样本 0 (已知为 none):")
    print(f"  - 值: {label_sample_none}")
    print(f"  - 类型: {type(label_sample_none)}\n")

    # 检查一个已知是 'Center' 的样本 (数据集里的第30000行)
    label_sample_center = df['failureType'].iloc[30000]
    print(f"样本 30000 (应为 Center):")
    print(f"  - 值: {label_sample_center}")
    print(f"  - 类型: {type(label_sample_center)}\n")
    
    # 检查一个已知是 'Scratch' 的样本 (数据集里的第800000行)
    label_sample_scratch = df['failureType'].iloc[800000]
    print(f"样本 800000 (应为 Scratch):")
    print(f"  - 值: {label_sample_scratch}")
    print(f"  - 类型: {type(label_sample_scratch)}\n")

if __name__ == "__main__":
    debug_label()