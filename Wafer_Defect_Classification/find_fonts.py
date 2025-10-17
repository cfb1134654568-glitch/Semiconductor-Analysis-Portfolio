import matplotlib.font_manager
import warnings

def find_system_fonts():
    # Suppress warnings that can sometimes appear
    warnings.filterwarnings("ignore", category=UserWarning)
    
    print("正在刷新matplotlib字体缓存并搜索系统字体...")
    try:
        # Rebuild the font cache
        matplotlib.font_manager._load_fontmanager(try_read_cache=False)
    except Exception as e:
        print(f"刷新字体缓存时出错: {e}")

    # Get all font names
    font_names = sorted([f.name for f in matplotlib.font_manager.fontManager.ttflist])
    
    print("--- Matplotlib 能找到的所有字体 ---")
    for name in font_names:
        print(name)
    print("--- 字体列表结束 ---")
    print("\n请在此列表中查找一个看起来像中文的字体 (例如: Microsoft YaHei, DengXian, SimHei, KaiTi, FangSong) 并告诉我它的名字。")

if __name__ == "__main__":
    find_system_fonts()