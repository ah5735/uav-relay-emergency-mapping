
import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

# 要匹配的列名子串，大小写不敏感，请根据需要修改
column_substring = 'relay_jump'

# 字体放大倍数：2.0~3.0 均可
FONT_SCALE = 1.5

def prettify_label(raw_name: str) -> str:
    """
    将文件名（去扩展名后的label）做规则化替换：
    - without ppo -> CA-EHOP w/o PPO
    - without trigger -> CA-EHOP w/o Trig
    其他保持不变
    """
    s_lower = raw_name.lower()

    # 注意：如果文件名可能同时包含两种子串，可按需调整优先级
    if 'without ppo' in s_lower:
        return 'CA-EHOP w/o PPO'
    if 'without trigger' in s_lower:
        return 'CA-EHOP w/o Trig'

    return raw_name

def main():
    # 全局放大字体（标题、坐标轴、刻度、图例等）
    base = 12
    plt.rcParams.update({
        "font.size": base * FONT_SCALE,
        "axes.titlesize": (base + 2) * FONT_SCALE,
        "axes.labelsize": base * FONT_SCALE,
        "xtick.labelsize": (base - 2) * FONT_SCALE,
        "ytick.labelsize": (base - 2) * FONT_SCALE,
        "legend.fontsize": (base - 2) * FONT_SCALE,
        "figure.titlesize": (base + 4) * FONT_SCALE
    })

    # 获取当前工作目录下所有的 CSV 文件
    csv_files = glob.glob(os.path.join(os.getcwd(), '*.csv'))
    if not csv_files:
        print("当前目录下没有找到任何 CSV 文件。")
        return

    print(f"找到 {len(csv_files)} 个 CSV 文件")

    # 新建一张图
    plt.figure(figsize=(10, 6))

    # 用于y轴标签：优先记录第一个成功匹配到的列名
    y_label_name = None

    # 遍历所有的 CSV 文件
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)

        # 查找列名包含指定子串的列
        matched_cols = [col for col in df.columns if column_substring.lower() in col.lower()]
        if not matched_cols:
            print(f'文件 {csv_file} 中未找到包含“{column_substring}”的列，跳过。')
            continue

        # 取第一个匹配到的列
        col_name = matched_cols[0]
        if y_label_name is None:
            y_label_name = col_name

        # x轴：使用第一列数据
        x_vals = df.iloc[:, 0]
        y_vals = df[col_name]

        # 获取文件名并去掉扩展名
        file_name = os.path.basename(csv_file)
        file_name_without_extension = os.path.splitext(file_name)[0]

        # 图例命名规则化替换
        legend_label = prettify_label(file_name_without_extension)

        # 绘制折线图，只画线
        plt.plot(x_vals, y_vals, label=legend_label)

    # 如果所有文件都没匹配到列，直接退出
    if y_label_name is None:
        print(f"所有 CSV 文件中都未找到包含“{column_substring}”的列。")
        return

    # 设置x轴显示从 0 到 500，标签为 0, 100, 200, ..., 500
    x_max = 500
    plt.xticks(range(0, x_max + 1, 100))
    plt.xlabel('Time step')

    # y轴标签：使用实际匹配到的列名
    plt.ylabel(y_label_name, rotation=90)

    # 不显示标题
    plt.title('')

    plt.grid(True, linewidth=1.2)
    plt.tight_layout()
    ax = plt.gca()
    ax.legend(loc="center left", bbox_to_anchor=(0.95, 0.5), framealpha=0.85)
    plt.tight_layout()
    plt.subplots_adjust(right=0.78)  # 给右侧图例留空间，可按需调 0.75~0.85


    plt.show()

if __name__ == '__main__':
    main()
