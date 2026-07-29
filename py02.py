# =============================================================================
# ===== 0. 用户配置 (请在这里修改您的文件路径和列名) =====
# =============================================================================

excel_file_path = r'D:\pycharmProjects\PythonProject10 -260727最终版\新建20260727.csv'  # 定义Excel数据文件的完整路径
target_column_name = 'UCS'          # 定义您数据中作为目标变量（Y值）的列的名称
sheet_name = None                   # 工作表名，None表示自动选择

# =============================================================================
# ===== 1. 准备工作：导入库、加载并准备数据 =====
# =============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.colors as mcolors
from matplotlib.patches import Ellipse, Rectangle
import os
import warnings
import re
from scipy import stats
from scipy.stats import pearsonr, spearmanr, kendalltau, gaussian_kde
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from statsmodels.nonparametric.smoothers_lowess import lowess
import shap
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import seaborn as sns
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                              AdaBoostRegressor, ExtraTreesRegressor)
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
import optuna
from optuna.samplers import TPESampler
import time
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import scaler

# 忽略警告
warnings.filterwarnings("ignore")

# =============================================================================
# 全局绘图设置（统一字体和样式）
# =============================================================================
matplotlib.use('TkAgg')            # 适用于本地显示窗口
plt.rcParams['font.sans-serif'] = ['SimHei', 'Times New Roman']   # 中文和英文混排
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

def sanitize_filename(name):
    return re.sub(r'[\\/*?:"<>|]', '_', name)

# =============================================================================
# 高级绘图函数：椭圆相关性矩阵
# =============================================================================
def plot_corr_ellipses(data, p_vals, r_vals, cmap, corr_max_scale=1.0, save_path="ellipse_corr.png"):
    """
    混合相关性矩阵图：下三角为椭圆（反映相关系数大小和方向），上三角为r值。
    """
    n = data.shape[0]
    fig, ax = plt.subplots(1, 1, figsize=(11, 10), dpi=100)
    labels = data.columns.tolist()

    # 遍历矩阵每个单元格
    for i in range(n):
        for j in range(n):
            corr = data.iloc[i, j]
            p = p_vals.iloc[i, j]
            color = cmap((corr + 1) / 2)

            if i == j:
                ax.text(j, i, labels[i], ha='center', va='center',
                        fontsize=14, weight='bold', color='black')
                continue

            if i > j:  # 下三角：椭圆
                scale = min(abs(corr) / corr_max_scale, 1.0)
                height = np.sqrt(1 - scale ** 2)
                width = scale
                angle = 45 if corr > 0 else -45
                ellipse = Ellipse(xy=(j, i), width=width, height=height,
                                  angle=angle, facecolor=color, edgecolor='none')
                ax.add_patch(ellipse)
                # 显著性星号
                stars = ''
                if p < 0.01:
                    stars = '**'
                elif p < 0.05:
                    stars = '*'
                if stars:
                    ax.text(j, i, stars, ha='center', va='center',
                            fontsize=20, color='black')

            else:  # 上三角：r数值
                r = r_vals.iloc[i, j]
                ax.text(j, i, f'{r:.2f}', ha='center', va='center',
                        fontsize=12, color=color, weight='bold')

    # 坐标轴设置
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=14, weight='bold')
    ax.set_yticklabels(labels, fontsize=14, weight='bold')
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(axis='both', which='major', length=4, width=1.5, colors='black')

    # 颜色条
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=-1, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation='vertical', fraction=0.05, pad=0.02, aspect=30)
    cbar.set_label('correlation coefficient(r)', size=18, weight='bold')
    cbar.outline.set_linewidth(1.5)
    cbar.ax.tick_params(labelsize=14, width=1.5)
    plt.setp(cbar.ax.get_yticklabels(), fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()


# =============================================================================
# 1.1数据加载与预处理
# =============================================================================
print("--- 开始执行任务 ---")
print(f"正在从 '{excel_file_path}' 加载数据...")

if excel_file_path.endswith('.csv'):
    if sheet_name:
        print("Warning: sheet_name parameter ignored for CSV files")
    df = pd.read_csv(excel_file_path)
elif excel_file_path.endswith(('.xlsx', '.xls')):
    if sheet_name:
        df = pd.read_excel(excel_file_path, sheet_name=sheet_name)
    else:
        df = pd.read_excel(excel_file_path)
else:
    raise ValueError("File must be either CSV (.csv) or Excel (.xlsx, .xls)")
print("数据加载成功！")

if target_column_name not in df.columns:
    print(f"错误：目标列 '{target_column_name}' 不存在于数据中！")
    print(f"可用的列为: {df.columns.tolist()}")
    exit()

y = df[target_column_name]
X = df.drop(columns=[target_column_name])

# 删除无用的特征列（请根据实际数据调整，此处以 'user_id', 'date' 为例）
X.drop(columns=['D', 'H'], inplace=True, errors='ignore')
print("已删除无用特征列 'D' 和 'H'。")
feature_names = X.columns.tolist()

# =============================================================================
# 1.2 数据清洗和缺失值处理
# =============================================================================
print("\n正在检查并处理数据中的缺失值...")
missing_before = X.isnull().sum()
if missing_before.sum() > 0:
    print("发现缺失值的特征:")
    for col, count in missing_before[missing_before > 0].items():
        print(f"  - {col}: {count} 个缺失值 ({count / len(X) * 100:.2f}%)")
else:
    print("  ✅ 原始特征数据中没有发现缺失值")

print("\n正在处理非数值特征...")
for col in X.columns:
    if X[col].dtype == 'object':
        print(f"  -> 处理特征 '{col}' (非数值类型)")
        X_converted = pd.to_numeric(X[col], errors='coerce')
        if X_converted.isnull().all():
            print(f"  -> 特征 '{col}' 是纯文本分类特征，使用因子化进行编码")
            X[col], _ = pd.factorize(X[col])
        else:
            X[col] = X_converted
            nan_count = X[col].isnull().sum()
            if nan_count > 0:
                median_val = X[col].median()
                print(f"  -> 特征 '{col}' 中存在 {nan_count} 个无法转换的值，使用中位数 ({median_val:.2f}) 填充")
                X[col].fillna(median_val, inplace=True)

print("\n进行最终缺失值检查和处理...")
missing_final = X.isnull().sum()
if missing_final.sum() > 0:
    print("最终缺失值处理:")
    for col in X.columns:
        if X[col].isnull().sum() > 0:
            if X[col].dtype in ['int64', 'float64']:
                fill_value = X[col].median()
                method = "Median"
            else:
                fill_value = X[col].mode()[0] if len(X[col].mode()) > 0 else 0
                method = "Mode"
            nan_count = X[col].isnull().sum()
            print(f"  -> 特征 '{col}': 使用{method} ({fill_value:.2f}) 填充 {nan_count} 个缺失值")
            X[col].fillna(fill_value, inplace=True)
else:
    print("  ✅ 所有缺失值已处理完成")

print(f"\n数据完整性验证:")
print(f"  - 总样本数: {len(X)}")
print(f"  - 总特征数: {len(X.columns)}")
print(f"  - 剩余缺失值: {X.isnull().sum().sum()}")
print(f"  - 数据类型分布:")
for dtype in X.dtypes.unique():
    count = (X.dtypes == dtype).sum()
    print(f"    - {dtype}: {count} 个特征")
print("数据预处理完成。")

# =============================================================================
# 1.3探索性数据分析 (EDA)
# =============================================================================
print("\n" + "=" * 60)
print("🔮 开始探索性数据分析 (EDA) 🔮")
print("=" * 60)

eda_output_folder = "EDA_Analysis_Results"
os.makedirs(eda_output_folder, exist_ok=True)
print(f"📁 EDA分析结果将保存到: '{eda_output_folder}' 文件夹")

plt.style.use('default')
sns.set_palette("husl")

# ===== 1.3.1 数据概览与统计 =====
print(f"\n⚡ 1.1.1 数据概览与统计信息分析")
print("-" * 40)
print(f"📊 数据集基本信息:")
print(f"   - 数据集形状: {df.shape}")
print(f"   - 总样本数: {len(df):,}")
print(f"   - 总特征数: {len(df.columns)}")
print(f"   - 目标变量: {target_column_name}")

print(f"\n📈 数据类型分布:")
dtype_counts = df.dtypes.value_counts()
for dtype, count in dtype_counts.items():
    print(f"   - {dtype}: {count} 个特征")

print(f"\n🔍 缺失值分析:")
missing_values = df.isnull().sum()
missing_percentage = (missing_values / len(df)) * 100
missing_summary = pd.DataFrame({
    'Missing_Count': missing_values,
    'Missing_Percentage': missing_percentage
}).sort_values('Missing_Count', ascending=False)
print(f"   - 总缺失值数: {missing_values.sum():,}")
print(f"   - 包含缺失值的特征数: {(missing_values > 0).sum()}")
if (missing_values > 0).sum() > 0:
    print(f"\n   前10个缺失值最多的特征:")
    for idx, (feature, row) in enumerate(missing_summary.head(10).iterrows()):
        if row['Missing_Count'] > 0:
            print(f"   {idx + 1:2d}. {feature:<20}: {row['Missing_Count']:>6,} ({row['Missing_Percentage']:5.2f}%)")
else:
    print("   ✅ 数据集中无缺失值")
missing_summary.to_csv(os.path.join(eda_output_folder, 'missing_values_analysis.csv'),
                       index=True, encoding='utf-8-sig')

print(f"\n📊 数值特征基本统计量:")
numeric_columns = df.select_dtypes(include=[np.number]).columns
desc_stats = df[numeric_columns].describe()
print(desc_stats.round(4))
desc_stats.to_csv(os.path.join(eda_output_folder, 'descriptive_statistics.csv'),
                  index=True, encoding='utf-8-sig')

# ===== 1.3.2 目标变量分布分析 =====
print(f"\n🌟 1.1.2 目标变量 '{target_column_name}' 分布分析")
print("-" * 40)
target_stats = y.describe()
print(f"📈 目标变量统计信息:")
print(f"   - Mean: {target_stats['mean']:.4f}")
print(f"   - Standard Deviation: {target_stats['std']:.4f}")
print(f"   - Minimum: {target_stats['min']:.4f}")
print(f"   - Maximum: {target_stats['max']:.4f}")
print(f"   - Median: {target_stats['50%']:.4f}")
print(f"   - Skewness: {y.skew():.4f}")
print(f"   - Kurtosis: {y.kurtosis():.4f}")

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
ax1.hist(y, bins=50, alpha=0.8, color='#4A90E2', edgecolor='white', linewidth=0.5, density=True)
ax1.axvline(y.mean(), color='#E74C3C', linestyle='-', linewidth=2, label=f'Mean: {y.mean():.3f}')
ax1.axvline(y.median(), color='#F39C12', linestyle='--', linewidth=2, label=f'Median: {y.median():.3f}')
ax1.set_xlabel(target_column_name, fontsize=15, fontname='Times New Roman')
ax1.set_ylabel('Density', fontsize=15, fontname='Times New Roman')
ax1.set_title(f'(a) Distribution of {target_column_name}', fontsize=15, fontweight='bold')
ax1.legend(frameon=False, fontsize=12)

y.plot.kde(ax=ax2, color='#4A90E2', linewidth=2)
ax2.axvline(y.mean(), color='#E74C3C', linestyle='--', linewidth=2, label=f'Mean: {y.mean():.3f}')
ax2.axvline(y.median(), color='#F39C12', linestyle='--', linewidth=2, label=f'Median: {y.median():.3f}')
ax2.set_xlabel(target_column_name, fontsize=15)
ax2.set_ylabel('Density', fontsize=15)
ax2.set_title(f'(b) KDE of {target_column_name}', fontweight='bold', fontsize=15)
ax2.legend(frameon=False, fontsize=12)

stats.probplot(y, dist="norm", plot=ax3)
ax3.set_xlabel(target_column_name, fontsize=15)
ax3.set_ylabel('Sample Quantiles', fontsize=15)
ax3.set_title(f'(c) Q-Q Plot vs Normal', fontweight='bold', fontsize=15)

ax4.boxplot(y, patch_artist=True, tick_labels=[target_column_name])
ax4.set_ylabel(target_column_name, fontsize=15)
ax4.set_title(f'(d) Box Plot of {target_column_name}', fontweight='bold', fontsize=15)

plt.tight_layout()
plt.savefig(os.path.join(eda_output_folder, 'target_variable_analysis.png'), dpi=300, bbox_inches='tight')
plt.show()

print(f"\n🔬 正态性检验结果:")
try:
    from scipy.stats import shapiro, normaltest, jarque_bera
    if len(y) <= 5000:
        shapiro_stat, shapiro_p = shapiro(y.sample(min(5000, len(y))))
        print(f"   - Shapiro-Wilk检验: 统计量={shapiro_stat:.4f}, p-value={shapiro_p:.4e}")
    dagostino_stat, dagostino_p = normaltest(y)
    print(f"   - D'Agostino检验: 统计量={dagostino_stat:.4f}, p-value={dagostino_p:.4e}")
    jb_stat, jb_p = jarque_bera(y)
    print(f"   - Jarque-Bera检验: 统计量={jb_stat:.4f}, p-value={jb_p:.4e}")
    if dagostino_p < 0.05:
        print(f"   ⚠️  目标变量可能不符合正态分布 (p < 0.05)")
    else:
        print(f"   ✅ 目标变量基本符合正态分布 (p >= 0.05)")
except Exception as e:
    print(f"   ❌ 正态性检验失败: {e}")

# ===== 1.3.3 特征与目标变量关系分析=====
print(f"\n✨ 1.1.3 特征与目标变量关系分析")
print("-" * 40)

# 确定数值特征
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
# 合并目标变量用于计算整体相关性（后续仅用特征部分绘图）
combined = pd.concat([X[numeric_features], y], axis=1)

# 使用 spearman 相关系数，并计算 p 值与 r
n_vars = combined.shape[1]
labels = combined.columns.tolist()
selected_method = 'spearman'
print(f"正在使用 {selected_method} 方法计算特征间相关性...")

corr_df = combined.corr(method=selected_method)
p_vals_df = pd.DataFrame(np.ones((n_vars, n_vars)), columns=labels, index=labels)
r_vals_df = pd.DataFrame(np.zeros((n_vars, n_vars)), columns=labels, index=labels)

for i in range(n_vars):
    for j in range(i, n_vars):
        if i == j:
            p_vals_df.iloc[i, j] = 0.0
            r_vals_df.iloc[i, j] = 1.0
        else:
            # 根据方法计算
            if selected_method == 'pearson':
                corr_val, p_val = pearsonr(combined.iloc[:, i], combined.iloc[:, j])
            elif selected_method == 'spearman':
                corr_val, p_val = spearmanr(combined.iloc[:, i], combined.iloc[:, j])
            else:  # kendall
                corr_val, p_val = kendalltau(combined.iloc[:, i], combined.iloc[:, j])

            p_vals_df.iloc[i, j] = p_val
            p_vals_df.iloc[j, i] = p_val
            r_vals_df.iloc[i, j] = corr_val
            r_vals_df.iloc[j, i] = corr_val

# 提取仅含特征的部分（用于绘制椭圆矩阵）
feat_corr = corr_df.loc[numeric_features, numeric_features]
feat_p = p_vals_df.loc[numeric_features, numeric_features]
feat_r = r_vals_df.loc[numeric_features, numeric_features]

# 配色方案（取自原椭圆脚本的自定义蓝-青-红）
custom_cmap = mcolors.LinearSegmentedColormap.from_list(
    "custom_cmap", [(0, "#2A17E3"), (0.5, "#008BFB"), (1, "#FF0051")]
)
# 也可选用其他：如 plt.cm.RdBu_r，但为保持原图风格，采用自定义
selected_cmap = custom_cmap

# 绘制椭圆相关性矩阵（替换原来的 seaborn 热力图，仍保存为 correlation_heatmap.png）
corr_max_actual = corr_df[corr_df < 1.0].abs().max().max()
print(f"最大绝对相关系数: {corr_max_actual:.2f}")
manual_scale = 1  # 固定为1，与原程序一致
plot_corr_ellipses(corr_df, p_vals_df, r_vals_df, selected_cmap, corr_max_scale=manual_scale,
                   save_path=os.path.join(eda_output_folder, 'ellipse_corr_initial.png'))
# ================================================================
# 1.3.4检查高相关性特征、删除指定列并重新生成椭圆相关性矩阵
# =============================================================================
print("\n" + "="*60)
print("🔍 检查高度相关的特征对 (|Spearman| > 0.8) 及特征剔除")
print("="*60)

# 1. 检查并打印 Spearman 相关系数绝对值大于 0.8 的特征对
high_corr_pairs = []
for i in range(len(numeric_features)):
    for j in range(i+1, len(numeric_features)):
        feat1 = numeric_features[i]
        feat2 = numeric_features[j]
        corr_val = corr_df.loc[feat1, feat2]
        if abs(corr_val) > 0.8:
            high_corr_pairs.append((feat1, feat2, corr_val))
            print(f"   ⚠️  高相关特征对: {feat1} 与 {feat2} (r = {corr_val:.4f})")

if not high_corr_pairs:
    print("   ✅ 没有发现 |Spearman| > 0.8 的特征对")

# 2. 删除指定的列数据：POFTC 和 Feldspar
cols_to_drop = ['POFTC', 'Feldspar']
dropped_cols = []
for col in cols_to_drop:
    if col in X.columns:
        X.drop(columns=[col], inplace=True)
        dropped_cols.append(col)
        print(f"   -> 已删除特征列: '{col}'")
    else:
        print(f"   -> 提示: 特征列 '{col}' 不存在于数据中，跳过删除。")

# 3. 更新特征列表
feature_names = X.columns.tolist()
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()

# 4. 重新计算相关系数矩阵并重新生成椭圆相关性矩阵
if dropped_cols:
    print("\n🔄 重新计算删除列后的 Spearman 相关性矩阵...")
    combined_new = pd.concat([X[numeric_features], y], axis=1)
    n_vars_new = combined_new.shape[1]
    labels_new = combined_new.columns.tolist()
    
    corr_df = combined_new.corr(method='spearman')
    p_vals_df = pd.DataFrame(np.ones((n_vars_new, n_vars_new)), columns=labels_new, index=labels_new)
    r_vals_df = pd.DataFrame(np.zeros((n_vars_new, n_vars_new)), columns=labels_new, index=labels_new)
    
    for i in range(n_vars_new):
        for j in range(i, n_vars_new):
            if i == j:
                p_vals_df.iloc[i, j] = 0.0
                r_vals_df.iloc[i, j] = 1.0
            else:
                corr_val, p_val = spearmanr(combined_new.iloc[:, i], combined_new.iloc[:, j])
                p_vals_df.iloc[i, j] = p_val
                p_vals_df.iloc[j, i] = p_val
                r_vals_df.iloc[i, j] = corr_val
                r_vals_df.iloc[j, i] = corr_val
                
    # 重新绘制椭圆相关性矩阵
    print("🎨 重新生成 Spearman 椭圆相关性矩阵...")
    plot_corr_ellipses(corr_df, p_vals_df, r_vals_df, selected_cmap, corr_max_scale=manual_scale, 
                       save_path=os.path.join(eda_output_folder, 'ellipse_corr_after_dropping.png'))
    print("✅ 新的椭圆相关性矩阵已生成并保存。")
else:
    print("\n✅ 未删除任何列，保持原有相关性矩阵。")


# 特征与目标变量的相关性（保留原有文字报告与 CSV 输出）
target_corr = corr_df[target_column_name].drop(target_column_name).sort_values(key=abs, ascending=False)
print(f"\n🔗 与目标变量相关性最强的前10个特征:")
for i, (feat, val) in enumerate(target_corr.head(10).items()):
    print(f"   {i + 1:2d}. {feat:<20}: {val:>8.4f}")

print(f"\n🔗 与目标变量相关性最弱的前5个特征:")
for i, (feat, val) in enumerate(target_corr.tail(5).items()):
    print(f"   {i + 1:2d}. {feat:<20}: {val:>8.4f}")

target_corr.to_csv(os.path.join(eda_output_folder, 'target_correlations.csv'),
                   header=['Correlation'], encoding='utf-8-sig')

# 绘制与目标变量相关性最强的6个特征的散点图（保留原有图表）
top_features = target_corr.head(6).index.tolist()
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()
for i, feature in enumerate(top_features):
    ax = axes[i]
    ax.scatter(X[feature], y, alpha=0.6, s=30, color='#FF6B6B', edgecolors='white', linewidth=0.5)
    z = np.polyfit(X[feature], y, 1)
    p = np.poly1d(z)
    ax.plot(X[feature], p(X[feature]), "#A23B72", alpha=0.8, linewidth=2)
    r2_simple = r2_score(y, p(X[feature]))
    ax.set_xlabel(feature, fontsize=11, fontname='Times New Roman')
    ax.set_ylabel(target_column_name, fontsize=11, fontname='Times New Roman')
    ax.set_title(f'{feature} vs {target_column_name}\nCorr: {target_corr[feature]:.3f}, R²: {r2_simple:.3f}',
                 fontsize=12, fontweight='bold', fontname='Times New Roman')
plt.suptitle('Top 6 Features vs Target Variable', fontsize=16, fontweight='bold', fontname='Times New Roman')
plt.tight_layout()
plt.savefig(os.path.join(eda_output_folder, 'top_features_scatter_plots.png'), dpi=300, bbox_inches='tight')
plt.show()

# ===== 1.3.5 特征分布分析 =====
print(f"\n🔮 1.1.4 特征分布分析")
print("-" * 40)
n_features = len(numeric_features)
n_cols = 4
n_rows = (n_features + n_cols - 1) // n_cols

if n_features > 0:
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4 * n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes]
    for i, feature in enumerate(numeric_features):
        if i < len(axes):
            ax = axes[i]
            ax.hist(X[feature], bins=30, alpha=0.7, color='#8983C3', edgecolor='black')
            ax.axvline(X[feature].mean(), color='#2E86AB', linestyle='--', linewidth=2,
                       label=f'Mean: {X[feature].mean():.2f}')
            ax.axvline(X[feature].median(), color='#A23B72', linestyle='--', linewidth=2,
                       label=f'Median: {X[feature].median():.2f}')
            ax.set_title(f'({chr(97 + i)}) {feature}\nSkew: {X[feature].skew():.2f}', fontsize=10, fontweight='bold')
            ax.set_xlabel(feature, fontsize=12)
            ax.set_ylabel('Frequency', fontsize=12)
            ax.legend(fontsize=8)
    for i in range(len(numeric_features), len(axes)):
        axes[i].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(eda_output_folder, 'feature_distributions.png'), dpi=300)
    plt.show()

# 箱线图检测离群值
if len(numeric_features) > 0:
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5 * n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes]
    outlier_summary = {}
    for i, feature in enumerate(numeric_features):
        if i < len(axes):
            ax = axes[i]
            ax.boxplot(X[feature], patch_artist=True, tick_labels=[feature])
            Q1 = X[feature].quantile(0.25)
            Q3 = X[feature].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = X[feature][(X[feature] < lower_bound) | (X[feature] > upper_bound)]
            outlier_summary[feature] = {
                'count': len(outliers),
                'percentage': len(outliers) / len(X[feature]) * 100,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }
            ax.set_title(
                f'({chr(97 + i)}) {feature}\nOutliers: {len(outliers)} ({outlier_summary[feature]["percentage"]:.1f}%)',
                fontsize=10, fontweight='bold')
    for i in range(len(numeric_features), len(axes)):
        axes[i].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(eda_output_folder, 'feature_boxplots.png'), dpi=300)
    plt.show()

    outlier_df = pd.DataFrame(outlier_summary).T.sort_values('percentage', ascending=False)
    print(f"\n🚨 离群值检测结果 (IQR):")
    print(outlier_df.head(10).to_string())
    outlier_df.to_csv(os.path.join(eda_output_folder, 'outlier_analysis.csv'), index=True, encoding='utf-8-sig')

# ===== 1.3.6 特征重要性初步分析 =====
print(f"\n⚡ 1.1.5 特征重要性初步分析")
print("-" * 40)
feature_variance = X[numeric_features].var().sort_values(ascending=False)
print(f"📊 特征方差排序 (前10个):")
for i, (feat, var) in enumerate(feature_variance.head(10).items()):
    print(f"   {i + 1:2d}. {feat:<20}: {var:>12.4f}")

try:
    from sklearn.feature_selection import mutual_info_regression
    print(f"\n🔍 正在计算互信息...")
    mi_scores = mutual_info_regression(X[numeric_features], y, random_state=0)
    mi_df = pd.DataFrame({'feature': numeric_features, 'mutual_info_score': mi_scores}
                         ).sort_values('mutual_info_score', ascending=False)
    print(f"🔗 互信息得分排序 (前10个):")
    for i, row in mi_df.head(10).iterrows():
        print(f"   {i + 1:2d}. {row['feature']:<20}: {row['mutual_info_score']:>12.6f}")
    mi_df.to_csv(os.path.join(eda_output_folder, 'mutual_information_scores.csv'), index=False, encoding='utf-8-sig')
except Exception as e:
    print(f"   ❌ 互信息计算失败: {e}")

# ===== 1.3.7 数据质量报告 =====
print(f"\n🌟 1.1.6 生成数据质量报告")
print("-" * 40)
quality_report_path = os.path.join(eda_output_folder, 'data_quality_report.txt')
with open(quality_report_path, 'w', encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("📊 数据质量与探索性分析报告\n")
    f.write("=" * 60 + "\n\n")
    f.write("1. 数据集基本信息:\n")
    f.write(f"   - 数据集形状: {df.shape}\n")
    f.write(f"   - 总样本数: {len(df):,}\n")
    f.write(f"   - 总特征数: {len(df.columns)}\n")
    f.write(f"   - 数值特征数: {len(numeric_features)}\n")
    f.write(f"   - 目标变量: {target_column_name}\n\n")
    f.write("2. 数据质量评估:\n")
    f.write(f"   - 总缺失值: {missing_values.sum():,}\n")
    f.write(f"   - 缺失值比例: {(missing_values.sum() / (len(df) * len(df.columns)) * 100):.2f}%\n")
    f.write(f"   - 包含缺失值的特征数: {(missing_values > 0).sum()}\n\n")
    f.write("3. 目标变量分析:\n")
    f.write(f"   - 均值: {y.mean():.4f}\n")
    f.write(f"   - 标准差: {y.std():.4f}\n")
    f.write(f"   - 偏度: {y.skew():.4f}\n")
    f.write(f"   - 峰度: {y.kurtosis():.4f}\n")
    f.write(f"   - 范围: [{y.min():.4f}, {y.max():.4f}]\n\n")
    f.write("4. 特征相关性分析:\n")
    f.write("   与目标变量相关性最强的5个特征:\n")
    for i, (feat, val) in enumerate(target_corr.head(5).items()):
        f.write(f"   {i + 1}. {feat}: {val:.4f}\n")
    f.write("\n")
    if 'outlier_df' in locals():
        f.write("5. 离群值分析:\n")
        for i, (feat, row) in enumerate(outlier_df.head(5).iterrows()):
            f.write(f"   {i + 1}. {feat}: {row['count']:.0f} ({row['percentage']:.1f}%)\n")

print(f"📄 数据质量报告已保存至: '{quality_report_path}'")

# ===== 总结 =====
print(f"\n" + "=" * 60)
print("✨ 探索性数据分析 (EDA) 完成! ✨")
print("=" * 60)
print(f"📁 所有EDA结果已保存到: '{eda_output_folder}' 文件夹")
print(f"📊 生成的文件包括:")
print(f"   - 缺失值分析 (missing_values_analysis.csv)")
print(f"   - 描述性统计 (descriptive_statistics.csv)")
print(f"   - 目标变量分析图 (target_variable_analysis.png)")
print(f"   - 相关性椭圆热力图 (correlation_heatmap.png)")
print(f"   - 目标变量相关性 (target_correlations.csv)")
print(f"   - 特征散点图 (top_features_scatter_plots.png)")
print(f"   - 特征分布图 (feature_distributions.png)")
print(f"   - 特征箱线图 (feature_boxplots.png)")
print(f"   - 离群值分析 (outlier_analysis.csv)")
print(f"   - 互信息得分 (mutual_information_scores.csv)")
print(f"   - 数据质量报告 (data_quality_report.txt)")

print(f"\n🔍 关键发现:")
print(f"   💎 数据集包含 {len(df):,} 个样本和 {len(feature_names)} 个有效特征")
print(f"   🌟 目标变量 '{target_column_name}' 的偏度为 {y.skew():.3f}")
if abs(y.skew()) > 1:
    print(f"   ⚠️  目标变量偏度较大，建议考虑变换")
print(f"   ✨ 与目标变量相关性最强的特征: '{target_corr.index[0]}' (相关性: {target_corr.iloc[0]:.3f})")
if 'outlier_df' in locals():
    worst_outlier_feature = outlier_df.index[0]
    worst_outlier_pct = outlier_df.iloc[0]['percentage']
    print(f"   🔮 离群值最多的特征: '{worst_outlier_feature}' ({worst_outlier_pct:.1f}%)")

print("-" * 60)
print("数据预处理与EDA全部完成，可继续后续建模（已预留X和y）。")

# =============================================================================
# ===== 2. 数据集划分与12种机器学习模型对比 =====
# =============================================================================
print("\n正在划分训练集和验证集...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

# =============================================================================
# ===== 数据集划分与数据完整性检查 =====
# =============================================================================
# 检查划分后数据的完整性
print(f"\n数据集划分完成。数据完整性检查:")
print(f"训练集: {X_train.shape[0]}样本, 验证集: {X_test.shape[0]}样本")

# 检查训练集和测试集的缺失值
train_missing = X_train.isnull().sum().sum()
test_missing = X_test.isnull().sum().sum()

if train_missing > 0 or test_missing > 0:
    print(f"⚠️  警告: 发现缺失值 - 训练集: {train_missing}, 测试集: {test_missing}")
    print("正在使用训练集的统计量进行填充...")

    # 使用训练集的统计量填充训练集和测试集
    for col in X_train.columns:
        if X_train[col].isnull().sum() > 0:
            if X_train[col].dtype in ['int64', 'float64']:
                fill_value = X_train[col].median()
            else:
                fill_value = X_train[col].mode()[0] if len(X_train[col].mode()) > 0 else 0
            X_train[col].fillna(fill_value, inplace=True)

        if col in X_test.columns and X_test[col].isnull().sum() > 0:
            if X_test[col].dtype in ['int64', 'float64']:
                fill_value = X_train[col].median()  # 使用训练集的统计量
            else:
                fill_value = X_train[col].mode()[0] if len(X_train[col].mode()) > 0 else 0
            X_test[col].fillna(fill_value, inplace=True)

    print("缺失值填充完成。")
else:
    print("✅ 训练集和测试集均无缺失值")

# 最终验证
final_train_missing = X_train.isnull().sum().sum()
final_test_missing = X_test.isnull().sum().sum()
print(f"最终缺失值检查 - 训练集: {final_train_missing}, 测试集: {final_test_missing}")

if final_train_missing == 0 and final_test_missing == 0:
    print("✅ 数据准备完成，可以开始模型训练")
else:
    print("❌ 数据仍然包含缺失值，需要进一步处理")
    # 如果还有缺失值，使用简单填充
    X_train = X_train.fillna(X_train.median())
    X_test = X_test.fillna(X_train.median())
    print("已使用中位数填充剩余缺失值")
print(f"数据集划分完成。训练集: {X_train.shape[0]}样本, 验证集: {X_test.shape[0]}样本。")  # 打印划分结果的样本数量

# 定义12种机器学习模型
models = {
    'XGBoost': xgb.XGBRegressor(random_state=0, eval_metric='rmse'),
    'LightGBM': lgb.LGBMRegressor(random_state=0, verbose=-1),
    'Random Forest': RandomForestRegressor(random_state=0),
    'Gradient Boosting': GradientBoostingRegressor(random_state=0),
    'Extra Trees': ExtraTreesRegressor(random_state=0),
    'AdaBoost': AdaBoostRegressor(random_state=0),
    'Support Vector Machine': SVR(),
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(random_state=0),
    'Lasso Regression': Lasso(random_state=0),
    'Decision Tree': DecisionTreeRegressor(random_state=0),
    'K-Nearest Neighbors': KNeighborsRegressor()
}

print(f"\n开始训练和评估 {len(models)} 种机器学习模型...")

# 存储模型性能结果
model_results = []
trained_models = {}

for name, model in models.items():
    print(f"\n正在训练 {name}...")
    start_time = time.time()
    # 对于需要缩放的模型，创建Pipeline
    if name in ['Support Vector Machine', 'Linear Regression', 'Ridge Regression',
                'Lasso Regression', 'ElasticNet', 'K-Nearest Neighbors']:
        # 创建一个包含缩放和模型的管道
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])
        trainable_model = pipeline
    else:
        # 树模型不需要缩放
        trainable_model = model

    try:
        # 训练模型
        trainable_model.fit(X_train, y_train)

        # 预测
        y_pred_train = trainable_model.predict(X_train)
        y_pred_test = trainable_model.predict(X_test)

        # 计算评估指标
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        train_mae = mean_absolute_error(y_train, y_pred_train)
        test_mae = mean_absolute_error(y_test, y_pred_test)

        # 计算交叉验证分数
        cv_scores = cross_val_score(trainable_model, X_train, y_train, cv=5, scoring='r2')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()

        training_time = time.time() - start_time

        # 存储结果
        # 计算额外的评估指标
        train_mse = mean_squared_error(y_train, y_pred_train)
        test_mse = mean_squared_error(y_test, y_pred_test)

        model_results.append({
            'Model': name,
            'Train_R2': train_r2,
            'Test_R2': test_r2,
            'Train_RMSE': train_rmse,
            'Test_RMSE': test_rmse,
            'Train_MAE': train_mae,
            'Test_MAE': test_mae,
            'Train_MSE': train_mse,
            'Test_MSE': test_mse,
            'CV_R2_Mean': cv_mean,
            'CV_R2_Std': cv_std,
            'Training_Time': training_time
        })

        # 保存训练好的模型
        trained_models[name] = trainable_model

        print(f"  {name} 训练完成:")
        print(f"    训练集 R2: {train_r2:.4f}, 测试集 R2: {test_r2:.4f}")
        print(f"    测试集 RMSE: {test_rmse:.4f}")
        print(f"    测试集 MAE: {test_mae:.4f}")
        print(f"    测试集 MSE: {test_mse:.4f}")
        print(f"    交叉验证 R2: {cv_mean:.4f} (±{cv_std:.4f})")
        print(f"    训练时间: {training_time:.2f}秒")

    except Exception as e:
        print(f"  {name} 训练失败: {str(e)}")
        continue

# 创建结果DataFrame
results_df = pd.DataFrame(model_results)
results_df = results_df.sort_values('Test_R2', ascending=False)

print("\n所有模型训练完成！模型性能排名（按测试集R2排序）:")
print("=" * 80)
for idx, row in results_df.iterrows():
    print(
        f"{idx + 1:2d}. {row['Model']:20s} | 测试R2: {row['Test_R2']:.4f} | 测试RMSE: {row['Test_RMSE']:.4f} | 测试MAE: {row['Test_MAE']:.4f} | 测试MSE: {row['Test_MSE']:.4f} | CV_R2: {row['CV_R2_Mean']:.4f}")

# =============================================================================
# ===== 3. 绘制模型性能对比图 =====
# =============================================================================
print("\n正在绘制模型性能对比图...")

# 创建输出目录
output_dir = "model_comparison_results"
os.makedirs(output_dir, exist_ok=True)

# 设置图表样式
plt.style.use('default')
sns.set_palette("husl")

# 图1: R2分数对比
fig, axes = plt.subplots(2, 3, figsize=(24, 16))
((ax1, ax2, ax3), (ax4, ax5, ax6)) = axes

# R2分数对比
models_sorted = results_df['Model'].tolist()
train_r2_sorted = results_df['Train_R2'].tolist()
test_r2_sorted = results_df['Test_R2'].tolist()

x_pos = np.arange(len(models_sorted))
width = 0.35

bars1 = ax1.bar(x_pos - width / 2, train_r2_sorted, width, label='Train R²', alpha=0.8)
bars2 = ax1.bar(x_pos + width / 2, test_r2_sorted, width, label='Test R²', alpha=0.8)

ax1.set_ylabel('R² Score', fontsize=15, fontname='Times New Roman')
ax1.set_title('(a) Model R² Score Comparison', fontweight='bold', fontsize=15, pad=-10, fontname='Times New Roman',
              loc='center', y=-0.22)
ax1.set_xticks(x_pos)
ax1.set_xticklabels(models_sorted, rotation=30, ha='right', fontname='Times New Roman')
ax1.legend(prop={'family': 'Times New Roman'})

# 设置刻度线标签字体为Times New Roman
for tick in ax1.get_xticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(15)  # 增大x轴刻度字体大小
for tick in ax1.get_yticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(15)  # 增大y轴刻度字体大小
# 确保刻度线与标签对齐
ax1.tick_params(axis='x', which='major', labelsize=15, rotation=30)
ax1.tick_params(axis='y', which='major', labelsize=15)

# 添加数值标签
for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
             f'{height:.3f}', ha='center', va='bottom', fontsize=8, fontname='Times New Roman')
for bar in bars2:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
             f'{height:.3f}', ha='center', va='bottom', fontsize=8, fontname='Times New Roman')

# RMSE对比
test_rmse_sorted = results_df['Test_RMSE'].tolist()
bars3 = ax2.bar(models_sorted, test_rmse_sorted, alpha=0.8, color='coral')
ax2.set_ylabel('RMSE', fontsize=15, fontname='Times New Roman')
ax2.set_title('(b) Model RMSE Comparison (Test Set)', fontweight='bold', fontsize=15, pad=-10,
              fontname='Times New Roman', loc='center', y=-0.22)
ax2.set_xticks(x_pos)
ax2.set_xticklabels(models_sorted, rotation=30, ha='right', fontname='Times New Roman')
ax2.legend(prop={'family': 'Times New Roman'})
# 设置刻度线标签字体为Times New Roman
for tick in ax2.get_xticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(15)  # 增大x轴刻度字体大小
for tick in ax2.get_yticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(15)  # 增大y轴刻度字体大小
# 确保刻度线与标签对齐
ax2.tick_params(axis='x', which='major', labelsize=15, rotation=30)
ax2.tick_params(axis='y', which='major', labelsize=15)

for bar in bars3:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2., height + height * 0.01,
             f'{height:.3f}', ha='center', va='bottom', fontsize=8, fontname='Times New Roman')

# MAE对比
test_mae_sorted = results_df['Test_MAE'].tolist()
bars4 = ax3.bar(models_sorted, test_mae_sorted, alpha=0.8, color='lightblue')
ax3.set_ylabel('MAE', fontsize=15, fontname='Times New Roman')
ax3.set_title('(c) Model MAE Comparison (Test Set)', fontweight='bold', fontsize=15, pad=-10,
              fontname='Times New Roman', loc='center', y=-0.22)
ax3.set_xticks(x_pos)
ax3.set_xticklabels(models_sorted, rotation=30, ha='right', fontname='Times New Roman')
ax3.legend(prop={'family': 'Times New Roman'})
# 设置刻度线标签字体为Times New Roman
for tick in ax3.get_xticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(15)  # 增大x轴刻度字体大小
for tick in ax3.get_yticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(15)  # 增大y轴刻度字体大小
# 确保刻度线与标签对齐
ax3.tick_params(axis='x', which='major', labelsize=15, rotation=30)
ax3.tick_params(axis='y', which='major', labelsize=15)

for bar in bars4:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width() / 2., height + height * 0.01,
             f'{height:.3f}', ha='center', va='bottom', fontsize=8, fontname='Times New Roman')

# MSE对比
test_mse_sorted = results_df['Test_MSE'].tolist()
bars5 = ax4.bar(models_sorted, test_mse_sorted, alpha=0.8, color='lightgreen')
ax4.set_ylabel('MSE', fontsize=15, fontname='Times New Roman')
ax4.set_title('(d) Model MSE Comparison (Test Set)', fontweight='bold', fontsize=15, pad=-10,
              fontname='Times New Roman', loc='center', y=-0.22)
ax4.set_xticks(x_pos)
ax4.set_xticklabels(models_sorted, rotation=30, ha='right', fontname='Times New Roman')
ax4.legend(prop={'family': 'Times New Roman'})
# 设置刻度线标签字体为Times New Roman
for tick in ax4.get_xticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(15)  # 增大x轴刻度字体大小
for tick in ax4.get_yticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(15)  # 增大y轴刻度字体大小
# 确保刻度线与标签对齐
ax4.tick_params(axis='x', which='major', labelsize=15, rotation=30)
ax4.tick_params(axis='y', which='major', labelsize=15)

for bar in bars5:
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width() / 2., height + height * 0.01,
             f'{height:.3f}', ha='center', va='bottom', fontsize=8, fontname='Times New Roman')

# 交叉验证分数对比
cv_means = results_df['CV_R2_Mean'].tolist()
cv_stds = results_df['CV_R2_Std'].tolist()
bars6 = ax5.bar(models_sorted, cv_means, yerr=cv_stds, alpha=0.8, color='gold', capsize=5)
ax5.set_ylabel('Cross-Validation R² Score', fontsize=15, fontname='Times New Roman')
ax5.set_title('(e) Model Cross-Validation Performance Comparison', fontweight='bold', fontsize=15, pad=-10,
              fontname='Times New Roman', loc='center', y=-0.22)
ax5.set_xticks(x_pos)
ax5.set_xticklabels(models_sorted, rotation=30, ha='right', fontname='Times New Roman')
ax5.legend(prop={'family': 'Times New Roman'})
# 设置刻度线标签字体为Times New Roman
for tick in ax5.get_xticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(15)  # 增大x轴刻度字体大小
for tick in ax5.get_yticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(15)  # 增大y轴刻度字体大小
# 确保刻度线与标签对齐
ax5.tick_params(axis='x', which='major', labelsize=15, rotation=30)
ax5.tick_params(axis='y', which='major', labelsize=15)

# 训练时间对比
training_times = results_df['Training_Time'].tolist()
bars7 = ax6.bar(models_sorted, training_times, alpha=0.8, color='orchid')
ax6.set_ylabel('Training Time (seconds)', fontsize=15, fontname='Times New Roman')
ax6.set_title('(f) Model Training Time Comparison', fontweight='bold', fontsize=15, pad=-10, fontname='Times New Roman',
              loc='center', y=-0.22)
ax6.set_xticks(x_pos)
ax6.set_xticklabels(models_sorted, rotation=30, ha='right', fontname='Times New Roman')
ax6.legend(prop={'family': 'Times New Roman'})
# 设置刻度线标签字体为Times New Roman
for tick in ax6.get_xticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(15)  # 增大x轴刻度字体大小
for tick in ax6.get_yticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(15)  # 增大y轴刻度字体大小
# 确保刻度线与标签对齐
ax6.tick_params(axis='x', which='major', labelsize=15, rotation=30)
ax6.tick_params(axis='y', which='major', labelsize=15)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'model_performance_comparison.png'), dpi=300, bbox_inches='tight')
plt.show()

# 综合性能雷达图
print("正在绘制综合性能雷达图...")
top_5_models = results_df.head(5)

# 准备雷达图数据，增加RMSE、MAE、MSE指标
categories = ['Test_R2', 'CV_R2_Mean', 'Training_Speed', 'Test_RMSE', 'Test_MAE', 'Test_MSE']
fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'))

# 归一化数据（训练时间需要反向归一化，时间越短越好；RMSE、MAE、MSE越小越好）
normalized_data = {}
for model_name in top_5_models['Model']:
    model_row = top_5_models[top_5_models['Model'] == model_name].iloc[0]

    # 归一化到0-1之间
    test_r2_norm = (model_row['Test_R2'] - results_df['Test_R2'].min()) / (
            results_df['Test_R2'].max() - results_df['Test_R2'].min())
    cv_r2_norm = (model_row['CV_R2_Mean'] - results_df['CV_R2_Mean'].min()) / (
            results_df['CV_R2_Mean'].max() - results_df['CV_R2_Mean'].min())
    # 训练时间反向归一化（时间越短得分越高）
    time_norm = 1 - (model_row['Training_Time'] - results_df['Training_Time'].min()) / (
            results_df['Training_Time'].max() - results_df['Training_Time'].min())
    # RMSE反向归一化（值越小越好）
    rmse_norm = 1 - (model_row['Test_RMSE'] - results_df['Test_RMSE'].min()) / (
            results_df['Test_RMSE'].max() - results_df['Test_RMSE'].min())
    # MAE反向归一化（值越小越好）
    mae_norm = 1 - (model_row['Test_MAE'] - results_df['Test_MAE'].min()) / (
            results_df['Test_MAE'].max() - results_df['Test_MAE'].min())
    # MSE反向归一化（值越小越好）
    mse_norm = 1 - (model_row['Test_MSE'] - results_df['Test_MSE'].min()) / (
            results_df['Test_MSE'].max() - results_df['Test_MSE'].min())

    normalized_data[model_name] = [test_r2_norm, cv_r2_norm, time_norm, rmse_norm, mae_norm, mse_norm]

# 绘制雷达图
angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]  # 完成圆圈

colors = plt.cm.Set3(np.linspace(0, 1, len(top_5_models)))
for i, model_name in enumerate(top_5_models['Model']):
    values = normalized_data[model_name]
    values += values[:1]  # 完成圆圈

    ax.plot(angles, values, 'o-', linewidth=2, label=model_name, color=colors[i])
    ax.fill(angles, values, alpha=0.25, color=colors[i])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(['Test R²', 'Cross-Validation R²', 'Training Speed', 'Test RMSE', 'Test MAE', 'Test MSE'],
                   fontname='Times New Roman', fontsize=14)
# 调整x轴标签位置，使其与最外的圆圈相切
ax.tick_params(axis='x', pad=20)  # 增加标签与轴的距离
ax.set_ylim(0, 1)
ax.set_title('Top 5 Models Comprehensive Performance Radar Chart', size=16, fontweight='bold', pad=20,
             fontname='Times New Roman')
# 设置y轴刻度标签字体和大小
for label in ax.get_yticklabels():
    label.set_fontname('Times New Roman')
    label.set_fontsize(14)

# 设置图例字体大小
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), prop={'family': 'Times New Roman', 'size': 14})

# 设置角度标签（特征名称）的字体大小
ax.tick_params(axis='x', which='major', labelsize=14)

plt.savefig(os.path.join(output_dir, 'top6_models_radar_chart.png'), dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# ===== 4 统计显著性检验 (Statistical Significance Testing) =====
# =============================================================================
print("\n" + "=" * 70)
print("📊 开始统计显著性检验分析 📊")
print("=" * 70)

# 创建统计检验输出文件夹
stats_test_folder = os.path.join(output_dir, "statistical_significance_tests")
os.makedirs(stats_test_folder, exist_ok=True)
print(f"📁 统计检验结果将保存到: '{stats_test_folder}' 文件夹")

# 导入必要的统计库
from scipy import stats
from scipy.stats import ttest_rel, wilcoxon, normaltest, levene
import itertools
from statsmodels.stats.multitest import multipletests

# ===== 4.1 收集详细的交叉验证分数 =====
print("\n🔬 4.1 收集详细交叉验证分数进行统计检验")
print("-" * 50)

# 选择Top 5模型进行详细分析
top_5_models_names = results_df.head(5)['Model'].tolist()
print(f"📈 将对以下Top 5模型进行统计显著性检验:")
for i, model_name in enumerate(top_5_models_names):
    print(f"   {i + 1}. {model_name}")

# 设置交叉验证参数
from sklearn.model_selection import StratifiedKFold, KFold

cv_folds = 10  # 使用10折交叉验证获得更稳定的结果
random_state = 42

print(f"\n🔄 正在进行 {cv_folds} 折交叉验证收集详细分数...")

# 存储每个模型的详细CV分数
detailed_cv_scores = {}
cv_statistics = {}

for model_name in top_5_models_names:
    print(f"  -> 正在评估: {model_name}")

    # 获取对应的模型
    if model_name in trained_models:
        model = trained_models[model_name]
    else:
        # 如果模型不在已训练模型中，重新创建
        if model_name == 'XGBoost':
            model = xgb.XGBRegressor(random_state=random_state, eval_metric='rmse')
        elif model_name == 'LightGBM':
            model = lgb.LGBMRegressor(random_state=random_state, verbose=-1)
        elif model_name == 'Random Forest':
            model = RandomForestRegressor(random_state=random_state)
        elif model_name == 'Gradient Boosting':
            model = GradientBoostingRegressor(random_state=random_state)
        elif model_name == 'Extra Trees':
            model = ExtraTreesRegressor(random_state=random_state)
        elif model_name == 'AdaBoost':
            model = AdaBoostRegressor(random_state=random_state)
        elif model_name == 'Support Vector Machine':
            model = SVR()
        elif model_name == 'Linear Regression':
            model = LinearRegression()
        elif model_name == 'Ridge Regression':
            model = Ridge(random_state=random_state)
        elif model_name == 'Lasso Regression':
            model = Lasso(random_state=random_state)
        elif model_name == 'ElasticNet':
            model = ElasticNet(random_state=random_state)
        elif model_name == 'Decision Tree':
            model = DecisionTreeRegressor(random_state=random_state)
        elif model_name == 'K-Nearest Neighbors':
            model = KNeighborsRegressor()

    try:
        # 执行详细的交叉验证
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(model, X_train, y_train, cv=kf, scoring='r2', n_jobs=-1)

        # 存储结果
        detailed_cv_scores[model_name] = cv_scores

        # 计算统计量
        cv_statistics[model_name] = {
            'mean': cv_scores.mean(),
            'std': cv_scores.std(),
            'min': cv_scores.min(),
            'max': cv_scores.max(),
            'median': np.median(cv_scores),
            'q25': np.percentile(cv_scores, 25),
            'q75': np.percentile(cv_scores, 75),
            'cv_coefficient': cv_scores.std() / cv_scores.mean() if cv_scores.mean() != 0 else np.inf
        }

        print(f"     ✅ 完成 - 平均R²: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

    except Exception as e:
        print(f"     ❌ 失败: {str(e)}")
        continue

# 显示详细统计信息
print(f"\n📊 详细交叉验证统计结果:")
print(f"{'模型':<20} {'均值':<8} {'标准差':<8} {'中位数':<8} {'最小值':<8} {'最大值':<8} {'变异系数':<10}")
print("-" * 85)
for model_name, stats_dict in cv_statistics.items():
    print(f"{model_name:<20} {stats_dict['mean']:<8.4f} {stats_dict['std']:<8.4f} "
          f"{stats_dict['median']:<8.4f} {stats_dict['min']:<8.4f} {stats_dict['max']:<8.4f} "
          f"{stats_dict['cv_coefficient']:<10.4f}")

# ===== 4.2 正态性检验 =====
print(f"\n🔬 4.2 正态性检验")
print("-" * 30)

normality_results = {}
print(f"{'模型':<20} {'Shapiro-Wilk':<15} {'p-value':<12} {'正态分布':<10}")
print("-" * 60)

for model_name, scores in detailed_cv_scores.items():
    # Shapiro-Wilk检验
    stat, p_value = stats.shapiro(scores)
    is_normal = p_value > 0.05
    normality_results[model_name] = {'statistic': stat, 'p_value': p_value, 'is_normal': is_normal}

    status = "✅ 是" if is_normal else "❌ 否"
    print(f"{model_name:<20} {stat:<15.4f} {p_value:<12.4e} {status:<10}")

# ===== 4.3 配对t检验 =====
print(f"\n📈 4.3 配对t检验 (Paired t-test)")
print("-" * 40)

# 获取最佳模型（排名第一）
best_model = top_5_models_names[0]
print(f"🏆 基准模型（最佳）: {best_model}")

# 进行配对t检验
ttest_results = {}
print(f"\n配对t检验结果:")
print(f"{'模型对比':<30} {'t统计量':<12} {'p-value':<12} {'显著性':<10} {'效应量(d)':<12}")
print("-" * 80)

for i, model_name in enumerate(top_5_models_names[1:], 1):
    if model_name in detailed_cv_scores:
        # 配对t检验
        t_stat, p_value = ttest_rel(detailed_cv_scores[best_model], detailed_cv_scores[model_name])

        # 计算Cohen's d效应量
        mean_diff = detailed_cv_scores[best_model].mean() - detailed_cv_scores[model_name].mean()
        pooled_std = np.sqrt((detailed_cv_scores[best_model].var() + detailed_cv_scores[model_name].var()) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std != 0 else 0

        # 判断显著性
        is_significant = p_value < 0.05
        significance = "🔴 显著" if is_significant else "⚪ 不显著"

        ttest_results[f"{best_model} vs {model_name}"] = {
            't_statistic': t_stat,
            'p_value': p_value,
            'is_significant': is_significant,
            'cohens_d': cohens_d,
            'mean_difference': mean_diff
        }

        comparison_name = f"{best_model} vs {model_name}"
        print(f"{comparison_name:<30} {t_stat:<12.4f} {p_value:<12.4e} {significance:<10} {cohens_d:<12.4f}")

# ===== 4.4 Wilcoxon符号秩检验 =====
print(f"\n📊 4.4 Wilcoxon符号秩检验 (非参数检验)")
print("-" * 45)

wilcoxon_results = {}
print(f"Wilcoxon符号秩检验结果:")
print(f"{'模型对比':<30} {'W统计量':<12} {'p-value':<12} {'显著性':<10}")
print("-" * 70)

for i, model_name in enumerate(top_5_models_names[1:], 1):
    if model_name in detailed_cv_scores:
        # Wilcoxon符号秩检验
        try:
            w_stat, p_value = wilcoxon(detailed_cv_scores[best_model], detailed_cv_scores[model_name])
            is_significant = p_value < 0.05
            significance = "🔴 显著" if is_significant else "⚪ 不显著"

            wilcoxon_results[f"{best_model} vs {model_name}"] = {
                'w_statistic': w_stat,
                'p_value': p_value,
                'is_significant': is_significant
            }

            comparison_name = f"{best_model} vs {model_name}"
            print(f"{comparison_name:<30} {w_stat:<12.4f} {p_value:<12.4e} {significance:<10}")

        except Exception as e:
            print(f"{model_name:<30} {'Error':<12} {'---':<12} {'❌ 失败':<10}")

# ===== 4.5 多重比较校正 =====
print(f"\n🔧 4.5 多重比较校正 (Bonferroni校正)")
print("-" * 40)

# 收集所有p值进行多重比较校正
t_test_p_values = [result['p_value'] for result in ttest_results.values()]
wilcoxon_p_values = [result['p_value'] for result in wilcoxon_results.values()]

if t_test_p_values:
    # Bonferroni校正
    rejected_t, corrected_p_t, _, _ = multipletests(t_test_p_values, method='bonferroni')

    print(f"配对t检验 - Bonferroni校正结果:")
    print(f"{'模型对比':<30} {'原始p值':<12} {'校正p值':<12} {'校正后显著性':<15}")
    print("-" * 75)

    for i, (comparison, result) in enumerate(ttest_results.items()):
        significance = "🔴 显著" if rejected_t[i] else "⚪ 不显著"
        print(f"{comparison:<30} {result['p_value']:<12.4e} {corrected_p_t[i]:<12.4e} {significance:<15}")

if wilcoxon_p_values:
    rejected_w, corrected_p_w, _, _ = multipletests(wilcoxon_p_values, method='bonferroni')

    print(f"\nWilcoxon检验 - Bonferroni校正结果:")
    print(f"{'模型对比':<30} {'原始p值':<12} {'校正p值':<12} {'校正后显著性':<15}")
    print("-" * 75)

    for i, (comparison, result) in enumerate(wilcoxon_results.items()):
        significance = "🔴 显著" if rejected_w[i] else "⚪ 不显著"
        print(f"{comparison:<30} {result['p_value']:<12.4e} {corrected_p_w[i]:<12.4e} {significance:<15}")

# ===== 4.6 可视化统计检验结果 =====
print(f"\n📊 4.6 生成统计检验可视化")
print("-" * 35)

# 绘制交叉验证分数箱线图
plt.figure(figsize=(14, 8))
cv_data = [detailed_cv_scores[model] for model in top_5_models_names if model in detailed_cv_scores]
cv_labels = [model for model in top_5_models_names if model in detailed_cv_scores]

bp = plt.boxplot(cv_data, labels=cv_labels, patch_artist=True, showmeans=True)

# 美化箱线图
colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightyellow', 'lightpink']
for patch, color in zip(bp['boxes'], colors[:len(bp['boxes'])]):
    patch.set_facecolor(color)

plt.ylabel('Cross-Validation R² Score', fontsize=14, fontweight='bold', fontname='Times New Roman')
plt.xticks(rotation=0, ha='center', fontname='Times New Roman', fontsize=14)
plt.xticks(rotation=0, ha='center', fontname='Times New Roman', fontsize=14)

# 确保刻度线与标签对齐
plt.tick_params(axis='x', which='major', labelsize=14, rotation=0, labelrotation=0, labelfontfamily='Times New Roman')
plt.tick_params(axis='y', which='major', labelsize=14, labelfontfamily='Times New Roman')

# 添加统计显著性标记
for i, model in enumerate(cv_labels[1:], 1):
    comparison_key = f"{best_model} vs {model}"
    if comparison_key in ttest_results:
        p_val = ttest_results[comparison_key]['p_value']
        if p_val < 0.001:
            significance_mark = "***"
        elif p_val < 0.01:
            significance_mark = "**"
        elif p_val < 0.05:
            significance_mark = "*"
        else:
            significance_mark = "ns"

        # 在箱线图上方添加显著性标记
        y_pos = max([max(scores) for scores in cv_data]) * (1.02 + i * 0.03)
        plt.text(i + 1, y_pos, significance_mark, ha='center', va='bottom', fontweight='bold', fontsize=12,
                 fontname='Times New Roman')

# 设置刻度线与标签对齐
plt.tick_params(axis='x', which='major', labelsize=14, rotation=0, labelrotation=0, labelfontfamily='Times New Roman')
plt.tick_params(axis='y', which='major', labelsize=14, labelfontfamily='Times New Roman')
plt.tight_layout()
plt.savefig(os.path.join(stats_test_folder, 'cv_scores_boxplot_with_significance.png'),
            dpi=300, bbox_inches='tight')
plt.show()

# 绘制效应量图
if ttest_results:
    plt.figure(figsize=(12, 6))

    comparisons = list(ttest_results.keys())
    effect_sizes = [ttest_results[comp]['cohens_d'] for comp in comparisons]
    p_values = [ttest_results[comp]['p_value'] for comp in comparisons]

    # 创建颜色映射
    colors = ['red' if p < 0.05 else 'gray' for p in p_values]

    bars = plt.bar(range(len(comparisons)), effect_sizes, color=colors, alpha=0.7)

    # 添加效应量解释线
    plt.axhline(y=0.2, color='green', linestyle='--', alpha=0.5, label='Small effect (d=0.2)')
    plt.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='Medium effect (d=0.5)')
    plt.axhline(y=0.8, color='red', linestyle='--', alpha=0.5, label='Large effect (d=0.8)')

    plt.ylabel("Cohen's d (Effect Size)", fontsize=14, fontweight='bold', fontname='Times New Roman')
    plt.title("Effect Size Analysis for Model Comparisons", fontsize=14, fontweight='bold', fontname='Times New Roman')
    plt.xticks(range(len(comparisons)), [comp.replace(f"{best_model} vs ", "") for comp in comparisons],
               rotation=0, ha='center', fontname='Times New Roman')
    plt.legend(prop={'family': 'Times New Roman'})

    # 添加数值标签
    for i, (bar, effect_size) in enumerate(zip(bars, effect_sizes)):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{effect_size:.3f}', ha='center', va='bottom', fontweight='bold', fontname='Times New Roman')

    # 设置刻度线与标签对齐
    plt.tick_params(axis='x', which='major', labelsize=14, rotation=0, labelrotation=0,
                    labelfontfamily='Times New Roman')
    plt.tick_params(axis='y', which='major', labelsize=14, labelfontfamily='Times New Roman')
    plt.tight_layout()
    plt.savefig(os.path.join(stats_test_folder, 'effect_size_analysis.png'),
                dpi=300, bbox_inches='tight')
    plt.show()

# 绘制p值热力图
if len(top_5_models_names) > 1:
    plt.figure(figsize=(10, 8))

    # 创建p值矩阵
    n_models = len(top_5_models_names)
    p_value_matrix = np.ones((n_models, n_models))

    for i, model1 in enumerate(top_5_models_names):
        for j, model2 in enumerate(top_5_models_names):
            if i != j and model1 in detailed_cv_scores and model2 in detailed_cv_scores:
                if f"{model1} vs {model2}" in ttest_results:
                    p_value_matrix[i, j] = ttest_results[f"{model1} vs {model2}"]['p_value']
                elif f"{model2} vs {model1}" in ttest_results:
                    p_value_matrix[i, j] = ttest_results[f"{model2} vs {model1}"]['p_value']

    # 绘制热力图
    mask = p_value_matrix == 1  # 遮盖对角线
    sns.heatmap(p_value_matrix, mask=mask, annot=True, fmt='.3e', cmap='RdYlBu_r',
                xticklabels=top_5_models_names, yticklabels=top_5_models_names,
                cbar_kws={'label': 'p-value'},
                annot_kws={"size": 12}, cbar=True)
    # 设置坐标轴标签字体大小
    plt.xticks(rotation=0, ha='center', fontname='Times New Roman', fontsize=12)
    plt.yticks(rotation=0, fontname='Times New Roman', fontsize=12)
    # 设置colorbar标签字体大小
    cbar = plt.gca().collections[0].colorbar
    cbar.set_label('p-value', fontsize=12, fontname='Times New Roman')
    cbar.ax.tick_params(labelsize=12)

    plt.title('P-value Matrix for Model Comparisons (t-test)', fontsize=12, fontweight='bold',
              fontname='Times New Roman')
    plt.xticks(rotation=0, ha='center', fontname='Times New Roman', fontsize=12)
    plt.yticks(rotation=0, fontname='Times New Roman', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(stats_test_folder, 'pvalue_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.show()

# ===== 4.7 生成统计检验报告 =====
print(f"\n📄 4.7 生成统计检验报告")
print("-" * 30)

# 创建详细的统计报告
report_path = os.path.join(stats_test_folder, 'statistical_significance_report.txt')

with open(report_path, 'w', encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("📊 模型性能统计显著性检验报告\n")
    f.write("=" * 80 + "\n\n")

    f.write("1. 分析概况:\n")
    f.write(f"   - 分析日期: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"   - 分析模型数量: {len(top_5_models_names)}\n")
    f.write(f"   - 交叉验证折数: {cv_folds}\n")
    f.write(f"   - 基准模型: {best_model}\n\n")

    f.write("2. 模型性能统计:\n")
    f.write(f"{'模型':<20} {'均值':<10} {'标准差':<10} {'中位数':<10} {'变异系数':<10}\n")
    f.write("-" * 65 + "\n")
    for model_name, stats_dict in cv_statistics.items():
        f.write(f"{model_name:<20} {stats_dict['mean']:<10.4f} {stats_dict['std']:<10.4f} "
                f"{stats_dict['median']:<10.4f} {stats_dict['cv_coefficient']:<10.4f}\n")
    f.write("\n")

    f.write("3. 正态性检验结果:\n")
    f.write(f"{'模型':<20} {'Shapiro-Wilk统计量':<18} {'p-value':<12} {'正态分布':<10}\n")
    f.write("-" * 65 + "\n")
    for model_name, norm_result in normality_results.items():
        is_normal = "是" if norm_result['is_normal'] else "否"
        f.write(f"{model_name:<20} {norm_result['statistic']:<18.4f} "
                f"{norm_result['p_value']:<12.4e} {is_normal:<10}\n")
    f.write("\n")

    f.write("4. 配对t检验结果:\n")
    f.write(f"{'模型对比':<30} {'t统计量':<12} {'p-value':<12} {'显著性':<10} {'效应量':<10}\n")
    f.write("-" * 80 + "\n")
    for comparison, result in ttest_results.items():
        significance = "显著" if result['is_significant'] else "不显著"
        f.write(f"{comparison:<30} {result['t_statistic']:<12.4f} {result['p_value']:<12.4e} "
                f"{significance:<10} {result['cohens_d']:<10.4f}\n")
    f.write("\n")

    f.write("5. Wilcoxon符号秩检验结果:\n")
    f.write(f"{'模型对比':<30} {'W统计量':<12} {'p-value':<12} {'显著性':<10}\n")
    f.write("-" * 70 + "\n")
    for comparison, result in wilcoxon_results.items():
        significance = "显著" if result['is_significant'] else "不显著"
        f.write(f"{comparison:<30} {result['w_statistic']:<12.4f} {result['p_value']:<12.4e} "
                f"{significance:<10}\n")
    f.write("\n")

    f.write("6. 多重比较校正 (Bonferroni):\n")
    if t_test_p_values:
        f.write("   配对t检验校正结果:\n")
        f.write(f"   {'模型对比':<30} {'原始p值':<12} {'校正p值':<12} {'校正后显著性':<12}\n")
        f.write("   " + "-" * 70 + "\n")
        for i, (comparison, result) in enumerate(ttest_results.items()):
            significance = "显著" if rejected_t[i] else "不显著"
            f.write(f"   {comparison:<30} {result['p_value']:<12.4e} {corrected_p_t[i]:<12.4e} "
                    f"{significance:<12}\n")
        f.write("\n")

    f.write("7. 结论与建议:\n")

    # 统计显著的比较数量
    significant_comparisons = sum(1 for result in ttest_results.values() if result['is_significant'])
    total_comparisons = len(ttest_results)

    f.write(f"   - 总比较次数: {total_comparisons}\n")
    f.write(f"   - 显著差异数量: {significant_comparisons}\n")
    f.write(f"   - 显著比例: {significant_comparisons / total_comparisons * 100:.1f}%\n\n")

    if significant_comparisons > 0:
        f.write("   主要发现:\n")
        for comparison, result in ttest_results.items():
            if result['is_significant']:
                effect_interpretation = ""
                if abs(result['cohens_d']) < 0.2:
                    effect_interpretation = "小效应"
                elif abs(result['cohens_d']) < 0.5:
                    effect_interpretation = "中等效应"
                elif abs(result['cohens_d']) < 0.8:
                    effect_interpretation = "大效应"
                else:
                    effect_interpretation = "非常大效应"

                f.write(f"   * {comparison}: 存在显著差异 (p={result['p_value']:.4e}, "
                        f"效应量={result['cohens_d']:.3f}, {effect_interpretation})\n")
        f.write("\n")
    else:
        f.write("   * 未发现统计显著的模型性能差异\n")
        f.write("   * 建议基于其他因素（如计算效率、可解释性）选择模型\n\n")

    f.write("   统计建议:\n")
    f.write("   * 所有结论基于10折交叉验证结果\n")
    f.write("   * 已进行Bonferroni多重比较校正\n")
    f.write("   * 建议结合业务需求和计算资源综合考虑\n")
    f.write("   * 如需更严格的检验，建议增加交叉验证折数或重复实验\n")

# 保存详细的数值结果
cv_scores_df = pd.DataFrame(detailed_cv_scores)
cv_scores_df.to_csv(os.path.join(stats_test_folder, 'detailed_cv_scores.csv'),
                    index=False, encoding='utf-8-sig')

# 保存统计检验结果
test_results_df = pd.DataFrame(ttest_results).T
test_results_df.to_csv(os.path.join(stats_test_folder, 'ttest_results.csv'),
                       index=True, encoding='utf-8-sig')

wilcoxon_results_df = pd.DataFrame(wilcoxon_results).T
wilcoxon_results_df.to_csv(os.path.join(stats_test_folder, 'wilcoxon_results.csv'),
                           index=True, encoding='utf-8-sig')

# ===== 总结 =====
print(f"\n" + "=" * 70)
print("✅ 统计显著性检验分析完成!")
print("=" * 70)

print(f"📁 所有统计检验结果已保存到: '{stats_test_folder}' 文件夹")
print(f"📊 生成的文件包括:")
print(f"   - 详细交叉验证分数 (detailed_cv_scores.csv)")
print(f"   - 配对t检验结果 (ttest_results.csv)")
print(f"   - Wilcoxon检验结果 (wilcoxon_results.csv)")
print(f"   - 交叉验证分数箱线图 (cv_scores_boxplot_with_significance.png)")
print(f"   - 效应量分析图 (effect_size_analysis.png)")
print(f"   - p值热力图 (pvalue_heatmap.png)")
print(f"   - 统计显著性报告 (statistical_significance_report.txt)")

print(f"\n🔍 关键统计结论:")
best_model_score = cv_statistics[best_model]['mean'] if best_model in cv_statistics else 0
print(f"   🏆 最佳模型: {best_model} (平均R²: {best_model_score:.4f})")

# 输出显著性结论
significant_count = sum(1 for result in ttest_results.values() if result['is_significant'])
total_count = len(ttest_results)

if significant_count > 0:
    print(f"   📈 发现 {significant_count}/{total_count} 个显著差异")
    print(f"   ⚠️  最佳模型在统计学上显著优于部分竞争模型")
else:
    print(f"   📊 未发现统计显著差异 ({total_count} 个比较)")
    print(f"   💡 建议基于计算效率和可解释性选择模型")

# 输出最大效应量
if ttest_results:
    max_effect = max(abs(result['cohens_d']) for result in ttest_results.values())
    max_effect_comparison = max(ttest_results.items(), key=lambda x: abs(x[1]['cohens_d']))
    print(f"   📏 最大效应量: {max_effect:.3f} ({max_effect_comparison[0]})")

print("-" * 70)

# =============================================================================
# ===== 5. 选择最优模型并进行贝叶斯优化 =====
# =============================================================================
best_model_name = results_df.iloc[0]['Model']
print(f"\n最优模型为: {best_model_name}")
print(f"测试集 R² 分数: {results_df.iloc[0]['Test_R2']:.4f}")

# 获取最优模型
best_model = trained_models[best_model_name]

# 绘制未优化模型的回归拟合图
print("\n正在绘制未优化模型的回归拟合图...")
y_train_pred_original = best_model.predict(X_train)
y_test_pred_original = best_model.predict(X_test)

# 计算训练集的指标
r2_train_original = r2_score(y_train, y_train_pred_original)
rmse_train_original = np.sqrt(mean_squared_error(y_train, y_train_pred_original))
mae_train_original = mean_absolute_error(y_train, y_train_pred_original)

# 计算验证集的指标
r2_test_original = r2_score(y_test, y_test_pred_original)
rmse_test_original = np.sqrt(mean_squared_error(y_test, y_test_pred_original))
mae_test_original = mean_absolute_error(y_test, y_test_pred_original)

print(f"\n未优化模型训练集评估指标: R2={r2_train_original:.4f}, RMSE={rmse_train_original:.4f}, MAE={mae_train_original:.4f}")
print(f"未优化模型验证集评估指标: R2={r2_test_original:.4f}, RMSE={rmse_test_original:.4f}, MAE={mae_test_original:.4f}")

plt.figure(figsize=(8, 8), dpi=150)
plt.scatter(y_train, y_train_pred_original, alpha=0.5, label='Train', color='blue')
plt.scatter(y_test, y_test_pred_original, alpha=0.7, label='Validation', color='red', marker='^')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2, label='1:1 (y=x)')
plt.xlabel('Actual Values', fontsize=16, fontname='Times New Roman')
plt.ylabel('Predicted Values', fontsize=16, fontname='Times New Roman')
plt.xticks(fontname='Times New Roman', fontsize=16)
plt.yticks(fontname='Times New Roman', fontsize=16)
plt.title(f'{best_model_name} Regression Fit Plot (Before Optimization)', fontsize=16, fontweight='bold',
          fontname='Times New Roman')
plt.legend(loc='upper left')
plt.grid(False)

metrics_text_original = (
    f'test dataset:\n'
    f'R^2 = {r2_test_original:.4f}\n'
    f'RMSE = {rmse_test_original:.4f}\n'
    f'MAE = {mae_test_original:.4f}\n\n'
    f'train dataset:\n'
    f'R^2 = {r2_train_original:.4f}\n'
    f'RMSE = {rmse_train_original:.4f}\n'
    f'MAE = {mae_train_original:.4f}')

plt.text(0.95, 0.05, metrics_text_original, transform=plt.gca().transAxes, fontsize=12,
         verticalalignment='bottom', horizontalalignment='right',
         bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.5),
         fontname='Times New Roman')

current_path = os.getcwd()
output_main_folder = os.path.join(current_path, 'output')
os.makedirs(output_main_folder, exist_ok=True)
original_fit_plot_path = os.path.join(output_main_folder, 'regression_fit_plot_before_optimization.png')
plt.savefig(original_fit_plot_path, bbox_inches='tight')
print(f"未优化模型回归拟合图已保存至: '{original_fit_plot_path}'")
plt.show()

print(f"\n开始对最优模型 {best_model_name} 进行贝叶斯优化...")

# 设置全局随机种子以确保可重复性
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# 定义贝叶斯优化的目标函数
def objective(trial):
    """贝叶斯优化的目标函数"""

    # 为每次试验设置固定的随机种子
    trial_random_state = RANDOM_STATE + trial.number

    if best_model_name == 'XGBoost':
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'random_state': trial_random_state
        }
        model = xgb.XGBRegressor(**params)

    elif best_model_name == 'LightGBM':
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'random_state': trial_random_state,
            'verbose': -1
        }
        model = lgb.LGBMRegressor(**params)

    elif best_model_name == 'Random Forest':
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 20),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            'random_state': trial_random_state,
            'bootstrap': True
        }
        model = RandomForestRegressor(**params)

    elif best_model_name == 'Support Vector Machine':
        params = {
            'C': trial.suggest_float('C', 0.1, 100, log=True),
            'gamma': trial.suggest_categorical('gamma', ['scale', 'auto']),
            'kernel': trial.suggest_categorical('kernel', ['rbf', 'linear', 'poly']),
            'epsilon': trial.suggest_float('epsilon', 0.01, 1.0)
        }
        model = SVR(**params)

    elif best_model_name == 'Gradient Boosting':
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'random_state': trial_random_state
        }
        model = GradientBoostingRegressor(**params)

    elif best_model_name == 'Extra Trees':
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 20),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            'random_state': trial_random_state,
            'bootstrap': True
        }
        model = ExtraTreesRegressor(**params)

    elif best_model_name == 'Decision Tree':
        params = {
            'max_depth': trial.suggest_int('max_depth', 3, 20),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            'random_state': trial_random_state
        }
        model = DecisionTreeRegressor(**params)

    else:
        # 对于其他模型，返回原始性能
        return results_df[results_df['Model'] == best_model_name]['CV_R2_Mean'].values[0]

    # 使用相同的交叉验证设置评估模型性能
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=kf, scoring='r2', n_jobs=-1)
    return cv_scores.mean()


# 运行贝叶斯优化
print("开始贝叶斯优化超参数搜索...")
study = optuna.create_study(
    direction='maximize',
    sampler=TPESampler(seed=RANDOM_STATE)
)

# 添加进度条
try:
    from tqdm.auto import tqdm

    pbar = tqdm(total=100, desc="贝叶斯优化进度")


    def progress_callback(study, trial):
        pbar.update(1)
        pbar.set_postfix({
            '最佳R²': f"{study.best_value:.4f}",
            '当前R²': f"{trial.value:.4f}" if trial.value else "运行中"
        })


    study.optimize(objective, n_trials=100, callbacks=[progress_callback])
    pbar.close()
except ImportError:
    # 如果没有tqdm，使用普通方式
    study.optimize(objective, n_trials=100, show_progress_bar=True)

print("\n贝叶斯优化完成！")
print(f"最佳参数: {study.best_params}")
print(f"最佳交叉验证 R² 分数: {study.best_value:.4f}")

# 验证最佳参数在交叉验证中的表现
print("\n验证最佳参数性能...")
best_params = study.best_params.copy()

# 确保随机种子一致
if 'random_state' not in best_params:
    best_params['random_state'] = RANDOM_STATE

# 使用最佳参数创建模型
if best_model_name == 'XGBoost':
    optimized_model = xgb.XGBRegressor(**best_params)
elif best_model_name == 'LightGBM':
    optimized_model = lgb.LGBMRegressor(**best_params)
elif best_model_name == 'Random Forest':
    optimized_model = RandomForestRegressor(**best_params)
elif best_model_name == 'Support Vector Machine':
    optimized_model = SVR(**best_params)
elif best_model_name == 'Gradient Boosting':
    optimized_model = GradientBoostingRegressor(**best_params)
elif best_model_name == 'Extra Trees':
    optimized_model = ExtraTreesRegressor(**best_params)
elif best_model_name == 'Decision Tree':
    optimized_model = DecisionTreeRegressor(**best_params)
else:
    optimized_model = best_model

# 使用相同的交叉验证验证最佳参数
kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores_final = cross_val_score(optimized_model, X_train, y_train, cv=kf, scoring='r2', n_jobs=-1)
print(f"最终交叉验证 R²: {cv_scores_final.mean():.4f} (±{cv_scores_final.std():.4f})")

# 训练优化后的模型
optimized_model.fit(X_train, y_train)

# 评估优化后的模型
y_pred_train_opt = optimized_model.predict(X_train)
y_pred_test_opt = optimized_model.predict(X_test)

opt_train_r2 = r2_score(y_train, y_pred_train_opt)
opt_test_r2 = r2_score(y_test, y_pred_test_opt)
opt_test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test_opt))
opt_test_mae = mean_absolute_error(y_test, y_pred_test_opt)

print(f"\n优化前后性能对比 ({best_model_name}):")
print("=" * 60)
print(f"{'指标':<15} {'优化前':<12} {'优化后':<12} {'提升':<12} {'提升百分比':<12}")
print("=" * 60)

original_test_r2 = results_df[results_df['Model'] == best_model_name]['Test_R2'].values[0]
original_test_rmse = results_df[results_df['Model'] == best_model_name]['Test_RMSE'].values[0]
original_test_mae = results_df[results_df['Model'] == best_model_name]['Test_MAE'].values[0]

r2_improvement = opt_test_r2 - original_test_r2
r2_improvement_pct = (r2_improvement / abs(original_test_r2)) * 100 if original_test_r2 != 0 else 0

rmse_improvement = original_test_rmse - opt_test_rmse  # RMSE降低是改进
rmse_improvement_pct = (rmse_improvement / original_test_rmse) * 100 if original_test_rmse != 0 else 0

mae_improvement = original_test_mae - opt_test_mae  # MAE降低是改进
mae_improvement_pct = (mae_improvement / original_test_mae) * 100 if original_test_mae != 0 else 0

print(
    f"{'测试集 R²':<15} {original_test_r2:<12.4f} {opt_test_r2:<12.4f} {r2_improvement:>+10.4f} {r2_improvement_pct:>+10.2f}%")
print(
    f"{'测试集 RMSE':<15} {original_test_rmse:<12.4f} {opt_test_rmse:<12.4f} {rmse_improvement:>+10.4f} {rmse_improvement_pct:>+10.2f}%")
print(
    f"{'测试集 MAE':<15} {original_test_mae:<12.4f} {opt_test_mae:<12.4f} {mae_improvement:>+10.4f} {mae_improvement_pct:>+10.2f}%")

print(f"\n交叉验证与测试集一致性检查:")
print(f"贝叶斯优化最佳CV R²: {study.best_value:.4f}")
print(f"最终验证CV R²: {cv_scores_final.mean():.4f}")
print(f"测试集 R²: {opt_test_r2:.4f}")

# 检查一致性
cv_test_diff = abs(cv_scores_final.mean() - opt_test_r2)
if cv_test_diff > 0.1:
    print(f"⚠️  警告: 交叉验证与测试集结果差异较大 ({cv_test_diff:.4f})")
    print("可能原因: 数据分布不一致或过拟合")
elif cv_test_diff > 0.05:
    print(f"📝 注意: 交叉验证与测试集结果有一定差异 ({cv_test_diff:.4f})")
else:
    print(f"✅ 良好: 交叉验证与测试集结果一致 ({cv_test_diff:.4f})")

# 训练优化后的模型
optimized_model.fit(X_train, y_train)

# 评估优化后的模型
y_pred_train_opt = optimized_model.predict(X_train)
y_pred_test_opt = optimized_model.predict(X_test)

opt_train_r2 = r2_score(y_train, y_pred_train_opt)
opt_test_r2 = r2_score(y_test, y_pred_test_opt)
opt_test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test_opt))
opt_test_mae = mean_absolute_error(y_test, y_pred_test_opt)

print(f"\n优化前后性能对比 ({best_model_name}):")
print("=" * 50)
print(f"{'指标':<15} {'优化前':<12} {'优化后':<12} {'提升':<10}")
print("=" * 50)
original_test_r2 = results_df[results_df['Model'] == best_model_name]['Test_R2'].values[0]
original_test_rmse = results_df[results_df['Model'] == best_model_name]['Test_RMSE'].values[0]
original_test_mae = results_df[results_df['Model'] == best_model_name]['Test_MAE'].values[0]

print(
    f"{'测试集 R²':<15} {original_test_r2:<12.4f} {opt_test_r2:<12.4f} {((opt_test_r2 - original_test_r2) / original_test_r2 * 100):>+7.2f}%")
print(
    f"{'测试集 RMSE':<15} {original_test_rmse:<12.4f} {opt_test_rmse:<12.4f} {((opt_test_rmse - original_test_rmse) / original_test_rmse * 100):>+7.2f}%")
print(f"\n=== 任务完成 ===")
print(f"最优模型: {best_model_name}")
print(f"最终测试集 R² 分数: {opt_test_r2:.4f}")
print(f"最终测试集 RMSE: {opt_test_rmse:.4f}")

print("\n正在绘制训练集与验证集的回归拟合图...")  # 打印开始绘制拟合图的提示
y_train_pred = y_pred_train_opt  # 使用模型对训练集进行预测
y_test_pred = y_pred_test_opt  # 使用模型对测试集进行预测

# 计算训练集的指标
r2_train = r2_score(y_train, y_train_pred)
rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
mae_train = mean_absolute_error(y_train, y_train_pred)

# 计算验证集的指标
r2_test = r2_score(y_test, y_test_pred)
rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))
mae_test = mean_absolute_error(y_test, y_test_pred)

print(f"\n训练集评估指标: R2={r2_train:.4f}, RMSE={rmse_train:.4f}, MAE={mae_train:.4f}")
print(f"验证集评估指标: R2={r2_test:.4f}, RMSE={rmse_test:.4f}, MAE={mae_test:.4f}")

plt.figure(figsize=(8, 8), dpi=150)  # 创建一个新的图形窗口，并设置大小和分辨率
plt.scatter(y_train, y_train_pred, alpha=0.5, label='Train', color='blue')  # 绘制训练集的真实值与预测值的散点图
plt.scatter(y_test, y_test_pred, alpha=0.7, label='Validation', color='red', marker='^')  # 绘制测试集的真实值与预测值的散点图
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2, label='1:1 (y=x)')  # 绘制一条y=x的参考线
plt.xlabel('Actual Values', fontsize=16, fontname='Times New Roman')  # 设置X轴标签
plt.ylabel('Predicted Values', fontsize=16, fontname='Times New Roman')  # 设置Y轴标签
# 设置刻度线标签字体和大小
plt.xticks(fontname='Times New Roman', fontsize=16)
plt.yticks(fontname='Times New Roman', fontsize=16)
# 最优模型拟合
plt.title(f'{best_model_name} Regression Fit Plot', fontsize=16, fontweight='bold',
          fontname='Times New Roman')  # 设置图表标题# 设置图表标题
plt.legend(loc='upper left')  # 显示图例，并放在左上角
plt.grid(False)  # 显示网格线

# 创建一个将在图上显示的文本框
metrics_text = (
    f'test dataset:\n'
    f'R^2 = {r2_test:.4f}\n'
    f'RMSE = {rmse_test:.4f}\n'
    f'MAE = {mae_test:.4f}\n\n'
    f'train dataset:\n'
    f'R^2 = {r2_train:.4f}\n'
    f'RMSE = {rmse_train:.4f}\n'
    f'MAE = {mae_train:.4f}')

# 将文本框放置在图的右下角
plt.text(0.95, 0.05, metrics_text, transform=plt.gca().transAxes, fontsize=12,
         verticalalignment='bottom', horizontalalignment='right',
         bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.5),
         fontname='Times New Roman')
# 定义当前路径是主输出文件夹的路径
current_path = os.getcwd()  # 获取当前脚本所在的目录路径
output_main_folder = os.path.join(current_path, 'output')  # 定义主输出文件

os.makedirs(output_main_folder, exist_ok=True)  # 创建主输出文件夹，如果已存在则不报错
fit_plot_path = os.path.join(output_main_folder, 'regression_fit_plot.png')  # 拼接拟合图的完整保存路径
plt.savefig(fit_plot_path, bbox_inches='tight')  # 保存图形，bbox_inches='tight'可以裁剪掉空白边缘
print(f"回归拟合图已保存至: '{fit_plot_path}'")  # 打印保存路径
plt.show()  # 显示图形

# =============================================================================
# =====6 绘制残差分布图 (Residual Distribution Plot) =====
# =============================================================================
print("\n正在绘制优化后模型的残差分布图并导出 Excel 文件...")

# 计算残差
residuals_train = y_train_pred - y_train
residuals_test = y_test_pred - y_test

# =============================================================================
# 6.1残差统计检验 (Shapiro-Wilk test)
# =============================================================================
from scipy.stats import shapiro

print("\n" + "="*60)
print("📊 残差统计检验分析 (Residual Statistical Tests)")
print("="*60)

for dataset_name, residuals in [('Train', residuals_train), ('Test', residuals_test)]:
    print(f"\n--- {dataset_name} Set Residuals ---")
    
    # 1. Shapiro-Wilk Test (正态性检验)
    # 注意：Shapiro-Wilk 检验通常适用于样本量在 3 到 5000 之间
    n_samples = len(residuals)
    if 3 <= n_samples <= 5000:
        sw_stat, sw_p = shapiro(residuals)
        print(f"  [Shapiro-Wilk Test] W = {sw_stat:.4f}, p-value = {sw_p:.4e}")
        if sw_p > 0.05:
            print(f"  -> 结论: 残差服从正态分布 (p > 0.05)")
        else:
            print(f"  -> 结论: 残差不服从正态分布 (p <= 0.05)")
    else:
        print(f"  [Shapiro-Wilk Test] 跳过 (样本量 {n_samples} 超出推荐范围 [3, 5000])")

print("="*60)

# ------------------------------------------------------------
# 导出残差数据至 Excel（保留原始顺序）
print("正在准备残差数据以导出到 Excel...")

# 构建训练集残差 DataFrame，保留 y_train 的原始索引
df_residuals_train = pd.DataFrame({
    'Dataset': 'Train',
    'Actual_Value': y_train.values,
    'Predicted_Value': y_train_pred,
    'Residual': residuals_train
}, index=y_train.index)   # 关键：保留原始索引

# 构建测试集残差 DataFrame，保留 y_test 的原始索引
df_residuals_test = pd.DataFrame({
    'Dataset': 'Test',
    'Actual_Value': y_test.values,
    'Predicted_Value': y_test_pred,
    'Residual': residuals_test
}, index=y_test.index)

# 合并并恢复原始数据的行顺序
df_residuals_all = pd.concat([df_residuals_train, df_residuals_test])
df_residuals_all.sort_index(inplace=True)          # 按原始索引排序

# 将原始索引放入单独一列，方便在 Excel 中查看（此时 df_residuals_all 的 index 就是原始索引）
df_residuals_all.reset_index(inplace=True)
df_residuals_all.rename(columns={'index': 'Original_Index'}, inplace=True)

# 统计摘要（不受顺序影响）
summary_stats = {
    'Dataset': ['Summary', 'Summary', 'Summary'],
    'Metric': ['Total_Samples', 'Mean_Residual', 'Std_Residual'],
    'Actual_Value': [len(df_residuals_all), np.nan, np.nan],
    'Predicted_Value': [np.nan, np.nan, np.nan],
    'Residual': [np.nan, df_residuals_all['Residual'].mean(), df_residuals_all['Residual'].std()]
}
df_summary = pd.DataFrame(summary_stats)

# 输出路径
residual_excel_path = os.path.join(output_main_folder, 'residual_analysis_data.xlsx')

# 写入 Excel
try:
    with pd.ExcelWriter(residual_excel_path, engine='openpyxl') as writer:
        df_residuals_all.to_excel(writer, sheet_name='Detailed_Residuals', index=False)
        df_summary.to_excel(writer, sheet_name='Summary_Statistics', index=False)
    print(f"✅ 残差数据已成功导出至 Excel: '{residual_excel_path}'")
except Exception as e:
    print(f"❌ 导出 Excel 失败：{e}")
    print("💡 请确保已安装 openpyxl 库 (pip install openpyxl)")

# ------------------------------------------------------------
# 计算 a20-index
def calc_a20_index(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mask = y_true != 0
    if mask.sum() == 0:
        return 0.0
    relative_error = np.abs((y_pred[mask] - y_true[mask]) / y_true[mask])
    return np.mean(relative_error <= 0.20) * 100

a20_train = calc_a20_index(y_train, y_train_pred)
a20_test = calc_a20_index(y_test, y_test_pred)
print(f"✅ 训练集 a20-index: {a20_train:.2f}%")
print(f"✅ 测试集 a20-index: {a20_test:.2f}%")

# ------------------------------------------------------------
# 绘图部分（保持不变）
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), dpi=150)

# 子图 1：残差散点图
ax1.scatter(y_train_pred, residuals_train, alpha=0.5, c='blue', label='Train Residuals', edgecolors='none')
ax1.scatter(y_test_pred, residuals_test, alpha=0.7, c='red', label='Test Residuals', marker='^', edgecolors='none')
ax1.axhline(0, color='black', linestyle='--', linewidth=2, label='Zero Error Line')
ax1.set_xlabel('Predicted Values', fontsize=14, fontname='Times New Roman')
ax1.set_ylabel('Residuals (Predicted - Actual)', fontsize=14, fontname='Times New Roman')
ax1.set_title('(a) Residuals vs. Predicted Values', fontsize=14, fontweight='bold', fontname='Times New Roman')
ax1.legend(prop={'family': 'Times New Roman', 'size': 12})
ax1.grid(True, linestyle=':', alpha=0.6)

# 添加 a20-index 文本框
a20_text = f'Train a20-index: {a20_train:.2f}%\nTest a20-index: {a20_test:.2f}%'
ax1.text(0.05, 0.95, a20_text, transform=ax1.transAxes, fontsize=12,
         verticalalignment='top', horizontalalignment='left',
         bbox=dict(boxstyle='round,pad=0.5', fc='lightblue', alpha=0.8, edgecolor='none'),
         fontname='Times New Roman', fontweight='bold')

for tick in ax1.get_xticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(12)
for tick in ax1.get_yticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(12)

# 子图 2：残差分布直方图 + KDE
counts, bins, patches = ax2.hist(residuals_test, bins=30, alpha=0.6, color='red', density=True, label='Test Residuals')
ax2.hist(residuals_train, bins=30, alpha=0.4, color='blue', density=True, label='Train Residuals')

if len(residuals_test) > 1:
    kde_test = gaussian_kde(residuals_test)
    x_range = np.linspace(min(residuals_test), max(residuals_test), 100)
    ax2.plot(x_range, kde_test(x_range), color='red', linewidth=2, label='Test KDE')

if len(residuals_train) > 1:
    kde_train = gaussian_kde(residuals_train)
    x_min = min(residuals_train.min(), residuals_test.min())
    x_max = max(residuals_train.max(), residuals_test.max())
    x_range_all = np.linspace(x_min, x_max, 100)
    ax2.plot(x_range_all, kde_train(x_range_all), color='blue', linewidth=2, label='Train KDE')

ax2.axvline(0, color='black', linestyle='--', linewidth=2, label='Zero Error')
ax2.set_xlabel('Residuals (Predicted - Actual)', fontsize=14, fontname='Times New Roman')
ax2.set_ylabel('Density', fontsize=14, fontname='Times New Roman')
ax2.set_title('(b) Distribution of Residuals', fontsize=14, fontweight='bold', fontname='Times New Roman')
ax2.legend(prop={'family': 'Times New Roman', 'size': 12})
ax2.grid(True, linestyle=':', alpha=0.6)

for tick in ax2.get_xticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(12)
for tick in ax2.get_yticklabels():
    tick.set_fontname('Times New Roman')
    tick.set_fontsize(12)

plt.suptitle(f'{best_model_name} Residual Analysis', fontsize=16, fontweight='bold', fontname='Times New Roman', y=1.02)
plt.tight_layout()

residual_plot_path = os.path.join(output_main_folder, 'residual_analysis_plot.png')
plt.savefig(residual_plot_path, bbox_inches='tight', dpi=300)
print(f"残差分布图已保存至：'{residual_plot_path}'")
plt.show()

model = optimized_model  # 将优化后的模型赋值给变量 model，方便后续使用
# =============================================================================
# ===== 6.2 经验公式评估与残差分析 =====
# =============================================================================
print("\n" + "="*70)
print("📐 开始经验公式评估分析")
print("="*70)

from scipy.optimize import curve_fit, minimize
from scipy.stats import pearsonr

# 定义 a20-index 计算函数
def calculate_a20_index(y_true, y_pred):
    """
    计算 a20-index：预测值在真实值 ±20% 范围内的样本比例
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # 计算相对误差
    relative_error = np.abs((y_pred - y_true) / y_true)
    
    # 计算在 ±20% 范围内的样本比例
    a20 = np.mean(relative_error <= 0.20) * 100
    
    return a20

# 定义评估指标计算函数
def calculate_metrics(y_true, y_pred, model_name):
    """
    计算并打印模型的所有评估指标
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # 移除 NaN 和无穷大值
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]
    
    if len(y_true_clean) == 0:
        print(f"  ⚠️  {model_name}: 无有效数据")
        return None
    
    # 计算指标
    r2 = r2_score(y_true_clean, y_pred_clean)
    rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
    mae = mean_absolute_error(y_true_clean, y_pred_clean)
    a20 = calculate_a20_index(y_true_clean, y_pred_clean)
    
    print(f"\n📊 {model_name} 评估指标:")
    print(f"   a20-index: {a20:.2f}%")
    print(f"   R²: {r2:.4f}")
    print(f"   RMSE: {rmse:.4f}")
    print(f"   MAE: {mae:.4f}")
    
    # 新增：残差统计检验 (Shapiro-Wilk test)
    residuals = y_pred_clean - y_true_clean
    from scipy.stats import shapiro
    n_res = len(residuals)
    
    # 1. Shapiro-Wilk Test (正态性检验)
    if 3 <= n_res <= 5000:
        sw_stat, sw_p = shapiro(residuals)
        print(f"   Shapiro-Wilk test (Normality): W={sw_stat:.4f}, p-value={sw_p:.4e}")
        if sw_p > 0.05:
            print(f"   -> 结论: 残差服从正态分布 (p > 0.05)")
        else:
            print(f"   -> 结论: 残差不服从正态分布 (p <= 0.05)")
    else:
        print(f"   Shapiro-Wilk test: Skipped (sample size {n_res} out of range [3, 5000])")

    return {
        'model': model_name,
        'a20_index': a20,
        'r2': r2,
        'rmse': rmse,
        'mae': mae,
        'y_true': y_true_clean,
        'y_pred': y_pred_clean
    }

# 定义残差分布图绘制函数
def plot_residual_distribution(y_true, y_pred, model_name, save_folder):
    """
    绘制残差分布图
    """
    residuals = np.array(y_pred) - np.array(y_true)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), dpi=150)
    
    # 子图1: 残差 vs 预测值散点图
    ax1.scatter(y_pred, residuals, alpha=0.6, color='#FF6B6B', edgecolors='white', linewidth=0.5)
    ax1.axhline(0, color='black', linestyle='--', linewidth=2, label='Zero Error Line')
    ax1.set_xlabel('Predicted Values', fontsize=14, fontname='Times New Roman')
    ax1.set_ylabel('Residuals (Predicted - Actual)', fontsize=14, fontname='Times New Roman')
    ax1.set_title(f'(a) {model_name} - Residuals vs. Predicted', fontsize=14, fontweight='bold', fontname='Times New Roman')
    ax1.legend(prop={'family': 'Times New Roman', 'size': 12})
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    for tick in ax1.get_xticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontsize(12)
    for tick in ax1.get_yticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontsize(12)
    
    # 子图2: 残差分布直方图 + KDE
    counts, bins, patches = ax2.hist(residuals, bins=30, alpha=0.6, color='#FF6B6B', density=True, label='Residuals')
    
    if len(residuals) > 1:
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(residuals)
        x_range = np.linspace(min(residuals), max(residuals), 100)
        ax2.plot(x_range, kde(x_range), color='#A23B72', linewidth=2, label='KDE')
    
    ax2.axvline(0, color='black', linestyle='--', linewidth=2, label='Zero Error')
    ax2.set_xlabel('Residuals (Predicted - Actual)', fontsize=14, fontname='Times New Roman')
    ax2.set_ylabel('Density', fontsize=14, fontname='Times New Roman')
    ax2.set_title(f'(b) {model_name} - Distribution of Residuals', fontsize=14, fontweight='bold', fontname='Times New Roman')
    ax2.legend(prop={'family': 'Times New Roman', 'size': 12})
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    for tick in ax2.get_xticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontsize(12)
    for tick in ax2.get_yticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontsize(12)
    
    plt.suptitle(f'{model_name} Residual Analysis', fontsize=16, fontweight='bold', fontname='Times New Roman', y=1.02)
    plt.tight_layout()
    
    # 保存图形
    sanitized_name = sanitize_filename(model_name)
    residual_plot_path = os.path.join(save_folder, f'residual_analysis_{sanitized_name}.png')
    plt.savefig(residual_plot_path, bbox_inches='tight', dpi=300)
    print(f"  ✅ {model_name} 残差分布图已保存至: '{residual_plot_path}'")
    plt.show()
    
    return residuals

# 创建经验公式输出文件夹
empirical_folder = os.path.join(output_main_folder, 'empirical_models')
os.makedirs(empirical_folder, exist_ok=True)

# =============================================================================
# 经验公式 1: σN = σ0 *(b*N+c)
# =============================================================================
print("\n" + "-"*70)
print(" 经验公式 1: σN = σ0 * (b * N + c)")
print("-"*70)

# 定义经验公式1的函数
def empirical_model_1(N, sigma0, b, c):
    """
    σN = σ0 * (b * N + c)
    """
    return sigma0 * (b * N + c)

# 从原始数据中提取变量（需要根据实际数据调整列名）
# 假设：sigma0_col 是初始强度列，N_col 是循环次数列
# 请根据实际情况修改这些列名
mask = np.isclose(df['NFTC'], 0)   # 若 NFTC 是整型可直接用 df['NFTC'] == 0
if mask.sum() == 0:
    raise ValueError("数据中没有 NFTC=0 的行，无法获取初始强度！")
sigma0_value = df.loc[mask, 'UCS'].iloc[0]   # 取第一个
df['NFTC为0时UCS值'] = sigma0_value
sigma0_col = 'NFTC为0时UCS值'  # NFTC为0时UCS值
N_col = 'NFTC'  # 请替换为实际的循环次数列名

# 检查列是否存在
if sigma0_col in df.columns and N_col in df.columns:
    sigma0_values = df[sigma0_col].values
    N_values = df[N_col].values
    y_true_emp1 = y.values  # 目标变量 UCS
    
    # 拟合参数 b, c
    print("\n🔧 正在拟合经验公式1的参数...")
    try:
        # 定义误差函数
        def error_func_1(params):
            b, c = params
            y_pred = empirical_model_1(N_values, sigma0_values, b, c)
            return np.sum((y_true_emp1 - y_pred) ** 2)
        
        # 使用优化算法拟合参数
        # 初始猜测值 b=0, c=1 (此时公式退化为 σN = σ0，符合物理意义)
        result = minimize(error_func_1, x0=[0.0, 1.0], method='L-BFGS-B')
        b_optimal, c_optimal = result.x
        
        print(f"  ✅ 拟合完成: b = {b_optimal:.6f}, c = {c_optimal:.6f}")
        
        # 计算预测值
        y_pred_emp1 = empirical_model_1(N_values, sigma0_values, b_optimal, c_optimal)
        
        # 计算评估指标
        metrics_emp1 = calculate_metrics(y_true_emp1, y_pred_emp1, "Empirical Model 1 (σN=σ0*(b*N+c))")
        
        # 绘制残差分布图
        if metrics_emp1:
            residuals_emp1 = plot_residual_distribution(
                metrics_emp1['y_true'], 
                metrics_emp1['y_pred'],
                "Empirical Model 1",
                empirical_folder
            )
            
            # 保存预测结果
            df_emp1 = pd.DataFrame({
                'Actual_UCS': y_true_emp1,
                'Predicted_UCS': y_pred_emp1,
                'Residual': residuals_emp1
            })
            emp1_csv_path = os.path.join(empirical_folder, 'empirical_model_1_predictions.csv')
            df_emp1.to_csv(emp1_csv_path, index=False, encoding='utf-8-sig')
            print(f"  ✅ 经验公式1预测结果已保存至: '{emp1_csv_path}'")
            
    except Exception as e:
        print(f"  ❌ 经验公式1拟合失败: {e}")
else:
    print(f"  ⚠️  未找到必需的列: sigma0_col='{sigma0_col}', N_col='{N_col}'")
    print(f"  💡 请根据实际数据修改代码中的列名")
    print(f"  📋 可用的列: {df.columns.tolist()}")

# =============================================================================
# 经验公式 2: σN = σ0 * [(β0 + β1*σ0 + β2*n0)/σ0] ^0.05N
# =============================================================================
print("\n" + "-"*70)
print("📐 经验公式 2: σN = σ0 * [(β0 + β1*σ0 + β2*n0)/σ0] ^ (0.05 * N)")
print("-"*70)

# 定义经验公式2的函数
def empirical_model_2(N, sigma0, n0, beta0, beta1, beta2):
    """
    经验公式 2: σN = σ0 * [(β0 + β1*σ0 + β2*n0) / σ0] ^ (0.05 * N)
    """
    # 避免数值溢出、除零和无效值错误
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        # 计算括号内的分子部分
        numerator = beta0 + beta1 * sigma0 + beta2 * n0
        # 计算底数: (β0 + β1*σ0 + β2*n0) / σ0
        base_term = numerator / sigma0
        # 计算指数: 0.05 * N
        exponent = 0.05 * N
        # 计算最终结果
        result = sigma0 * np.power(base_term, exponent)
        # 处理无穷大、NaN以及负数底数开方产生的复数（统一转为NaN）
        result = np.where(np.isfinite(result), result, np.nan)
    return result

# 从原始数据中提取变量（需要根据实际数据调整列名）
# 假设：sigma0_col 是初始强度列，N_col 是循环次数列
# 请根据实际情况修改这些列名
mask = np.isclose(df['NFTC'], 0)   # 若 NFTC 是整型可直接用 df['NFTC'] == 0
if mask.sum() == 0:
    raise ValueError("数据中没有 NFTC=0 的行，无法获取初始强度！")
sigma0_value = df.loc[mask, 'UCS'].iloc[0]   # 取第一个
df['NFTC为0时UCS值'] = sigma0_value
sigma0_col = 'NFTC为0时UCS值'  # NFTC为0时UCS值
N_col = 'NFTC'  # 请替换为实际的循环次数列名
# 从原始数据中提取变量
# 假设：n0_col 是另一个初始参数列
mask = np.isclose(df['NFTC'], 0)   # 若 NFTC 为整型，可直接 df['NFTC'] == 0
if mask.sum() == 0:
    raise ValueError("数据中没有 NFTC=0 的行，无法获取初始孔隙度！")
porosity_value = df.loc[mask, 'Porosity'].iloc[0]   # 取第一个值
df['NFTC为0时Porosity值'] = porosity_value
n0_col = 'NFTC为0时Porosity值'  # 请替换为实际的列名

# 检查列是否存在
if sigma0_col in df.columns and N_col in df.columns and n0_col in df.columns:
    sigma0_values = df[sigma0_col].values
    N_values = df[N_col].values
    n0_values = df[n0_col].values
    y_true_emp2 = y.values  # 目标变量 UCS
    
    # 拟合参数 β0, β1, β2
    print("\n🔧 正在拟合经验公式2的参数...")
    try:
        # 定义误差函数
        def error_func_2(params):
            beta0, beta1, beta2 = params
            y_pred = empirical_model_2(N_values, sigma0_values, n0_values, beta0, beta1, beta2)
            # 移除NaN值
            mask = np.isfinite(y_pred)
            if mask.sum() == 0:
                return 1e10
            return np.sum((y_true_emp2[mask] - y_pred[mask]) ** 2)
        
        # 使用优化算法拟合参数
        result = minimize(error_func_2, x0=[1.0, 0.01, 0.01], method='L-BFGS-B')
        beta0_optimal, beta1_optimal, beta2_optimal = result.x
        
        print(f"  ✅ 拟合完成:")
        print(f"     β0 = {beta0_optimal:.6f}")
        print(f"     β1 = {beta1_optimal:.6f}")
        print(f"     β2 = {beta2_optimal:.6f}")
        
        # 计算预测值
        y_pred_emp2 = empirical_model_2(N_values, sigma0_values, n0_values, 
                                        beta0_optimal, beta1_optimal, beta2_optimal)
        
        # 移除NaN值
        mask_valid = np.isfinite(y_pred_emp2)
        y_true_emp2_valid = y_true_emp2[mask_valid]
        y_pred_emp2_valid = y_pred_emp2[mask_valid]
        
        # 计算评估指标
        metrics_emp2 = calculate_metrics(y_true_emp2_valid, y_pred_emp2_valid, 
                                        "Empirical Model 2 (σN = σ0 * [(β0 + β1*σ0 + β2*n0)/σ0] ^ (0.05 * N))")
        
        # 绘制残差分布图
        if metrics_emp2:
            residuals_emp2 = plot_residual_distribution(
                metrics_emp2['y_true'], 
                metrics_emp2['y_pred'],
                "Empirical Model 2",
                empirical_folder
            )
            
            # 保存预测结果
            df_emp2 = pd.DataFrame({
                'Actual_UCS': y_true_emp2_valid,
                'Predicted_UCS': y_pred_emp2_valid,
                'Residual': residuals_emp2
            })
            emp2_csv_path = os.path.join(empirical_folder, 'empirical_model_2_predictions.csv')
            df_emp2.to_csv(emp2_csv_path, index=False, encoding='utf-8-sig')
            print(f"  ✅ 经验公式2预测结果已保存至: '{emp2_csv_path}'")
            
    except Exception as e:
        print(f"  ❌ 经验公式2拟合失败: {e}")
        import traceback
        traceback.print_exc()
else:
    print(f"  ⚠️  未找到必需的列: sigma0_col='{sigma0_col}', N_col='{N_col}', n0_col='{n0_col}'")
    print(f"  💡 请根据实际数据修改代码中的列名")
    print(f"   可用的列: {df.columns.tolist()}")

# =============================================================================
#6.3 经验公式对比总结
# =============================================================================
print("\n" + "="*70)
print("📊 经验公式评估总结")
print("="*70)

# 收集所有经验公式的结果
empirical_results = []

if 'metrics_emp1' in locals() and metrics_emp1:
    empirical_results.append(metrics_emp1)
    
if 'metrics_emp2' in locals() and metrics_emp2:
    empirical_results.append(metrics_emp2)

if empirical_results:
    # 创建对比表格
    print("\n📋 经验公式性能对比:")
    print(f"{'模型':<50} {'a20-index (%)':<15} {'R²':<10} {'RMSE':<10} {'MAE':<10}")
    print("-"*95)
    
    for metrics in empirical_results:
        print(f"{metrics['model']:<50} {metrics['a20_index']:>12.2f}% {metrics['r2']:>10.4f} {metrics['rmse']:>10.4f} {metrics['mae']:>10.4f}")
    
    # 保存对比结果
    comparison_df = pd.DataFrame(empirical_results)
    comparison_csv_path = os.path.join(empirical_folder, 'empirical_models_comparison.csv')
    comparison_df[['model', 'a20_index', 'r2', 'rmse', 'mae']].to_csv(
        comparison_csv_path, index=False, encoding='utf-8-sig'
    )
    print(f"\n✅ 经验公式对比结果已保存至: '{comparison_csv_path}'")
    
    # 找出最佳经验公式
    best_empirical = max(empirical_results, key=lambda x: x['r2'])
    print(f"\n🏆 最佳经验公式: {best_empirical['model']}")
    print(f"   R² = {best_empirical['r2']:.4f}")
else:
    print("\n⚠️  没有成功评估的经验公式")

print("\n" + "="*70)
print("✅ 经验公式评估分析完成!")
print("="*70)
print(f"📁 所有经验公式分析结果已保存到: '{empirical_folder}' 文件夹")


# =============================================================================
# ===== 7. SHAP分析 (所有计算基于X_test) =====
# =============================================================================
print("\n正在使用最佳模型在 *测试集* 上计算SHAP值...")  # 打印开始在测试集上计算SHAP值的提示
explainer = shap.Explainer(model)  # 使用训练好的最佳模型创建一个SHAP解释器
print("正在计算主效应SHAP值 (基于X_test)...")  # 打印开始计算主效应SHAP值的提示
shap_values_obj = explainer(X_test)  # 将测试集数据传入解释器，计算每个样本每个特征的SHAP值
shap_values = shap_values_obj.values  # 从SHAP解释对象中提取SHAP值矩阵
print("主效应SHAP值计算完成。")  # 打印计算完成的提示

print("\n正在计算SHAP交互效应值 (基于X_test)...")  # 打印开始计算交互效应SHAP值的提示
shap_interaction_values = explainer.shap_interaction_values(X_test)  # 计算SHAP交互效应值，
print("SHAP交互效应值计算完成。")  # 打印计算完成的提示

print("\n正在根据 SHAP 值对特征进行排序...")  # 打印开始排序特征的提示
mean_shap = np.abs(shap_values).mean(axis=0)  # 计算每个特征的SHAP绝对值的平均值，作为其重要性度量
shap_df = pd.DataFrame({  # 创建一个DataFrame来存储特征名和其重要性
    "feature": feature_names,  # 特征名称列
    "mean_shap": mean_shap  # 平均绝对SHAP值列
}).sort_values("mean_shap", ascending=False)  # 按重要性降序排序
sorted_features = shap_df["feature"].values  # 获取排序后的特征名称列表
print("特征排序完成。")  # 打印排序完成的提示

X_test_sorted = X_test[sorted_features]  # 按照排序后的特征顺序，重新排列测试集的列
orig_index = [feature_names.index(f) for f in sorted_features]  # 获取排序后特征在原始特征列表中的索引
shap_values_sorted = shap_values[:, orig_index]  # 按照新的特征顺序，重新排列SHAP值矩阵的列
shap_interaction_values_sorted = shap_interaction_values[:, orig_index][:, :, orig_index]  # 同样，重新排列交互效应值矩阵的行和列


# =============================================================================
# ===== 通用辅助函数 =====
# =============================================================================
def bootstrap_lowess_ci(x, y, n_boot=200, frac=0.5, ci_level=0.95):  # 定义一个函数，用bootstrap方法计算lowess平滑的置信区间
    """
    使用bootstrap方法计算lowess平滑的置信区间。
    参数说明:
    x (pd.Series): 模型的输入特征（自变量）。
    y (pd.Series): 模型的输出或真实值（因变量）。
    n_boot (int): bootstrap抽样的次数。次数越多，置信区间的估计越稳定，但计算成本也越高。默认为200次。
    frac (float): lowess平滑器中使用的样本比例。这个值控制平滑的程度，介于0和1之间。
                  值越小，曲线越贴近数据点；值越大，曲线越平滑。默认为0.5。
    ci_level (float): 置信区间的水平。例如，0.95表示计算95%的置信区间。默认为0.95。
    返回:
    tuple: (主平滑曲线, (x轴范围, 置信下界, 置信上界)) 或 (None, None)
    """
    if len(x) < 10: return None, None  # 如果样本点太少，则不进行计算
    boot_lines = []  # 初始化一个列表，用于存储每次bootstrap抽样得到的平滑曲线
    x_range = np.linspace(x.min(), x.max(), 100)  # 在x的范围内生成100个等间距点，用于插值
    for _ in range(n_boot):  # 循环进行n_boot次bootstrap抽样
        sample_indices = np.random.choice(len(x), len(x), replace=True)  # 有放回地抽取样本索引
        x_sample, y_sample = x.iloc[sample_indices], y[sample_indices]  # 根据索引获取抽样数据
        sorted_indices = np.argsort(x_sample)  # 对抽样的x值进行排序
        x_sorted, y_sorted = x_sample.iloc[sorted_indices].values, y_sample[sorted_indices]  # 获取排序后的x和y
        if len(np.unique(x_sorted)) < 2: continue  # 如果抽样后x的唯一值少于2个，则跳过此次循环
        smoothed = lowess(y_sorted, x_sorted, frac=frac)  # 对抽样数据进行lowess平滑
        interp_func = np.interp(x_range, smoothed[:, 0], smoothed[:, 1])  # 将平滑结果插值到x_range上
        boot_lines.append(interp_func)  # 将插值后的曲线添加到列表中
    if not boot_lines: return None, None  # 如果未能生成任何bootstrap曲线，则返回None
    sorted_indices_orig = np.argsort(x)  # 对原始x数据进行排序
    x_sorted_orig, y_sorted_orig = x.iloc[sorted_indices_orig].values, y[sorted_indices_orig]  # 获取排序后的原始x和y
    main_smoothed = lowess(y_sorted_orig, x_sorted_orig, frac=frac)  # 对完整的原始数据进行lowess平滑，作为主曲线
    boot_lines_arr = np.array(boot_lines)  # 将bootstrap曲线列表转换为numpy数组
    alpha = (1 - ci_level) / 2  # 计算置信水平对应的alpha值
    lower_bound, upper_bound = np.quantile(boot_lines_arr, alpha, axis=0), np.quantile(boot_lines_arr, 1 - alpha,
                                                                                       axis=0)  # 计算每个点的上下置信边界
    return main_smoothed, (x_range, lower_bound, upper_bound)  # 返回主平滑曲线和置信区间数据


def find_and_plot_crossings(ax, x_curve, y_curve, color, base_y_offset=0.9):  # 定义一个函数，用于寻找并绘制曲线与y=0的交点（阈值）
    """
    在给定的Matplotlib Axes上寻找并绘制一条曲线与y=0轴的交点（阈值）。
    该函数通过线性插值精确计算交点位置，并用垂直虚线和文本标签在图上标记出来。
    文本标签会自动上下交错排列以避免重叠。
    参数说明:
    ax (matplotlib.axes.Axes): 要在其上绘图的Matplotlib子图对象。
    x_curve (np.array): 曲线的x坐标数组。
    y_curve (np.array): 曲线的y坐标数组。函数将寻找此曲线与y=0的交点。
    color (str): 用于绘制垂直线和文本背景的颜色。应与对应曲线的颜色匹配。
    base_y_offset (float): 控制文本标签垂直位置的基准偏移量，相对于y轴的高度。
                           默认为0.9，即从顶部向下10%的位置开始，然后交替向下排列。
    """
    sign_changes = np.where(np.diff(np.sign(y_curve)))[0]  # 找到y值符号发生变化的位置
    for i, k in enumerate(sign_changes):  # 遍历所有符号变化点
        x1, y1, x2, y2 = x_curve[k], y_curve[k], x_curve[k + 1], y_curve[k + 1]  # 获取变化点前后的坐标
        if (y2 - y1) == 0: continue  # 避免除以零
        x_root = x1 - y1 * (x2 - x1) / (y2 - y1)  # 使用线性插值计算交点的x坐标（根）
        ax.axvline(x=x_root, color=color, linestyle='--', linewidth=1)  # 在交点位置绘制一条垂直虚线
        y_text_position = ax.get_ylim()[1] * (base_y_offset - (i % 2) * 0.1)  # 计算文本标签的y坐标，使其上下交错防止重叠
        ax.text(x_root, y_text_position, f' {x_root:.2f} ', color='white', backgroundcolor=color, ha='center',
                va='center', fontsize=9, fontname='Times New Roman',
                bbox=dict(facecolor=color, edgecolor='none', pad=1))  # 在垂直线上方添加文本标签显示交点值


def find_roots(x_curve, y_curve):  # 定义一个函数，只计算曲线与y=0的交点，不绘图
    """
    计算一条曲线与y=0轴的所有交点（即方程的根），但不进行绘图。
    该函数通过线性插值法来精确估算交点的x坐标值。
    参数说明:
    x_curve (np.array): 曲线的x坐标数组。
    y_curve (np.array): 曲线的y坐标数组。函数将寻找此曲线与y=0的交点。
    返回:
    list: 一个包含所有计算出的交点（根）的x坐标值的列表。如果不存在交点，则返回空列表。
    """
    roots = []  # 初始化一个列表用于存储交点
    sign_changes = np.where(np.diff(np.sign(y_curve)))[0]  # 找到y值符号发生变化的位置
    for k in sign_changes:  # 遍历所有符号变化点
        x1, y1, x2, y2 = x_curve[k], y_curve[k], x_curve[k + 1], y_curve[k + 1]  # 获取变化点前后的坐标
        if (y2 - y1) == 0: continue  # 避免除以零
        x_root = x1 - y1 * (x2 - x1) / (y2 - y1)  # 使用线性插值计算交点的x坐标
        roots.append(x_root)  # 将计算出的交点添加到列表中
    return roots  # 返回所有交点的列表


# =============================================================================
# ===== 8. SHAP总览图与依赖图绘制=====
# =============================================================================

print("\n正在绘制 SHAP 特征重要性总览图...")  # 打印开始绘制总览图的提示
fig = plt.figure(figsize=(10, 10), dpi=300)  # 创建一个新的图形窗口
ax_sw = fig.add_axes([0.32, 0.11, 0.59, 0.77])  # 在图中添加一个子图(axes)用于绘制蜂群图(swarm plot)
ax_bar = ax_sw.twiny()  # 创建一个共享y轴的第二个x轴，用于绘制条形图
ax_bar.set_zorder(0);  # 将条形图坐标轴置于底层
ax_sw.set_zorder(1);  # 将蜂群图坐标轴置于顶层
ax_sw.patch.set_alpha(0)  # 将顶层坐标轴的背景设置为透明

y_pos = np.arange(len(sorted_features))[::-1]  # 计算每个特征在y轴上的位置
ax_bar.barh(y=y_pos, width=shap_df["mean_shap"].values, height=0.6, color="blue", alpha=0.5, edgecolor="none",
            zorder=0)  # 绘制水平条形图，表示每个特征的平均重要性
xlim_bar = shap_df["mean_shap"].values.max() * 1.05  # 计算条形图x轴的上限
ax_bar.set_xlim(0, xlim_bar)  # 设置条形图x轴的范围
xticks_bar = np.linspace(0, xlim_bar, 5)  # 计算条形图x轴的刻度
ax_bar.set_xticks(xticks_bar)  # 设置条形图x轴的刻度
ax_bar.set_xticklabels([f"{x:.2f}" for x in xticks_bar], fontname='Times New Roman')  # 设置条形图x轴的刻度标签格式
ax_bar.set_xlabel("Mean (|SHAP| value)", fontsize=10, fontname='Times New Roman')  # 设置条形图x轴的标签
ax_bar.set_yticks(y_pos)  # 设置y轴刻度位置（与蜂群图共享）

max_abs_shap = np.abs(shap_values_sorted).max()  # 计算所有SHAP值的最大绝对值
xlim_sw = max_abs_shap * 1.1  # 计算蜂群图x轴的范围
ax_sw.set_xlim(-xlim_sw, xlim_sw)  # 设置蜂群图x轴的范围
sw_xticks = np.linspace(-xlim_sw, xlim_sw, 5)  # 计算蜂群图x轴的刻度
ax_sw.set_xticks(sw_xticks)  # 设置蜂群图x轴的刻度
ax_sw.set_xticklabels([f"{x:.2f}" for x in sw_xticks], fontname='Times New Roman')  # 设置蜂群图x轴的刻度标签格式
ax_sw.set_xlabel("SHAP value (impact on model output)", fontsize=10, fontname='Times New Roman')  # 设置蜂群图x轴的标签

expl_main = shap.Explanation(  # 创建一个SHAP的Explanation对象，这是新版shap库绘图所需的标准格式
    values=shap_values_sorted,  # 排序后的SHAP值
    data=X_test_sorted.values,  # 排序后的特征值
    feature_names=list(sorted_features),  # 排序后的特征名
    base_values=shap_values_obj.base_values[0]  # 模型的基准值
)
# 将当前轴设置为 ax_sw
plt.sca(ax_sw)
# 然后不带 ax 参数调用
shap.summary_plot(shap_values_sorted, X_test_sorted,
                  max_display=len(sorted_features),
                  plot_type="dot",
                  show=False)
# 在指定的子图上绘制蜂群图
ax_sw.set_yticks(y_pos)  # 设置y轴刻度位置
ax_sw.set_yticklabels(sorted_features, fontsize=12, fontname='Times New Roman')  # 设置y轴刻度标签（特征名称）
ax_sw.tick_params(axis='y', length=4)  # 调整y轴刻度线的长度

# ===== 移除顶部和右侧的图框 =====
ax_sw.spines['top'].set_visible(False)
ax_sw.spines['right'].set_visible(False)
ax_sw.spines['right'].set_visible(False)
ax_bar.spines['top'].set_visible(False)
ax_bar.spines['right'].set_visible(False)

combined_image_path = os.path.join(output_main_folder, 'combined_shap_summary_plot.png')  # 拼接组合图的保存路径
plt.savefig(combined_image_path, dpi=300, bbox_inches='tight')  # 保存图形
print(f"SHAP 特征重要性总览图已保存至: '{combined_image_path}'")  # 打印保存成功的提示
plt.show()  # 显示图形

# 创建单独的图形用于SHAP summary plot
print("\n正在绘制 SHAP 特征重要性总览图...")
fig_shap = plt.figure(figsize=(10, 10), dpi=300)

# 绘制SHAP蜂群图
shap.summary_plot(shap_values_sorted, X_test_sorted,
                  max_display=len(sorted_features),
                  plot_type="dot",
                  show=False)

plt.title('SHAP Feature Importance Summary', fontsize=16, fontweight='bold', fontname='Times New Roman')
# 设置刻度标签字体为Times New Roman
plt.xticks(fontname='Times New Roman', fontsize=12)
plt.yticks(fontname='Times New Roman', fontsize=12)
separate_image_path = os.path.join(output_main_folder, 'shap_summary_plot.png')
plt.savefig(separate_image_path, dpi=300, bbox_inches='tight')
print(f"SHAP 特征重要性图已保存至: '{separate_image_path}'")
plt.show()

# 创建特征重要性数据框并保存为CSV
shap_importance_df = pd.DataFrame({
    'Feature': sorted_features,
    'Mean_Abs_SHAP': shap_df["mean_shap"].values
})
shap_importance_path = os.path.join(output_main_folder, 'shap_feature_importance.csv')
shap_importance_df.to_csv(shap_importance_path, index=False, encoding='utf-8-sig')
print(f"SHAP 特征重要性数据已保存至: '{shap_importance_path}'")

# 绘制SHAP特征重要性条形图
plt.figure(figsize=(10, max(6, len(sorted_features) * 0.3)), dpi=150)
y_pos = np.arange(len(sorted_features))

# 创建渐变色彩
colors = plt.cm.viridis(np.linspace(0, 1, len(sorted_features)))

# 绘制水平条形图
bars = plt.barh(y_pos, shap_df["mean_shap"].values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

# 设置图表属性
plt.xlabel('Mean(|SHAP value|)', fontsize=12, fontweight='bold', fontname='Times New Roman')
plt.ylabel('Features', fontsize=12, fontweight='bold', fontname='Times New Roman')
plt.title('SHAP Feature Importance', fontsize=14, fontweight='bold', fontname='Times New Roman')

# 设置y轴标签
plt.yticks(y_pos, sorted_features, fontsize=10, fontname='Times New Roman')
plt.xticks(fontsize=10, fontname='Times New Roman')

# 在每个条形上添加数值标签
for i, (bar, value) in enumerate(zip(bars, shap_df["mean_shap"].values)):
    plt.text(value + plt.xlim()[1] * 0.01, bar.get_y() + bar.get_height()/2, 
             f'{value:.4f}', 
             ha='left', va='center', fontsize=9, fontname='Times New Roman', fontweight='bold')

# 添加网格线
plt.grid(axis='x', alpha=0.3, linestyle='--')

# 调整布局并保存
plt.tight_layout()
shap_importance_plot_path = os.path.join(output_main_folder, 'shap_feature_importance.png')
plt.savefig(shap_importance_plot_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"SHAP 特征重要性图表已保存至: '{shap_importance_plot_path}'")


def plot_shap_dependence(feature_name, x_values, shap_values_for_feature, save_folder,
                         custom_annotation=None):  # 定义一个函数，用于绘制单个特征的SHAP依赖图
    """
    绘制并保存单个特征的SHAP依赖图。
    **SHAP值散点图**: 显示每个样本的特征值与其对应的SHAP值的关系（蓝色散点）。
    **特征值分布直方图**: 以背景条形图的形式展示该特征在数据集中的分布情况（红色条形）。
    **LOWESS平滑拟合曲线**: 揭示SHAP值随特征值变化的平均趋势（深蓝色实线）。
    **置信区间**: 为LOWESS曲线提供统计可靠性范围，通常是95%置信区间（浅蓝色填充区域）。
    **阈值（交点）标定**: 自动寻找并标记出拟合曲线与y=0的交点，这些点是特征影响方向（正/负）发生改变的关键阈值（绿色虚线和标签）。
    **自定义注释**: 允许用户在图上添加自定义文本。
    参数说明:
    feature_name (str): 要绘制的特征的名称。将用作图表X轴标签和输出文件名的一部分。
    x_values (pd.Series or np.array): 该特征在数据集中的所有样本值。
    shap_values_for_feature (np.array): 与x_values一一对应的SHAP值。
    save_folder (str): 用于保存生成图像文件的文件夹路径。
    custom_annotation (dict, optional): 一个可选字典，用于在图上添加自定义注释。
                                     例如: {'text': '关键区域', 'x': 0.8, 'y': 0.8}
    """
    print(f"  -> 正在绘制特征: {feature_name} ...")  # 打印正在绘制哪个特征的提示
    fig_dep, ax1 = plt.subplots(figsize=(8, 6), dpi=150)  # 创建一个新的图形和子图
    ax2 = ax1.twinx()  # 创建共享x轴的第二个y轴
    ax2.patch.set_alpha(0)  # 将第二个y轴的背景设置为透明

    counts, bin_edges = np.histogram(x_values, bins=30)  # 计算特征值的分布直方图数据
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2  # 计算每个柱子的中心位置
    bin_width = bin_edges[1] - bin_edges[0]  # 计算每个柱子的宽度
    ax1.bar(bin_centers, counts, width=bin_width * 0.6, align='center', color='#2A17E3', alpha=0.6,
            label='Distribution')  # 在ax1上绘制分布直方图
    ax1.set_ylabel('Distribution', fontsize=20, fontname='Times New Roman')  # 设置ax1的y轴标签
    ax1.set_ylim(0, counts.max() * 1.1)  # 设置ax1的y轴范围

    ax2.scatter(x_values, shap_values_for_feature, alpha=0.8, s=25, color='#FF0051', edgecolors='none',
                label='Sample', zorder=2)  # 在ax2上绘制SHAP值的散点图
    if len(x_values) > 1:  # 检查样本数量是否足够
        main_fit, ci_data = bootstrap_lowess_ci(x_values, shap_values_for_feature, frac=0.3)  # 计算lowess平滑曲线和置信区间
        if main_fit is not None and ci_data is not None:  # 如果成功计算
            ax2.plot(main_fit[:, 0], main_fit[:, 1], color='#FC3F9A', lw=2.5, label='LOWESS Fit', zorder=4)  # 绘制主平滑曲线
            ax2.fill_between(ci_data[0], ci_data[1], ci_data[2], color='#FC3F9A', alpha=0.36, label='95%CI')  # 填充置信区间
            ax2.axhline(0, color='black', linestyle='--', lw=1, zorder=1)  # 绘制y=0的参考线
            find_and_plot_crossings(ax2, main_fit[:, 0], main_fit[:, 1], '#595959', base_y_offset=0.95)  # 寻找并绘制阈值线，调整标签位置避免重叠

    ax2.set_ylabel('SHAP value', fontsize=20, fontname='Times New Roman')  # 设置ax2的y轴标签
    y_max = np.abs(shap_values_for_feature).max() * 1.15  # 计算ax2的y轴范围
    if y_max < 1e-6: y_max = 1  # 避免范围过小
    ax2.set_ylim(-y_max, y_max)  # 设置ax2的y轴范围
    ax1.set_xlabel(f'{feature_name}', fontsize=20, fontname='Times New Roman')  # 设置共享的x轴标签

    # 设置刻度线标签字体和大小
    for tick in ax1.get_xticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontsize(20)
    for tick in ax1.get_yticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontsize(20)
    for tick in ax2.get_xticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontsize(20)
    for tick in ax2.get_yticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontsize(20)

    if custom_annotation and isinstance(custom_annotation, dict):  # 检查是否有自定义注释
        text = custom_annotation.get('text', '');  # 获取注释文本
        x_pos = custom_annotation.get('x', 0.95);  # 获取注释x坐标
        y_pos = custom_annotation.get('y', 0.95)  # 获取注释y坐标
        props = {'ha': custom_annotation.get('ha', 'right'), 'va': custom_annotation.get('va', 'top'),
                 'fontsize': custom_annotation.get('fontsize', 12), 'color': custom_annotation.get('color', '#A23B72'),
                 'fontweight': custom_annotation.get('fontweight', 'bold'), 'fontname': 'Times New Roman'}  # 定义注释的样式
        ax1.text(x_pos, y_pos, text, transform=ax1.transAxes, **props)  # 在图上添加自定义注释

    h1, l1 = ax1.get_legend_handles_labels();  # 获取ax1的图例句柄和标签
    h2, l2 = ax2.get_legend_handles_labels()  # 获取ax2的图例句柄和标签
    ax2.legend(h2 + h1, l2 + l1, loc='upper right', fontsize=10, prop={'family': 'Times New Roman'})  # 合并两个y轴的图例并显示

    sanitized_feature_name = sanitize_filename(feature_name)  # 清理特征名以用作文件名
    output_filename = f"dependence_plot_{sanitized_feature_name}.png"  # 构建输出文件名
    full_path = os.path.join(save_folder, output_filename)  # 拼接完整保存路径
    fig_dep.savefig(full_path, dpi=200, bbox_inches='tight')  # 保存图形
    plt.close(fig_dep)  # 关闭图形，释放内存


print("\n开始为所有特征批量生成依赖图...")  # 打印批量生成依赖图的开始提示
output_folder_dep = os.path.join(output_main_folder, 'dependence_plots')  # 定义依赖图的输出文件夹路径
os.makedirs(output_folder_dep, exist_ok=True)  # 创建该文件夹
print(f"所有依赖图将被保存到 '{output_folder_dep}' 文件夹中。")  # 打印保存路径提示

for i, feature_name in enumerate(sorted_features):  # 遍历所有排序后的特征
    x_data_loop = X_test_sorted[feature_name]  # 获取当前特征的数值
    if not np.isfinite(x_data_loop).all():  # 检查特征值中是否包含NaN或无穷大等非有限值
        print(f"  -> 跳过特征: '{feature_name}'，因为它包含非有限值 (例如 NaN)。")  # 如果有，则跳过该特征
        continue  # 继续下一个循环
    y_data_shap_loop = shap_values_sorted[:, i]  # 获取当前特征对应的SHAP值
    annotation_for_this_plot = None  # 初始化注释为空
    plot_shap_dependence(feature_name=feature_name, x_values=x_data_loop, shap_values_for_feature=y_data_shap_loop,
                         save_folder=output_folder_dep, custom_annotation=annotation_for_this_plot)  # 调用绘图函数绘制并保存依赖图

print(f"\n任务完成！所有依赖图已成功生成并保存。")  # 打印任务完成的提示

# =============================================================================
# ===== 9. 提取并保存每个特征的详细SHAP交互值 =====
# =============================================================================
print("\n正在为每个特征提取详细的、每个样本的SHAP交互值...")  # 打印开始提取交互值的提示
output_folder_interactions = os.path.join(output_main_folder, 'interaction_values_per_feature')  # 定义交互值CSV文件的输出文件夹
os.makedirs(output_folder_interactions, exist_ok=True)  # 创建该文件夹
print(f"每个特征的详细交互值将被保存到 '{output_folder_interactions}' 文件夹中。")  # 打印保存路径提示

for i, primary_feature_name in enumerate(sorted_features):  # 遍历每个特征，作为"主特征"
    interaction_data = {}  # 初始化一个字典，用于存储该主特征与其他所有特征的交互值
    for j, secondary_feature_name in enumerate(sorted_features):  # 再次遍历所有特征，作为"次要特征"
        if i == j: continue  # 如果主特征和次要特征是同一个，则跳过
        column_name = f"interaction_{sanitize_filename(primary_feature_name)}_vs_{sanitize_filename(secondary_feature_name)}"  # 构建列名
        interaction_values_for_pair = shap_interaction_values_sorted[:, i, j]  # 从交互效应矩阵中提取这对特征的交互值
        interaction_data[column_name] = interaction_values_for_pair  # 将交互值存入字典

    feature_interaction_df = pd.DataFrame(interaction_data)  # 将字典转换为DataFrame
    print(f"  -> 正在处理主特征: '{primary_feature_name}'，并保存其交互值...")  # 打印正在处理哪个主特征的提示
    csv_filename = f"interactions_for_{sanitize_filename(primary_feature_name)}.csv"  # 构建CSV文件名
    full_path = os.path.join(output_folder_interactions, csv_filename)  # 拼接完整保存路径
    feature_interaction_df.to_csv(full_path, index=False,
                                  encoding='utf-8-sig')  # 将DataFrame保存为CSV文件，使用'utf-8-sig'编码以兼容Excel打开中文

print(f"\n任务完成！所有 {len(sorted_features)} 个特征的详细交互值已作为独立的CSV文件保存。")  # 打印任务完成的提示

if len(sorted_features) > 0:  # 检查是否有特征
    first_feature_name = sorted_features[0]  # 获取最重要的特征名称
    print(f"\n预览：最重要的特征 '{first_feature_name}' 与其他特征的交互值 (前5行):")  # 打印预览提示
    first_feature_csv_path = os.path.join(output_folder_interactions,
                                          f"interactions_for_{sanitize_filename(first_feature_name)}.csv")  # 获取其对应的CSV文件路径
    if os.path.exists(first_feature_csv_path):  # 检查文件是否存在
        preview_df = pd.read_csv(first_feature_csv_path)  # 读取该CSV文件
        print(preview_df.head())  # 打印文件的前5行作为预览

# =============================================================================
# ===== 10. 绘制高级SHAP交互图 =====
# =============================================================================
print("\n--- 开始执行高级交互图绘制 ---")  # 打印开始高级交互图的提示


# 定义一个函数，用于绘制两个特征之间的高级交互图
def plot_advanced_interaction(primary_feature_name,
                              interacting_feature_name,
                              x_values,
                              interaction_feature_values,
                              shap_interaction_slice,
                              save_folder):
    """
    绘制并保存一个高级的、信息丰富的特征交互SHAP图。
    该函数旨在可视化一个主特征（primary_feature）的SHAP值如何受到一个交互特征（interacting_feature）的影响。
    图表主要包含以下几个部分：
    1.  **交互散点图**: 以主特征值为X轴，SHAP交互值为Y轴。散点的颜色由交互特征的值决定，
        使用'seismic'（蓝-白-红）色谱，直观展示交互特征值高低对主特征效应的影响。
    2.  **分组拟合曲线**: 将交互特征按其中位数分为"高值组"和"低值组"，并为这两组数据
        分别绘制LOWESS平滑拟合曲线（红色和蓝色实线）及其置信区间。这清晰地揭示了
        主特征的效应趋势是否因交互特征的水平不同而改变。
    3.  **共同阈值标定**: 自动计算并寻找两组拟合曲线共同穿过y=0的"稳定"阈值点。
        如果找到，则用紫色虚线和标签在图上标出。这个阈值点可能代表一个不受交互特征影响的、
        稳健的效应转变点。
    4.  **背景分布图**: 以灰色条形图在背景中展示主特征的数据分布，为趋势分析提供数据密度参考。
    参数说明:
    primary_feature_name (str): 主特征的名称，将显示在X轴。
    interacting_feature_name (str): 交互特征的名称，其值将决定散点的颜色和分组。
    x_values (pd.Series or np.array): 主特征的实际值数组。
    interaction_feature_values (pd.Series or np.array): 交互特征的实际值数组。
    shap_interaction_slice (np.array): 对应的主特征与交互特征之间的SHAP交互值数组。
    save_folder (str): 用于保存生成图像文件的文件夹路径。
    """
    sanitized_primary, sanitized_interacting = sanitize_filename(primary_feature_name), sanitize_filename(
        interacting_feature_name)  # 清理主特征和交互特征的名称
    print(f"  -> 正在绘制: '{primary_feature_name}' (交互特征: '{interacting_feature_name}')")  # 打印正在绘制哪对特征的提示
    fig, ax1 = plt.subplots(figsize=(9, 6), dpi=200)  # 创建一个新的图形和子图
    ax2 = ax1.twinx()  # 创建共享x轴的第二个y轴

    cmap = mcolors.LinearSegmentedColormap.from_list("custom_cmap", ["blue", "#4B0082", "red"])
    points = ax2.scatter(x_values, shap_interaction_slice, c=interaction_feature_values,
                         cmap=cmap, alpha=1, s=25, zorder=2, label='sample')  # 在ax2上绘制散点图，点的颜色由交互特征的值决定
    median_val = interaction_feature_values.median()  # 计算交互特征值的中位数
    low_mask, high_mask = interaction_feature_values <= median_val, interaction_feature_values > median_val  # 根据中位数创建两个布尔掩码，用于分组

    # --- 修改1：修正图例(Legend)的标签文本 ---
    groups = {  # 定义两个组的配置信息
        'low': {'mask': low_mask, 'color': 'blue', 'offset': 0.9,
                'label': f' {interacting_feature_name} <= {median_val:.2f}'},  # 低值组的配置，包含动态生成的图例标签
        'high': {'mask': high_mask, 'color': 'red', 'offset': 0.8,
                 'label': f' {interacting_feature_name} > {median_val:.2f}'}  # 高值组的配置
    }

    counts, bin_edges = np.histogram(x_values, bins=30)  # 计算主特征的分布数据
    bin_centers, bin_width = (bin_edges[:-1] + bin_edges[1:]) / 2, bin_edges[1] - bin_edges[0]  # 计算柱子中心和宽度
    ax1.bar(bin_centers, counts, width=bin_width * 0.7, color='gray', alpha=0.2, label='Distribution')  # 在ax1上绘制分布直方图
    ax1.set_ylabel('Distribution', fontsize=20, fontname='Times New Roman')  # 设置ax1的y轴标签
    ax1.set_ylim(0, counts.max() * 1.1)  # 设置ax1的y轴范围

    # 设置ax1刻度线标签字体和大小
    for tick in ax1.get_xticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontsize(20)
    for tick in ax1.get_yticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontsize(20)

    fits, roots = {}, {}  # 初始化字典用于存储拟合曲线和根
    for name, info in groups.items():  # 遍历高低值两个组
        x_group, shap_group = x_values[info['mask']], shap_interaction_slice[info['mask']]  # 根据掩码获取分组数据
        if len(x_group) < 10: continue  # 如果组内样本太少，则跳过
        main_fit, ci_data = bootstrap_lowess_ci(x_group, shap_group)  # 对该组数据进行lowess平滑和置信区间计算
        if main_fit is not None and ci_data is not None:  # 如果计算成功
            ax2.plot(main_fit[:, 0], main_fit[:, 1], color=f'dark{info["color"]}', lw=2.5,
                     label=info['label'])  # <-- 使用修正后的标签来绘制平滑曲线
            ax2.fill_between(ci_data[0], ci_data[1], ci_data[2], color=info['color'], alpha=0.15)  # 填充该曲线的置信区间
            fits[name] = main_fit  # 存储拟合曲线
            roots[name] = find_roots(main_fit[:, 0], main_fit[:, 1])  # 计算并存储该曲线的根

    if 'low' in roots and 'high' in roots:  # 如果高低两组都找到了根
        tolerance = (x_values.max() - x_values.min()) * 0.05  # 定义一个容差，用于判断两个根是否"接近"
        for r_low in roots['low']:  # 遍历低值组的根
            for r_high in roots['high']:  # 遍历高值组的根
                if abs(r_low - r_high) < tolerance:  # 如果两个根非常接近
                    avg_root = (r_low + r_high) / 2  # 计算它们的平均值
                    ax2.axvline(x=avg_root, color='black', linestyle='--', linewidth=1)  # 在该位置绘制一条紫色的垂直虚线，表示共同的阈值
                    ax2.text(avg_root, ax2.get_ylim()[1] * 0.9, f' {avg_root:.2f} ', color='white',
                             backgroundcolor='purple', ha='center', va='center', fontsize=15, fontname='Times New Roman',
                             bbox=dict(facecolor='purple', edgecolor='none', pad=1))  # 在线上方添加文本标签

    # ---调整颜色条(Color Bar)的间距 ---
    # 在图窗(Figure)的指定位置手动创建一个新的坐标系(Axes)，专门用于放置颜色条。
    # 这种方法提供了最精确的布局控制。
    # 坐标 [left, bottom, width, height] 是相对于整个图窗的比例（0到1）。
    #   left=0.92: 颜色条的左边界从图窗左侧92%处开始，即放在主图的右侧并留出一些间隙。
    #   bottom=0.11, height=0.77: 定义了颜色条的垂直位置和长度，使其与主图的坐标系在垂直方向上对齐，解决了颜色条自动变短的问题。
    #   width=0.03: 定义了颜色条的宽度，这个值现在是唯一独立控制颜色条"粗细"的参数。
    cbar_ax = fig.add_axes([1.0, 0.11, 0.015, 0.77])
    # 将颜色条(colorbar)绘制到我们刚刚创建的专用坐标系 cbar_ax 中。
    #   points: 这是散点图对象(ax.scatter的返回值)，颜色条将根据它的颜色映射(cmap)和数据范围来绘制。
    #   cax=cbar_ax: 这里的 cax 参数是关键，它告诉matplotlib"请把颜色条画在这个指定的cbar_ax里"，而不是让它自动寻找位置。
    cbar = fig.colorbar(points, cax=cbar_ax)
    cbar.set_label(f"Value of {interacting_feature_name}", size=20, fontname='Times New Roman')  # 设置颜色条的标签
    
    # 设置颜色条刻度线标签字体和大小
    cbar.ax.tick_params(labelsize=20)
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontname('Times New Roman')

    ax1.set_xlabel(f'{primary_feature_name}', fontsize=20, fontname='Times New Roman')  # 设置x轴标签
    ax2.set_ylabel(f'SHAP Interaction Value', fontsize=20, fontname='Times New Roman')  # 设置ax2的y轴标签
    # fig.suptitle(f"Interaction: {primary_feature_name} vs {interacting_feature_name}", fontsize=14) # 设置整个图的标题
    ax2.axhline(0, color='black', linestyle='--', lw=1, zorder=0)  # 绘制y=0的参考线
    y_max_abs = np.abs(shap_interaction_slice).max() * 1.1  # 计算ax2的y轴范围
    ax2.set_ylim(-y_max_abs if y_max_abs > 1e-6 else -1, y_max_abs if y_max_abs > 1e-6 else 1)  # 设置ax2的y轴范围
    ax2.legend(loc='best', fontsize=15, prop={'family': 'Times New Roman'})  # 显示图例
    ax1.set_zorder(0);  # 将ax1置于底层
    ax2.set_zorder(1);  # 将ax2置于顶层
    ax2.patch.set_alpha(0)  # 将ax2的背景设置为透明

    # 设置ax2刻度线标签字体和大小
    for tick in ax2.get_xticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontsize(20)
    for tick in ax2.get_yticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontsize(20)

    output_filename = f"interaction_{sanitized_primary}_vs_{sanitized_interacting}.png"  # 构建输出文件名
    full_path = os.path.join(save_folder, output_filename)  # 拼接完整保存路径
    fig.savefig(full_path, dpi=200, bbox_inches='tight')  # 保存图形
    plt.close(fig)  # 关闭图形，释放内存


output_folder_advanced_interactions = os.path.join(output_main_folder,
                                                   'advanced_interaction_plots_final')  # 定义高级交互图的输出文件夹
os.makedirs(output_folder_advanced_interactions, exist_ok=True)  # 创建该文件夹
print(f"\n所有高级交互图将按指定条件被保存到 '{output_folder_advanced_interactions}' 文件夹中。")  # 打印保存路径提示

n_features = len(sorted_features)  # 获取特征总数
for i in range(n_features):  # 遍历所有特征，作为主特征
    primary_feature_name = sorted_features[i]  # 获取主特征名称
    for j in range(n_features):  # 再次遍历所有特征，作为交互特征
        if i == j: continue  # 如果是同一个特征，则跳过
        interacting_feature_name = sorted_features[j]  # 获取交互特征名称
        x_values = X_test_sorted[primary_feature_name]  # 获取主特征的数值
        interaction_feature_values = X_test_sorted[interacting_feature_name]  # 获取交互特征的数值（用于着色）
        shap_interaction_slice = shap_interaction_values_sorted[:, i, j] * 2  # 获取这对特征的交互SHAP值（乘以2是为了与shap库的默认行为保持一致）
        plot_advanced_interaction(  # 调用高级交互图的绘图函数
            primary_feature_name=primary_feature_name,
            interacting_feature_name=interacting_feature_name,
            x_values=x_values,
            interaction_feature_values=interaction_feature_values,
            shap_interaction_slice=shap_interaction_slice,
            save_folder=output_folder_advanced_interactions
        )

print(f"\n--- 所有绘图任务完成！ ---")  # 打印所有任务完成的最终提示


# ==== 11. SHAP聚类分析 ========================
def shap_clustering_analysis(model, X, y, feature_names, model_name="Best Model"):  # 定义函数
    """
    基于SHAP值的样本聚类分析
    """
    print(f"\n生成{model_name}的SHAP聚类分析...")  # 打印提示信息

    from sklearn.cluster import KMeans  # 导入KMeans聚类算法
    from sklearn.decomposition import PCA  # 导入主成分分析（PCA）用于降维

    # 准备数据
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 注意：这里我们不重新训练模型，而是使用已训练好的模型
    # 创建SHAP解释器
    explainer = shap.Explainer(model, X_scaled)  # 使用已训练的模型
    shap_values_obj = explainer(X_scaled)  # 计算SHAP值

    # 对于树模型，shap_values可能是Explanation对象，需要提取values
    if hasattr(shap_values_obj, 'values'):
        shap_values = shap_values_obj.values
    else:
        shap_values = shap_values_obj

    # 如果是多维数组（例如分类问题），则取第一个输出
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 0]
    elif shap_values.ndim == 1:
        shap_values = shap_values.reshape(-1, 1)

    # 使用K-means对SHAP值进行聚类
    n_clusters = min(4, len(X) // 10)  # 动态确定聚类数，最多4个，且保证每类至少10个样本
    if n_clusters < 2:
        n_clusters = 2  # 至少需要2个簇才能进行聚类

    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(shap_values)

    # PCA降维用于可视化
    pca = PCA(n_components=2, random_state=42)  # 创建PCA实例，降到2维
    shap_pca = pca.fit_transform(shap_values)  # 对SHAP值进行PCA降维

    # 创建可视化
    fig_cluster = plt.figure(figsize=(18, 10))  # 创建图形窗口

    # 1. PCA散点图
    ax1 = plt.subplot(2, 3, 1)  # 创建子图1
    scatter = ax1.scatter(shap_pca[:, 0], shap_pca[:, 1], c=clusters, cmap='tab10', s=50, alpha=0.6, edgecolors='black',
                          linewidth=0.5)  # 绘制PCA降维后的散点图，颜色表示簇
    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=11)  # 设置x轴标签，并标注方差解释率
    ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=11)  # 设置y轴标签
    ax1.set_title('SHAP值聚类 (PCA投影)', fontsize=12, fontweight='bold')  # 设置子图标题
    ax1.grid(True, alpha=0.3)  # 添加网格

    # 添加聚类中心
    centers_pca = pca.transform(kmeans.cluster_centers_)  # 将聚类中心也进行PCA变换
    ax1.scatter(centers_pca[:, 0], centers_pca[:, 1], c='red', marker='*', s=300, edgecolors='black', linewidth=2,
                label='聚类中心')  # 在图上标记聚类中心
    ax1.legend()  # 显示图例

    # 2. 每个聚类的平均SHAP值
    ax2 = plt.subplot(2, 3, 2)  # 创建子图2
    cluster_mean_shap = []  # 存储每个簇的平均SHAP值
    for c in range(n_clusters):
        mask = clusters == c  # 创建簇掩码
        mean_shap = np.abs(shap_values[mask]).mean(axis=0)  # 计算该簇样本的平均绝对SHAP值
        cluster_mean_shap.append(mean_shap)

    # 选择top 5特征
    global_mean_shap = np.abs(shap_values).mean(axis=0)
    top_features_idx = np.argsort(global_mean_shap)[-5:]

    x = np.arange(len(top_features_idx))  # x轴位置
    width = 0.8 / n_clusters  # 计算每个条形的宽度

    for c in range(n_clusters):  # 遍历每个簇
        values = [cluster_mean_shap[c][idx] for idx in top_features_idx]  # 提取该簇在Top 5特征上的平均SHAP值
        ax2.bar(x + c * width, values, width, label=f'聚类 {c + 1}', alpha=0.8)  # 绘制分组条形图

    ax2.set_xlabel('特征', fontsize=11)
    ax2.set_ylabel('平均|SHAP值|', fontsize=11)
    ax2.set_title('各聚类的特征重要性', fontsize=12, fontweight='bold')
    ax2.set_xticks(x + width * (n_clusters - 1) / 2)
    ax2.set_xticklabels([feature_names[idx][:10] if idx < len(feature_names) else f"Feature {idx}"
                         for idx in top_features_idx], rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    # 3. 聚类的目标变量分布
    ax3 = plt.subplot(2, 3, 3)  # 创建子图3
    cluster_data = []  # 存储每个簇的目标值
    for c in range(n_clusters):
        mask = clusters == c  # 创建簇掩码
        cluster_data.append(y[mask])  # 获取该簇的目标变量值

    bp = ax3.boxplot(cluster_data, labels=[f'聚类 {i + 1}' for i in range(n_clusters)],
                     patch_artist=True)  # 绘制箱线图

    colors = plt.cm.tab10(np.linspace(0, 0.8, n_clusters))  # 生成颜色
    for patch, color in zip(bp['boxes'], colors):  # 为每个箱体上色
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax3.set_xlabel('聚类', fontsize=11)  # 设置x轴标签
    ax3.set_ylabel(f'{target_column_name}', fontsize=11)  # 设置y轴标签
    ax3.set_title(f'各聚类的{target_column_name}分布', fontsize=12, fontweight='bold')  # 设置子图标题
    ax3.grid(True, alpha=0.3, axis='y')  # 添加y轴网格

    # 4. 聚类大小饼图
    ax4 = plt.subplot(2, 3, 4)  # 创建子图4
    cluster_sizes = [np.sum(clusters == c) for c in range(n_clusters)]  # 计算每个簇的样本数
    colors = plt.cm.tab10(np.linspace(0, 0.8, n_clusters))  # 生成颜色
    wedges, texts, autotexts = ax4.pie(cluster_sizes, labels=[f'聚类 {i + 1}' for i in range(n_clusters)],
                                       colors=colors,
                                       autopct='%1.1f%%', startangle=90)  # 绘制饼图

    for autotext in autotexts:  # 美化百分比文本
        autotext.set_color('white')
        autotext.set_fontsize(10)
        autotext.set_weight('bold')

    ax4.set_title('Cluster Sample Distribution', fontsize=12, fontweight='bold')  # 设置子图标题

    # 5. 聚类特征热图
    ax5 = plt.subplot(2, 3, (5, 6))

    # 计算每个聚类的平均特征值
    cluster_mean_features = np.zeros((n_clusters, len(top_features_idx)))  # 初始化矩阵
    for c in range(n_clusters):
        mask = clusters == c  # 创建簇掩码
        cluster_mean_features[c] = X_scaled[mask][:, top_features_idx].mean(axis=0)  # 计算该簇在Top 5特征上的平均值

    im = ax5.imshow(cluster_mean_features.T, cmap='coolwarm', aspect='auto')
    ax5.set_yticks(range(len(top_features_idx)))
    ax5.set_yticklabels([feature_names[idx][:15] if idx < len(feature_names) else f"Feature {idx}"
                         for idx in top_features_idx])
    ax5.set_xticks(range(n_clusters))
    ax5.set_xticklabels([f'聚类 {i + 1}' for i in range(n_clusters)])
    ax5.set_title('聚类特征均值热图', fontsize=12, fontweight='bold')

    # 添加数值
    for i in range(len(top_features_idx)):  # 遍历行
        for j in range(n_clusters):  # 遍历列
            text = ax5.text(j, i, f'{cluster_mean_features[j, i]:.2f}', ha="center", va="center", color="white",
                            fontsize=9)  # 在格子中添加数值

    plt.colorbar(im, ax=ax5, label='标准化特征值')  # 添加颜色条

    plt.suptitle(f'SHAP聚类分析 - {model_name}', fontsize=16, fontweight='bold')

    # 创建输出目录（如果不存在）
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    # 保存图形
    filename = f'shap_clustering_{model_name.replace(" ", "_")}.png'
    filepath = os.path.join(output_dir, filename)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"SHAP聚类分析已保存到: {filepath}")


# 调用函数进行SHAP聚类分析
try:
    shap_clustering_analysis(optimized_model, X_train, y_train, feature_names, best_model_name)
except Exception as e:
    print(f"SHAP聚类分析失败: {e}")

# =============================================================================
# ===== 12. SHAP可视化分析 =====
# =============================================================================
print("\n=== 开始SHAP可视化分析 ===")

# 创建可视化的输出文件夹
enhanced_shap_folder = os.path.join(output_main_folder, 'enhanced_shap_visualizations')
os.makedirs(enhanced_shap_folder, exist_ok=True)
print(f"增强版SHAP可视化将保存到: '{enhanced_shap_folder}'")

# 12.1 SHAP决策图（Decision Plot）
print("\n12.1 正在生成SHAP决策图...")
try:
    # 选择前10个最重要的特征和前50个样本进行决策图可视化
    n_samples_decision = min(50, len(X_test))
    n_features_decision = min(10, len(sorted_features))

    # 创建决策图
    plt.figure(figsize=(12, 8))
    shap.decision_plot(
        base_value=shap_values_obj.base_values[0],
        shap_values=shap_values_sorted[:n_samples_decision, :n_features_decision],
        features=X_test_sorted.iloc[:n_samples_decision, :n_features_decision],
        feature_names=sorted_features[:n_features_decision],
        show=False
    )
    plt.title('SHAP Decision Plot - Top 10 Features for 50 Samples', fontsize=14, fontweight='bold',
              fontname='Times New Roman')
    # 设置刻度线标签字体和大小
    plt.xticks(fontname='Times New Roman', fontsize=12)
    plt.yticks(fontname='Times New Roman', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(enhanced_shap_folder, 'shap_decision_plot.png'), dpi=300, bbox_inches='tight')
    plt.show()
    print("  ✓ SHAP决策图已生成")
except Exception as e:
    print(f"  ✗ SHAP决策图生成失败: {e}")

# 12.2 SHAP瀑布图（Waterfall Plot）
print("\n12.2 正在生成SHAP瀑布图...")
try:
    # 为前3个样本分别生成瀑布图，显示前14个特征
    n_features_waterfall = min(14, len(sorted_features))  # 确保不超过实际特征数
    for sample_idx in range(min(3, len(X_test))):
        plt.figure(figsize=(12, 8))
        # 四舍五入处理，保留两位小数
        base_value_rounded = np.round(shap_values_obj.base_values[0], 2)
        shap_values_rounded = np.round(shap_values_sorted[sample_idx, :n_features_waterfall], 2)
        feature_values_rounded = X_test_sorted.iloc[sample_idx, :n_features_waterfall].round(2)
        
        shap.plots.waterfall(
            shap.Explanation(
                values=shap_values_rounded,
                base_values=base_value_rounded,
                data=feature_values_rounded,
                feature_names=sorted_features[:n_features_waterfall]
            ),
            show=False,
            max_display=n_features_waterfall
        )
        plt.title(f'SHAP Waterfall Plot - Sample {sample_idx + 1}',
                  fontsize=14, fontweight='bold', fontname='Times New Roman')
        # 设置刻度线标签字体和大小
        plt.xticks(fontname='Times New Roman', fontsize=12)
        plt.yticks(fontname='Times New Roman', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(enhanced_shap_folder, f'shap_waterfall_plot_sample_{sample_idx + 1}.png'),
                    dpi=300, bbox_inches='tight')
        plt.show()
    print("  ✓ SHAP瀑布图已生成")
    print(f"  - 显示特征数: {n_features_waterfall}")
except Exception as e:
    print(f"  ✗ SHAP瀑布图生成失败: {e}")

# 12.3 SHAP力图（Force Plot）
print("\n12.3 正在生成SHAP力图...")
try:
    # 为单个样本生成力图
    for sample_idx in range(min(3, len(X_test))):
        # 四舍五入处理，保留两位小数
        expected_value_rounded = np.round(explainer.expected_value, 2)
        shap_values_rounded = np.round(shap_values[sample_idx], 2)
        feature_values_rounded = X_test_sorted.iloc[sample_idx].round(2)

        shap_force_plot = shap.force_plot(
            expected_value_rounded,
            shap_values_rounded,
            feature_values_rounded,
            feature_names=sorted_features,
            matplotlib=True,
            show=False
        )
        # 获取图形并调整尺寸（关键步骤）
        fig = plt.gcf()
        fig.set_size_inches(16, 4)  # 增加宽度解决重叠
        # 调整标题位置，避免与图形内容重叠
        plt.title(f'SHAP Force Plot - Sample {sample_idx + 1}', fontsize=14, fontweight='bold',
                  fontname='Times New Roman', loc='center', pad=60)
        # 设置刻度线标签字体和大小
        plt.xticks(fontname='Times New Roman', fontsize=14)
        plt.yticks(fontname='Times New Roman', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(enhanced_shap_folder, f'shap_force_plot_sample_{sample_idx + 1}.png'),
                    dpi=300, bbox_inches='tight', pad_inches=0.5)
        plt.show()
    print("  ✓ SHAP力图已生成")
except Exception as e:
    print(f"  ✗ SHAP力图生成失败: {e}")

# 12.4 SHAP热力图
print("\n12.4 正在生成SHAP热力图...")
try:
    # 选择前20个样本和前15个特征
    n_samples_heatmap = min(20, len(X_test))
    n_features_heatmap = min(15, len(sorted_features))

    plt.figure(figsize=(12, 8))
    shap.plots.heatmap(
        shap.Explanation(
            values=shap_values_sorted[:n_samples_heatmap, :n_features_heatmap],
            data=X_test_sorted.iloc[:n_samples_heatmap, :n_features_heatmap].values,
            feature_names=sorted_features[:n_features_heatmap]
        ),
        show=False
    )
    plt.title('SHAP Heatmap - Feature Importance Across Samples', fontsize=14, fontweight='bold',
              fontname='Times New Roman', loc='center', pad=20)
    # 设置刻度线标签字体和大小
    plt.xticks(fontname='Times New Roman', fontsize=12)
    plt.yticks(fontname='Times New Roman', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(enhanced_shap_folder, 'shap_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.show()
    print("  ✓ SHAP热力图已生成")
except Exception as e:
    print(f"  ✗ SHAP热力图生成失败: {e}")

# 12.5 加权交互网络图
print("\n12.5 正在生成加权交互网络图...")
try:
    # 计算特征交互强度矩阵
    n_features_network = len(sorted_features)
    interaction_strength_matrix = np.zeros((n_features_network, n_features_network))

    # 计算每对特征的交互强度（使用交互SHAP值的均值绝对值）
    for i in range(n_features_network):
        for j in range(n_features_network):
            if i != j:
                interaction_strength_matrix[i, j] = np.abs(shap_interaction_values_sorted[:, i, j]).mean()

    # 创建网络图
    plt.figure(figsize=(12, 10))

    # 创建无向图
    import networkx as nx

    G = nx.Graph()

    # 添加节点（特征）
    for i, feature in enumerate(sorted_features):
        G.add_node(i, name=feature)

    # 添加边（交互），只保留强度大于阈值的边
    threshold = np.percentile(interaction_strength_matrix[interaction_strength_matrix > 0], 75)  # 取前25%的强交互
    edges_added = 0
    edge_weights = []
    for i in range(n_features_network):
        for j in range(i + 1, n_features_network):
            strength = interaction_strength_matrix[i, j]
            if strength > threshold:
                G.add_edge(i, j, weight=strength)
                edge_weights.append(strength)
                edges_added += 1

    # 设置节点位置
    pos = nx.spring_layout(G, k=3, iterations=60)

    # 根据节点的总交互强度设置节点大小
    node_strength = np.sum(interaction_strength_matrix, axis=1)
    normalized_node_size = 500 + 1500 * (node_strength - node_strength.min()) / (
                node_strength.max() - node_strength.min())

    # 绘制节点，节点大小表示总交互强度，节点颜色根据特征名称首字母进行区分
    node_labels = {i: feature for i, feature in enumerate(sorted_features)}
    # 为每个节点分配颜色，基于特征名称首字母
    unique_first_chars = list(set([feature[0].upper() for feature in sorted_features]))
    unique_first_chars.sort()
    color_map = plt.cm.get_cmap('tab20', len(unique_first_chars))
    node_colors = [color_map(unique_first_chars.index(feature[0].upper())) for feature in sorted_features]
    nodes = nx.draw_networkx_nodes(G, pos, node_size=normalized_node_size, node_color=node_colors, alpha=0.9)

    # 绘制边，边的粗细和颜色表示交互强度
    edges = G.edges()
    weights = [G[u][v]['weight'] for u, v in edges]

    # 归一化边权重用于线宽
    normalized_weights = [w / max(weights) * 5 for w in weights] if weights else [1]

    # 创建颜色映射
    cmap = plt.cm.viridis
    edge_colors = [cmap(w / max(weights)) for w in weights] if weights else ['gray']

    nx.draw_networkx_edges(G, pos, width=normalized_weights, alpha=0.7, edge_color=edge_colors, edge_cmap=cmap)

    # 绘制标签
    nx.draw_networkx_labels(G, pos, node_labels, font_size=8, font_family='Times New Roman')

    # 添加颜色条
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=min(weights), vmax=max(weights)))
    sm.set_array([])
    cbar = plt.colorbar(sm, shrink=0.8, aspect=20)
    cbar.set_label('Interaction Strength', fontname='Times New Roman', fontsize=12)

    plt.title(f'Weighted Feature Interaction Network\n(Top 25% strongest interactions, {edges_added} edges shown)',
              fontsize=14, fontweight='bold', fontname='Times New Roman')
    plt.axis('off')

    # 保存图形到增强版SHAP可视化文件夹
    plt.tight_layout()
    network_plot_path = os.path.join(enhanced_shap_folder, 'weighted_interaction_network.png')
    plt.savefig(network_plot_path, dpi=300, bbox_inches='tight')
    plt.show()

    # 保存交互强度矩阵到同一文件夹
    interaction_df = pd.DataFrame(interaction_strength_matrix,
                                  index=sorted_features,
                                  columns=sorted_features)
    interaction_matrix_path = os.path.join(enhanced_shap_folder, 'feature_interaction_strength_matrix.csv')
    interaction_df.to_csv(interaction_matrix_path, encoding='utf-8-sig')

    print("  ✓ 加权交互网络图已生成")
    print(f"  - 使用阈值: {threshold:.6f} (前25%的交互强度)")
    print(f"  - 显示的边数: {edges_added}")
    print(f"  - 网络图已保存至: {network_plot_path}")
    print(f"  - 交互强度矩阵已保存至: {interaction_matrix_path}")

except Exception as e:
    print(f"  ✗ 加权交互网络图生成失败: {e}")

# 12.6 特征聚类分析
print("\n12.6 正在进行SHAP特征聚类分析...")
try:
    from sklearn.cluster import KMeans
    from scipy.cluster.hierarchy import dendrogram, linkage
    from sklearn.metrics import silhouette_score

    # 使用SHAP值进行特征聚类
    shap_importance = np.abs(shap_values_sorted).mean(axis=0)

    # 层次聚类
    plt.figure(figsize=(12, 8))
    linkage_matrix = linkage(shap_importance.reshape(-1, 1), method='ward')
    dendrogram(linkage_matrix, labels=sorted_features, orientation='left')
    plt.title('Feature Clustering Based on SHAP Importance', fontsize=14, fontweight='bold', fontname='Times New Roman',
              loc='center', pad=20)
    plt.xlabel('Distance', fontname='Times New Roman')
    plt.tight_layout()
    plt.savefig(os.path.join(enhanced_shap_folder, 'shap_feature_clustering.png'), dpi=300, bbox_inches='tight')
    plt.show()

    print("  ✓ SHAP特征聚类分析已完成")
except Exception as e:
    print(f"  ✗ SHAP特征聚类分析失败: {e}")

# 12.7 SHAP值分布分析
print("\n12.7 正在生成SHAP值分布分析...")
try:
    # 为前6个最重要的特征绘制SHAP值分布
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, feature_name in enumerate(sorted_features[:6]):
        ax = axes[i]
        shap_vals = shap_values_sorted[:, i]

        # 绘制直方图
        ax.hist(shap_vals, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax.axvline(shap_vals.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {shap_vals.mean():.3f}')
        ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)

        ax.set_title(f'{feature_name}', fontsize=12, fontweight='bold', fontname='Times New Roman')
        ax.set_xlabel('SHAP Value', fontname='Times New Roman', fontsize=12)
        ax.set_ylabel('Frequency', fontname='Times New Roman', fontsize=12)
        # 设置刻度线标签字体和大小
        for tick in ax.get_xticklabels():
            tick.set_fontname('Times New Roman')
            tick.set_fontsize(12)
        for tick in ax.get_yticklabels():
            tick.set_fontname('Times New Roman')
            tick.set_fontsize(12)
        ax.legend(prop={'family': 'Times New Roman', 'size': 10})

    plt.suptitle('SHAP Value Distributions for Top 6 Features', fontsize=16, fontweight='bold',
                 fontname='Times New Roman')
    # 设置全局刻度线标签字体和大小
    for ax in axes:
        for tick in ax.get_xticklabels():
            tick.set_fontname('Times New Roman')
            tick.set_fontsize(12)
        for tick in ax.get_yticklabels():
            tick.set_fontname('Times New Roman')
            tick.set_fontsize(12)
    plt.tight_layout()
    plt.savefig(os.path.join(enhanced_shap_folder, 'shap_value_distributions.png'), dpi=300, bbox_inches='tight')
    plt.show()
    print("  ✓ SHAP值分布分析已完成")
except Exception as e:
    print(f"  ✗ SHAP值分布分析失败: {e}")

# 12.8 SHAP特征相关性矩阵
print("\n12.8 正在生成SHAP特征相关性矩阵...")
try:
    # 计算SHAP值的相关性矩阵
    shap_corr = np.corrcoef(shap_values_sorted.T)

    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(shap_corr, dtype=bool))
    # 使用更美观的 'coolwarm' 颜色映射，并调整其他参数
    sns.heatmap(shap_corr, mask=mask, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.2f', cbar_kws={"shrink": .8, "aspect": 20},
                xticklabels=sorted_features, yticklabels=sorted_features,
                linewidths=0.1, linecolor='white', annot_kws={"size": 14})
    plt.title('SHAP Values Correlation Matrix', fontsize=16, fontweight='bold', fontname='Times New Roman', pad=20)
    plt.xticks(rotation=45, ha='right', fontname='Times New Roman', fontsize=16)
    plt.yticks(rotation=0, fontname='Times New Roman', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(enhanced_shap_folder, 'shap_correlation_matrix.png'), dpi=300, bbox_inches='tight')
    plt.show()
    print("  ✓ SHAP特征相关性矩阵已生成")
except Exception as e:
    print(f"  ✗ SHAP特征相关性矩阵生成失败: {e}")

# 12.9 SHAP交互值矩阵
print("\n12.9 正在生成SHAP交互值矩阵...")
try:
    # 计算SHAP交互值的平均矩阵
    n_features = len(sorted_features)
    shap_interaction_matrix = np.zeros((n_features, n_features))
    
    # 计算每对特征的平均交互值
    for i in range(n_features):
        for j in range(n_features):
            if i != j:
                shap_interaction_matrix[i, j] = np.mean(shap_interaction_values_sorted[:, i, j])
            else:
                # 对角线元素设为0或NaN，因为特征与自身的交互无意义
                shap_interaction_matrix[i, j] = 0

    plt.figure(figsize=(12, 10))
    # 创建掩码，仅显示下半部分三角形（不含对角线）
    mask = np.triu(np.ones_like(shap_interaction_matrix, dtype=bool), k=1)
    
    # 使用中心化的颜色映射来突出正负交互作用
    vmax = np.abs(shap_interaction_matrix[~mask]).max()  # 获取非掩码区域的最大绝对值
    vmin = -vmax  # 设置对称的颜色范围
    
    sns.heatmap(shap_interaction_matrix, 
                mask=mask,  # 应用掩码
                annot=True, 
                cmap='RdBu_r',  # 使用红蓝色彩映射（红-白-蓝）
                center=0,  # 中心化颜色映射在0
                square=True, 
                fmt='.2f', 
                cbar_kws={"shrink": .8, "aspect": 20},
                xticklabels=sorted_features, 
                yticklabels=sorted_features,
                linewidths=0.1, 
                linecolor='white', 
                annot_kws={"size": 14},
                vmin=vmin,  # 设置最小值
                vmax=vmax)  # 设置最大值
    plt.title('SHAP Interaction Values Matrix (Mean)', fontsize=16, fontweight='bold', fontname='Times New Roman', pad=20)
    plt.xticks(rotation=45, ha='right', fontname='Times New Roman', fontsize=16)
    plt.yticks(rotation=0, fontname='Times New Roman', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(enhanced_shap_folder, 'shap_interaction_matrix.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    # 保存交互值矩阵到CSV文件
    interaction_df = pd.DataFrame(shap_interaction_matrix, 
                                 index=sorted_features, 
                                 columns=sorted_features)
    interaction_df.to_csv(os.path.join(enhanced_shap_folder, 'shap_interaction_matrix.csv'), 
                         encoding='utf-8-sig')
    
    print("  ✓ SHAP交互值矩阵已生成")
    print(f"  ✓ SHAP交互值矩阵已保存至: {os.path.join(enhanced_shap_folder, 'shap_interaction_matrix.csv')}")
except Exception as e:
    print(f"  ✗ SHAP交互值矩阵生成失败: {e}")

# 12.10 SHAP稳定性分析
print("\n12.10 正在进行SHAP稳定性分析...")
try:
    # 使用bootstrap方法分析SHAP值的稳定性
    n_bootstrap = 50
    bootstrap_means = []

    for _ in range(n_bootstrap):
        # 随机抽样
        sample_indices = np.random.choice(len(X_test), size=int(0.8 * len(X_test)), replace=True)
        bootstrap_shap = shap_values_sorted[sample_indices]
        bootstrap_mean = np.abs(bootstrap_shap).mean(axis=0)
        bootstrap_means.append(bootstrap_mean)

    bootstrap_means = np.array(bootstrap_means)

    # 计算均值和标准差
    mean_importance = bootstrap_means.mean(axis=0)
    std_importance = bootstrap_means.std(axis=0)
    cv_importance = std_importance / mean_importance  # 变异系数

    # 绘制稳定性箱型图
    plt.figure(figsize=(12, 8))
    # 创建箱型图数据：每个特征的所有bootstrap样本
    box_data = [bootstrap_means[:, i] for i in range(len(sorted_features))]

    # 绘制箱型图
    box_plot = plt.boxplot(box_data, labels=sorted_features, patch_artist=True)

    # 设置箱型图样式
    colors = plt.cm.Set3(np.linspace(0, 1, len(sorted_features)))  # 使用更丰富的色彩映射
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.9)

    plt.xticks(rotation=45, ha='right', fontname='Times New Roman', fontsize=20)
    plt.yticks(rotation=0, ha='right', fontname='Times New Roman', fontsize=20)
    plt.ylabel('Mean Absolute SHAP Value', fontname='Times New Roman', fontsize=20)
    plt.title('SHAP Value Stability Analysis (Bootstrap Boxplot)', fontsize=20, fontweight='bold',
              fontname='Times New Roman')
    plt.grid(False, alpha=0)
    plt.tight_layout()
    plt.savefig(os.path.join(enhanced_shap_folder, 'shap_stability_analysis.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # 保存稳定性数据
    stability_df = pd.DataFrame({
        'Feature': sorted_features,
        'Mean_SHAP': mean_importance,
        'Std_SHAP': std_importance,
        'CV_SHAP': cv_importance
    }).sort_values('CV_SHAP')

    stability_df.to_csv(os.path.join(enhanced_shap_folder, 'shap_stability_analysis.csv'),
                        index=False, encoding='utf-8-sig')

    print("  ✓ SHAP稳定性分析已完成")
    print(f"  前5个最稳定的特征（按变异系数排序）:")
    for i, row in stability_df.head().iterrows():
        print(f"    {row['Feature']}: CV = {row['CV_SHAP']:.4f}")

except Exception as e:
    print(f"  ✗ SHAP稳定性分析失败: {e}")

# 12.11 综合SHAP报告
print("\n12.11 正在生成综合SHAP分析报告...")
try:
    # 创建综合报告
    report_path = os.path.join(enhanced_shap_folder, 'comprehensive_shap_report.txt')

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=== 综合SHAP分析报告 ===\n")
        f.write("=" * 50 + "\n\n")

        f.write("1. 模型基本信息:\n")
        f.write(f"   - 模型类型: {best_model_name}\n")
        f.write(f"   - 测试样本数: {len(X_test)}\n")
        f.write(f"   - 特征数量: {len(sorted_features)}\n")
        f.write(f"   - 模型基准值: {shap_values_obj.base_values[0]:.4f}\n\n")

        f.write("2. 特征重要性排名（按平均绝对SHAP值）:\n")
        for i, (feature, importance) in enumerate(zip(sorted_features, shap_df["mean_shap"].values)):
            f.write(f"   {i + 1:2d}. {feature:20s}: {importance:.6f}\n")
        f.write("\n")

        f.write("3. SHAP值统计信息:\n")
        f.write(f"   - 最大SHAP值: {shap_values_sorted.max():.6f}\n")
        f.write(f"   - 最小SHAP值: {shap_values_sorted.min():.6f}\n")
        f.write(f"   - SHAP值总体标准差: {shap_values_sorted.std():.6f}\n")
        f.write(f"   - 平均绝对SHAP值: {np.abs(shap_values_sorted).mean():.6f}\n\n")
        f.write("4. 特征贡献度分析:\n")
        positive_contrib = (shap_values_sorted > 0).sum(axis=0) / len(shap_values_sorted)
        for i, (feature, pos_ratio) in enumerate(zip(sorted_features, positive_contrib)):
            f.write(f"   {feature:20s}: {pos_ratio * 100:5.1f}% 样本为正贡献\n")
        f.write("\n")

        f.write("5. 分析建议:\n")
        f.write("   a) 关注前5个最重要的特征进行模型优化\n")
        f.write("   b) 对于贡献度方向不一致的特征，建议进一步分析其条件依赖关系\n")
        f.write("   c) 可以考虑特征工程来提升模型稳定性\n")
        f.write("   d) 建议定期重新评估特征重要性以确保模型的时效性\n")

    print(f"  ✓ 综合SHAP分析报告已保存至: {report_path}")
except Exception as e:
    print(f"  ✗ 综合SHAP分析报告生成失败: {e}")

print(f"\n=== 增强版SHAP可视化分析完成 ===")
print(f"所有增强版可视化已保存到: '{enhanced_shap_folder}'")
print("\n生成的文件包括:")
print("  - SHAP决策图")
print("  - SHAP瀑布图（多个样本）")
print("  - SHAP力图（多个样本）")
print("  - SHAP热力图")
print("  - 加权交互网络图")
print("  - SHAP特征聚类分析")
print("  - SHAP值分布分析")
print("  - SHAP特征相关性矩阵")
print("  - SHAP稳定性分析")
print("  - 综合SHAP分析报告")
# =============================================================================
# ===== 13. 新数据预测功能 =====
# =============================================================================
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import os
import pandas as pd
from tkinter import filedialog, Tk
import warnings
warnings.filterwarnings("ignore")


def load_new_data():
    """
    通过文件对话框加载新的CSV数据
    返回: DataFrame对象
    """
    # 隐藏主窗口
    root = Tk()
    root.withdraw()
    
    # 打开文件对话框选择CSV文件
    file_path = filedialog.askopenfilename(
        title="请选择要预测的CSV数据文件",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    
    if not file_path:
        print("❌ 未选择文件")
        return None
        
    try:
        # 读取CSV文件
        df = pd.read_csv(file_path)
        print(f"✅ 成功加载数据文件: {file_path}")
        print(f"📊 数据形状: {df.shape}")
        print(f"📋 前5行数据预览:")
        print(df.head())
        return df
    except Exception as e:
        print(f"❌ 读取文件时出错: {e}")
        return None
    finally:
        root.destroy()


def prepare_new_data(df, feature_names, target_column=None):
    """
    准备新数据用于预测
    
    参数:
    df: 输入的DataFrame
    feature_names: 训练时使用的特征名称列表
    target_column: 目标列名称（如果存在）
    
    返回:
    X_new: 特征数据
    y_new: 目标数据（如果存在）
    """
    # 检查是否包含目标列
    has_target = target_column and target_column in df.columns
    
    # 提取特征列
    missing_features = [col for col in feature_names if col not in df.columns]
    if missing_features:
        print(f"⚠️  警告: 新数据中缺少以下特征列: {missing_features}")
        print("💡 将使用0填充缺失的特征")
        # 对于缺失的特征，添加0值列
        for col in missing_features:
            df[col] = 0
    
    # 选择特征列
    X_new = df[feature_names].copy()
    
    # 处理非数值特征
    for col in X_new.columns:
        if X_new[col].dtype == 'object':
            print(f"  -> 处理特征 '{col}' (非数值类型)")
            X_converted = pd.to_numeric(X_new[col], errors='coerce')
            if X_converted.isnull().all():
                print(f"  -> 特征 '{col}' 是纯文本分类特征，使用因子化进行编码")
                X_new[col], _ = pd.factorize(X_new[col])
            else:
                X_new[col] = X_converted
                nan_count = X_new[col].isnull().sum()
                if nan_count > 0:
                    median_val = X_new[col].median()
                    print(f"  -> 特征 '{col}' 中存在 {nan_count} 个无法转换的值，使用中位数 ({median_val:.2f}) 填充")
                    X_new[col].fillna(median_val, inplace=True)
    
    # 处理缺失值
    if X_new.isnull().sum().sum() > 0:
        print("  -> 处理剩余缺失值...")
        for col in X_new.columns:
            if X_new[col].isnull().sum() > 0:
                fill_value = X_new[col].median()
                X_new[col].fillna(fill_value, inplace=True)
        print("  ✅ 缺失值处理完成")
    
    y_new = df[target_column] if has_target else None
    
    return X_new, y_new


def plot_prediction_fit(y_true, y_pred, title="Prediction Fit Plot", save_path=None):
    """
    绘制预测值与真实值的回归拟合图

    参数:
    y_true: 真实值数组
    y_pred: 预测值数组
    title: 图表标题
    save_path: 保存路径（可选）
    """
    # 设置matplotlib使用可交互的后端
    plt.switch_backend('TkAgg')  # 或者尝试 'Qt5Agg'
    
    # 设置字体为Times New Roman
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['axes.unicode_minus'] = False

    # 创建图形
    plt.figure(figsize=(8, 8), dpi=150)

    # 数据验证 - 确保没有NaN或无限值
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]

    if len(y_true_clean) == 0:
        print("❌ 错误: 没有有效数据可用于绘图")
        return None, None, None

    # 绘制散点图
    plt.scatter(y_true_clean, y_pred_clean, alpha=0.7, color='blue', s=30, label='Data points')

    # 绘制1:1参考线
    min_val = min(min(y_true_clean), min(y_pred_clean))
    max_val = max(max(y_true_clean), max(y_pred_clean))
    margin = (max_val - min_val) * 0.05  # 添加5%边距
    plt.plot([min_val - margin, max_val + margin],
             [min_val - margin, max_val + margin],
             'k--', lw=2, label='1:1 (y=x)')

    # 计算评估指标
    r2 = r2_score(y_true_clean, y_pred_clean)
    rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
    mae = mean_absolute_error(y_true_clean, y_pred_clean)

    # 设置标签和标题
    plt.xlabel('Actual values', fontsize=15, fontweight='bold', fontname='Times New Roman')
    plt.ylabel('Predicted values', fontsize=15, fontweight='bold', fontname='Times New Roman')
    plt.title(title, fontsize=15, fontweight='bold', fontname='Times New Roman')

    # 添加图例
    plt.legend(loc='upper left', prop={'family': 'Times New Roman'})
    plt.grid(False, alpha=0.3)

    # 添加评估指标文本框
    metrics_text = (
        f'R² = {r2:.4f}\n'
        f'RMSE = {rmse:.4f}\n'
        f'MAE = {mae:.4f}\n'
        f'Sample count = {len(y_true_clean)}'
    )

    plt.text(0.03, 0.85, metrics_text, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', horizontalalignment='left',
             bbox=dict(boxstyle='round,pad=0.8', fc='lightblue', alpha=0.8, edgecolor='none'),
             fontweight='bold', fontfamily='Times New Roman')

    # 设置坐标轴范围
    plt.xlim(min_val - margin, max_val + margin)
    plt.ylim(min_val - margin, max_val + margin)

    # 设置坐标轴刻度标签字体和大小
    plt.xticks(fontsize=15, fontname='Times New Roman')
    plt.yticks(fontsize=15, fontname='Times New Roman')

    # 调整布局
    plt.tight_layout()

    # 保存图像（如果提供了路径）
    if save_path:
        # 确保目录存在
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"✅ 预测拟合图已保存至: '{save_path}'")

    # 显示图形
    plt.show(block=True)  # block=True 会阻塞程序直到图形窗口关闭

    return r2, rmse, mae


def predict_new_data(model, feature_names, target_column_name):
    """
    对新数据进行预测的完整流程
    
    参数:
    model: 已训练的模型
    feature_names: 特征名称列表
    target_column_name: 目标列名称
    """
    print("\n" + "="*60)
    print("🔮 开始新数据预测流程")
    print("="*60)
    
    # 加载新数据
    print("\n📥 正在加载新数据...")
    new_data_df = load_new_data()
    if new_data_df is None:
        return
    
    # 准备数据
    print("\n⚙️  正在准备数据...")
    X_new, y_new = prepare_new_data(new_data_df, feature_names, target_column_name)
    print(f"✅ 数据准备完成，特征矩阵形状: {X_new.shape}")
    
    # 进行预测
    print("\n🔮 正在进行预测...")
    try:
        y_pred = model.predict(X_new)
        print(f"✅ 预测完成，共预测 {len(y_pred)} 个样本")
    except Exception as e:
        print(f"❌ 预测时出错: {e}")
        return
    
    # 保存预测结果
    print("\n💾 正在保存预测结果...")
    result_df = new_data_df.copy()
    result_df[f'Predicted_{target_column_name}'] = y_pred
    
    # 如果有真实值，计算评估指标
    if y_new is not None:
        result_df[target_column_name] = y_new
        # 移除缺失值后计算指标
        mask = np.isfinite(y_new) & np.isfinite(y_pred)
        if mask.sum() > 0:
            r2 = r2_score(y_new[mask], y_pred[mask])
            rmse = np.sqrt(mean_squared_error(y_new[mask], y_pred[mask]))
            mae = mean_absolute_error(y_new[mask], y_pred[mask])
            print(f"\n📊 预测评估指标:")
            print(f"   R²: {r2:.4f}")
            print(f"   RMSE: {rmse:.4f}")
            print(f"   MAE: {mae:.4f}")
            
            # 绘制拟合图
            print("\n📊 正在绘制预测拟合图...")
            plot_prediction_fit(
                y_true=y_new[mask], 
                y_pred=y_pred[mask],
                title=f"New data predicts results - {target_column_name}",
                save_path="new_data_prediction_fit.png"
            )
        else:
            print("⚠️  无法计算评估指标，因为没有有效的配对数据")
    
    # 保存结果到CSV
    output_file = "new_data_predictions.csv"
    result_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"✅ 预测结果已保存至: {output_file}")
    print(f"📋 预测结果预览:")
    print(result_df[[col for col in result_df.columns if target_column_name in col or 'Predicted' in col]].head(10))

# 调用预测函数以执行新数据预测流程
predict_new_data(optimized_model, feature_names, target_column_name)
# =============================================================================
# ===== 14. 保存模型和预处理文件供Streamlit使用 =====
# =============================================================================
print("\n正在保存模型和预处理文件供Streamlit调用...")

# 创建保存目录
save_dir = "saved_models"
os.makedirs(save_dir, exist_ok=True)

# 1. 保存最优模型
model_to_save = optimized_model  # 贝叶斯优化后的模型
model_save_path = os.path.join(save_dir, 'Best_Model_Optimized.pkl')
joblib.dump(model_to_save, model_save_path)
print(f"✅ 最优模型已保存至: {model_save_path}")

# 2. 保存特征名称
feature_save_path = os.path.join(save_dir, 'feature_names1.pkl')
joblib.dump(feature_names, feature_save_path)
print(f"✅ 特征名称已保存至: {feature_save_path}")

# 3. 保存Scaler（注意：树模型不需要缩放，但为了兼容性，我们保存一个"假"scaler或None）
#    由于你的最优模型大概率是树模型（LightGBM/XGBoost/RF），不需要缩放。
#    我们可以保存一个None，或者保存一个用训练集拟合好的scaler供未来扩展。
#    为了确保Streamlit不出错，这里我们保存一个真实的scaler（即使模型不用，留作备用）。
try:
    # 检查是否存在scaler变量（如果之前定义过）
    if 'scaler' in locals():
        scaler_to_save = scaler
    else:
        # 如果没有，就创建一个并拟合（但树模型不用，仅为了占位）
        from sklearn.preprocessing import StandardScaler
        scaler_to_save = StandardScaler().fit(X_train)
    scaler_save_path = os.path.join(save_dir, 'scaler1.pkl')
    joblib.dump(scaler_to_save, scaler_save_path)
    print(f"✅ Scaler已保存至: {scaler_save_path}")
except Exception as e:
    print(f"⚠️ Scaler保存失败（不影响树模型预测）: {e}")

print("所有文件保存完成！现在可以运行Streamlit了。")