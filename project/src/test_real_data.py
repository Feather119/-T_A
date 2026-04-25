"""
真实数据验证脚本
测试 decode 模块在真实数据下的基础功能
"""
import pickle
import random
from decode import decode, virtual_customers, M
from energy_cost import VEHICLE_PARAMS

# 1. 检查时间窗格式
print("===== 检查时间窗数据 =====")
sample_vid = list(virtual_customers.keys())[0]
sample = virtual_customers[sample_vid]
print(f"虚拟客户 {sample_vid} 的 early={sample['early']} (类型: {type(sample['early']).__name__})")
print(f"虚拟客户 {sample_vid} 的 late={sample['late']} (类型: {type(sample['late']).__name__})")

# 如果还是字符串，说明 pkl 中的时间窗未转换，需要重新预处理
if isinstance(sample['early'], str):
    print("\n⚠️  时间窗仍为字符串！请重新运行 preprocess.py，并在其中加入时间转换。")
    print("在 preprocess.py 的保存前加入以下代码：")
    print("""
    def time_to_hours(t):
        h, m = map(int, t.split(':'))
        return (h - 8) + m / 60.0
    virtual_df['early'] = virtual_df['early'].apply(time_to_hours)
    virtual_df['late'] = virtual_df['late'].apply(time_to_hours)
    """)
    exit(1)

# 2. 解码一条随机染色体
print("\n===== 解码随机染色体 =====")
test_chrom = list(range(M))
random.shuffle(test_chrom)
print(f"染色体长度: {len(test_chrom)}")
solution, cost = decode(test_chrom)

if solution is None:
    print("❌ 解码失败！")
else:
    print(f"✅ 解码成功，总成本: {cost:.2f}")
    print(f"使用车辆数: {len(solution)}")
    for i, r in enumerate(solution):
        # 计算单车总成本
        vehicle_cost = sum(r['cost_detail'].values())
        print(f"  车{i + 1}: 车型{r['vehicle_type']}, 客户数{len(r['route'])}, "
              f"载重{sum(r['quantities']):.0f}kg, 成本{vehicle_cost:.2f}")