"""
测试 energy_cost 和 decode 模块
使用手工构造的小规模数据，便于逐项验证
"""
import sys
import pickle
import numpy as np
import pandas as pd

# 先不加载真实数据，而是构造模拟数据
# 模拟距离矩阵 (3x3: 0=配送中心, 1=客户A, 2=客户B)
dist_data = np.array([
    [0, 10, 20],
    [10, 0, 15],
    [20, 15, 0]
])
dist_matrix = pd.DataFrame(dist_data, index=[0,1,2], columns=[0,1,2])

# 模拟虚拟客户表 (仅有2个虚拟客户，都属于原始客户1和2)
virtual_df_data = {
    'virtual_id': [0, 1],
    'original_id': [1, 2],
    'weight': [500, 800],
    'volume': [2.0, 3.0],
    'early': [1.0, 2.0],   # 1h=9:00, 2h=10:00
    'late': [3.0, 4.0],
    'is_green': [False, False]
}
virtual_df = pd.DataFrame(virtual_df_data)
M = 2

# 手动构造预处理字典并保存为 pkl，以便 decode 加载
mock_data = {
    'virtual_df': virtual_df,
    'M': M,
    'dist_matrix': dist_matrix,
    'DEPOT_COORD': (20, 20),
    'CITY_CENTER': (0, 0),
    'GREEN_RADIUS': 10
}
with open('preprocessed_data.pkl', 'wb') as f:
    pickle.dump(mock_data, f)

# 现在导入要测试的模块 (decode 会加载这个 pkl)
from energy_cost import (
    VEHICLE_PARAMS, arc_cost, START_COST,
    WAIT_COST_RATE, LATE_COST_RATE, SERVICE_TIME
)
from decode import virtual_customers, original_time_windows, compute_path_cost, decode

# ================== 1. 测试 arc_cost ==================
print("=" * 50)
print("测试 arc_cost")
# 车辆类型1 (燃油车, Q=3000, U=13.5)
# 从配送中心(0)到客户1(1)，出发时间 t=0 (8:00)，载重 q_curr=500
arr, e_cost, c_cost = arc_cost(0, 1, 0.0, 500, 1, dist_matrix)
print(f"0→1, t=0, q=500: 到达={arr:.3f}h, 能耗成本={e_cost:.3f}, 碳排放成本={c_cost:.3f}")
# 手工验算：距离10km，8:00拥堵 v=9.8 km/h, 时间=10/9.8≈1.0204h
# FPK(9.8)=0.0025*9.8^2 -0.2554*9.8 +31.75 ≈ 0.2401 -2.5029 +31.75 ≈ 29.487
# 载重修正: q/Q=500/3000=1/6, 1+0.4*(1/6)=1+0.0667=1.0667, 修正后FPK≈31.45
# 能耗: 31.45 * 10 /100 = 3.145 L, 成本=3.145*7.61≈23.93
# 碳排放: 3.145*2.547*0.65≈5.20
# 我们看输出数量级是否接近

# 测试跨时段行驶：从8:50出发，距离30km (但这里只有10km，选个稍大的距离)
# 可以把距离矩阵里0→2设为30km来测，但矩阵固定了，暂且测试基础功能。

# ================== 2. 测试 compute_path_cost ==================
print("\n" + "=" * 50)
print("测试 compute_path_cost")
# 一条简单路径：配送中心 → 客户1 → 客户2 → 配送中心，车型1，各送500, 800
total_cost, detail = compute_path_cost([1,2], [500,800], 1)
print(f"总成本: {total_cost:.3f}")
print(f"成本明细: {detail}")

# ================== 3. 测试 decode ==================
print("\n" + "=" * 50)
print("测试 decode")
# 染色体: [0,1] 即优先服务虚拟客户0，再虚拟客户1
solution, cost = decode([0, 1])
if solution is None:
    print("解码失败！")
else:
    print(f"解码成功，总成本: {cost:.3f}")
    for i, route in enumerate(solution):
        print(f"车辆{i+1}: 车型{route['vehicle_type']}, 路线{route['route']}, 配送量{route['quantities']}")
        print(f"  成本: {route['cost_detail']}")