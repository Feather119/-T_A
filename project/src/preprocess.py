"""
数据预处理模块
功能：
1. 读取订单信息、距离矩阵、客户坐标、时间窗
2. 按客户聚合总重量和总体积
3. 判定绿色配送区客户
4. 拆分超重/超容客户为虚拟客户
5. 时间窗格式转换（HH:MM → 小时数）
"""

import pandas as pd
import numpy as np
import pickle

# ==================== 配置参数 ====================
DATA_DIR = '../data/'
DEPOT_COORD = (20, 20)
CITY_CENTER = (0, 0)
GREEN_RADIUS = 10
MAX_WEIGHT = 3000
MAX_VOLUME = 15

# ==================== 1. 读取数据 ====================
print("正在读取数据...")
orders_df = pd.read_excel(DATA_DIR + '订单信息.xlsx')
dist_matrix = pd.read_excel(DATA_DIR + '距离矩阵.xlsx', index_col=0)
coords_df = pd.read_excel(DATA_DIR + '客户坐标信息.xlsx')
time_window_df = pd.read_excel(DATA_DIR + '时间窗.xlsx')

# ==================== 2. 聚合客户需求 ====================
print("正在聚合客户需求...")
customer_demand = orders_df.groupby('目标客户编号').agg(
    总重量=('重量', 'sum'),
    总体积=('体积', 'sum')
).reset_index()
customer_demand.columns = ['customer_id', 'total_weight', 'total_volume']

# 补全1~98号客户（无订单的客户需求为0）
all_customer_ids = list(range(1, 99))
existing_ids = customer_demand['customer_id'].tolist()
missing_ids = set(all_customer_ids) - set(existing_ids)
if missing_ids:
    missing_df = pd.DataFrame({
        'customer_id': list(missing_ids),
        'total_weight': 0.0,
        'total_volume': 0.0
    })
    customer_demand = pd.concat([customer_demand, missing_df], ignore_index=True)
    customer_demand.sort_values('customer_id', inplace=True)
    customer_demand.reset_index(drop=True, inplace=True)

# ==================== 3. 处理坐标数据 ====================
coords_df = coords_df[coords_df['类型'] != 'Depot'].copy()
coords_df = coords_df.rename(columns={'ID': 'customer_id', 'X (km)': 'x', 'Y (km)': 'y'})
coords_df = coords_df[['customer_id', 'x', 'y']]

# ==================== 4. 处理时间窗数据 ====================
time_window_df = time_window_df.rename(columns={
    '客户编号': 'customer_id',
    '开始时间': 'early',
    '结束时间': 'late'
})

# ==================== 5. 合并坐标和时间窗 ====================
customer_info = customer_demand.merge(coords_df, on='customer_id', how='left')
customer_info = customer_info.merge(time_window_df, on='customer_id', how='left')

# ==================== 6. 判定绿色配送区客户 ====================
print("正在判定绿色配送区客户...")
def is_in_green_zone(row):
    dist_to_center = np.sqrt((row['x'] - CITY_CENTER[0])**2 + (row['y'] - CITY_CENTER[1])**2)
    return dist_to_center <= GREEN_RADIUS

customer_info['is_green'] = customer_info.apply(is_in_green_zone, axis=1)

# ==================== 7. 虚拟客户拆分 ====================
print("正在拆分虚拟客户...")
virtual_customers = []
virtual_id = 0

for idx, row in customer_info.iterrows():
    cust_id = row['customer_id']
    weight = row['total_weight']
    volume = row['total_volume']
    if weight <= 0 and volume <= 0:
        continue

    n_parts = max(
        int(np.ceil(weight / MAX_WEIGHT)),
        int(np.ceil(volume / MAX_VOLUME))
    )
    n_parts = max(1, n_parts)

    part_weight = weight / n_parts
    part_vol = volume / n_parts

    for _ in range(n_parts):
        virtual_customers.append({
            'virtual_id': virtual_id,
            'original_id': cust_id,
            'x': row['x'],
            'y': row['y'],
            'weight': part_weight,
            'volume': part_vol,
            'early': row['early'],
            'late': row['late'],
            'is_green': row['is_green']
        })
        virtual_id += 1

virtual_df = pd.DataFrame(virtual_customers)
M = len(virtual_df)

print(f"虚拟客户总数: {M}")
print(f"实际有需求的客户数: {virtual_df['original_id'].nunique()}")

# ==================== 8. 时间窗格式转换 ====================
print("正在转换时间窗格式（HH:MM → 小时数）...")

def time_to_hours(t_str):
    """将 'HH:MM' 字符串转换为从8:00起算的小时数"""
    if isinstance(t_str, (int, float)):
        return float(t_str)
    h, m = map(int, str(t_str).split(':'))
    return (h - 8) + m / 60.0

virtual_df['early'] = virtual_df['early'].apply(time_to_hours)
virtual_df['late'] = virtual_df['late'].apply(time_to_hours)

# ==================== 9. 距离矩阵处理 ====================
dist_matrix.index = dist_matrix.index.astype(int)
dist_matrix.columns = dist_matrix.columns.astype(int)

# ==================== 10. 保存预处理结果 ====================
print("正在保存预处理结果...")
with open('preprocessed_data.pkl', 'wb') as f:
    pickle.dump({
        'virtual_df': virtual_df,
        'M': M,
        'dist_matrix': dist_matrix,
        'customer_info': customer_info,
        'DEPOT_COORD': DEPOT_COORD,
        'CITY_CENTER': CITY_CENTER,
        'GREEN_RADIUS': GREEN_RADIUS
    }, f)

print("预处理完成！")