"""
数据预处理模块
功能：
1. 读取订单信息、距离矩阵、客户坐标、时间窗
2. 按客户聚合总重量和总体积
3. 判定绿色配送区客户
4. 拆分超重/超容客户为虚拟客户
5. 时间窗格式转换（HH:MM → 小时数）
"""

import pandas as pd                       # 导入pandas用于数据处理
import numpy as np                        # 导入numpy用于数值计算
import pickle                             # 导入pickle用于保存处理后的数据

# ==================== 配置参数 ====================
DATA_DIR = '../data/'                     # 原始数据存放的相对路径
DEPOT_COORD = (20, 20)                    # 配送中心的二维坐标
CITY_CENTER = (0, 0)                      # 市中心坐标，用于判断绿色配送区
GREEN_RADIUS = 10                         # 绿色配送区的半径（单位：km）
MAX_WEIGHT = 3000                         # 单辆车的最大载重量（单位：kg）
MAX_VOLUME = 15                           # 单辆车的最大容积（单位：m³）

# ==================== 1. 读取数据 ====================
print("正在读取数据...")                  # 打印提示信息
orders_df = pd.read_excel(DATA_DIR + '订单信息.xlsx')   # 读取订单数据文件
dist_matrix = pd.read_excel(DATA_DIR + '距离矩阵.xlsx', index_col=0)  # 读距离矩阵，第一列作为行索引
coords_df = pd.read_excel(DATA_DIR + '客户坐标信息.xlsx') # 读客户坐标文件
time_window_df = pd.read_excel(DATA_DIR + '时间窗.xlsx') # 读时间窗文件

# ==================== 2. 聚合客户需求 ====================
print("正在聚合客户需求...")              # 打印提示信息
# 按目标客户编号分组，汇总重量和体积
customer_demand = orders_df.groupby('目标客户编号').agg(
    总重量=('重量', 'sum'),              # 对重量求和，列名设为“总重量”
    总体积=('体积', 'sum')               # 对体积求和，列名设为“总体积”
).reset_index()                          # 重置索引，使分组键变为普通列
customer_demand.columns = ['customer_id', 'total_weight', 'total_volume']  # 重命名列

# 确保98个客户都存在，即使没有订单也补上（重量和体积为0）
all_customer_ids = list(range(1, 99))    # 生成1~98的整数列表，代表所有客户ID
existing_ids = customer_demand['customer_id'].tolist()  # 已有订单的客户ID列表
missing_ids = set(all_customer_ids) - set(existing_ids)  # 找出缺少的客户ID（集合差运算）
if missing_ids:                          # 如果存在缺失的客户
    missing_df = pd.DataFrame({          # 创建一个DataFrame存放缺失客户
        'customer_id': list(missing_ids), # 客户ID列
        'total_weight': 0.0,             # 缺失客户的总重量设为0
        'total_volume': 0.0              # 缺失客户的总容积设为0
    })
    # 将缺失客户追加到原有数据中，ignore_index=True表示重新生成索引
    customer_demand = pd.concat([customer_demand, missing_df], ignore_index=True)
    customer_demand.sort_values('customer_id', inplace=True)  # 按客户ID升序排列
    customer_demand.reset_index(drop=True, inplace=True)      # 重置索引并丢弃旧索引

# ==================== 3. 处理坐标数据 ====================
# 坐标文件中包含配送中心（类型为Depot），我们只需要客户点
coords_df = coords_df[coords_df['类型'] != 'Depot'].copy()  # 筛选出非Depot的行，并创建副本
coords_df = coords_df.rename(columns={                        # 重命名列以统一格式
    'ID': 'customer_id',                 # 将“ID”列改为“customer_id”
    'X (km)': 'x',                       # 将“X (km)”改为“x”
    'Y (km)': 'y'                        # 将“Y (km)”改为“y”
})
coords_df = coords_df[['customer_id', 'x', 'y']]  # 只保留需要的三列

# ==================== 4. 处理时间窗数据 ====================
time_window_df = time_window_df.rename(columns={  # 重命名时间窗列
    '客户编号': 'customer_id',           # 客户编号列改为customer_id
    '开始时间': 'early',                 # 最早到达时间列改为early
    '结束时间': 'late'                   # 最晚到达时间列改为late
})

# ==================== 5. 合并坐标和时间窗 ====================
# 先合并需求与坐标，再合并时间窗，最终得到包含全部信息的客户信息表
customer_info = customer_demand.merge(coords_df, on='customer_id', how='left')  # 左连接，保留所有需求记录
customer_info = customer_info.merge(time_window_df, on='customer_id', how='left')  # 再连接时间窗

# ==================== 6. 判定绿色配送区客户 ====================
print("正在判定绿色配送区客户...")        # 打印提示信息
def is_in_green_zone(row):                # 定义一个判断是否在绿区的函数
    # 计算该客户坐标到市中心(0,0)的欧氏距离
    dist_to_center = np.sqrt((row['x'] - CITY_CENTER[0])**2 + (row['y'] - CITY_CENTER[1])**2)
    return dist_to_center <= GREEN_RADIUS # 距离小于等于半径则返回True

# 对每一行应用上述函数，生成is_green列，True表示在绿区内
customer_info['is_green'] = customer_info.apply(is_in_green_zone, axis=1)

# ==================== 7. 虚拟客户拆分 ====================
print("正在拆分虚拟客户...")             # 打印提示信息
virtual_customers = []                    # 初始化一个列表，用于存储拆分后的虚拟客户信息
virtual_id = 0                            # 虚拟客户ID计数器

# 遍历每个客户
for idx, row in customer_info.iterrows(): # 逐行迭代客户信息表
    cust_id = row['customer_id']          # 获取当前客户ID
    weight = row['total_weight']          # 获取当前客户总需求重量
    volume = row['total_volume']          # 获取当前客户总需求体积
    if weight <= 0 and volume <= 0:       # 如果该客户无需求
        continue                          # 跳过，不生成虚拟客户

    # 计算需要拆分的份数：重量和体积分别需要多少辆最大能力车，取最大值
    n_parts = max(
        int(np.ceil(weight / MAX_WEIGHT)), # 重量维度需要的最少车数（向上取整）
        int(np.ceil(volume / MAX_VOLUME))  # 体积维度需要的最少车数
    )
    n_parts = max(1, n_parts)             # 至少拆为1份（即不拆分）

    # 均匀分配每份虚拟客户的重量和体积
    part_weight = weight / n_parts        # 每份的重量
    part_vol = volume / n_parts           # 每份的体积

    # 生成n_parts个虚拟客户
    for _ in range(n_parts):
        virtual_customers.append({        # 向列表中添加一个字典，表示一个虚拟客户
            'virtual_id': virtual_id,     # 虚拟客户ID
            'original_id': cust_id,       # 所属原始客户ID
            'x': row['x'],                # 经度/坐标x
            'y': row['y'],                # 纬度/坐标y
            'weight': part_weight,        # 分配到的重量
            'volume': part_vol,           # 分配到的体积
            'early': row['early'],        # 最早服务时间（HH:MM格式）
            'late': row['late'],          # 最晚服务时间
            'is_green': row['is_green']   # 是否在绿色配送区内
        })
        virtual_id += 1                   # 虚拟ID自增

virtual_df = pd.DataFrame(virtual_customers)  # 将列表转换为DataFrame
M = len(virtual_df)                       # 虚拟客户总数量

print(f"虚拟客户总数: {M}")              # 打印虚拟客户总数
print(f"实际有需求的客户数: {virtual_df['original_id'].nunique()}")  # 打印有订单的原客户数

# ==================== 8. 时间窗格式转换 ====================
print("正在转换时间窗格式（HH:MM → 小时数）...")  # 打印提示信息

def time_to_hours(t_str):                 # 定义时间字符串转小时数的函数
    """将 'HH:MM' 字符串转换为从8:00起算的小时数"""
    if isinstance(t_str, (int, float)):   # 如果传入的已经是数值
        return float(t_str)               # 直接返回浮点数
    h, m = map(int, str(t_str).split(':')) # 分割小时和分钟，转为整数
    return (h - 8) + m / 60.0             # 计算相对于8:00的小时数

# 将early和late列都转换为小时数
virtual_df['early'] = virtual_df['early'].apply(time_to_hours)
virtual_df['late'] = virtual_df['late'].apply(time_to_hours)

# ==================== 9. 距离矩阵处理 ====================
dist_matrix.index = dist_matrix.index.astype(int)   # 行索引强制转为整数（节点编号）
dist_matrix.columns = dist_matrix.columns.astype(int) # 列名强制转为整数

# ==================== 10. 保存预处理结果 ====================
print("正在保存预处理结果...")           # 打印提示信息
with open('preprocessed_data.pkl', 'wb') as f:  # 打开（或创建）二进制文件用于写入
    pickle.dump({                         # 使用pickle将数据字典序列化保存
        'virtual_df': virtual_df,         # 虚拟客户数据框
        'M': M,                           # 虚拟客户（最终客户）数量
        'dist_matrix': dist_matrix,       # 距离矩阵
        'customer_info': customer_info,   # 原始客户信息（含需求、坐标、时间窗、绿区标记）
        'DEPOT_COORD': DEPOT_COORD,       # 配送中心坐标
        'CITY_CENTER': CITY_CENTER,       # 市中心坐标
        'GREEN_RADIUS': GREEN_RADIUS      # 绿区半径
    }, f)

print("预处理完成！")                    # 打印结束提示