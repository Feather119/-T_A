"""
解码器模块：Regret-2 插入启发式（完全按设计方案实现）
功能：
- 将排列（染色体）解码为完整的车辆路径方案，并计算总成本。
- 采用全局 Regret-2 插入：每次从候选集中选择遗憾值最大的客户，
  插入到当前所有已开车辆中的最佳位置；若无可行位置或开新车更优，则开启新车。
- 每一次插入后重新计算整条路径的完整闭环成本，保证时间窗惩罚、能耗、碳排放的精确性。
"""

# 导入必要的库
import numpy as np
from energy_cost import (
    VEHICLE_PARAMS, arc_cost, START_COST,
    WAIT_COST_RATE, LATE_COST_RATE, SERVICE_TIME
)
import pickle

# ================== 加载预处理数据 ==================
# 从pickle文件中加载预处理数据
with open('preprocessed_data.pkl', 'rb') as f:
    data = pickle.load(f)

# 提取虚拟客户数据框
virtual_df = data['virtual_df']
# 提取虚拟客户数量
M = data['M']
# 提取距离矩阵
dist_matrix = data['dist_matrix']

# 构建虚拟客户快速查找表，方便根据虚拟ID快速获取客户信息
virtual_customers = {}
# 遍历虚拟客户数据框中的每一行
for _, row in virtual_df.iterrows():
    # 获取虚拟客户ID
    vid = row['virtual_id']
    # 将客户信息存储到查找表中
    virtual_customers[vid] = {
        'original_id': row['original_id'],  # 原始客户ID
        'weight': row['weight'],            # 重量
        'volume': row['volume'],            # 体积
        'early': row['early'],              # 时间窗开始时间
        'late': row['late'],                # 时间窗结束时间
        'is_green': row['is_green']         # 是否为绿色客户
    }

# 按原始客户ID快速获取时间窗（用于路径成本计算）
original_time_windows = {}
# 遍历所有唯一的原始客户ID
for orig_id in virtual_df['original_id'].unique():
    # 获取该原始客户的第一条记录
    row = virtual_df[virtual_df['original_id'] == orig_id].iloc[0]
    # 存储时间窗信息
    original_time_windows[orig_id] = {
        'early': row['early'],  # 时间窗开始时间
        'late': row['late']     # 时间窗结束时间
    }


def choose_vehicle_type(weight, volume, available_counts):
    """
    选择能容纳给定重量和体积的车型，优先容积最小，容积相同选载重最小。
    对应设计方案：遍历所有 A_k > 0 的车型，选择能容纳且容积最小的车型。
    """
    # 初始化最佳车型、最佳容积和最佳载重
    best_k = None
    best_U = float('inf')
    best_Q = float('inf')
    # 遍历所有车型
    for k, params in VEHICLE_PARAMS.items():
        # 如果该车型库存为0，跳过
        if available_counts.get(k, 0) <= 0:
            continue
        # 检查该车型是否能容纳给定的重量和体积
        if weight <= params['Q'] and volume <= params['U']:
            # 选择容积最小的车型，容积相同则选择载重最小的
            if params['U'] < best_U or (params['U'] == best_U and params['Q'] < best_Q):
                best_U = params['U']
                best_Q = params['Q']
                best_k = k
    # 返回最佳车型
    return best_k


def compute_path_cost(route_original_ids, quantities, vehicle_type):
    """
    计算一条完整闭环路径的总成本。
    路径从配送中心(0)出发，按顺序服务客户，最后返回配送中心。
    包含启动成本、动态能耗、碳排放、早到等待、晚到惩罚。
    返回 (total_cost, detail_dict)
    """
    # 处理空路径情况
    if not route_original_ids:  # 空路径
        return START_COST, {'start': START_COST, 'energy': 0, 'carbon': 0,
                            'wait': 0, 'late': 0}

    # 初始化时间（从8:00出发）
    t = 0.0  # 从 8:00 出发
    # 计算总载重
    total_load = sum(quantities)
    # 当前载重（离开配送中心时满载）
    q_curr = total_load  # 离开配送中心时满载
    # 当前位置（0为配送中心）
    pos = 0  # 当前所在节点 (0为配送中心)

    # 初始化各项成本
    energy_sum = 0.0  # 能耗成本
    carbon_sum = 0.0  # 碳排放成本
    wait_sum = 0.0    # 等待时间
    late_sum = 0.0    # 迟到时间

    # 遍历路径中的每个客户
    for idx, orig_id in enumerate(route_original_ids):
        # 获取该客户的时间窗
        tw = original_time_windows[orig_id]
        early = tw['early']
        late = tw['late']

        # 行驶到该客户，计算到达时间、能耗和碳排放
        arr, e_cost, c_cost = arc_cost(pos, orig_id, t, q_curr, vehicle_type, dist_matrix)
        energy_sum += e_cost  # 累加能耗成本
        carbon_sum += c_cost  # 累加碳排放成本
        t = arr  # 更新当前时间为到达时间

        # 时间窗处理
        wait = max(0.0, early - t)  # 计算等待时间（如果早到）
        service_start = max(t, early)  # 服务开始时间（早到则等待到时间窗开始）
        late_time = max(0.0, service_start - late)  # 计算迟到时间（如果迟到）
        wait_sum += wait  # 累加等待时间
        late_sum += late_time  # 累加迟到时间

        # 计算离开时间（服务时间固定）
        t = service_start + SERVICE_TIME
        # 卸货，更新载重
        q_curr -= quantities[idx]
        # 更新当前位置为该客户
        pos = orig_id

    # 返回配送中心
    arr, e_cost, c_cost = arc_cost(pos, 0, t, q_curr, vehicle_type, dist_matrix)
    energy_sum += e_cost  # 累加返回配送中心的能耗
    carbon_sum += c_cost  # 累加返回配送中心的碳排放
    # 返回配送中心后不需要时间窗惩罚

    # 计算总成本
    total = (START_COST + energy_sum + carbon_sum +
             wait_sum * WAIT_COST_RATE + late_sum * LATE_COST_RATE)
    # 构建成本详情字典
    detail = {
        'start': START_COST,              # 启动成本
        'energy': energy_sum,             # 能耗成本
        'carbon': carbon_sum,             # 碳排放成本
        'wait': wait_sum * WAIT_COST_RATE, # 等待惩罚成本
        'late': late_sum * LATE_COST_RATE  # 迟到惩罚成本
    }
    # 返回总成本和成本详情
    return total, detail


def decode(chromosome):
    """
    将染色体（排列）解码为完整的车辆路径方案。
    动态拆分随库存变化自适应：每次插入前确保所有未分配客户能被当前可用车型容纳。
    """
    # 1. 初始化车辆库存
    # 从VEHICLE_PARAMS中获取每种车型的数量
    available = {k: params['count'] for k, params in VEHICLE_PARAMS.items()}
    # 将染色体转换为未分配客户列表
    unassigned = list(chromosome)
    # 初始化活跃路径列表
    active_routes = []

    # 辅助函数：获取当前可用车型可承载的最大重量和最大容积
    def get_max_capacities():
        # 初始化最大重量和最大容积
        max_w = 0
        max_v = 0
        # 遍历所有车型
        for k in available:
            # 如果该车型有库存
            if available[k] > 0:
                # 更新最大重量和最大容积
                max_w = max(max_w, VEHICLE_PARAMS[k]['Q'])
                max_v = max(max_v, VEHICLE_PARAMS[k]['U'])
        # 返回最大重量和最大容积
        return max_w, max_v

    # 2. 主循环：每次迭代都先根据当前可用车型调整客户大小
    while unassigned:
        # 动态拆分：只要存在任何客户超重/超大，就拆分它
        split_cnt = 0               # 拆分次数计数器
        MAX_SPLITS = 200            # 最大允许拆分次数
        while True:
            # 超过最大拆分次数，丢弃该染色体
            if split_cnt > MAX_SPLITS:
                print(f"[拆分超限] 染色体前5个基因: {chromosome[:5]}，拆分次数已达上限 {MAX_SPLITS}，该个体被丢弃。")
                return None, float('inf')

            # 获取当前可用车型的最大载重和最大容积
            max_q, max_u = get_max_capacities()
            # 如果所有车型库存耗尽但仍有未分配客户，解码失败
            if max_q == 0 and unassigned:
                print("[解码失败] 所有车型库存耗尽，但仍有未分配客户。")
                return None, float('inf')

            # 标记是否需要拆分
            need_split = False
            # 遍历未分配客户列表
            i = 0
            while i < len(unassigned):
                # 获取当前客户的虚拟ID
                vid = unassigned[i]
                # 获取客户信息
                vinfo = virtual_customers[vid]
                # 检查客户是否超重或超大
                if vinfo['weight'] > max_q or vinfo['volume'] > max_u:
                    # 需要拆分
                    need_split = True
                    # 拆分成两个重量均等的子客户
                    w1 = vinfo['weight'] / 2.0
                    w2 = vinfo['weight'] - w1
                    # 计算体积拆分比例（保持密度不变）
                    ratio = w1 / vinfo['weight'] if vinfo['weight'] > 0 else 0.5
                    v1 = vinfo['volume'] * ratio
                    v2 = vinfo['volume'] - v1

                    # 生成临时虚拟ID（负数，确保唯一性）
                    new_id1 = -1 - len(virtual_customers) - 2 * len(unassigned)
                    new_id2 = new_id1 - 1
                    # 存储第一个新客户的信息
                    virtual_customers[new_id1] = {
                        'original_id': vinfo['original_id'],
                        'weight': w1,
                        'volume': v1,
                        'early': vinfo['early'],
                        'late': vinfo['late'],
                        'is_green': vinfo['is_green']
                    }
                    # 存储第二个新客户的信息
                    virtual_customers[new_id2] = {
                        'original_id': vinfo['original_id'],
                        'weight': w2,
                        'volume': v2,
                        'early': vinfo['early'],
                        'late': vinfo['late'],
                        'is_green': vinfo['is_green']
                    }
                    # 替换列表中位置i的客户为两个新客户
                    unassigned[i] = new_id1
                    unassigned.insert(i + 1, new_id2)
                    # 拆分计数增加
                    split_cnt += 2
                    # 继续检查当前位置i的新客户
                    continue
                # 移动到下一个客户
                i += 1

            # 如果不需要拆分，退出循环
            if not need_split:
                break   # 所有客户均可被至少一种车型装载

        # 取候选集（前10个）
        L = min(len(unassigned), 10)
        candidates = unassigned[:L]

        # 初始化最佳整体方案
        best_overall = None  # (regret, vid, route_idx, pos, delta, new_k)

        # 遍历候选集中的每个客户
        for vid in candidates:
            # 获取客户信息
            vinfo = virtual_customers[vid]
            w, vol, orig = vinfo['weight'], vinfo['volume'], vinfo['original_id']

            # 初始化最佳和次佳成本增量
            best_delta = float('inf')
            second_delta = float('inf')
            # 初始化最佳路径索引、位置和新车类型
            best_route_idx = None
            best_pos = None
            best_new_k = None

            # 2.1 尝试插入现有车辆
            for r_idx, rs in enumerate(active_routes):
                # 获取车辆类型
                k = rs['vehicle_type']
                # 获取车辆参数
                params = VEHICLE_PARAMS[k]
                # 检查车辆是否能容纳当前客户
                if rs['load_w'] + w > params['Q'] or rs['load_v'] + vol > params['U']:
                    continue
                # 获取当前路径的成本
                old_cost = rs['complete_cost']
                # 尝试插入到路径的所有可能位置
                for pos in range(len(rs['route']) + 1):
                    # 生成新路径
                    new_route = rs['route'][:]
                    new_route.insert(pos, orig)
                    # 生成新的数量列表
                    new_qty = rs['quantities'][:]
                    new_qty.insert(pos, w)
                    # 计算新路径的成本
                    new_cost, _ = compute_path_cost(new_route, new_qty, k)
                    # 计算成本增量
                    delta = new_cost - old_cost
                    # 更新最佳和次佳成本增量
                    if delta < best_delta:
                        second_delta = best_delta
                        best_delta = delta
                        best_route_idx = r_idx
                        best_pos = pos
                    elif delta < second_delta:
                        second_delta = delta

            # 2.2 考虑开新车
            # 选择合适的车型
            new_k = choose_vehicle_type(w, vol, available)
            if new_k is not None:
                # 生成新车路径
                new_route = [orig]
                new_qty = [w]
                # 计算新车路径的成本
                new_cost, _ = compute_path_cost(new_route, new_qty, new_k)
                delta = new_cost
                # 更新最佳和次佳成本增量
                if delta < best_delta:
                    second_delta = best_delta
                    best_delta = delta
                    best_route_idx = -1  # -1表示新车
                    best_pos = 0
                    best_new_k = new_k
                elif delta < second_delta:
                    second_delta = delta

            # 如果找到可行方案
            if best_delta < float('inf'):
                # 计算遗憾值：次小成本 - 最小成本（若不存在次小方案则设为大数）
                regret = (second_delta - best_delta) if second_delta < float('inf') else 1e9
                # 更新最佳整体方案（选择遗憾值最大的客户）
                if best_overall is None or regret > best_overall[0]:
                    best_overall = (regret, vid, best_route_idx, best_pos, best_delta, best_new_k)

        # 如果没有找到可行方案，解码失败
        if best_overall is None:
            print(f"\n[解码失败] 候选集大小: {len(candidates)}, 未分配客户总数: {len(unassigned)}")
            print(f"当前已开车辆数: {len(active_routes)}")
            max_q, max_u = get_max_capacities()
            print(f"当前可用车型最大载重: {max_q} kg, 最大容积: {max_u} m³")
            print(f"当前可用车型库存: {available}")
            # 打印候选客户的详细信息
            for vid in candidates:
                vinfo = virtual_customers[vid]
                w = vinfo['weight']
                v = vinfo['volume']
                feasible_ks = []
                # 检查哪些车型可以容纳该客户
                for k, params in VEHICLE_PARAMS.items():
                    if w <= params['Q'] and v <= params['U'] and available.get(k, 0) > 0:
                        feasible_ks.append(k)
                print(f"  虚拟客户 {vid} (原客户 {vinfo['original_id']}): 重{w:.1f}kg, 体积{v:.2f}m³, "
                      f"可容纳车型: {feasible_ks if feasible_ks else '无'}")
            return None, float('inf')

        # 2.3 执行插入
        # 提取最佳方案的信息
        _, sel_vid, target_idx, target_pos, _, new_k = best_overall
        # 获取选中客户的信息
        sel_info = virtual_customers[sel_vid]
        sel_w, sel_vol, sel_orig = sel_info['weight'], sel_info['volume'], sel_info['original_id']

        if target_idx == -1:  # 新车
            # 检查车型库存
            if available[new_k] <= 0:
                return None, float('inf')
            # 减少车型库存
            available[new_k] -= 1
            # 创建新车记录
            new_rs = {
                'vehicle_type': new_k,      # 车型
                'route': [sel_orig],        # 路径（只包含当前客户）
                'quantities': [sel_w],      # 数量
                'load_w': sel_w,            # 当前载重
                'load_v': sel_vol,          # 当前容积
            }
            # 计算新车路径的成本
            new_rs['complete_cost'], new_rs['complete_detail'] = compute_path_cost(
                new_rs['route'], new_rs['quantities'], new_k
            )
            # 将新车添加到活跃路径列表
            active_routes.append(new_rs)
        else:  # 插入已有车
            # 获取目标路径
            rs = active_routes[target_idx]
            # 插入客户到路径
            rs['route'].insert(target_pos, sel_orig)
            # 插入数量到数量列表
            rs['quantities'].insert(target_pos, sel_w)
            # 更新载重和容积
            rs['load_w'] += sel_w
            rs['load_v'] += sel_vol
            # 获取车辆类型
            k = rs['vehicle_type']
            # 重新计算路径成本
            new_cost, new_detail = compute_path_cost(rs['route'], rs['quantities'], k)
            # 更新路径成本和详情
            rs['complete_cost'] = new_cost
            rs['complete_detail'] = new_detail

        # 从未分配列表中移除已分配的客户
        unassigned.remove(sel_vid)

    # 3. 输出结果
    # 计算总成本（所有车辆成本之和）
    total_cost = sum(rs['complete_cost'] for rs in active_routes)
    # 构建解决方案列表
    solution = []
    for rs in active_routes:
        solution.append({
            'vehicle_type': rs['vehicle_type'],  # 车型
            'route': rs['route'],                # 客户访问顺序
            'quantities': rs['quantities'],      # 配送量
            'cost_detail': rs['complete_detail']  # 分项成本
        })
    # 返回解决方案和总成本
    return solution, total_cost