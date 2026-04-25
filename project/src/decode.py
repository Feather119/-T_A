"""
解码器模块：Regret-2 插入启发式（完全按设计方案实现）
功能：
- 将排列（染色体）解码为完整的车辆路径方案，并计算总成本。
- 采用全局 Regret-2 插入：每次从候选集中选择遗憾值最大的客户，
  插入到当前所有已开车辆中的最佳位置；若无可行位置或开新车更优，则开启新车。
- 每一次插入后重新计算整条路径的完整闭环成本，保证时间窗惩罚、能耗、碳排放的精确性。
"""

import numpy as np
from energy_cost import (
    VEHICLE_PARAMS, arc_cost, START_COST,
    WAIT_COST_RATE, LATE_COST_RATE, SERVICE_TIME
)
import pickle

# ================== 加载预处理数据 ==================
with open('preprocessed_data.pkl', 'rb') as f:
    data = pickle.load(f)

virtual_df = data['virtual_df']
M = data['M']
dist_matrix = data['dist_matrix']

# 构建虚拟客户快速查找表
virtual_customers = {}
for _, row in virtual_df.iterrows():
    vid = row['virtual_id']
    virtual_customers[vid] = {
        'original_id': row['original_id'],
        'weight': row['weight'],
        'volume': row['volume'],
        'early': row['early'],
        'late': row['late'],
        'is_green': row['is_green']
    }

# 按原始客户ID快速获取时间窗（用于路径成本计算）
original_time_windows = {}
for orig_id in virtual_df['original_id'].unique():
    row = virtual_df[virtual_df['original_id'] == orig_id].iloc[0]
    original_time_windows[orig_id] = {
        'early': row['early'],
        'late': row['late']
    }


def choose_vehicle_type(weight, volume, available_counts):
    """
    选择能容纳给定重量和体积的车型，优先容积最小，容积相同选载重最小。
    对应设计方案：遍历所有 A_k > 0 的车型，选择能容纳且容积最小的车型。
    """
    best_k = None
    best_U = float('inf')
    best_Q = float('inf')
    for k, params in VEHICLE_PARAMS.items():
        if available_counts.get(k, 0) <= 0:
            continue
        if weight <= params['Q'] and volume <= params['U']:
            if params['U'] < best_U or (params['U'] == best_U and params['Q'] < best_Q):
                best_U = params['U']
                best_Q = params['Q']
                best_k = k
    return best_k


def compute_path_cost(route_original_ids, quantities, vehicle_type):
    """
    计算一条完整闭环路径的总成本。
    路径从配送中心(0)出发，按顺序服务客户，最后返回配送中心。
    包含启动成本、动态能耗、碳排放、早到等待、晚到惩罚。
    返回 (total_cost, detail_dict)
    """
    if not route_original_ids:  # 空路径
        return START_COST, {'start': START_COST, 'energy': 0, 'carbon': 0,
                            'wait': 0, 'late': 0}

    t = 0.0  # 从 8:00 出发
    total_load = sum(quantities)
    q_curr = total_load  # 离开配送中心时满载
    pos = 0  # 当前所在节点 (0为配送中心)

    energy_sum = 0.0
    carbon_sum = 0.0
    wait_sum = 0.0
    late_sum = 0.0

    for idx, orig_id in enumerate(route_original_ids):
        # 获取该客户的时间窗
        tw = original_time_windows[orig_id]
        early = tw['early']
        late = tw['late']

        # 行驶到该客户
        arr, e_cost, c_cost = arc_cost(pos, orig_id, t, q_curr, vehicle_type, dist_matrix)
        energy_sum += e_cost
        carbon_sum += c_cost
        t = arr

        # 时间窗处理
        wait = max(0.0, early - t)
        service_start = max(t, early)
        late_time = max(0.0, service_start - late)
        wait_sum += wait
        late_sum += late_time

        # 离开时间
        t = service_start + SERVICE_TIME
        # 卸货，更新载重
        q_curr -= quantities[idx]
        pos = orig_id

    # 返回配送中心
    arr, e_cost, c_cost = arc_cost(pos, 0, t, q_curr, vehicle_type, dist_matrix)
    energy_sum += e_cost
    carbon_sum += c_cost
    # 返回配送中心后不需要时间窗惩罚

    total = (START_COST + energy_sum + carbon_sum +
             wait_sum * WAIT_COST_RATE + late_sum * LATE_COST_RATE)
    detail = {
        'start': START_COST,
        'energy': energy_sum,
        'carbon': carbon_sum,
        'wait': wait_sum * WAIT_COST_RATE,
        'late': late_sum * LATE_COST_RATE
    }
    return total, detail


def decode(chromosome):
    """
    将染色体（排列）解码为完整的车辆路径方案。
    动态拆分随库存变化自适应：每次插入前确保所有未分配客户能被当前可用车型容纳。
    """
    # 1. 初始化车辆库存
    available = {k: params['count'] for k, params in VEHICLE_PARAMS.items()}
    unassigned = list(chromosome)
    active_routes = []

    # 辅助：获取当前可用车型可承载的最大重量和最大容积
    def get_max_capacities():
        max_w = 0
        max_v = 0
        for k in available:
            if available[k] > 0:
                max_w = max(max_w, VEHICLE_PARAMS[k]['Q'])
                max_v = max(max_v, VEHICLE_PARAMS[k]['U'])
        return max_w, max_v

    # 2. 主循环：每次迭代都先根据当前可用车型调整客户大小
    while unassigned:
        # 动态拆分：只要存在任何客户超重/超大，就拆分它
        while True:
            max_q, max_u = get_max_capacities()
            if max_q == 0 and unassigned:
                print("[解码失败] 所有车型库存耗尽，但仍有未分配客户。")
                return None, float('inf')

            need_split = False
            i = 0
            while i < len(unassigned):
                vid = unassigned[i]
                vinfo = virtual_customers[vid]
                if vinfo['weight'] > max_q or vinfo['volume'] > max_u:
                    need_split = True
                    # 拆分成两个重量均等的子客户
                    w1 = vinfo['weight'] / 2.0
                    w2 = vinfo['weight'] - w1
                    ratio = w1 / vinfo['weight'] if vinfo['weight'] > 0 else 0.5
                    v1 = vinfo['volume'] * ratio
                    v2 = vinfo['volume'] - v1

                    # 生成临时虚拟ID（负数）
                    new_id1 = -1 - len(virtual_customers) - 2 * len(unassigned)
                    new_id2 = new_id1 - 1
                    virtual_customers[new_id1] = {
                        'original_id': vinfo['original_id'],
                        'weight': w1,
                        'volume': v1,
                        'early': vinfo['early'],
                        'late': vinfo['late'],
                        'is_green': vinfo['is_green']
                    }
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
                    # 继续检查当前位置i的新客户
                    continue
                i += 1

            if not need_split:
                break   # 所有客户均可被至少一种车型装载

        # 取候选集（前10个）
        L = min(len(unassigned), 10)
        candidates = unassigned[:L]

        best_overall = None  # (regret, vid, route_idx, pos, delta, new_k)

        for vid in candidates:
            vinfo = virtual_customers[vid]
            w, vol, orig = vinfo['weight'], vinfo['volume'], vinfo['original_id']

            best_delta = float('inf')
            second_delta = float('inf')
            best_route_idx = None
            best_pos = None
            best_new_k = None

            # 2.1 尝试插入现有车辆
            for r_idx, rs in enumerate(active_routes):
                k = rs['vehicle_type']
                params = VEHICLE_PARAMS[k]
                if rs['load_w'] + w > params['Q'] or rs['load_v'] + vol > params['U']:
                    continue
                old_cost = rs['complete_cost']
                for pos in range(len(rs['route']) + 1):
                    new_route = rs['route'][:]
                    new_route.insert(pos, orig)
                    new_qty = rs['quantities'][:]
                    new_qty.insert(pos, w)
                    new_cost, _ = compute_path_cost(new_route, new_qty, k)
                    delta = new_cost - old_cost
                    if delta < best_delta:
                        second_delta = best_delta
                        best_delta = delta
                        best_route_idx = r_idx
                        best_pos = pos
                    elif delta < second_delta:
                        second_delta = delta

            # 2.2 考虑开新车
            new_k = choose_vehicle_type(w, vol, available)
            if new_k is not None:
                new_route = [orig]
                new_qty = [w]
                new_cost, _ = compute_path_cost(new_route, new_qty, new_k)
                delta = new_cost
                if delta < best_delta:
                    second_delta = best_delta
                    best_delta = delta
                    best_route_idx = -1
                    best_pos = 0
                    best_new_k = new_k
                elif delta < second_delta:
                    second_delta = delta

            if best_delta < float('inf'):
                regret = (second_delta - best_delta) if second_delta < float('inf') else 1e9
                if best_overall is None or regret > best_overall[0]:
                    best_overall = (regret, vid, best_route_idx, best_pos, best_delta, best_new_k)

        if best_overall is None:
            print(f"\n[解码失败] 候选集大小: {len(candidates)}, 未分配客户总数: {len(unassigned)}")
            print(f"当前已开车辆数: {len(active_routes)}")
            max_q, max_u = get_max_capacities()
            print(f"当前可用车型最大载重: {max_q} kg, 最大容积: {max_u} m³")
            print(f"当前可用车型库存: {available}")
            for vid in candidates:
                vinfo = virtual_customers[vid]
                w = vinfo['weight']
                v = vinfo['volume']
                feasible_ks = []
                for k, params in VEHICLE_PARAMS.items():
                    if w <= params['Q'] and v <= params['U'] and available.get(k, 0) > 0:
                        feasible_ks.append(k)
                print(f"  虚拟客户 {vid} (原客户 {vinfo['original_id']}): 重{w:.1f}kg, 体积{v:.2f}m³, "
                      f"可容纳车型: {feasible_ks if feasible_ks else '无'}")
            return None, float('inf')

        # 2.3 执行插入
        _, sel_vid, target_idx, target_pos, _, new_k = best_overall
        sel_info = virtual_customers[sel_vid]
        sel_w, sel_vol, sel_orig = sel_info['weight'], sel_info['volume'], sel_info['original_id']

        if target_idx == -1:  # 新车
            if available[new_k] <= 0:
                return None, float('inf')
            available[new_k] -= 1
            new_rs = {
                'vehicle_type': new_k,
                'route': [sel_orig],
                'quantities': [sel_w],
                'load_w': sel_w,
                'load_v': sel_vol,
            }
            new_rs['complete_cost'], new_rs['complete_detail'] = compute_path_cost(
                new_rs['route'], new_rs['quantities'], new_k
            )
            active_routes.append(new_rs)
        else:  # 插入已有车
            rs = active_routes[target_idx]
            rs['route'].insert(target_pos, sel_orig)
            rs['quantities'].insert(target_pos, sel_w)
            rs['load_w'] += sel_w
            rs['load_v'] += sel_vol
            k = rs['vehicle_type']
            new_cost, new_detail = compute_path_cost(rs['route'], rs['quantities'], k)
            rs['complete_cost'] = new_cost
            rs['complete_detail'] = new_detail

        unassigned.remove(sel_vid)

    # 3. 输出结果
    total_cost = sum(rs['complete_cost'] for rs in active_routes)
    solution = []
    for rs in active_routes:
        solution.append({
            'vehicle_type': rs['vehicle_type'],
            'route': rs['route'],
            'quantities': rs['quantities'],
            'cost_detail': rs['complete_detail']
        })
    return solution, total_cost