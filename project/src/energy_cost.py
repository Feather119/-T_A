"""
能耗与成本计算模块
包含：基础能耗函数、载重修正能耗、单弧段成本、完整路径成本
依赖：speed_time (get_speed, segment_end)
"""

from speed_time import get_speed, segment_end

# ==================== 车辆参数 ====================
# 车型编号 1~5
VEHICLE_PARAMS = {
    1: {'type': 'fuel',   'Q': 3000, 'U': 13.5, 'count': 60},
    2: {'type': 'fuel',   'Q': 1500, 'U': 10.8, 'count': 50},
    3: {'type': 'fuel',   'Q': 1250, 'U': 6.5,  'count': 50},
    4: {'type': 'electric','Q': 3000, 'U': 15.0, 'count': 10},
    5: {'type': 'electric','Q': 1250, 'U': 8.5,  'count': 15},
}

# 能源价格与碳转换系数
P_FUEL = 7.61          # 元/升
P_ELEC = 1.64          # 元/度
ETA = 2.547            # 燃油碳排放系数 kg CO2/L
GAMMA = 0.501          # 电力碳排放系数 kg CO2/kWh
C_CARBON = 0.65        # 碳价 元/kg CO2
START_COST = 400       # 每辆车启动成本

# 时间窗惩罚费率
WAIT_COST_RATE = 20    # 元/小时
LATE_COST_RATE = 50    # 元/小时
SERVICE_TIME = 1/3     # 20分钟


def FPK(v):
    """燃油车基础百公里油耗 (L/100km)"""
    return 0.0025 * v * v - 0.2554 * v + 31.75


def EPK(v):
    """新能源车基础百公里电耗 (kWh/100km)"""
    return 0.0014 * v * v - 0.12 * v + 36.19


def corrected_fpk(v, q, Qk):
    """燃油车实时载重修正后百公里油耗"""
    rho = q / Qk if Qk > 0 else 0
    return FPK(v) * (1 + 0.4 * rho)


def corrected_epk(v, q, Qk):
    """新能源车实时载重修正后百公里电耗"""
    rho = q / Qk if Qk > 0 else 0
    return EPK(v) * (1 + 0.35 * rho)


def travel_segments(depart_time, distance):
    """
    分段恒速行驶，返回到达时间和各子段信息。
    :return: (arrival_time, segments)
        segments 为列表，每个元素 (speed, length) 表示该子段的速度和行驶距离
    """
    t = depart_time
    d_rem = distance
    segments = []

    while d_rem > 0:
        v = get_speed(t)
        t_seg = segment_end(t)

        if t_seg == float('inf'):
            segments.append((v, d_rem))
            t += d_rem / v
            d_rem = 0
        else:
            dt_avail = t_seg - t
            d_can = v * dt_avail
            if d_can >= d_rem:
                segments.append((v, d_rem))
                t += d_rem / v
                d_rem = 0
            else:
                segments.append((v, d_can))
                d_rem -= d_can
                t = t_seg

    return t, segments


def arc_cost(i, j, depart_time, q_curr, vehicle_type, dist_matrix):
    """
    计算单弧段的成本
    :param i: 起点节点ID (整数，0为配送中心)
    :param j: 终点节点ID
    :param depart_time: 出发时刻 (h)
    :param q_curr: 车辆离开i时的实时载重 (kg)
    :param vehicle_type: 车型编号 (1~5)
    :param dist_matrix: 距离矩阵 DataFrame (索引和列为节点ID)
    :return: (arrival_time, energy_cost, carbon_cost)
    """
    # 获取距离
    d = dist_matrix.loc[i, j]
    if d == 0:
        return depart_time, 0.0, 0.0

    # 车辆信息
    vtype = VEHICLE_PARAMS[vehicle_type]['type']
    Qk = VEHICLE_PARAMS[vehicle_type]['Q']

    # 获取分段行程
    arrival, segments = travel_segments(depart_time, d)

    energy_cost = 0.0
    carbon_cost = 0.0

    for speed, length in segments:
        if vtype == 'fuel':
            consump_per_100km = corrected_fpk(speed, q_curr, Qk)
            fuel_L = consump_per_100km * length / 100.0
            energy_cost += fuel_L * P_FUEL
            carbon_cost += fuel_L * ETA * C_CARBON
        else:  # electric
            consump_per_100km = corrected_epk(speed, q_curr, Qk)
            elec_kWh = consump_per_100km * length / 100.0
            energy_cost += elec_kWh * P_ELEC
            carbon_cost += elec_kWh * GAMMA * C_CARBON

    return arrival, energy_cost, carbon_cost

