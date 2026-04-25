"""
能耗与成本计算模块
包含：基础能耗函数、载重修正能耗、单弧段成本、完整路径成本
依赖：speed_time (get_speed, segment_end)
"""

from speed_time import get_speed, segment_end  # 导入速度与时间相关函数

# ==================== 车辆参数 ====================
# 定义5种车型的属性，每个车型用一个字典表示
VEHICLE_PARAMS = {
    1: {'type': 'fuel',   'Q': 3000, 'U': 13.5, 'count': 60},  # 车型1：燃油车，载重3000kg，容积13.5m³，60辆
    2: {'type': 'fuel',   'Q': 1500, 'U': 10.8, 'count': 50},  # 车型2：燃油车，载重1500kg，容积10.8m³，50辆
    3: {'type': 'fuel',   'Q': 1250, 'U': 6.5,  'count': 50},  # 车型3：燃油车，载重1250kg，容积6.5m³，50辆
    4: {'type': 'electric','Q': 3000, 'U': 15.0, 'count': 10},  # 车型4：新能源车，载重3000kg，容积15.0m³，10辆
    5: {'type': 'electric','Q': 1250, 'U': 8.5,  'count': 15},  # 车型5：新能源车，载重1250kg，容积8.5m³，15辆
}

# 能源价格与碳转换系数
P_FUEL = 7.61          # 燃油价格（元/升）
P_ELEC = 1.64          # 电力价格（元/度）
ETA = 2.547            # 燃油碳排放系数（kg CO2 / 升）
GAMMA = 0.501          # 电力碳排放系数（kg CO2 / 度）
C_CARBON = 0.65        # 碳排放交易价格（元/kg CO2）
START_COST = 400       # 每辆车的固定启动成本（元）

# 时间窗惩罚费率
WAIT_COST_RATE = 20    # 早于时间窗到达的等待成本（元/小时）
LATE_COST_RATE = 50    # 晚于时间窗到达的惩罚成本（元/小时）
SERVICE_TIME = 1/3     # 每个客户的服务时间（20分钟 = 1/3小时）


def FPK(v):
    """燃油车基础百公里油耗 (L/100km)
       参数v：当前车速（km/h）
       返回：百公里油耗"""
    return 0.0025 * v * v - 0.2554 * v + 31.75


def EPK(v):
    """新能源车基础百公里电耗 (kWh/100km)
       参数v：当前车速（km/h）
       返回：百公里电耗"""
    return 0.0014 * v * v - 0.12 * v + 36.19


def corrected_fpk(v, q, Qk):
    """
    燃油车实时载重修正后的实际百公里油耗
       参数v：车速（km/h）
       参数q：当前载重量（kg）
       参数Qk：该车型的最大载重量（kg）
       返回：修正后的百公里油耗 (L/100km)
    """
    rho = q / Qk if Qk > 0 else 0          # 计算装载率（载荷/额定载荷），防止除以0
    return FPK(v) * (1 + 0.4 * rho)        # 满载时能耗增加40%，线性插值


def corrected_epk(v, q, Qk):
    """
    新能源车实时载重修正后的实际百公里电耗
       参数v：车速（km/h）
       参数q：当前载重量（kg）
       参数Qk：该车型的最大载重量（kg）
       返回：修正后的百公里电耗 (kWh/100km)
    """
    rho = q / Qk if Qk > 0 else 0          # 装载率
    return EPK(v) * (1 + 0.35 * rho)       # 满载时能耗增加35%，线性插值


def travel_segments(depart_time, distance):
    """
    分段恒速行驶，返回到达时间和各子段信息。
       参数depart_time：出发时刻（小时，相对于8:00）
       参数distance：行驶距离（km）
       返回：(到达时刻, 分段列表)
       分段列表中的每个元素为 (速度, 在该速度下行驶的距离)
    """
    t = depart_time          # 当前时刻
    d_rem = distance         # 剩余距离
    segments = []            # 分段信息列表

    while d_rem > 0:         # 只要还有剩余距离未行驶完
        v = get_speed(t)     # 获取t时刻所在时段的速度
        t_seg = segment_end(t)  # 获取t时刻所在时段的结束时刻

        if t_seg == float('inf'):  # 如果当前时段是最后一个（无结束限制）
            segments.append((v, d_rem))   # 剩余距离全部按当前速度行驶
            t += d_rem / v                # 更新到达时刻
            d_rem = 0                     # 距离全部跑完
        else:
            dt_avail = t_seg - t          # 距离时段结束还有多少小时
            d_can = v * dt_avail          # 在时段结束前最多能跑多少公里
            if d_can >= d_rem:            # 若在时段内能跑完全程
                segments.append((v, d_rem))  # 剩余距离全用这个速度
                t += d_rem / v               # 时间增加
                d_rem = 0                    # 跑完
            else:                         # 当前时段跑不完全程
                segments.append((v, d_can))  # 只跑完时段内能跑的距离
                d_rem -= d_can               # 减去已跑距离
                t = t_seg                   # 时间跳到该时段结束，进入下一时段

    return t, segments                     # 返回到达时刻和分段信息


def arc_cost(i, j, depart_time, q_curr, vehicle_type, dist_matrix):
    """
    计算单条弧段(i→j)的能耗成本与碳排放成本
       参数i：起点节点ID（整数，0为配送中心）
       参数j：终点节点ID
       参数depart_time：从i出发的时刻（小时，相对于8:00）
       参数q_curr：离开i时车辆上的实时载重（kg）
       参数vehicle_type：车型编号（1~5）
       参数dist_matrix：距离矩阵DataFrame，索引和列均为节点ID
       返回：(到达时刻, 能耗成本(元), 碳排放成本(元))
    """
    d = dist_matrix.loc[i, j]        # 查询i到j的距离
    if d == 0:                       # 距离为0，无需行驶
        return depart_time, 0.0, 0.0  # 直接返回出发时刻，成本为0

    vtype = VEHICLE_PARAMS[vehicle_type]['type']  # 获取动力类型 'fuel' 或 'electric'
    Qk = VEHICLE_PARAMS[vehicle_type]['Q']        # 获取该车型的额定载重

    arrival, segments = travel_segments(depart_time, d)  # 获得行驶的分段信息

    energy_cost = 0.0    # 初始化能耗成本累加
    carbon_cost = 0.0    # 初始化碳排放成本累加

    for speed, length in segments:          # 遍历每个子段
        if vtype == 'fuel':                # 燃油车
            consump_per_100km = corrected_fpk(speed, q_curr, Qk)  # 当前状态百公里油耗
            fuel_L = consump_per_100km * length / 100.0           # 该子段耗油量（升）
            energy_cost += fuel_L * P_FUEL                        # 累加燃料成本
            carbon_cost += fuel_L * ETA * C_CARBON                # 累加碳排放成本
        else:                              # 新能源车
            consump_per_100km = corrected_epk(speed, q_curr, Qk)  # 百公里电耗
            elec_kWh = consump_per_100km * length / 100.0         # 该子段耗电量（度）
            energy_cost += elec_kWh * P_ELEC                      # 累加电费
            carbon_cost += elec_kWh * GAMMA * C_CARBON            # 累加碳排放成本（电耗对应的碳排放）

    return arrival, energy_cost, carbon_cost  # 返回到达时刻与两项成本