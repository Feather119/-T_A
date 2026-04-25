"""
时变速度与行驶时间计算模块
基于分段恒速假设和 FIFO 递推算法
"""

# ==================== 速度时段定义 ====================
# 时段边界（以 8:00 为 0 点的偏移小时数）
SEGMENT_BOUNDS = [
    (0, 1, 9.8),       # 08:00-09:00 拥堵
    (1, 2, 55.3),      # 09:00-10:00 顺畅
    (2, 3.5, 35.4),    # 10:00-11:30 一般
    (3.5, 5, 9.8),     # 11:30-13:00 拥堵
    (5, 7, 55.3),      # 13:00-15:00 顺畅
    (7, 9, 35.4),      # 15:00-17:00 一般
    (9, 11, 9.8),      # 17:00-19:00 拥堵
    (11, 13, 35.4),    # 19:00-21:00 一般
    (13, float('inf'), 55.3)  # 21:00 以后 顺畅
]


def get_speed(t):
    """
    获取时刻 t 对应的恒定速度
    :param t: 从 8:00 开始的小时数
    :return: 速度 (km/h)
    """
    for start, end, speed in SEGMENT_BOUNDS:
        if start <= t < end:
            return speed
    return SEGMENT_BOUNDS[-1][2]  # 兜底返回最后一段的速度


def segment_end(t):
    """
    获取时刻 t 所在时段的结束时刻
    :param t: 从 8:00 开始的小时数
    :return: 时段结束时刻 (h)，若为最后一段则返回 inf
    """
    for start, end, _ in SEGMENT_BOUNDS:
        if start <= t < end:
            return end
    return float('inf')


def travel_time(depart_time, distance):
    """
    分段恒速 FIFO 递推，计算行驶时间
    :param depart_time: 出发时刻 (h)，以 8:00 为 0 点
    :param distance: 行驶距离 (km)
    :return: 到达时刻 (h)
    """
    t = depart_time
    d_rem = distance

    while d_rem > 0:
        v = get_speed(t)
        t_seg = segment_end(t)

        if t_seg == float('inf'):
            # 最后一个时段，直接跑完剩余距离
            return t + d_rem / v

        dt_avail = t_seg - t
        d_can = v * dt_avail

        if d_can >= d_rem:
            # 当前时段内即可完成
            return t + d_rem / v
        else:
            # 消耗掉当前时段，进入下一个时段
            d_rem -= d_can
            t = t_seg

    return t