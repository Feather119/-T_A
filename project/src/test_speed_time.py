"""
测试时变速度与行驶时间模块
"""

import pickle
from speed_time import get_speed, segment_end, travel_time

# 1. 加载预处理数据（获取距离矩阵，用来随机取距离）
with open('preprocessed_data.pkl', 'rb') as f:
    data = pickle.load(f)

dist_matrix = data['dist_matrix']

# 2. 测试 get_speed 和 segment_end
print("=" * 50)
print("测试 get_speed 和 segment_end")
test_times = [0, 0.5, 1.5, 3, 5.5, 8, 10, 12, 15]
for t in test_times:
    hh = 8 + int(t)
    mm = int((t - int(t)) * 60)
    print(f"时刻 {hh:02d}:{mm:02d}  |  速度 {get_speed(t):.1f} km/h  |  时段结束于 {segment_end(t):.2f} h")

# 3. 测试 travel_time
print("\n" + "=" * 50)
print("测试 travel_time (从 8:00 出发，距离随机选取)")

# 选择几个典型距离（来自距离矩阵，如配送中心到前几个客户的距离）
test_distances = [5, 20, 50, 100, 149]

for d in test_distances:
    t_arr = travel_time(0, d)   # 8:00 出发
    hh = 8 + int(t_arr)
    mm = int((t_arr - int(t_arr)) * 60)
    print(f"距离 {d:6.1f} km  ->  到达时刻 {hh:02d}:{mm:02d}  (行驶时间 {t_arr:.2f} h)")

# 4. 跨时段测试：从 8:50 出发（拥堵），距离 30 km
print("\n" + "=" * 50)
print("跨时段测试：8:50 出发，30 km")
t_arr = travel_time(50/60, 30)   # 8:50 即 50/60 小时
hh = 8 + int(t_arr)
mm = int((t_arr - int(t_arr)) * 60)
print(f"出发 8:50，行驶 30 km，到达时刻 {hh:02d}:{mm:02d}")

# 5. 极端测试：很短和很长的距离
print("\n" + "=" * 50)
print("极端测试：距离 0 km 和 200 km")
print(f"距离 0 km，出发 8:00 -> 到达 {travel_time(0, 0):.2f} h")
t200 = travel_time(0, 200)
hh = 8 + int(t200)
mm = int((t200 - int(t200)) * 60)
print(f"距离 200 km，出发 8:00 -> 到达 {hh:02d}:{mm:02d} (行驶 {t200:.2f} h)")