"""
ALNS 验证脚本
功能：
1. 加载 GA 最优染色体
2. 解码为路径方案
3. 使用 ALNS 进行局部搜索优化
4. 验证优化结果的可行性与成本变化
"""
import pickle
from decode import decode
from alns import optimize_with_alns  # 或者直接使用 ALNS 类

# -------------------- 1. 加载 GA 结果 --------------------
# 根据需要选择最终结果或中间结果
result_file = 'ga_result.pkl'  # 若想测试中间解可改为 'ga_intermediate.pkl'
try:
    with open(result_file, 'rb') as f:
        ga_result = pickle.load(f)
    print(f"成功加载 {result_file}")
except FileNotFoundError:
    print(f"文件 {result_file} 不存在，请检查路径。")
    exit(1)

chromosome = ga_result['best_chromosome']
ga_cost = ga_result.get('best_cost', None)

# -------------------- 2. 解码为路径方案 --------------------
print("解码最优染色体...")
solution, initial_cost = decode(chromosome)
if solution is None:
    print("解码失败，请检查染色体或解码模块。")
    exit(1)

print(f"GA 最优成本: {ga_cost if ga_cost else '未知'}")
print(f"解码后成本: {initial_cost:.2f}")
print(f"初始车辆数: {len(solution)}")

# -------------------- 3. 统计初始解信息 --------------------
total_demand = 285122.0  # 从预处理已知总需求重量
delivered = sum(sum(r['quantities']) for r in solution)
print(f"初始方案总配送重量: {delivered:.2f} kg (需求: {total_demand} kg)")

# -------------------- 4. 运行 ALNS 优化 --------------------
print("\n开始 ALNS 局部搜索...")
# 使用较小的迭代次数进行快速验证（可调整）
alns_iterations = 1000  # 测试时建议先使用 20~50，正式可加大
optimized_solution, optimized_cost = optimize_with_alns(
    solution, initial_cost, max_iterations=alns_iterations
)

# -------------------- 5. 输出优化结果 --------------------
print("\n========== 优化结果 ==========")
print(f"优化后成本: {optimized_cost:.2f}")
print(f"成本降低: {initial_cost - optimized_cost:.2f}")
print(f"优化后车辆数: {len(optimized_solution)}")

# 统计优化后的配送重量
opt_delivered = sum(sum(r['quantities']) for r in optimized_solution)
print(f"优化后总配送重量: {opt_delivered:.2f} kg")
if abs(opt_delivered - total_demand) > 1.0:
    print(f"警告：配送重量与总需求不匹配！缺少 {total_demand - opt_delivered:.2f} kg")
else:
    print("可行性检查通过：所有需求均已配送。")

# 检查是否所有原始客户的货物都被覆盖（可选）
all_original_ids = set()
for r in optimized_solution:
    all_original_ids.update(r['route'])
print(f"覆盖的原始客户数: {len(all_original_ids)} (共 98 个客户，部分可能无需求)")

# 输出部分车辆明细（前3辆）
print("\n前3辆车信息示例：")
for i, r in enumerate(optimized_solution[:3]):
    detail = r['cost_detail']
    print(f"车{i+1}: 车型{r['vehicle_type']}, 客户数{len(r['route'])}, "
          f"载重{sum(r['quantities']):.0f}kg, "
          f"成本={r['complete_cost']:.2f}")

# -------------------- 6. 保存优化结果 --------------------
output_file = 'alns_optimized_result.pkl'
with open(output_file, 'wb') as f:
    pickle.dump({
        'initial_cost': initial_cost,
        'optimized_cost': optimized_cost,
        'optimized_solution': optimized_solution,
        'ga_cost': ga_cost,
        'alns_iterations': alns_iterations
    }, f)
print(f"\n优化结果已保存至 {output_file}")