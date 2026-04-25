"""
自适应大邻域搜索 (ALNS) 模块
对路径方案进行破坏-修复优化，包含车辆合并算子
"""

import random
import numpy as np
from copy import deepcopy
from energy_cost import VEHICLE_PARAMS, compute_path_cost, choose_vehicle_type
import pickle

# 加载预处理数据（用于获取距离矩阵和时间窗）
with open('preprocessed_data.pkl', 'rb') as f:
    data = pickle.load(f)
dist_matrix = data['dist_matrix']

# 导入 decode 模块中的辅助映射（用于客户时间窗）
from decode import original_time_windows, virtual_customers

# ================== 算子权重与得分系统 ==================
class ALNS:
    def __init__(self, initial_solution, initial_cost, seed=42):
        self.routes = deepcopy(initial_solution)
        self.best_routes = deepcopy(initial_solution)
        self.current_cost = initial_cost
        self.best_cost = initial_cost

        self.destroy_weights = {
            'random_removal': 1.0,
            'related_removal': 1.0,
            'worst_removal': 1.0,
            'congested_removal': 1.0,
            'time_window_removal': 1.0,
            'close_route': 1.0
        }
        self.repair_weights = {
            'greedy_insert': 1.0,
            'regret2_insert': 1.0,
            'time_aware_insert': 1.0,
            'merge_into_existing': 1.0
        }
        self.destroy_scores = {k: 0 for k in self.destroy_weights}
        self.repair_scores = {k: 0 for k in self.repair_weights}
        self.destroy_counts = {k: 0 for k in self.destroy_weights}
        self.repair_counts = {k: 0 for k in self.repair_weights}

        self.rng = random.Random(seed)

    def _get_available_counts(self, routes):
        """计算当前方案下各车型剩余库存"""
        used = {k: 0 for k in VEHICLE_PARAMS}
        for r in routes:
            used[r['vehicle_type']] += 1
        return {k: VEHICLE_PARAMS[k]['count'] - used[k] for k in VEHICLE_PARAMS}

    def _choose_destroy(self):
        """轮盘赌选择破坏算子"""
        total = sum(self.destroy_weights.values())
        r = self.rng.random() * total
        cumul = 0
        for name, w in self.destroy_weights.items():
            cumul += w
            if r <= cumul:
                return name
        return 'random_removal'

    def _choose_repair(self):
        """轮盘赌选择修复算子"""
        total = sum(self.repair_weights.values())
        r = self.rng.random() * total
        cumul = 0
        for name, w in self.repair_weights.items():
            cumul += w
            if r <= cumul:
                return name
        return 'greedy_insert'

    def _update_weights(self):
        """每50次迭代更新权重"""
        for name in self.destroy_weights:
            if self.destroy_counts[name] > 0:
                self.destroy_weights[name] = (1 - 0.8) * self.destroy_weights[name] + \
                    0.8 * (self.destroy_scores[name] / self.destroy_counts[name])
        for name in self.repair_weights:
            if self.repair_counts[name] > 0:
                self.repair_weights[name] = (1 - 0.8) * self.repair_weights[name] + \
                    0.8 * (self.repair_scores[name] / self.repair_counts[name])
        # 重置分数和计数
        self.destroy_scores = {k: 0 for k in self.destroy_weights}
        self.repair_scores = {k: 0 for k in self.repair_weights}
        self.destroy_counts = {k: 0 for k in self.destroy_weights}
        self.repair_counts = {k: 0 for k in self.repair_weights}

    def _record_score(self, destroy_name, repair_name, score):
        self.destroy_scores[destroy_name] += score
        self.repair_scores[repair_name] += score
        self.destroy_counts[destroy_name] += 1
        self.repair_counts[repair_name] += 1

    # ================== 破坏算子 ==================
    def _destroy_random_removal(self, routes, q=0.2):
        """随机移除 q*100% 的客户"""
        all_items = []
        for r in routes:
            for orig_id, w in zip(r['route'], r['quantities']):
                all_items.append((orig_id, w, r))
        num_remove = max(1, int(len(all_items) * q))
        removed = []
        for _ in range(num_remove):
            if not all_items:
                break
            idx = self.rng.randrange(len(all_items))
            orig, w, parent = all_items.pop(idx)
            # 从原路径删除
            i = parent['route'].index(orig)  # 简化：假设唯一
            del parent['route'][i]
            del parent['quantities'][i]
            # 更新车辆的载重信息
            parent['load_w'] -= w
            # 体积同步减（需要知道体积，可通过密度估算）
            # 为简化，我们暂不更新 load_v，后续需要重新计算
            removed.append((orig, w))
        # 清理空车
        new_routes = [r for r in routes if r['route']]
        return new_routes, removed

    def _destroy_close_route(self, routes):
        """关闭一辆装载率最低的车辆，将其所有客户移除"""
        if len(routes) <= 1:
            return routes, []
        # 计算每辆车的装载率（重量）
        rates = []
        for idx, r in enumerate(routes):
            k = r['vehicle_type']
            Qk = VEHICLE_PARAMS[k]['Q']
            load = sum(r['quantities'])
            rates.append((load / Qk, idx))
        rates.sort(key=lambda x: x[0])
        # 随机选择前50%低装载率中的一辆
        top_n = max(1, len(routes) // 2)
        selected_idx = rates[self.rng.randint(0, top_n)][1]
        removed_vehicle = routes[selected_idx]
        removed_customers = list(zip(removed_vehicle['route'], removed_vehicle['quantities']))
        # 从方案中移除该车
        new_routes = [r for i, r in enumerate(routes) if i != selected_idx]
        return new_routes, removed_customers

    # 其它破坏算子暂时简化，可根据设计补充
    # 这里我们重点实现 close_route + merge 组合

    # ================== 修复算子 ==================
    def _repair_greedy_insert(self, routes, removed):
        """贪心插入：逐个插入到成本增加最小的位置"""
        for orig, w in removed:
            best_delta = float('inf')
            best_route_idx = None
            best_pos = None
            # 尝试插入现有车辆
            for r_idx, r in enumerate(routes):
                k = r['vehicle_type']
                params = VEHICLE_PARAMS[k]
                # 计算该客户体积（通过原客户密度）
                # 简化：从虚拟客户中获取平均体积重量比
                # 这里需要一个密度映射，先略过，直接使用重量估算体积，或者从原始数据获取
                # 临时方案：取虚拟客户中该 orig 的任意一条记录获取体积-重量比
                density = 1.0  # placeholder，实际应计算
                for vid, vinfo in virtual_customers.items():
                    if vinfo['original_id'] == orig:
                        density = vinfo['volume'] / vinfo['weight'] if vinfo['weight'] > 0 else 1
                        break
                est_vol = w * density
                if r['load_w'] + w > params['Q'] or (r.get('load_v', 0) + est_vol) > params['U']:
                    continue
                old_cost = r['complete_cost']
                for pos in range(len(r['route']) + 1):
                    new_route = r['route'][:]
                    new_route.insert(pos, orig)
                    new_qty = r['quantities'][:]
                    new_qty.insert(pos, w)
                    new_cost, _ = compute_path_cost(new_route, new_qty, k)
                    delta = new_cost - old_cost
                    if delta < best_delta:
                        best_delta = delta
                        best_route_idx = r_idx
                        best_pos = pos
            # 考虑开新车
            available = self._get_available_counts(routes)
            # 选择车型
            new_k = choose_vehicle_type(w, est_vol, available)
            if new_k is not None:
                new_cost, _ = compute_path_cost([orig], [w], new_k)
                delta = new_cost
                if delta < best_delta:
                    best_delta = delta
                    best_route_idx = -1
                    best_pos = 0
                    best_new_k = new_k

            if best_route_idx == -1:  # 开新车
                new_r = {
                    'vehicle_type': best_new_k,
                    'route': [orig],
                    'quantities': [w],
                    'load_w': w,
                    'load_v': est_vol,
                    'complete_cost': best_cost,
                    'cost_detail': {}  # 可后续补全
                }
                # 重新计算实际成本
                cost, detail = compute_path_cost([orig], [w], best_new_k)
                new_r['complete_cost'] = cost
                new_r['cost_detail'] = detail
                routes.append(new_r)
            else:
                r = routes[best_route_idx]
                r['route'].insert(best_pos, orig)
                r['quantities'].insert(best_pos, w)
                r['load_w'] += w
                r['load_v'] += est_vol
                cost, detail = compute_path_cost(r['route'], r['quantities'], r['vehicle_type'])
                r['complete_cost'] = cost
                r['cost_detail'] = detail
        return routes

    def _repair_merge_into_existing(self, routes, removed):
        """专门配合 close_route：尝试将移除的客户合并到剩余车辆中"""
        # 与贪心插入类似，但不允许开新车（否则合并无意义）
        # 实际可复用贪心插入逻辑，但限制不开新车
        # 为简化，直接调用贪心插入并传入一个标志位，此处略
        return self._repair_greedy_insert(routes, removed)  # 简化

    # ================== 主优化循环 ==================
    def run(self, iterations=200, T0=None, cooling_rate=0.9975):
        if T0 is None:
            T0 = 0.05 * self.current_cost
        T = T0
        for it in range(iterations):
            destroy_name = self._choose_destroy()
            repair_name = self._choose_repair()

            # 备份
            old_routes = deepcopy(self.routes)
            old_cost = self.current_cost

            # 破坏
            if destroy_name == 'random_removal':
                new_routes, removed = self._destroy_random_removal(old_routes, q=0.2)
            elif destroy_name == 'close_route':
                new_routes, removed = self._destroy_close_route(old_routes)
            else:
                new_routes, removed = self._destroy_random_removal(old_routes, q=0.15)  # 默认随机

            # 修复
            if repair_name == 'greedy_insert':
                repaired_routes = self._repair_greedy_insert(new_routes, removed)
            elif repair_name == 'merge_into_existing':
                repaired_routes = self._repair_merge_into_existing(new_routes, removed)
            else:
                repaired_routes = self._repair_greedy_insert(new_routes, removed)  # 默认贪心

            if not repaired_routes:
                # 修复失败，回退
                self.routes = old_routes
                continue

            new_cost = sum(r['complete_cost'] for r in repaired_routes)

            # 接受判断
            if new_cost < self.current_cost:
                self.routes = repaired_routes
                self.current_cost = new_cost
                score = 5 if new_cost < self.best_cost else 2
                if new_cost < self.best_cost:
                    self.best_routes = deepcopy(repaired_routes)
                    self.best_cost = new_cost
            else:
                delta = new_cost - self.current_cost
                if T > 1e-6 and self.rng.random() < np.exp(-delta / T):
                    self.routes = repaired_routes
                    self.current_cost = new_cost
                    score = 2
                else:
                    score = 0

            self._record_score(destroy_name, repair_name, score)

            T *= cooling_rate

            # 每50次迭代更新权重
            if (it + 1) % 50 == 0:
                self._update_weights()

        return self.best_routes, self.best_cost