"""
自适应大邻域搜索（ALNS）模块 — 强制车辆合并版
位置索引精确删除 + 强制 close_route 仅与 merge_insert 配对
"""

import numpy as np
import random
import copy
import pickle
from decode import compute_path_cost, choose_vehicle_type
from energy_cost import VEHICLE_PARAMS, START_COST

# ------------------- 加载数据 --------------------
with open('preprocessed_data.pkl', 'rb') as f:
    data = pickle.load(f)

virtual_df = data['virtual_df']
dist_matrix = data['dist_matrix']

orig_density = {}
original_time_windows = {}
for _, row in virtual_df.iterrows():
    oid = row['original_id']
    w = row['weight']
    v = row['volume']
    if oid not in orig_density:
        orig_density[oid] = v / w if w > 0 else 1.0
        original_time_windows[oid] = {'early': row['early'], 'late': row['late']}

CONGESTION_PERIODS = [
    (0.0, 1.0),
    (3.5, 5.0),
    (9.0, 11.0)
]

class ALNS:
    SERVICE_TIME = 1 / 3

    def __init__(self, initial_solution, initial_cost, max_iterations=1000):
        self.initial_solution = copy.deepcopy(initial_solution)
        self.initial_cost = initial_cost
        self.max_iterations = max_iterations

        self._normalize_solution(self.initial_solution)
        self.current_solution = copy.deepcopy(self.initial_solution)
        self.current_cost = sum(r['complete_cost'] for r in self.current_solution)
        self.best_solution = copy.deepcopy(self.initial_solution)
        self.best_cost = self.current_cost

        self.destroy_ops = {
            'random_remove': self.random_remove,
            'related_remove': self.related_remove,
            'worst_cost_remove': self.worst_cost_remove,
            'congestion_remove': self.congestion_remove,
            'tw_violation_remove': self.time_window_violation_remove,
            'close_route': self.close_route      # 关闭路线
        }
        self.repair_ops = {
            'greedy_insert': self.greedy_insert,
            'regret2_insert': self.regret2_insert,
            'tw_aware_insert': self.time_window_aware_insert,
            'split_adjust': self.split_adjust_insert,
            'merge_insert': self.merge_insert    # 合并插入（不开新车）
        }

        self.destroy_w = {k: 1.0 for k in self.destroy_ops}
        self.repair_w = {k: 1.0 for k in self.repair_ops}
        self.destroy_score = {k: 0 for k in self.destroy_ops}
        self.repair_score = {k: 0 for k in self.repair_ops}
        self.destroy_cnt = {k: 0 for k in self.destroy_ops}
        self.repair_cnt = {k: 0 for k in self.repair_ops}

        self.T = 0.2 * self.current_cost
        self.cooling = 0.9975
        self.phi = 0.8
        self.update_interval = 50
        self.history = [self.current_cost]

    # ------- 工具 (不变) -------
    def _vol(self, orig_id, qty):
        return qty * orig_density.get(orig_id, 1.0)

    def _update(self, route):
        route['load_w'] = sum(route['quantities'])
        route['load_v'] = sum(self._vol(o, q) for o, q in zip(route['route'], route['quantities']))
        c, d = compute_path_cost(route['route'], route['quantities'], route['vehicle_type'])
        route['complete_cost'] = c
        route['cost_detail'] = d

    def _normalize_solution(self, solution):
        for r in solution:
            if 'complete_cost' not in r or 'load_w' not in r or 'load_v' not in r:
                self._update(r)

    def _total_weight(self, solution):
        return sum(sum(r['quantities']) for r in solution)

    # ---------- 位置索引精确删除 ----------
    def _collect_all_items(self, sol):
        items = []
        for vi, r in enumerate(sol):
            for pos, (orig, qty) in enumerate(zip(r['route'], r['quantities'])):
                items.append((vi, pos, orig, qty))
        return items

    def _apply_removal(self, sol, indices_to_remove):
        removed = []
        groups = {}
        for vi, pos, orig, qty in indices_to_remove:
            groups.setdefault(vi, []).append((pos, orig, qty))
        new_sol = []
        for vi, r in enumerate(sol):
            if vi not in groups:
                new_sol.append(copy.deepcopy(r))
                continue
            to_del = sorted(groups[vi], key=lambda x: x[0], reverse=True)
            rr = copy.deepcopy(r)
            for pos, orig, qty in to_del:
                del rr['route'][pos]
                del rr['quantities'][pos]
                removed.append((orig, qty))
            if rr['route']:
                self._update(rr)
                new_sol.append(rr)
        return new_sol, removed

    # ------- 破坏算子 -------
    def random_remove(self, sol, ratio=0.15):
        all_items = self._collect_all_items(sol)
        if not all_items:
            return sol, []
        n = max(1, int(len(all_items) * ratio))
        selected = random.sample(all_items, n)
        return self._apply_removal(sol, selected)

    def related_remove(self, sol, k=5):
        info = []
        for vi, r in enumerate(sol):
            t = 0.0; pos = 0; q = sum(r['quantities'])
            for pi, (orig, qty) in enumerate(zip(r['route'], r['quantities'])):
                from energy_cost import arc_cost
                arr, _, _ = arc_cost(pos, orig, t, q, r['vehicle_type'], dist_matrix)
                info.append((vi, pi, orig, arr, qty))
                tw = original_time_windows[orig]
                t = max(arr, tw['early']) + self.SERVICE_TIME
                q -= qty
                pos = orig
        if not info:
            return sol, []
        seed = random.choice(info)
        sid, stime = seed[2], seed[3]
        dists = []
        for vi, pi, orig, atime, qty in info:
            sd = dist_matrix.at[sid, orig] if sid != orig else 0
            td = abs(atime - stime)
            dists.append((sd + td * 10, vi, pi, orig, qty))
        dists.sort()
        selected = [(x[1], x[2], x[3], x[4]) for x in dists[:min(k, len(dists))]]
        return self._apply_removal(sol, selected)

    def worst_cost_remove(self, sol, k=5):
        items = []
        for vi, r in enumerate(sol):
            base = r['complete_cost']
            for pi, (orig, qty) in enumerate(zip(r['route'], r['quantities'])):
                nr = r['route'][:pi] + r['route'][pi+1:]
                nq = r['quantities'][:pi] + r['quantities'][pi+1:]
                newc, _ = compute_path_cost(nr, nq, r['vehicle_type']) if nr else (START_COST, {})
                items.append((base - newc, vi, pi, orig, qty))
        if not items:
            return sol, []
        items.sort(reverse=True, key=lambda x: x[0])
        selected = [(x[1], x[2], x[3], x[4]) for x in items[:min(k, len(items))]]
        return self._apply_removal(sol, selected)

    def congestion_remove(self, sol):
        to_remove = []
        for vi, r in enumerate(sol):
            t = 0.0; pos = 0; q = sum(r['quantities'])
            for pi, (orig, qty) in enumerate(zip(r['route'], r['quantities'])):
                from energy_cost import arc_cost
                arr, _, _ = arc_cost(pos, orig, t, q, r['vehicle_type'], dist_matrix)
                if any(st <= arr < en for st, en in CONGESTION_PERIODS):
                    to_remove.append((vi, pi, orig, qty))
                tw = original_time_windows[orig]
                t = max(arr, tw['early']) + self.SERVICE_TIME
                q -= qty
                pos = orig
        if not to_remove:
            all_items = self._collect_all_items(sol)
            if all_items:
                return self._apply_removal(sol, random.sample(all_items, 1))
            return sol, []
        if len(to_remove) > 10:
            to_remove = random.sample(to_remove, 10)
        return self._apply_removal(sol, to_remove)

    def time_window_violation_remove(self, sol, max_remove=5):
        viol = []
        for vi, r in enumerate(sol):
            t = 0.0; pos = 0; q = sum(r['quantities'])
            for pi, (orig, qty) in enumerate(zip(r['route'], r['quantities'])):
                from energy_cost import arc_cost
                arr, _, _ = arc_cost(pos, orig, t, q, r['vehicle_type'], dist_matrix)
                tw = original_time_windows[orig]
                wait = max(0.0, tw['early'] - arr)
                late = max(0.0, arr - tw['late'])
                penalty = wait * 20 + late * 50
                if penalty > 1e-6:
                    viol.append((penalty, vi, pi, orig, qty))
                t = max(arr, tw['early']) + self.SERVICE_TIME
                q -= qty
                pos = orig
        if not viol:
            all_items = self._collect_all_items(sol)
            if all_items:
                return self._apply_removal(sol, random.sample(all_items, 1))
            return sol, []
        viol.sort(reverse=True, key=lambda x: x[0])
        selected = [(x[1], x[2], x[3], x[4]) for x in viol[:max_remove]]
        return self._apply_removal(sol, selected)

    def close_route(self, sol):
        if len(sol) <= 1:
            return sol, []
        ratios = []
        for idx, r in enumerate(sol):
            w = sum(r['quantities'])
            v = sum(self._vol(o, q) for o, q in zip(r['route'], r['quantities']))
            Q = VEHICLE_PARAMS[r['vehicle_type']]['Q']
            U = VEHICLE_PARAMS[r['vehicle_type']]['U']
            ratios.append((min(w/Q, v/U), idx))
        ratios.sort()
        idx = ratios[0][1]
        removed = list(zip(sol[idx]['route'], sol[idx]['quantities']))
        new_sol = [r for i, r in enumerate(sol) if i != idx]
        return new_sol, removed

    # ------- 修复核心 -------
    def _insert_one(self, sol, orig, qty, allow_new):
        best_delta = float('inf')
        best_route = None; best_pos = None; best_new_k = None
        for ri, r in enumerate(sol):
            k = r['vehicle_type']
            par = VEHICLE_PARAMS[k]
            if sum(r['quantities']) + qty > par['Q']: continue
            if sum(self._vol(o, q) for o, q in zip(r['route'], r['quantities'])) + self._vol(orig, qty) > par['U']: continue
            oldc = r['complete_cost']
            for pos in range(len(r['route']) + 1):
                nr = r['route'][:pos] + [orig] + r['route'][pos:]
                nq = r['quantities'][:pos] + [qty] + r['quantities'][pos:]
                newc, _ = compute_path_cost(nr, nq, k)
                d = newc - oldc
                if d < best_delta:
                    best_delta = d; best_route = ri; best_pos = pos
        if allow_new:
            add_v = self._vol(orig, qty)
            nk = choose_vehicle_type(qty, add_v, {k: p['count'] for k, p in VEHICLE_PARAMS.items()})
            if nk is not None:
                newc, _ = compute_path_cost([orig], [qty], nk)
                d = newc
                if d < best_delta:
                    best_delta = d; best_route = -1; best_pos = 0; best_new_k = nk
        if best_route == -1 and best_new_k is not None:
            nr = {'vehicle_type': best_new_k, 'route': [orig], 'quantities': [qty]}
            self._update(nr)
            sol.append(nr)
            return True
        elif best_route is not None:
            r = sol[best_route]
            r['route'].insert(best_pos, orig)
            r['quantities'].insert(best_pos, qty)
            self._update(r)
            return True
        return False

    def _force_insert(self, sol, orig_id, qty, allow_new):
        if self._insert_one(sol, orig_id, qty, allow_new): return True
        if qty < 1e-4: return False
        q1 = qty / 2.0; q2 = qty - q1
        return (self._force_insert(sol, orig_id, q1, allow_new) and
                self._force_insert(sol, orig_id, q2, allow_new))

    def _repair_all(self, sol, removed, allow_new):
        for orig, qty in removed:
            if not self._force_insert(sol, orig, qty, allow_new):
                return False
        return True

    def greedy_insert(self, sol, removed, allow_new=True):
        if self._repair_all(sol, removed, allow_new): return sol
        return None

    def regret2_insert(self, sol, removed, allow_new=True):
        regrets = []
        for orig, qty in removed:
            best = float('inf'); second = float('inf')
            for r in sol:
                k = r['vehicle_type']; par = VEHICLE_PARAMS[k]
                if sum(r['quantities']) + qty > par['Q']: continue
                if sum(self._vol(o, q) for o, q in zip(r['route'], r['quantities'])) + self._vol(orig, qty) > par['U']: continue
                oldc = r['complete_cost']
                for pos in range(len(r['route']) + 1):
                    nr = r['route'][:pos] + [orig] + r['route'][pos:]
                    nq = r['quantities'][:pos] + [qty] + r['quantities'][pos:]
                    newc, _ = compute_path_cost(nr, nq, k)
                    d = newc - oldc
                    if d < best: second = best; best = d
                    elif d < second: second = d
            if allow_new:
                add_v = self._vol(orig, qty)
                nk = choose_vehicle_type(qty, add_v, {k: p['count'] for k, p in VEHICLE_PARAMS.items()})
                if nk is not None:
                    newc, _ = compute_path_cost([orig], [qty], nk)
                    d = newc
                    if d < best: second = best; best = d
                    elif d < second: second = d
            reg = second - best if second < float('inf') else 1e9
            regrets.append((reg, orig, qty))
        regrets.sort(reverse=True, key=lambda x: x[0])
        for _, orig, qty in regrets:
            if not self._force_insert(sol, orig, qty, allow_new): return None
        return sol

    def time_window_aware_insert(self, sol, removed, allow_new=True):
        for orig, qty in removed:
            best_delta = float('inf')
            best_route = None; best_pos = None; best_new_k = None
            for ri, r in enumerate(sol):
                k = r['vehicle_type']; par = VEHICLE_PARAMS[k]
                if sum(r['quantities']) + qty > par['Q']: continue
                if sum(self._vol(o, q) for o, q in zip(r['route'], r['quantities'])) + self._vol(orig, qty) > par['U']: continue
                oldc = r['complete_cost']
                for pos in range(len(r['route']) + 1):
                    nr = r['route'][:pos] + [orig] + r['route'][pos:]
                    nq = r['quantities'][:pos] + [qty] + r['quantities'][pos:]
                    newc, ndet = compute_path_cost(nr, nq, k)
                    adj = newc + (ndet['wait'] + ndet['late']) * 0.5
                    d = adj - oldc
                    if d < best_delta: best_delta = d; best_route = ri; best_pos = pos
            if allow_new:
                add_v = self._vol(orig, qty)
                nk = choose_vehicle_type(qty, add_v, {k: p['count'] for k, p in VEHICLE_PARAMS.items()})
                if nk is not None:
                    newc, ndet = compute_path_cost([orig], [qty], nk)
                    adj = newc + (ndet['wait'] + ndet['late']) * 0.5
                    d = adj
                    if d < best_delta: best_delta = d; best_route = -1; best_pos = 0; best_new_k = nk
            if best_route == -1 and best_new_k is not None:
                nr = {'vehicle_type': best_new_k, 'route': [orig], 'quantities': [qty]}
                self._update(nr); sol.append(nr)
            elif best_route is not None:
                r = sol[best_route]; r['route'].insert(best_pos, orig); r['quantities'].insert(best_pos, qty); self._update(r)
            else:
                if not self._force_insert(sol, orig, qty, allow_new): return None
        return sol

    def split_adjust_insert(self, sol, removed, allow_new=True):
        if self._repair_all(sol, removed, allow_new): return sol
        return None

    def merge_insert(self, sol, removed):
        if self._repair_all(sol, removed, allow_new=False): return sol
        return None

    # ------- 主循环 (强制 close_route 绑定 merge_insert) -------
    # ------- 主循环（精简输出 + 定期保存） -------
    def run(self, save_path_prefix='alns_intermediate'):
        print(f"ALNS 开始，初始成本 {self.current_cost:.2f}，初始重量 {self._total_weight(self.current_solution):.2f}")
        print(f"最大迭代次数: {self.max_iterations}")
        print("=" * 60)

        for it in range(self.max_iterations):
            # 若选择 close_route，则强制绑定 merge_insert（不开新车）
            dname = self._select_operator(self.destroy_ops, self.destroy_w)
            if dname == 'close_route':
                rname = 'merge_insert'
            else:
                rname = self._select_operator(self.repair_ops, self.repair_w)

            self.destroy_cnt[dname] += 1
            self.repair_cnt[rname] += 1

            before_w = self._total_weight(self.current_solution)
            work_sol = copy.deepcopy(self.current_solution)
            self._normalize_solution(work_sol)

            destroy_op = self.destroy_ops[dname]
            damaged, removed = destroy_op(work_sol)
            if not removed:
                continue

            repair_op = self.repair_ops[rname]
            repaired = repair_op(copy.deepcopy(damaged), removed)
            if repaired is None:
                continue

            for r in repaired:
                self._update(r)

            after_w = self._total_weight(repaired)
            # 重量不一致时打印警告（这是您要求保留的检查性打印）
            if abs(after_w - before_w) > 0.5:
                print(f"Iter {it+1}: {dname}+{rname} **重量不一致** ({before_w:.1f}->{after_w:.1f}), 跳过")
                continue

            new_cost = sum(r['complete_cost'] for r in repaired)
            delta = new_cost - self.current_cost

            accept = False
            if delta < 0:
                accept = True
            else:
                prob = np.exp(-delta / self.T) if self.T > 1e-6 else 0
                if random.random() < prob:
                    accept = True

            # 每代核心信息输出
            status = "接受" if accept else "拒绝"
            best_flag = "√" if (accept and new_cost < self.best_cost) else ""
            print(f"Iter {it+1:4d}: {dname}+{rname} | new_cost={new_cost:.2f} | delta={delta:.2f} | {status} | T={self.T:.2f} {best_flag}")

            if accept:
                self.current_solution = repaired
                self.current_cost = new_cost
                if new_cost < self.best_cost:
                    self.best_solution = copy.deepcopy(repaired)
                    self.best_cost = new_cost
                    self.destroy_score[dname] += 10
                    self.repair_score[rname] += 10
                    print(f"  >>> 新最优成本: {new_cost:.2f}")
                else:
                    if delta < 0:
                        self.destroy_score[dname] += 5
                        self.repair_score[rname] += 5
                    else:
                        self.destroy_score[dname] += 2
                        self.repair_score[rname] += 2

            self.T *= self.cooling
            self.history.append(self.current_cost)

            # 定期更新权重
            if (it + 1) % self.update_interval == 0:
                self._update_weights()

            # 每50代保存中间结果
            if (it + 1) % 50 == 0:
                inter_file = f"{save_path_prefix}_iter{it+1}.pkl"
                with open(inter_file, 'wb') as f:
                    pickle.dump({
                        'best_solution': self.best_solution,
                        'best_cost': self.best_cost,
                        'current_cost': self.current_cost,
                        'iteration': it + 1,
                        'history': self.history
                    }, f)
                print(f"  [已保存中间结果至 {inter_file}]")

        final_w = self._total_weight(self.best_solution)
        print("=" * 60)
        print(f"ALNS 完成，最优成本 {self.best_cost:.2f}，最终重量 {final_w:.1f}")
        return self.best_solution, self.best_cost

    def _select_operator(self, ops, weights):
        total = sum(weights.values())
        r = random.uniform(0, total)
        cum = 0
        for name, w in weights.items():
            cum += w
            if r <= cum:
                return name
        return list(ops.keys())[0]

    def _update_weights(self):
        for d in self.destroy_ops:
            if self.destroy_cnt[d] > 0:
                avg = self.destroy_score[d] / self.destroy_cnt[d]
                self.destroy_w[d] = (1 - self.phi) * self.destroy_w[d] + self.phi * avg
            self.destroy_score[d] = 0; self.destroy_cnt[d] = 0
        for r in self.repair_ops:
            if self.repair_cnt[r] > 0:
                avg = self.repair_score[r] / self.repair_cnt[r]
                self.repair_w[r] = (1 - self.phi) * self.repair_w[r] + self.phi * avg
            self.repair_score[r] = 0; self.repair_cnt[r] = 0


def optimize_with_alns(initial_solution, initial_cost, max_iterations=1000):
    alns = ALNS(initial_solution, initial_cost, max_iterations)
    return alns.run()