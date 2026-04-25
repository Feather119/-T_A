"""
遗传算法核心模块
包含：适应度计算、选择、交叉、变异、精英保留、种群初始化
依赖：decode.py（提供解码与成本计算）
"""

import numpy as np
import random
import pickle
from decode import decode, virtual_customers

# ================== 加载数据 ==================
with open('preprocessed_data.pkl', 'rb') as f:
    data = pickle.load(f)
M = data['M']

# ================== 算法参数 ==================
POP_SIZE = 150  # 种群大小
GENERATIONS = 300  # 最大代数
CROSSOVER_PROB = 0.85  # 交叉概率
MUTATION_PROB = 0.1  # 变异概率
ELITE_COUNT = 2  # 精英保留数
TOURNAMENT_SIZE = 2  # 锦标赛选择比赛规模


# ================== 辅助函数 ==================
def random_chromosome():
    """生成一个随机的排列（染色体）"""
    chrom = list(range(M))
    np.random.shuffle(chrom)
    return chrom


def calc_fitness(chromosome):
    """
    计算适应度 = 1 / 总成本
    不可行解返回 0.0（相当于无穷大成本）
    """
    solution, cost = decode(chromosome)
    if solution is None:
        return 0.0
    # 避免除以零
    if cost <= 0:
        return 1e10
    return 1.0 / cost


def tournament_select(population, fitnesses):
    """二元锦标赛选择，返回选择的一个染色体"""
    idx1 = random.randrange(len(population))
    idx2 = random.randrange(len(population))
    if fitnesses[idx1] > fitnesses[idx2]:
        return population[idx1][:]
    else:
        return population[idx2][:]


def pmx_crossover(parent1, parent2):
    """
    部分匹配交叉（PMX），返回两个子代
    """
    size = len(parent1)
    # 随机选择两个交叉点
    cx1 = random.randint(0, size - 2)
    cx2 = random.randint(cx1 + 1, size - 1)

    # 创建子代初始为 -1
    child1 = [-1] * size
    child2 = [-1] * size

    # 复制交叉段
    child1[cx1:cx2 + 1] = parent1[cx1:cx2 + 1]
    child2[cx1:cx2 + 1] = parent2[cx1:cx2 + 1]

    # 建立映射并填充剩余位置
    def fill_child(child, p1, p2, cx1, cx2):
        # 映射来自p2的交叉段
        mapping = {}
        for i in range(cx1, cx2 + 1):
            mapping[p2[i]] = p1[i]

        for i in range(size):
            if child[i] == -1:
                val = p2[i]
                while val in mapping and val in child[cx1:cx2 + 1]:
                    val = mapping[val]
                child[i] = val
        return child

    child1 = fill_child(child1, parent1, parent2, cx1, cx2)
    child2 = fill_child(child2, parent2, parent1, cx1, cx2)

    return child1, child2


def mutate_swap(chromosome):
    """交换变异：随机交换两个位置的基因"""
    i, j = random.sample(range(len(chromosome)), 2)
    chromosome[i], chromosome[j] = chromosome[j], chromosome[i]
    return chromosome


def mutate_inversion(chromosome):
    """反转变异：随机选择一段子序列反转"""
    i, j = sorted(random.sample(range(len(chromosome)), 2))
    chromosome[i:j + 1] = reversed(chromosome[i:j + 1])
    return chromosome


# ================== 种群初始化 ==================
def init_population():
    """按比例混合生成初始种群：60% 随机、25% 节约法种子（简化）、15% 聚类种子（暂用随机代替，后续可替换）"""
    pop = []
    # 随机部分
    for _ in range(int(POP_SIZE * 0.6)):
        pop.append(random_chromosome())
    # 节约法种子和聚类种子：这里先用随机代替，实际使用时替换为真正的种子生成函数
    for _ in range(POP_SIZE - len(pop)):
        pop.append(random_chromosome())
    return pop


# ================== 主算法（不依赖 ALNS） ==================
def run_ga(verbose=True):
    """运行遗传算法，返回最优个体、最优成本和收敛曲线"""
    population = init_population()
    fitnesses = [calc_fitness(ind) for ind in population]

    best_idx = np.argmax(fitnesses)
    best_individual = population[best_idx][:]
    best_cost = 1.0 / fitnesses[best_idx] if fitnesses[best_idx] > 0 else float('inf')

    history = []  # 记录每代最优成本

    for gen in range(GENERATIONS):
        # --- 精英保留 ---
        elite_indices = np.argsort(fitnesses)[-ELITE_COUNT:]  # 适应度最高的索引
        elites = [population[i][:] for i in elite_indices]

        # --- 选择与交叉 ---
        offspring = []
        while len(offspring) < POP_SIZE - ELITE_COUNT:
            p1 = tournament_select(population, fitnesses)
            p2 = tournament_select(population, fitnesses)
            if random.random() < CROSSOVER_PROB:
                c1, c2 = pmx_crossover(p1, p2)
            else:
                c1, c2 = p1[:], p2[:]
            offspring.append(c1)
            if len(offspring) < POP_SIZE - ELITE_COUNT:
                offspring.append(c2)

        # --- 变异 ---
        for i in range(len(offspring)):
            if random.random() < MUTATION_PROB:
                if random.random() < 0.5:
                    offspring[i] = mutate_swap(offspring[i])
                else:
                    offspring[i] = mutate_inversion(offspring[i])

        # --- 生成新种群 ---
        population = elites + offspring
        fitnesses = [calc_fitness(ind) for ind in population]

        # --- 更新全局最优 ---
        current_best_idx = np.argmax(fitnesses)
        current_best_cost = 1.0 / fitnesses[current_best_idx] if fitnesses[current_best_idx] > 0 else float('inf')
        if current_best_cost < best_cost:
            best_cost = current_best_cost
            best_individual = population[current_best_idx][:]

        history.append(best_cost)
        if verbose and gen % 50 == 0:
            print(f"第 {gen} 代: 当前最优成本 {best_cost:.2f}")

    return best_individual, best_cost, history


if __name__ == "__main__":
    best_chrom, best_cost, hist = run_ga(verbose=True)
    print("\n=== 遗传算法完成 ===")
    print(f"最优成本: {best_cost:.2f}")
    # 可以保存结果或进一步分析