"""
遗传算法模块（支持种子继续优化）
"""

import numpy as np
import multiprocessing
import pickle
import time
import random
import os

# ================== 数据加载与参数设置 ==================
with open('preprocessed_data.pkl', 'rb') as f:
    data = pickle.load(f)

M = data['M']

# 遗传算法参数（可在运行时被覆盖）
POP_SIZE = 150
GENERATIONS = 300
CROSSOVER_PROB = 0.85
MUTATION_PROB = 0.1
ELITE_COUNT = 2
DECODE_TIMEOUT = 30          # 秒


# ================== 遗传算子 ==================
def generate_chromosome():
    return list(np.random.permutation(M))


def tournament_selection(population, fitnesses, tournament_size=2):
    idx1, idx2 = np.random.choice(len(population), size=2, replace=False)
    return population[idx1].copy() if fitnesses[idx1] > fitnesses[idx2] else population[idx2].copy()


def pmx_crossover(parent1, parent2):
    """PMX 安全版本（无死循环）"""
    size = len(parent1)
    start, end = sorted(np.random.choice(size, 2, replace=False))

    child1 = parent1.copy()
    child2 = parent2.copy()
    child1[start:end+1] = parent2[start:end+1]
    child2[start:end+1] = parent1[start:end+1]

    mapping1 = {parent2[i]: parent1[i] for i in range(start, end+1)}
    mapping2 = {parent1[i]: parent2[i] for i in range(start, end+1)}

    for i in range(size):
        if i < start or i > end:
            while child1[i] in mapping1:
                child1[i] = mapping1[child1[i]]
            while child2[i] in mapping2:
                child2[i] = mapping2[child2[i]]
    return child1, child2


def mutate(chromosome):
    if np.random.random() < 0.5:
        idx1, idx2 = np.random.choice(len(chromosome), 2, replace=False)
        chromosome[idx1], chromosome[idx2] = chromosome[idx2], chromosome[idx1]
    else:
        start, end = sorted(np.random.choice(len(chromosome), 2, replace=False))
        chromosome[start:end+1] = chromosome[start:end+1][::-1]
    return chromosome


# ================== 并行适应度评估 ==================
def evaluate_fitness(chromosome):
    try:
        with open('preprocessed_data.pkl', 'rb') as f:
            data = pickle.load(f)
        from decode import decode
        solution, total_cost = decode(chromosome)
        if solution is None:
            return 0.0
        return 1.0 / total_cost
    except Exception as e:
        print(f"评估适应度时出错: {e}")
        return 0.0


def evaluate_population(population):
    fitnesses = []
    pool_size = min(multiprocessing.cpu_count(), len(population))
    print(f"使用 {pool_size} 个进程进行并行评估")
    with multiprocessing.Pool(processes=pool_size) as pool:
        tasks = [pool.apply_async(evaluate_fitness, (chrom,)) for chrom in population]
        for i, task in enumerate(tasks):
            try:
                fitness = task.get(timeout=DECODE_TIMEOUT)
            except multiprocessing.TimeoutError:
                print(f"第 {i+1} 个染色体评估超时，适应度设为0")
                fitness = 0.0
            except Exception as e:
                print(f"第 {i+1} 个染色体评估出错: {e}")
                fitness = 0.0
            fitnesses.append(fitness)
    return fitnesses


# ================== 种群初始化（支持种子） ==================
def init_population(seed_chromosome=None):
    population = []
    if seed_chromosome is not None:
        population.append(seed_chromosome)          # 种子放在第一个位置
    while len(population) < POP_SIZE:
        population.append(generate_chromosome())
    return population


# ================== 主进化循环（支持参数覆盖） ==================
def run_ga(seed_chromosome=None, generations=None, pop_size=None,
           mutation_prob=None, tournament_size=None):
    global POP_SIZE, GENERATIONS, MUTATION_PROB, TOURNAMENT_SIZE

    # 若有传入参数，则覆盖全局变量（仅本次运行）
    if pop_size is not None:
        POP_SIZE = pop_size
    if generations is not None:
        GENERATIONS = generations
    if mutation_prob is not None:
        MUTATION_PROB = mutation_prob
    if tournament_size is not None:
        TOURNAMENT_SIZE = tournament_size

    print("开始运行遗传算法...")
    population = init_population(seed_chromosome)
    print(f"种群初始化完成，大小: {len(population)}")

    # 评估初始种群
    fitnesses = evaluate_population(population)

    best_idx = np.argmax(fitnesses)
    best_chromosome = population[best_idx].copy()
    best_fitness = fitnesses[best_idx]
    best_cost = 1.0 / best_fitness if best_fitness > 0 else float('inf')
    cost_history = [best_cost]
    print(f"初始最优成本: {best_cost:.2f}")

    for gen in range(GENERATIONS):
        # 精英保留
        sorted_indices = np.argsort(fitnesses)[::-1]
        elites = [population[i].copy() for i in sorted_indices[:ELITE_COUNT]]

        # 选择与交叉
        offspring = []
        while len(offspring) < POP_SIZE - ELITE_COUNT:
            p1 = tournament_selection(population, fitnesses, tournament_size)
            p2 = tournament_selection(population, fitnesses, tournament_size)
            if np.random.random() < CROSSOVER_PROB:
                c1, c2 = pmx_crossover(p1, p2)
                offspring.extend([c1, c2])
            else:
                offspring.extend([p1, p2])
        offspring = offspring[:POP_SIZE - ELITE_COUNT]

        # 变异
        for i in range(len(offspring)):
            if np.random.random() < MUTATION_PROB:
                offspring[i] = mutate(offspring[i])

        new_population = elites + offspring
        new_fitnesses = evaluate_population(new_population)

        new_best_idx = np.argmax(new_fitnesses)
        new_best_fitness = new_fitnesses[new_best_idx]
        new_best_cost = 1.0 / new_best_fitness if new_best_fitness > 0 else float('inf')

        if new_best_cost < best_cost:
            best_chromosome = new_population[new_best_idx].copy()
            best_fitness = new_best_fitness
            best_cost = new_best_cost
            print(f"第 {gen+1} 代: 发现更优解！成本 = {best_cost:.2f}")

        cost_history.append(best_cost)
        print(f"第 {gen+1} 代: 最优成本 = {best_cost:.2f}")

        # 每10代保存中间结果
        if (gen + 1) % 10 == 0:
            with open('ga_intermediate.pkl', 'wb') as f:
                pickle.dump({
                    'best_chromosome': best_chromosome,
                    'best_cost': best_cost,
                    'generation': gen + 1,
                    'cost_history': cost_history
                }, f)

        population = new_population
        fitnesses = new_fitnesses

    # 保存最终结果
    with open('ga_result.pkl', 'wb') as f:
        pickle.dump({
            'best_chromosome': best_chromosome,
            'best_cost': best_cost,
            'cost_history': cost_history
        }, f)
    print(f"遗传算法完成，最优成本: {best_cost:.2f}")
    return best_chromosome, best_cost, cost_history


# ================== 主程序入口 ==================
if __name__ == "__main__":
    # 若存在之前的结果，则以此为种子继续优化
    if os.path.exists('ga_result.pkl'):
        print("检测到已有 ga_result.pkl，以最优染色体为种子继续进化...")
        with open('ga_result.pkl', 'rb') as f:
            prev = pickle.load(f)
        seed = prev['best_chromosome']
        # 可调整参数：例如增加变异概率，继续200代
        best_chrom, best_cost, hist = run_ga(
            seed_chromosome=seed,
            generations=200,
            mutation_prob=0.2,
            tournament_size=3
        )
    else:
        # 首次运行
        best_chrom, best_cost, hist = run_ga()

    print(f"最终最优成本: {best_cost:.2f}")