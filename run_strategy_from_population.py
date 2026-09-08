#!/usr/bin/env python
"""Run saved or built-in ordering strategies with the EA placement backend.

Use --list_builtin, or --dataset DATASET --search_dir DIRECTORY --list.
See docs/EXPERIMENTS.md for single-seed and multi-seed examples.
Original research implementation by Mo."""

from paths import add_path_arguments, configure_paths

import argparse
import os
import sys
import json
import glob
import random
import time
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count

# 确保可以导入本地模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from order_generator import (
    OrderGeneratorRegistry,
    create_custom_generator,
    OrderGenerator
)
from EA_unified import run_ea_unified


@dataclass
class StrategyInfo:
    """策略信息"""
    name: str
    code: str
    description: str
    is_builtin: bool
    source_file: str
    generation: int
    mean_hpwl: float
    min_hpwl: float
    valid_ratio: float
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, d: dict) -> 'StrategyInfo':
        return cls(**d)


# ============================================================================
# 内置方法支持
# ============================================================================

def get_builtin_strategy(strategy_name: str) -> Optional[StrategyInfo]:
    """
    获取内置策略信息
    
    Args:
        strategy_name: 策略名称
    
    Returns:
        策略信息，如果不是内置策略返回 None
    """
    try:
        generator = OrderGeneratorRegistry.get(strategy_name)
        if generator is not None:
            return StrategyInfo(
                name=generator.name,
                code=generator.get_priority_code() if hasattr(generator, 'get_priority_code') else "",
                description=generator.description,
                is_builtin=True,
                source_file="builtin",
                generation=0,
                mean_hpwl=0,
                min_hpwl=0,
                valid_ratio=1.0
            )
    except Exception:
        pass
    return None


def list_builtin_strategies() -> Dict[str, StrategyInfo]:
    """
    列出所有内置策略
    
    Returns:
        策略名称到策略信息的映射
    """
    strategies = {}
    for name in OrderGeneratorRegistry.list_all():
        generator = OrderGeneratorRegistry.get(name)
        strategies[name] = StrategyInfo(
            name=generator.name,
            code=generator.get_priority_code() if hasattr(generator, 'get_priority_code') else "",
            description=generator.description,
            is_builtin=True,
            source_file="builtin",
            generation=0,
            mean_hpwl=0,
            min_hpwl=0,
            valid_ratio=1.0
        )
    return strategies


def print_builtin_strategies():
    """打印内置策略列表"""
    strategies = list_builtin_strategies()
    
    print("\n" + "=" * 100)
    print("内置策略列表")
    print("=" * 100)
    print(f"{'策略名称':<30} {'类型':<10} {'描述':<60}")
    print("-" * 100)
    
    for name, s in sorted(strategies.items()):
        # 获取生成器判断是静态还是动态
        gen = OrderGeneratorRegistry.get(name)
        strategy_type = "静态" if gen.is_static else "动态"
        desc_short = s.description[:57] + "..." if len(s.description) > 60 else s.description
        print(f"{name:<30} {strategy_type:<10} {desc_short:<60}")
    
    print("=" * 100)
    print(f"共 {len(strategies)} 个内置策略")
    print("\n提示: 内置策略可直接使用，例如:")
    print("  python run_strategy_from_population.py --dataset adaptec3 --strategy field_potential --seed 42")


# ============================================================================
# 种群文件操作
# ============================================================================

def find_population_files(dataset: str, search_dir: str = "evolution_results") -> List[str]:
    """
    查找指定数据集的所有种群文件
    
    Args:
        dataset: 数据集名称
        search_dir: 搜索目录
    
    Returns:
        种群文件路径列表
    """
    pattern = os.path.join(search_dir, f"population_{dataset}_seed*.json")
    files = glob.glob(pattern)
    return sorted(files)


def load_strategy_from_file(filepath: str, strategy_name: str) -> Optional[StrategyInfo]:
    """
    从种群文件中加载指定策略
    
    Args:
        filepath: 种群文件路径
        strategy_name: 策略名称
    
    Returns:
        策略信息，如果未找到返回 None
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for ind in data.get("individuals", []):
            if ind["name"] == strategy_name:
                return StrategyInfo(
                    name=ind["name"],
                    code=ind.get("code", ""),
                    description=ind.get("description", ""),
                    is_builtin=ind.get("is_builtin", False),
                    source_file=filepath,
                    generation=ind.get("generation", 0),
                    mean_hpwl=ind.get("mean_hpwl", float('inf')),
                    min_hpwl=ind.get("min_hpwl", float('inf')),
                    valid_ratio=ind.get("valid_ratio", 0)
                )
        return None
    except Exception as e:
        print(f"[警告] 加载文件失败 {filepath}: {e}")
        return None


def find_strategy(dataset: str, strategy_name: str, search_dir: str = "evolution_results", 
                  prefer_builtin: bool = True) -> Optional[StrategyInfo]:
    """
    在所有种群文件中搜索指定策略，也支持内置策略
    
    Args:
        dataset: 数据集名称
        strategy_name: 策略名称
        search_dir: 搜索目录
        prefer_builtin: 是否优先使用内置策略
    
    Returns:
        策略信息，如果未找到返回 None
    """
    # 首先检查是否为内置策略
    if prefer_builtin:
        builtin = get_builtin_strategy(strategy_name)
        if builtin is not None:
            print(f">>> 找到内置策略: {strategy_name}")
            return builtin
    
    # 在种群文件中搜索
    pop_files = find_population_files(dataset, search_dir)
    
    best_strategy = None
    
    for filepath in pop_files:
        strategy = load_strategy_from_file(filepath, strategy_name)
        if strategy:
            # 如果是第一次找到，或者找到了更好的（valid_ratio更高）
            if best_strategy is None or (strategy.valid_ratio > best_strategy.valid_ratio):
                best_strategy = strategy
    
    return best_strategy


def list_all_strategies(dataset: str, search_dir: str = "evolution_results") -> Dict[str, StrategyInfo]:
    """
    列出指定数据集的所有可用策略
    
    Args:
        dataset: 数据集名称
        search_dir: 搜索目录
    
    Returns:
        策略名称到策略信息的映射
    """
    pop_files = find_population_files(dataset, search_dir)
    strategies = {}
    
    for filepath in pop_files:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            for ind in data.get("individuals", []):
                name = ind["name"]
                if name not in strategies or ind.get("valid_ratio", 0) > strategies[name].valid_ratio:
                    strategies[name] = StrategyInfo(
                        name=name,
                        code=ind.get("code", ""),
                        description=ind.get("description", ""),
                        is_builtin=ind.get("is_builtin", False),
                        source_file=filepath,
                        generation=ind.get("generation", 0),
                        mean_hpwl=ind.get("mean_hpwl", float('inf')),
                        min_hpwl=ind.get("min_hpwl", float('inf')),
                        valid_ratio=ind.get("valid_ratio", 0)
                    )
        except Exception as e:
            print(f"[警告] 加载文件失败 {filepath}: {e}")
    
    return strategies


def run_strategy_ea(
    dataset: str,
    strategy: StrategyInfo,
    seed: int,
    init_round: int = 100,
    stop_round: int = 3000,
    save_dir: str = "result/EA_custom",
    verbose: bool = True
) -> float:
    """
    运行策略的EA优化
    
    Args:
        dataset: 数据集名称
        strategy: 策略信息
        seed: 随机种子
        init_round: 初始化轮数
        stop_round: EA迭代轮数
        save_dir: 保存目录
        verbose: 是否打印详细信息
    
    Returns:
        最终最优HPWL
    """
    random.seed(seed)
    np.random.seed(seed)
    
    if verbose:
        print("\n" + "=" * 70)
        print(f"运行策略EA优化")
        print(f"Dataset: {dataset}, Seed: {seed}")
        print(f"Strategy: {strategy.name}")
        print(f"  - Description: {strategy.description}")
        print(f"  - Source: {os.path.basename(strategy.source_file)}")
        print(f"  - Is Builtin: {strategy.is_builtin}")
        print(f"  - Eval Results: min_hpwl={strategy.min_hpwl:.0f}, mean={strategy.mean_hpwl:.0f}")
        print("=" * 70)
    
    if strategy.is_builtin:
        # 内置策略直接使用
        if verbose:
            print(f">>> 使用内置策略: {strategy.name}")
        
        best_hpwl = run_ea_unified(
            dataset=dataset,
            seed=seed,
            order_generator_name=strategy.name,
            init_round=init_round,
            stop_round=stop_round,
            save_dir=save_dir,
            verbose=verbose
        )
    else:
        # 自定义策略需要注册
        if verbose:
            print(f">>> 注册自定义策略: {strategy.name}")
            print(f">>> 代码长度: {len(strategy.code)} 字符")
        
        # 创建并注册自定义生成器
        custom_gen = create_custom_generator(
            strategy.name,
            strategy.description,
            strategy.code
        )
        OrderGeneratorRegistry.register(custom_gen)
        
        best_hpwl = run_ea_unified(
            dataset=dataset,
            seed=seed,
            order_generator_name=strategy.name,
            init_round=init_round,
            stop_round=stop_round,
            save_dir=save_dir,
            verbose=verbose
        )
    
    return best_hpwl


# ============================================================================
# 并行执行的工作函数（必须在模块级别定义）
# ============================================================================

def _run_single_task(
    dataset: str,
    strategy_dict: dict,
    seed: int,
    init_round: int,
    stop_round: int,
    save_dir: str,
    verbose: bool
) -> dict:
    """
    在子进程中运行单个EA任务
    
    Args:
        dataset: 数据集名称
        strategy_dict: 策略信息字典
        seed: 随机种子
        init_round: 初始化轮数
        stop_round: EA迭代轮数
        save_dir: 保存目录
        verbose: 是否打印详细信息
    
    Returns:
        结果字典
    """
    import random
    import numpy as np
    from order_generator import OrderGeneratorRegistry, create_custom_generator
    from EA_unified import run_ea_unified
    
    strategy = StrategyInfo.from_dict(strategy_dict)
    
    random.seed(seed)
    np.random.seed(seed)
    
    start_time = time.time()
    
    try:
        if verbose:
            print(f"\n[PID {os.getpid()}] 开始: {strategy.name} seed={seed}")
        
        if strategy.is_builtin:
            best_hpwl = run_ea_unified(
                dataset=dataset,
                seed=seed,
                order_generator_name=strategy.name,
                init_round=init_round,
                stop_round=stop_round,
                save_dir=save_dir,
                verbose=verbose
            )
        else:
            # 自定义策略需要注册
            custom_gen = create_custom_generator(
                strategy.name,
                strategy.description,
                strategy.code
            )
            OrderGeneratorRegistry.register(custom_gen)
            
            best_hpwl = run_ea_unified(
                dataset=dataset,
                seed=seed,
                order_generator_name=strategy.name,
                init_round=init_round,
                stop_round=stop_round,
                save_dir=save_dir,
                verbose=verbose
            )
        
        elapsed = time.time() - start_time
        
        if verbose:
            print(f"\n[PID {os.getpid()}] 完成: {strategy.name} seed={seed}, HPWL={best_hpwl:,.0f}, 耗时={elapsed:.1f}s")
        
        return {
            'strategy': strategy.name,
            'seed': seed,
            'best_hpwl': best_hpwl,
            'status': 'success',
            'elapsed': elapsed
        }
        
    except Exception as e:
        import traceback
        elapsed = time.time() - start_time
        
        print(f"\n[PID {os.getpid()}] 失败: {strategy.name} seed={seed}, 错误: {e}")
        traceback.print_exc()
        
        return {
            'strategy': strategy.name,
            'seed': seed,
            'best_hpwl': None,
            'status': 'failed',
            'error': str(e),
            'elapsed': elapsed
        }


def run_parallel(
    dataset: str,
    tasks: List[Tuple[StrategyInfo, int]],  # [(strategy, seed), ...]
    init_round: int = 100,
    stop_round: int = 3000,
    save_dir: str = "result/EA_custom",
    n_parallel: int = 4,
    verbose: bool = True
) -> List[dict]:
    """
    并行运行多个EA任务
    
    Args:
        dataset: 数据集名称
        tasks: 任务列表 [(strategy, seed), ...]
        init_round: 初始化轮数
        stop_round: EA迭代轮数
        save_dir: 保存目录
        n_parallel: 并行进程数
        verbose: 是否打印详细信息
    
    Returns:
        结果列表
    """
    total_tasks = len(tasks)
    
    print(f"\n{'=' * 80}")
    print(f"并行EA优化")
    print(f"{'=' * 80}")
    print(f"数据集: {dataset}")
    print(f"任务数: {total_tasks}")
    print(f"并行度: {n_parallel}")
    print(f"EA参数: init_round={init_round}, stop_round={stop_round}")
    print(f"{'=' * 80}")
    
    # 打印任务列表
    print("\n任务列表:")
    for i, (strategy, seed) in enumerate(tasks):
        print(f"  {i+1}. {strategy.name} (seed={seed})")
    print()
    
    results = []
    completed = 0
    start_time = time.time()
    
    # 使用 ProcessPoolExecutor 并行执行
    with ProcessPoolExecutor(max_workers=n_parallel) as executor:
        # 提交所有任务
        future_to_task = {}
        for strategy, seed in tasks:
            future = executor.submit(
                _run_single_task,
                dataset,
                strategy.to_dict(),
                seed,
                init_round,
                stop_round,
                save_dir,
                verbose
            )
            future_to_task[future] = (strategy.name, seed)
        
        # 收集结果
        for future in as_completed(future_to_task):
            task_name, task_seed = future_to_task[future]
            completed += 1
            
            try:
                result = future.result()
                results.append(result)
                
                elapsed_total = time.time() - start_time
                print(f"\n>>> 进度: {completed}/{total_tasks} 完成 "
                      f"(总耗时: {elapsed_total:.1f}s)")
                
            except Exception as e:
                print(f"\n>>> 任务异常: {task_name} seed={task_seed}: {e}")
                results.append({
                    'strategy': task_name,
                    'seed': task_seed,
                    'best_hpwl': None,
                    'status': 'failed',
                    'error': str(e)
                })
    
    total_time = time.time() - start_time
    print(f"\n>>> 所有任务完成，总耗时: {total_time:.1f}s")
    
    return results


def print_strategies_table(strategies: Dict[str, StrategyInfo]):
    """打印策略表格"""
    if not strategies:
        print("没有找到任何策略")
        return
    
    # 按 min_hpwl 排序（有效的策略在前）
    sorted_strategies = sorted(
        strategies.values(),
        key=lambda s: (s.valid_ratio < 0.5, s.min_hpwl)  # 无效策略排后面
    )
    
    print("\n" + "=" * 120)
    print(f"{'策略名称':<30} {'类型':<10} {'代':<5} {'min_hpwl':>15} {'mean_hpwl':>15} {'有效率':>10} {'来源文件':<30}")
    print("-" * 120)
    
    for s in sorted_strategies:
        strategy_type = "内置" if s.is_builtin else "LLM生成"
        source_short = os.path.basename(s.source_file)[:28]
        
        # 处理 inf 值的显示
        min_hpwl_str = f"{s.min_hpwl:,.0f}" if s.min_hpwl != float('inf') else "inf"
        mean_hpwl_str = f"{s.mean_hpwl:,.0f}" if s.mean_hpwl != float('inf') else "inf"
        
        valid_marker = "" if s.valid_ratio >= 0.5 else " ⚠"
        
        print(f"{s.name:<30} {strategy_type:<10} {s.generation:<5} {min_hpwl_str:>15} {mean_hpwl_str:>15} {s.valid_ratio:>9.1%}{valid_marker} {source_short:<30}")
    
    print("=" * 120)
    print(f"共 {len(strategies)} 个策略")
    print("⚠ 表示有效率低于50%的策略")


def main():
    parser = argparse.ArgumentParser(
        description='从种群文件中提取策略并运行EA优化',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # 基本参数
    parser.add_argument('--dataset', type=str, default=None,
                        help='数据集名称 (例如: adaptec1, adaptec3)')
    parser.add_argument('--search_dir', type=str, default='evolution_results',
                        help='搜索种群文件的目录 (default: evolution_results)')
    
    # 策略选择
    parser.add_argument('--strategy', type=str, default=None,
                        help='要运行的策略名称')
    parser.add_argument('--strategies', type=str, default=None,
                        help='要运行的多个策略名称，逗号分隔')
    parser.add_argument('--list', action='store_true',
                        help='列出所有可用策略')
    parser.add_argument('--list_builtin', action='store_true',
                        help='列出所有内置策略')
    
    # 种子参数
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子 (default: 42)')
    parser.add_argument('--seeds', type=str, default=None,
                        help='多个随机种子，逗号分隔 (例如: 42,2026,2027)')
    
    # EA参数
    parser.add_argument('--init_round', type=int, default=100,
                        help='EA初始化轮数 (default: 100)')
    parser.add_argument('--stop_round', type=int, default=999999,
                        help='EA迭代轮数 (default: 3000)')
    parser.add_argument('--save_dir', type=str, default='result/EA_custom',
                        help='结果保存目录 (default: result/EA_custom)')
    
    # 并行选项
    parser.add_argument('--parallel', action='store_true',
                        help='启用并行执行')
    parser.add_argument('--n_parallel', type=int, default=4,
                        help='并行进程数 (default: 4)')
    
    # 其他选项
    parser.add_argument('--quiet', action='store_true',
                        help='减少输出')
    parser.add_argument('--show_code', action='store_true',
                        help='显示策略代码')
    
    add_path_arguments(parser)
    args = parser.parse_args()
    configure_paths(args)
    
    # 列出内置策略
    if args.list_builtin:
        print_builtin_strategies()
        return
    
    # 检查 dataset 是否指定
    if args.dataset is None:
        if args.list:
            print("[错误] --list 需要指定 --dataset")
            sys.exit(1)
        if args.strategy or args.strategies:
            print("[错误] 运行策略需要指定 --dataset")
            sys.exit(1)
        print("[错误] 请指定数据集 --dataset 或使用 --list_builtin 查看内置策略")
        sys.exit(1)
    
    # 列出所有策略
    if args.list:
        print(f"\n>>> 搜索数据集 {args.dataset} 的种群文件...")
        pop_files = find_population_files(args.dataset, args.search_dir)
        print(f">>> 找到 {len(pop_files)} 个种群文件")
        for f in pop_files:
            print(f"    - {os.path.basename(f)}")
        
        strategies = list_all_strategies(args.dataset, args.search_dir)
        print_strategies_table(strategies)
        return
    
    # 确定要运行的策略列表
    strategy_names = []
    if args.strategy:
        strategy_names.append(args.strategy)
    if args.strategies:
        strategy_names.extend(args.strategies.split(','))
    
    if not strategy_names:
        print("[错误] 请指定要运行的策略 (--strategy 或 --strategies)")
        print("使用 --list 查看可用策略")
        sys.exit(1)
    
    # 确定种子列表
    seeds = [args.seed]
    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(',')]
    
    # 查找所有策略
    strategies_to_run = []
    
    for strategy_name in strategy_names:
        strategy_name = strategy_name.strip()
        
        print(f"\n>>> 搜索策略: {strategy_name}")
        strategy = find_strategy(args.dataset, strategy_name, args.search_dir)
        
        if strategy is None:
            print(f"[错误] 未找到策略 '{strategy_name}'")
            print(f"使用 --list 查看可用策略")
            continue
        
        print(f">>> 找到策略: {strategy.name}")
        print(f"    描述: {strategy.description[:80]}...")
        print(f"    来源: {os.path.basename(strategy.source_file)}")
        
        if args.show_code and not strategy.is_builtin:
            print(f"\n>>> 策略代码:\n{'-' * 60}")
            print(strategy.code)
            print(f"{'-' * 60}\n")
        
        strategies_to_run.append(strategy)
    
    if not strategies_to_run:
        print("[错误] 没有找到任何有效策略")
        sys.exit(1)
    
    # 生成任务列表
    tasks = []
    for strategy in strategies_to_run:
        for seed in seeds:
            tasks.append((strategy, seed))
    
    print(f"\n>>> 共 {len(tasks)} 个任务 ({len(strategies_to_run)} 策略 x {len(seeds)} 种子)")
    
    # 执行任务
    if args.parallel or len(tasks) > 1:
        # 并行执行
        n_parallel = min(args.n_parallel, len(tasks))
        print(f">>> 启用并行模式，使用 {n_parallel} 个进程")
        
        results = run_parallel(
            dataset=args.dataset,
            tasks=tasks,
            init_round=args.init_round,
            stop_round=args.stop_round,
            save_dir=args.save_dir,
            n_parallel=n_parallel,
            verbose=not args.quiet
        )
    else:
        # 串行执行（单任务）
        results = []
        for strategy, seed in tasks:
            print(f"\n>>> 运行 {strategy.name} with seed={seed}")
            
            try:
                best_hpwl = run_strategy_ea(
                    dataset=args.dataset,
                    strategy=strategy,
                    seed=seed,
                    init_round=args.init_round,
                    stop_round=args.stop_round,
                    save_dir=args.save_dir,
                    verbose=not args.quiet
                )
                
                results.append({
                    'strategy': strategy.name,
                    'seed': seed,
                    'best_hpwl': best_hpwl,
                    'status': 'success'
                })
                
            except Exception as e:
                print(f"[错误] 运行失败: {e}")
                import traceback
                traceback.print_exc()
                
                results.append({
                    'strategy': strategy.name,
                    'seed': seed,
                    'best_hpwl': None,
                    'status': 'failed',
                    'error': str(e)
                })
    
    # 打印汇总结果
    print("\n" + "=" * 100)
    print("运行结果汇总")
    print("=" * 100)
    print(f"{'策略':<35} {'Seed':>8} {'Best HPWL':>15} {'耗时(s)':>12} {'状态':>10}")
    print("-" * 100)
    
    # 按策略和种子排序结果
    results_sorted = sorted(results, key=lambda r: (r['strategy'], r['seed']))
    
    for r in results_sorted:
        hpwl_str = f"{r['best_hpwl']:,.0f}" if r['best_hpwl'] else "N/A"
        elapsed_str = f"{r.get('elapsed', 0):.1f}" if r.get('elapsed') else "N/A"
        print(f"{r['strategy']:<35} {r['seed']:>8} {hpwl_str:>15} {elapsed_str:>12} {r['status']:>10}")
    
    print("=" * 100)
    
    # 计算统计信息
    successful = [r for r in results if r['status'] == 'success']
    if successful:
        # 按策略分组统计
        from collections import defaultdict
        by_strategy = defaultdict(list)
        for r in successful:
            by_strategy[r['strategy']].append(r['best_hpwl'])
        
        print("\n策略统计:")
        print("-" * 80)
        print(f"{'策略':<35} {'样本数':>8} {'平均HPWL':>15} {'最优HPWL':>15} {'标准差':>12}")
        print("-" * 80)
        
        # 按平均HPWL排序
        strategy_stats = []
        for strategy, hpwls in by_strategy.items():
            mean_hpwl = np.mean(hpwls)
            min_hpwl = min(hpwls)
            std_hpwl = np.std(hpwls) if len(hpwls) > 1 else 0
            strategy_stats.append((strategy, len(hpwls), mean_hpwl, min_hpwl, std_hpwl))
        
        strategy_stats.sort(key=lambda x: x[2])  # 按平均HPWL排序
        
        for strategy, n, mean, min_val, std in strategy_stats:
            print(f"{strategy:<35} {n:>8} {mean:>15,.0f} {min_val:>15,.0f} {std:>12,.0f}")
        
        print("-" * 80)
        
        # 最佳结果
        best_result = min(successful, key=lambda r: r['best_hpwl'])
        print(f"\n🏆 最佳结果: {best_result['strategy']} (seed={best_result['seed']}) "
              f"HPWL = {best_result['best_hpwl']:,.0f}")
    
    print("=" * 100)


if __name__ == "__main__":
    main()
