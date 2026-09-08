#!/usr/bin/env python3
"""
可视化多个种群搜索结果的演化过程。

输入: 多个.json种群搜索结果文件
输出: 图片可视化，x轴是种群代数，y轴是每一代最佳HPWL (mean_hpwl±std_hpwl)
"""

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import glob


def load_population_file(filepath: str) -> dict:
    """加载单个种群JSON文件"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_best_per_generation(data: dict) -> Dict[int, Tuple[float, float, str]]:
    """
    从种群数据中提取每一代的最佳个体。
    
    Returns:
        Dict[generation -> (mean_hpwl, std_hpwl, name)]
    """
    generation_best = {}
    
    individuals = data.get('individuals', [])
    
    for ind in individuals:
        gen = ind.get('generation', 0)
        mean_hpwl = ind.get('mean_hpwl', float('inf'))
        std_hpwl = ind.get('std_hpwl', 0)
        name = ind.get('name', 'unknown')
        valid_ratio = ind.get('valid_ratio', 0)
        
        # 跳过无效的结果（mean_hpwl为inf或valid_ratio为0）
        if mean_hpwl == float('inf') or valid_ratio == 0:
            continue
        
        # 更新该代的最佳结果
        if gen not in generation_best or mean_hpwl < generation_best[gen][0]:
            generation_best[gen] = (mean_hpwl, std_hpwl, name)
    
    return generation_best


def collect_multi_seed_results(filepaths: List[str]) -> Dict[str, Dict[int, Tuple[float, float, str]]]:
    """
    收集多个种群文件的结果。
    
    Returns:
        Dict[seed_label -> Dict[generation -> (mean_hpwl, std_hpwl, name)]]
    """
    results = {}
    
    for filepath in filepaths:
        data = load_population_file(filepath)
        seed = data.get('base_seed', 'unknown')
        dataset = data.get('dataset', 'unknown')
        label = f"{dataset}_seed{seed}"
        
        generation_best = extract_best_per_generation(data)
        results[label] = generation_best
    
    return results


def aggregate_across_seeds(
    multi_seed_results: Dict[str, Dict[int, Tuple[float, float, str]]]
) -> Tuple[List[int], List[float], List[float], List[float], List[float]]:
    """
    聚合多个seed的结果，计算每代的均值和标准差。
    
    Returns:
        (generations, mean_values, std_values, min_values, max_values)
    """
    # 收集所有代数
    all_generations = set()
    for seed_results in multi_seed_results.values():
        all_generations.update(seed_results.keys())
    
    generations = sorted(all_generations)
    
    mean_values = []
    std_values = []
    min_values = []
    max_values = []
    
    for gen in generations:
        gen_values = []
        for seed_results in multi_seed_results.values():
            if gen in seed_results:
                gen_values.append(seed_results[gen][0])  # mean_hpwl
        
        if gen_values:
            mean_values.append(np.mean(gen_values))
            std_values.append(np.std(gen_values))
            min_values.append(np.min(gen_values))
            max_values.append(np.max(gen_values))
        else:
            mean_values.append(np.nan)
            std_values.append(np.nan)
            min_values.append(np.nan)
            max_values.append(np.nan)
    
    return generations, mean_values, std_values, min_values, max_values


def plot_single_seed(
    generation_best: Dict[int, Tuple[float, float, str]],
    ax: plt.Axes,
    label: str,
    color: Optional[str] = None
):
    """绘制单个seed的演化曲线"""
    generations = sorted(generation_best.keys())
    mean_hpwls = [generation_best[g][0] for g in generations]
    std_hpwls = [generation_best[g][1] for g in generations]
    
    line = ax.errorbar(
        generations, mean_hpwls, yerr=std_hpwls,
        marker='o', capsize=5, capthick=2, linewidth=2,
        label=label, color=color
    )
    
    # 标注每个点的最佳策略名称
    for gen, mean, std in zip(generations, mean_hpwls, std_hpwls):
        name = generation_best[gen][2]
        ax.annotate(
            name, (gen, mean),
            textcoords="offset points",
            xytext=(0, 10),
            ha='center',
            fontsize=7,
            rotation=45
        )
    
    return line


def plot_multi_seed_aggregated(
    multi_seed_results: Dict[str, Dict[int, Tuple[float, float, str]]],
    ax: plt.Axes,
    label: str = "Aggregated"
):
    """绘制多seed聚合的演化曲线"""
    generations, means, stds, mins, maxs = aggregate_across_seeds(multi_seed_results)
    
    # 绘制均值线
    line, = ax.plot(generations, means, 'o-', linewidth=2.5, markersize=8, label=f"{label} (mean)")
    color = line.get_color()
    
    # 填充标准差区域
    ax.fill_between(
        generations,
        np.array(means) - np.array(stds),
        np.array(means) + np.array(stds),
        alpha=0.3, color=color,
        label=f"{label} (±1 std)"
    )
    
    # 绘制min/max范围
    ax.fill_between(
        generations, mins, maxs,
        alpha=0.1, color=color,
        label=f"{label} (min-max)"
    )
    
    return line


def plot_evolution_results(
    filepaths: List[str],
    output_path: str = "evolution_visualization.png",
    aggregate: bool = True,
    show_individual: bool = True,
    figsize: Tuple[int, int] = (14, 8),
    title: Optional[str] = None
):
    """
    主绘图函数。
    
    Args:
        filepaths: JSON文件路径列表
        output_path: 输出图片路径
        aggregate: 是否显示聚合结果
        show_individual: 是否显示每个seed的单独曲线
        figsize: 图片大小
        title: 图片标题
    """
    # 收集所有结果
    multi_seed_results = collect_multi_seed_results(filepaths)
    
    if not multi_seed_results:
        print("No valid results found!")
        return
    
    # 创建图形
    fig, ax = plt.subplots(figsize=figsize)
    
    # 颜色映射
    colors = plt.cm.tab10(np.linspace(0, 1, len(multi_seed_results)))
    
    # 绘制每个seed的曲线
    if show_individual:
        for (label, gen_best), color in zip(multi_seed_results.items(), colors):
            plot_single_seed(gen_best, ax, label, color=color)
    
    # 绘制聚合结果
    if aggregate and len(multi_seed_results) > 1:
        plot_multi_seed_aggregated(multi_seed_results, ax, label="All Seeds")
    
    # 设置图形属性
    ax.set_xlabel('Generation', fontsize=14)
    ax.set_ylabel('Best HPWL (mean ± std)', fontsize=14)
    
    if title:
        ax.set_title(title, fontsize=16)
    else:
        # 从文件名推断数据集名称
        datasets = set()
        for path in filepaths:
            data = load_population_file(path)
            datasets.add(data.get('dataset', 'unknown'))
        dataset_str = ', '.join(datasets)
        ax.set_title(f'Evolution Progress - {dataset_str}', fontsize=16)
    
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(max(max(r.keys()) for r in multi_seed_results.values()) + 1))
    
    # 格式化y轴
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Visualization saved to: {output_path}")
    
    # 打印统计信息
    print("\n" + "=" * 60)
    print("Summary Statistics:")
    print("=" * 60)
    
    for label, gen_best in multi_seed_results.items():
        print(f"\n{label}:")
        for gen in sorted(gen_best.keys()):
            mean, std, name = gen_best[gen]
            print(f"  Gen {gen}: {mean:.2f} ± {std:.2f} ({name})")


def plot_comparison_subplot(
    filepaths: List[str],
    output_path: str = "evolution_comparison.png",
    figsize: Tuple[int, int] = (16, 10)
):
    """
    创建对比子图，每个seed一个子图。
    """
    multi_seed_results = collect_multi_seed_results(filepaths)
    
    n_seeds = len(multi_seed_results)
    if n_seeds == 0:
        print("No valid results found!")
        return
    
    # 计算子图布局
    n_cols = min(3, n_seeds)
    n_rows = (n_seeds + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    axes = axes.flatten()
    
    colors = plt.cm.Set2(np.linspace(0, 1, 8))
    
    for idx, (label, gen_best) in enumerate(multi_seed_results.items()):
        ax = axes[idx]
        
        generations = sorted(gen_best.keys())
        mean_hpwls = [gen_best[g][0] for g in generations]
        std_hpwls = [gen_best[g][1] for g in generations]
        names = [gen_best[g][2] for g in generations]
        
        # 绘制误差棒
        ax.errorbar(
            generations, mean_hpwls, yerr=std_hpwls,
            marker='o', capsize=5, capthick=2, linewidth=2,
            color=colors[idx % len(colors)]
        )
        
        # 标注策略名称
        for gen, mean, name in zip(generations, mean_hpwls, names):
            ax.annotate(
                name, (gen, mean),
                textcoords="offset points",
                xytext=(0, 8),
                ha='center',
                fontsize=8,
                rotation=30
            )
        
        ax.set_xlabel('Generation', fontsize=11)
        ax.set_ylabel('HPWL', fontsize=11)
        ax.set_title(label, fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(generations)
        ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))
    
    # 隐藏多余的子图
    for idx in range(n_seeds, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Evolution Progress Comparison', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Comparison visualization saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Visualize evolution results from population JSON files.'
    )
    parser.add_argument(
        'files', nargs='+',
        help='JSON population files or glob patterns (e.g., "evolution_results/population_*.json")'
    )
    parser.add_argument(
        '-o', '--output',
        default='evolution_visualization.png',
        help='Output image path (default: evolution_visualization.png)'
    )
    parser.add_argument(
        '--no-aggregate', action='store_true',
        help='Do not show aggregated results across seeds'
    )
    parser.add_argument(
        '--no-individual', action='store_true',
        help='Do not show individual seed curves'
    )
    parser.add_argument(
        '--subplot', action='store_true',
        help='Create comparison subplots instead of overlaid curves'
    )
    parser.add_argument(
        '--title', type=str, default=None,
        help='Custom title for the plot'
    )
    parser.add_argument(
        '--figsize', type=int, nargs=2, default=[12, 12],
        help='Figure size in inches (width height)'
    )
    
    args = parser.parse_args()
    
    # 展开glob模式
    filepaths = []
    for pattern in args.files:
        matched = glob.glob(pattern)
        if matched:
            filepaths.extend(matched)
        elif Path(pattern).exists():
            filepaths.append(pattern)
        else:
            print(f"Warning: No files matched pattern '{pattern}'")
    
    if not filepaths:
        print("Error: No valid input files found!")
        return
    
    filepaths = sorted(set(filepaths))  # 去重并排序
    print(f"Processing {len(filepaths)} files:")
    for f in filepaths:
        print(f"  - {f}")
    
    if args.subplot:
        plot_comparison_subplot(
            filepaths,
            output_path=args.output,
            figsize=tuple(args.figsize)
        )
    else:
        plot_evolution_results(
            filepaths,
            output_path=args.output,
            aggregate=not args.no_aggregate,
            show_individual=not args.no_individual,
            figsize=tuple(args.figsize),
            title=args.title
        )


if __name__ == '__main__':
    main()
