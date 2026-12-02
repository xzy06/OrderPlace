"""
============================================================================
统一接口的EA算法 (Unified EA Algorithm)
============================================================================

使用统一的顺序生成器接口进行EA优化

特点:
- 任意OrderGenerator都可以直接使用
- 支持LLM生成的自定义策略
- 统一的实验框架

作者: Mo
日期: 2026.01
============================================================================
"""

from paths import add_path_arguments, configure_paths

import random
import argparse
import time
import csv
import os
import sys
import numpy as np

from place_db import PlaceDB
from utils import write_final_placement, _compute_macro_features
from common import grid_setting, my_inf

from order_generator import (
    OrderGeneratorRegistry,
    get_order_generator,
    create_custom_generator
)
from greedy_placer_unified import (
    greedy_placer_unified,
    random_guiding_unified
)

# 导入统一的 placedb 加载函数
from evaluate_unified import get_placedb


def run_ea_unified(
    dataset: str,
    seed: int,
    order_generator_name: str,
    init_round: int = 100,
    stop_round: int = 3000,
    save_dir: str = "result/EA_unified",
    verbose: bool = True
):
    """
    使用统一接口运行EA算法
    
    Args:
        dataset: 数据集名称
        seed: 随机种子
        order_generator_name: 顺序生成器名称
        init_round: 初始化轮数
        stop_round: EA迭代轮数
        save_dir: 保存目录
        verbose: 是否打印详细信息
    
    Returns:
        best_hpwl: 最终最优HPWL
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # 加载数据（支持 bigblue2/bigblue4）
    placedb = get_placedb(dataset)
    _compute_macro_features(placedb)
    
    grid_num = grid_setting[dataset]["grid_num"]
    grid_size = grid_setting[dataset]["grid_size"]
    
    # 获取顺序生成器
    order_generator = get_order_generator(order_generator_name)
    
    # 创建保存目录
    curve_dir = os.path.join(save_dir, "curve")
    placement_dir = os.path.join(save_dir, "placement")
    os.makedirs(curve_dir, exist_ok=True)
    os.makedirs(placement_dir, exist_ok=True)
    
    curve_path = os.path.join(curve_dir, f"{dataset}_seed_{seed}_{order_generator_name}.csv")
    placement_path = os.path.join(placement_dir, f"{dataset}_seed_{seed}_{order_generator_name}.csv")
    
    curve_file = open(curve_path, "a+", newline="")
    curve_writer = csv.writer(curve_file)
    
    if verbose:
        print("=" * 60)
        print(f"Unified EA Algorithm")
        print(f"Dataset: {dataset}, Seed: {seed}")
        print(f"Order Generator: {order_generator_name}")
        print(f"  - Type: {'Static' if order_generator.is_static else 'Dynamic'}")
        print(f"  - Description: {order_generator.description}")
        print(f"Init rounds: {init_round}, EA rounds: {stop_round}")
        print("=" * 60)
    
    best_hpwl = my_inf
    best_place_record = None
    best_placed_macro = None
    
    # ========== 初始化阶段 ==========
    for round_idx in range(init_round):
        place_record = random_guiding_unified(placedb, grid_num, grid_size)
        placed_macros, hpwl, order = greedy_placer_unified(
            placedb, grid_num, grid_size, place_record, order_generator, verbose=False
        )
        
        if hpwl < best_hpwl:
            best_place_record = place_record
            best_hpwl = hpwl
            best_placed_macro = placed_macros
            write_final_placement(best_placed_macro, placement_path)
            
            if verbose:
                print(f"Init {round_idx+1}/{init_round}: New best HPWL = {best_hpwl:.0f}")
        
        curve_writer.writerow([hpwl, time.time(), "init"])
        curve_file.flush()
    
    if verbose:
        print(f"\nInitialization done. Best HPWL: {best_hpwl:.0f}")
        print("\nStarting EA optimization...")
    
    # ========== EA优化阶段 ==========
    place_record = best_place_record
    improvements = 0
    
    for round_idx in range(stop_round):
        # 随机选择两个macro交换
        node_id_ls = list(place_record.keys())
        node_a, node_b = random.sample(node_id_ls, 2)
        
        # 保存原位置
        node_a_loc = (place_record[node_a]["loc_x"], place_record[node_a]["loc_y"])
        node_b_loc = (place_record[node_b]["loc_x"], place_record[node_b]["loc_y"])
        
        # 交换
        place_record[node_a]["loc_x"], place_record[node_a]["loc_y"] = node_b_loc
        place_record[node_b]["loc_x"], place_record[node_b]["loc_y"] = node_a_loc
        
        # 重新放置
        placed_macro, hpwl, _ = greedy_placer_unified(
            placedb, grid_num, grid_size, place_record, order_generator, verbose=False
        )
        
        if hpwl >= best_hpwl:
            # 恢复
            place_record[node_a]["loc_x"], place_record[node_a]["loc_y"] = node_a_loc
            place_record[node_b]["loc_x"], place_record[node_b]["loc_y"] = node_b_loc
        else:
            best_hpwl = hpwl
            best_placed_macro = placed_macro
            write_final_placement(best_placed_macro, placement_path)
            improvements += 1
            
            if verbose:
                print(f"EA {round_idx+1}/{stop_round}: New best HPWL = {best_hpwl:.0f} "
                      f"(improvements: {improvements})")
        
        curve_writer.writerow([hpwl, time.time()])
        curve_file.flush()
    
    if verbose:
        print("\n" + "=" * 60)
        print(f"Done! Final best HPWL: {best_hpwl:.0f}")
        print(f"Total improvements: {improvements}")
        print("=" * 60)
    
    curve_file.close()
    
    return best_hpwl


def run_experiment_with_custom_generator(
    dataset: str,
    seed: int,
    custom_name: str,
    custom_description: str,
    custom_code: str,
    init_round: int = 100,
    stop_round: int = 3000,
    verbose: bool = True
):
    """
    使用LLM生成的自定义策略运行实验
    
    Example:
        custom_code = '''
        area = ctx.get_node_attr(node_id, 'area', 0)
        degree = ctx.get_node_attr(node_id, 'degree', 0)
        connectivity = 0
        if ctx.placed_macros:
            for pid in ctx.placed_macros:
                connectivity += len(ctx.get_shared_nets(node_id, pid))
        return -(area * 0.001 + degree * 10 + connectivity * 5)
        '''
        
        run_experiment_with_custom_generator(
            'adaptec1', 42,
            'llm_v1', 'LLM generated strategy v1',
            custom_code
        )
    """
    # 创建并注册自定义生成器
    custom_gen = create_custom_generator(custom_name, custom_description, custom_code)
    OrderGeneratorRegistry.register(custom_gen)
    
    if verbose:
        print(f"Registered custom generator: {custom_name}")
    
    return run_ea_unified(
        dataset, seed, custom_name,
        init_round, stop_round,
        save_dir="result/EA_custom",
        verbose=verbose
    )


def main():
    parser = argparse.ArgumentParser(description='统一接口的EA算法')
    parser.add_argument('--dataset', type=str, default='adaptec1')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--order_generator', type=str, default='net_area_desc',
                        help=f'Order generator name. Available: {OrderGeneratorRegistry.list_all()}')
    parser.add_argument('--init_round', type=int, default=100)
    parser.add_argument('--stop_round', type=int, default=3000)
    parser.add_argument('--save_dir', type=str, default='result/EA_unified')
    parser.add_argument('--list_generators', action='store_true',
                        help='List all available generators and exit')
    add_path_arguments(parser)
    args = parser.parse_args()
    configure_paths(args)
    
    if args.list_generators:
        print(OrderGeneratorRegistry.describe_all())
        return
    
    run_ea_unified(
        args.dataset,
        args.seed,
        args.order_generator,
        args.init_round,
        args.stop_round,
        args.save_dir,
        verbose=True
    )


if __name__ == "__main__":
    main()
