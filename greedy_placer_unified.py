"""
============================================================================
统一接口的贪心放置器 (Unified Greedy Placer)
============================================================================

将统一的顺序生成器接口与贪心放置器结合

作者: Mo
日期: 2026.01
============================================================================
"""

from paths import add_path_arguments, configure_paths

import math
import numpy as np
from scipy.spatial import distance
import time
from typing import Dict, List, Tuple, Optional

from place_db import PlaceDB
from common import (
    GridSize,
    grid_cell_bottom_left,
    grid_cell_center,
    grid_setting,
    my_inf,
    scale_macro_to_grid,
    split_grid_size,
)
from utils import cal_hpwl, _compute_macro_features

from order_generator import (
    PlacementContext, 
    OrderGenerator, 
    OrderGeneratorRegistry,
    get_order_generator,
    create_context_from_placedb
)


def greedy_placer_unified(
    placedb: PlaceDB,
    grid_num: int,
    grid_size: GridSize,
    place_record: Dict,
    order_generator: OrderGenerator,
    verbose: bool = False
) -> Tuple[Dict, float, List[str]]:
    """
    使用统一接口的贪心放置器
    
    Args:
        placedb: PlaceDB对象
        grid_num: 网格数量
        grid_size: 网格大小
        place_record: 初始位置记录
        order_generator: 顺序生成器
        verbose: 是否打印详细信息
    
    Returns:
        placed_macros: 放置结果
        hpwl: 总HPWL
        placement_order: 实际放置顺序
    """
    # 创建上下文
    ctx = create_context_from_placedb(placedb, grid_num, grid_size)
    grid_size_x, grid_size_y = split_grid_size(grid_size)
    
    placed_macros = {}
    hpwl_info_for_each_net = {}
    hpwl = 0
    placement_order = []
    
    time_start = time.time()
    
    while ctx.remaining_macros:
        # 使用生成器选择下一个macro
        if order_generator.is_static and not placement_order:
            # 静态方法：一次生成完整顺序
            full_order = order_generator.generate_order(ctx)
            node_id = full_order[0] if full_order else None
        else:
            # 动态方法或继续静态顺序
            if order_generator.is_static:
                # 静态方法继续
                full_order = order_generator.generate_order(ctx)
                node_id = None
                for nid in full_order:
                    if nid in ctx.remaining_macros:
                        node_id = nid
                        break
            else:
                # 动态方法：每次重新选择
                # 更新上下文
                ctx.placed_macros = placed_macros
                ctx.hpwl_info = hpwl_info_for_each_net
                node_id = order_generator.select_next(ctx)
        
        if node_id is None:
            break
        
        ctx.remaining_macros.remove(node_id)
        placement_order.append(node_id)
        
        # ============ 标准贪心放置逻辑 ============
        x = placedb.node_info[node_id]["x"]
        y = placedb.node_info[node_id]["y"]
        scaled_x, scaled_y = scale_macro_to_grid(x, y, grid_size)
        placedb.node_info[node_id]["scaled_x"] = scaled_x
        placedb.node_info[node_id]["scaled_y"] = scaled_y
        
        # 位置mask
        position_mask = np.ones((grid_num, grid_num)) * my_inf
        position_mask[:grid_num - scaled_x + 1, :grid_num - scaled_y + 1] = 1
        
        # 排除已放置macros
        for key1 in placed_macros.keys():
            bottom_left_x = max(0, placed_macros[key1]["loc_x"] - scaled_x + 1)
            bottom_left_y = max(0, placed_macros[key1]["loc_y"] - scaled_y + 1)
            top_right_x = min(grid_num, placed_macros[key1]["loc_x"] + placed_macros[key1]["scaled_x"])
            top_right_y = min(grid_num, placed_macros[key1]["loc_y"] + placed_macros[key1]["scaled_y"])
            position_mask[int(bottom_left_x):int(top_right_x), 
                         int(bottom_left_y):int(top_right_y)] = my_inf
        
        loc_x_ls = np.where(position_mask == 1)[0]
        
        if len(loc_x_ls) == 0:
            if verbose:
                print(f"no_legal_place for {node_id}")
            return {}, my_inf, []
        
        # Wire mask
        wire_mask = np.ones((grid_num, grid_num)) * 0.1
        net_ls = {net_id: placedb.net_info[net_id] 
                  for net_id in placedb.net_info.keys() 
                  if node_id in placedb.net_info[net_id]["nodes"]}
        
        for net_id in net_ls.keys():
            if net_id in hpwl_info_for_each_net:
                x_offset = net_ls[net_id]["nodes"][node_id]["x_offset"] + 0.5 * x
                y_offset = net_ls[net_id]["nodes"][node_id]["y_offset"] + 0.5 * y
                for col in range(grid_num):
                    x_co = col * grid_size_x + x_offset
                    y_co = col * grid_size_y + y_offset
                    if x_co < hpwl_info_for_each_net[net_id]["x_min"]:
                        wire_mask[col, :] += hpwl_info_for_each_net[net_id]["x_min"] - x_co
                    elif x_co > hpwl_info_for_each_net[net_id]["x_max"]:
                        wire_mask[col, :] += x_co - hpwl_info_for_each_net[net_id]["x_max"]
                    if y_co < hpwl_info_for_each_net[net_id]["y_min"]:
                        wire_mask[:, col] += hpwl_info_for_each_net[net_id]["y_min"] - y_co
                    elif y_co > hpwl_info_for_each_net[net_id]["y_max"]:
                        wire_mask[:, col] += y_co - hpwl_info_for_each_net[net_id]["y_max"]
        
        wire_mask = np.multiply(wire_mask, position_mask)
        min_ele = np.min(wire_mask)
        
        # 选择最接近初始位置的最优位置
        chosen_loc_x = list(np.where(wire_mask == min_ele)[0])
        chosen_loc_y = list(np.where(wire_mask == min_ele)[1])
        chosen_coor = list(zip(chosen_loc_x, chosen_loc_y))
        
        tup_order = []
        for tup in chosen_coor:
            tup_order.append(distance.euclidean(
                tup, (place_record[node_id]["loc_x"], place_record[node_id]["loc_y"])
            ))
        chosen_coor = list(zip(chosen_coor, tup_order))
        chosen_coor.sort(key=lambda x: x[1])
        
        chosen_loc_x = chosen_coor[0][0][0]
        chosen_loc_y = chosen_coor[0][0][1]
        best_hpwl = min_ele
        
        # 更新HPWL信息
        center_loc_x, center_loc_y = grid_cell_center(chosen_loc_x, chosen_loc_y, x, y, grid_size)
        
        for net_id in net_ls.keys():
            x_offset = net_ls[net_id]["nodes"][node_id]["x_offset"]
            y_offset = net_ls[net_id]["nodes"][node_id]["y_offset"]
            if net_id not in hpwl_info_for_each_net:
                hpwl_info_for_each_net[net_id] = {
                    "x_max": center_loc_x + x_offset,
                    "x_min": center_loc_x + x_offset,
                    "y_max": center_loc_y + y_offset,
                    "y_min": center_loc_y + y_offset
                }
            else:
                if hpwl_info_for_each_net[net_id]["x_max"] < center_loc_x + x_offset:
                    hpwl_info_for_each_net[net_id]["x_max"] = center_loc_x + x_offset
                elif hpwl_info_for_each_net[net_id]["x_min"] > center_loc_x + x_offset:
                    hpwl_info_for_each_net[net_id]["x_min"] = center_loc_x + x_offset
                if hpwl_info_for_each_net[net_id]["y_max"] < center_loc_y + y_offset:
                    hpwl_info_for_each_net[net_id]["y_max"] = center_loc_y + y_offset
                elif hpwl_info_for_each_net[net_id]["y_min"] > center_loc_y + y_offset:
                    hpwl_info_for_each_net[net_id]["y_min"] = center_loc_y + y_offset
        
        hpwl += best_hpwl
        bottom_left_x, bottom_left_y = grid_cell_bottom_left(chosen_loc_x, chosen_loc_y, grid_size, 452, 452)
        placed_macros[node_id] = {
            "scaled_x": scaled_x, "scaled_y": scaled_y,
            "loc_x": chosen_loc_x, "loc_y": chosen_loc_y,
            "x": x, "y": y,
            "center_loc_x": center_loc_x, "center_loc_y": center_loc_y,
            "bottom_left_x": bottom_left_x,
            "bottom_left_y": bottom_left_y
        }
    
    time_end = time.time()
    verified_hpwl = cal_hpwl(placed_macros, placedb)
    
    if verbose:
        print(f"[{order_generator.name}] verified hpwl: {verified_hpwl}, time: {time_end - time_start:.2f}s")
    
    return placed_macros, verified_hpwl, placement_order


def random_guiding_unified(placedb: PlaceDB, grid_num: int, grid_size: GridSize) -> Dict:
    """生成随机初始位置"""
    import random
    
    placed_macros = {}
    for node_id in placedb.node_info.keys():
        x = placedb.node_info[node_id]["x"]
        y = placedb.node_info[node_id]["y"]
        scaled_x, scaled_y = scale_macro_to_grid(x, y, grid_size)
        placedb.node_info[node_id]["scaled_x"] = scaled_x
        placedb.node_info[node_id]["scaled_y"] = scaled_y
        
        idx_x = random.randint(0, grid_num - 1)
        idx_y = random.randint(0, grid_num - 1)
        
        center_loc_x, center_loc_y = grid_cell_center(idx_x, idx_y, x, y, grid_size)
        bottom_left_x, bottom_left_y = grid_cell_bottom_left(idx_x, idx_y, grid_size)
        
        placed_macros[node_id] = {
            "scaled_x": scaled_x, "scaled_y": scaled_y,
            "loc_x": idx_x, "loc_y": idx_y,
            "x": x, "y": y,
            "center_loc_x": center_loc_x, "center_loc_y": center_loc_y,
            "bottom_left_x": bottom_left_x,
            "bottom_left_y": bottom_left_y
        }
    return placed_macros


def evaluate_order_generator(
    placedb: PlaceDB,
    grid_num: int,
    grid_size: GridSize,
    generator_name: str,
    n_samples: int = 100,
    verbose: bool = False
) -> Dict:
    """
    评估一个顺序生成器
    
    Args:
        placedb: PlaceDB对象
        grid_num: 网格数量
        grid_size: 网格大小
        generator_name: 生成器名称
        n_samples: 采样数量
        verbose: 是否打印详细信息
    
    Returns:
        评估结果字典
    """
    import random
    
    generator = get_order_generator(generator_name)
    _compute_macro_features(placedb)
    
    hpwl_list = []
    time_start = time.time()
    
    for seed in range(n_samples):
        random.seed(seed)
        np.random.seed(seed)
        
        place_record = random_guiding_unified(placedb, grid_num, grid_size)
        placed_macros, hpwl, _ = greedy_placer_unified(
            placedb, grid_num, grid_size, place_record, generator, verbose=False
        )
        
        hpwl_list.append(hpwl)
    
    time_cost = time.time() - time_start
    valid_hpwl = [h for h in hpwl_list if h < my_inf * 0.9]
    
    result = {
        "generator": generator_name,
        "n_samples": n_samples,
        "valid_ratio": len(valid_hpwl) / len(hpwl_list),
        "mean": np.mean(valid_hpwl) if valid_hpwl else float('inf'),
        "std": np.std(valid_hpwl) if valid_hpwl else 0,
        "min": np.min(valid_hpwl) if valid_hpwl else float('inf'),
        "max": np.max(valid_hpwl) if valid_hpwl else float('inf'),
        "time_cost": time_cost
    }
    
    if verbose:
        print(f"[{generator_name}] mean={result['mean']:.0f}, min={result['min']:.0f}, "
              f"valid={result['valid_ratio']:.1%}, time={time_cost:.1f}s")
    
    return result


def compare_generators(
    dataset: str,
    generators: List[str] = None,
    n_samples: int = 50
) -> List[Dict]:
    """
    比较多个顺序生成器
    
    Args:
        dataset: 数据集名称
        generators: 要比较的生成器列表，None表示全部
        n_samples: 每个生成器的采样数量
    
    Returns:
        评估结果列表
    """
    if generators is None:
        generators = OrderGeneratorRegistry.list_all()
    
    placedb = PlaceDB(dataset)
    grid_num = grid_setting[dataset]["grid_num"]
    grid_size = grid_setting[dataset]["grid_size"]
    _compute_macro_features(placedb)
    
    results = []
    
    print(f"\n{'=' * 60}")
    print(f"Comparing {len(generators)} order generators on {dataset}")
    print(f"Samples per generator: {n_samples}")
    print(f"{'=' * 60}")
    
    for gen_name in generators:
        result = evaluate_order_generator(
            placedb, grid_num, grid_size, gen_name, n_samples, verbose=True
        )
        results.append(result)
    
    # 排序结果
    results.sort(key=lambda x: x['min'])
    
    print(f"\n{'=' * 60}")
    print("Ranking by minimum HPWL:")
    print(f"{'=' * 60}")
    
    for i, r in enumerate(results):
        print(f"{i+1}. {r['generator']:<25} min={r['min']:>12,.0f} "
              f"mean={r['mean']:>12,.0f} valid={r['valid_ratio']:>6.1%}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='统一接口测试')
    parser.add_argument('--dataset', type=str, default='adaptec1')
    parser.add_argument('--n_samples', type=int, default=30)
    parser.add_argument('--generators', nargs='+', default=None)
    add_path_arguments(parser)
    args = parser.parse_args()
    configure_paths(args)
    
    results = compare_generators(
        args.dataset,
        args.generators,
        args.n_samples
    )
