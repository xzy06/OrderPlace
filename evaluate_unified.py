"""
============================================================================
统一的高并行评估器 (Unified Parallel Evaluator)
============================================================================

整合 evaluate_sequence_quality.py 的两层并行评估方法，
支持所有统一接口的OrderGenerator（包括LLM生成的策略）

特点:
- 两层并行: 策略级 + 样本级
- 支持内置策略和LLM生成策略
- 统一的评估接口
- 支持 bigblue2/bigblue4 数据集（使用筛选后的 macro 列表）

作者: Mo
日期: 2026.01
============================================================================
"""

from paths import add_path_arguments, configure_paths

import math
import time
import random
import os
import sys
import numpy as np
from multiprocessing import Pool, cpu_count
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any
from scipy.spatial import distance

from place_db import PlaceDB
from common import (
    GridSize,
    grid_cell_center,
    grid_setting,
    my_inf,
    scale_macro_to_grid,
    split_grid_size,
)
from utils import cal_hpwl, _compute_macro_features

from order_generator import (
    OrderGenerator,
    OrderGeneratorRegistry,
    PlacementContext,
    create_context_from_placedb,
    get_order_generator,
    create_custom_generator
)


# ============================================================================
# BigBlue2/BigBlue4 数据集支持
# ============================================================================

# EAPlace 根目录（默认相对路径）
from paths import eaplace_root as get_eaplace_root, layout_cache_path

EAPLACE_ROOT = str(get_eaplace_root())


def _load_eaplace_db(benchmark: str, eaplace_root: str = None):
    """
    从 EAPlace 加载数据库（用于 bigblue2/bigblue4）
    
    Args:
        benchmark: 数据集名称
        eaplace_root: EAPlace-master 目录路径
    
    Returns:
        EAPlace 的 PlaceDB 对象
    """
    if eaplace_root is None:
        eaplace_root = str(get_eaplace_root())
    
    eaplace_root = os.path.abspath(eaplace_root)
    if not os.path.isdir(eaplace_root):
        raise FileNotFoundError(f"EAPlace root not found: {eaplace_root}")

    # 临时添加到 sys.path
    if eaplace_root not in sys.path:
        sys.path.insert(0, eaplace_root)
    
    from placedb import PlaceDB as EAPlaceDB

    cwd = os.getcwd()
    os.chdir(eaplace_root)
    try:
        return EAPlaceDB(benchmark)
    finally:
        os.chdir(cwd)


def _build_bigblue_placedb(eaplace_db):
    """
    从 EAPlace 的 PlaceDB 构建适合 WireMask 使用的 placedb
    
    只保留被标记为 macro 的节点（根据 node_list pkl 文件筛选）
    
    Args:
        eaplace_db: EAPlace 的 PlaceDB 对象
    
    Returns:
        适合 WireMask 使用的 placedb 对象
    """
    class BigBluePlaceDB:
        pass

    placedb = BigBluePlaceDB()
    placedb.benchmark = eaplace_db.benchmark
    placedb.max_height = eaplace_db.height
    placedb.max_width = eaplace_db.width
    placedb.node_info: Dict[str, Dict[str, Any]] = {}
    placedb.net_info: Dict[int, Dict[str, Any]] = {}
    placedb.port_info = {}

    # 只保留被标记为 macro 的节点
    macro_nodes = [
        node_name for node_name, info in eaplace_db.node_info.items() if info.get("macro")
    ]
    
    print(f"[BigBlue] {eaplace_db.benchmark}: 筛选后 macro 数量 = {len(macro_nodes)}")

    for idx, node_name in enumerate(macro_nodes):
        info = eaplace_db.node_info[node_name]
        placedb.node_info[node_name] = {
            "id": idx,
            "x": info["x"],
            "y": info["y"],
        }

    net_id = 0
    for net_name, net in eaplace_db.net_info.items():
        nodes = {}
        for pin_id in net["pins"]:
            pin = eaplace_db.pin_info[pin_id]
            node_name = pin["node"]
            if node_name not in placedb.node_info:
                continue
            if node_name in nodes:
                continue
            nodes[node_name] = {
                "x_offset": pin["x"],
                "y_offset": pin["y"],
            }

        if len(nodes) <= 1:
            continue

        placedb.net_info[net_id] = {
            "nodes": nodes,
            "ports": {},
            "id": net_id,
        }
        net_id += 1

    placedb.node_cnt = len(placedb.node_info)
    placedb.net_cnt = len(placedb.net_info)
    
    print(f"[BigBlue] {eaplace_db.benchmark}: net 数量 = {placedb.net_cnt}")
    
    return placedb


def get_placedb(dataset: str, eaplace_root: str = None):
    """
    获取 PlaceDB 对象（统一接口，支持 bigblue2/bigblue4）
    
    Args:
        dataset: 数据集名称
        eaplace_root: EAPlace-master 目录路径（仅 bigblue2/bigblue4 需要）
    
    Returns:
        PlaceDB 对象
    """
    if dataset in {"bigblue2", "bigblue4"}:
        print(f"[{dataset}] 使用 EAPlace 加载筛选后的 macro 列表...")
        eaplace_db = _load_eaplace_db(dataset, eaplace_root)
        return _build_bigblue_placedb(eaplace_db)
    else:
        return PlaceDB(dataset)


@dataclass
class EvaluationResult:
    """评估结果数据类"""
    strategy: str
    description: str
    is_static: bool
    hpwl_list: List[float]
    valid_hpwl_list: List[float]
    mean: float
    std: float
    min_val: float
    max_val: float
    median: float
    q25: float
    q75: float
    valid_ratio: float
    n_samples: int
    time_cost: float
    code: Optional[str] = None  # LLM生成的代码


# ============================================================================
# 预生成初始布局管理
# ============================================================================

import pickle
import os

# 全局缓存：存储已加载的初始布局
_CACHED_LAYOUTS: Dict[str, List[Dict]] = {}


def _random_guiding_single(placedb, grid_num: int, grid_size: GridSize, seed: int) -> Dict:
    """生成单个随机初始位置（使用指定seed）"""
    random.seed(seed)
    np.random.seed(seed)
    
    place_record = {}
    for node_id in placedb.node_info.keys():
        x = placedb.node_info[node_id]["x"]
        y = placedb.node_info[node_id]["y"]
        scaled_x, scaled_y = scale_macro_to_grid(x, y, grid_size)
        
        idx_x = random.randint(0, grid_num - 1)
        idx_y = random.randint(0, grid_num - 1)
        
        center_loc_x, center_loc_y = grid_cell_center(idx_x, idx_y, x, y, grid_size)
        
        place_record[node_id] = {
            "scaled_x": scaled_x, "scaled_y": scaled_y,
            "loc_x": idx_x, "loc_y": idx_y,
            "x": x, "y": y,
            "center_loc_x": center_loc_x, "center_loc_y": center_loc_y,
        }
    return place_record


def generate_initial_layouts(
    dataset: str, 
    n_samples: int = 100, 
    save_path: str = None,
    base_seed: int = 0
) -> List[Dict]:
    """
    预生成n个随机初始布局
    
    Args:
        dataset: 数据集名称
        n_samples: 样本数量
        save_path: 保存路径（可选）
        base_seed: 基础随机种子
    
    Returns:
        初始布局列表
    """
    print(f"生成 {n_samples} 个初始布局 (dataset={dataset}, base_seed={base_seed})...")
    
    placedb = get_placedb(dataset)
    _compute_macro_features(placedb)
    grid_num = grid_setting[dataset]["grid_num"]
    grid_size = grid_setting[dataset]["grid_size"]
    
    layouts = []
    for i in range(n_samples):
        seed = base_seed + i
        layout = _random_guiding_single(placedb, grid_num, grid_size, seed)
        layouts.append(layout)
    
    # 保存到文件
    if save_path is None:
        save_path = layout_cache_path(dataset, n_samples, base_seed)
    
    with open(save_path, 'wb') as f:
        pickle.dump({
            'dataset': dataset,
            'n_samples': n_samples,
            'base_seed': base_seed,
            'grid_num': grid_num,
            'grid_size': grid_size,
            'layouts': layouts
        }, f)
    
    print(f"✓ 初始布局已保存到: {save_path}")
    
    # 缓存
    cache_key = f"{dataset}_{n_samples}_{base_seed}"
    _CACHED_LAYOUTS[cache_key] = layouts
    
    return layouts


def load_initial_layouts(
    dataset: str,
    n_samples: int = 100,
    base_seed: int = 0,
    save_path: str = None,
    auto_generate: bool = True
) -> List[Dict]:
    """
    加载预生成的初始布局
    
    Args:
        dataset: 数据集名称
        n_samples: 样本数量
        base_seed: 基础随机种子
        save_path: 加载路径
        auto_generate: 如果文件不存在是否自动生成
    
    Returns:
        初始布局列表
    """
    # 检查缓存
    cache_key = f"{dataset}_{n_samples}_{base_seed}"
    if cache_key in _CACHED_LAYOUTS:
        return _CACHED_LAYOUTS[cache_key]
    
    # 确定文件路径
    if save_path is None:
        save_path = layout_cache_path(dataset, n_samples, base_seed)
    
    # 尝试加载
    if os.path.exists(save_path):
        with open(save_path, 'rb') as f:
            data = pickle.load(f)
        
        # 验证
        if (data['dataset'] == dataset and 
            data['n_samples'] >= n_samples and 
            data['base_seed'] == base_seed):
            layouts = data['layouts'][:n_samples]
            _CACHED_LAYOUTS[cache_key] = layouts
            print(f"✓ 已加载初始布局: {save_path} ({len(layouts)} 个样本)")
            return layouts
        else:
            print(f"⚠ 布局文件参数不匹配，重新生成...")
    
    # 文件不存在或不匹配
    if auto_generate:
        return generate_initial_layouts(dataset, n_samples, save_path, base_seed)
    else:
        raise FileNotFoundError(f"初始布局文件不存在: {save_path}")


def get_or_create_layouts(
    dataset: str,
    n_samples: int = 100,
    base_seed: int = 0
) -> List[Dict]:
    """获取或创建初始布局（自动缓存）"""
    return load_initial_layouts(dataset, n_samples, base_seed, auto_generate=True)


# ============================================================================
# 单样本评估函数（用于进程池并行）- 使用预生成布局
# ============================================================================

def _evaluate_single_sample(args) -> float:
    """
    评估单个样本（使用预生成的初始布局）
    
    Args:
        args: (sample_idx, generator_name, dataset, is_custom, custom_code, place_record)
              place_record: 预生成的初始布局
    
    Returns:
        hpwl: HPWL值
    """
    sample_idx, generator_name, dataset, is_custom, custom_code, place_record = args
    
    # 重新加载数据（因为在子进程中）
    import os
    import sys
    from place_db import PlaceDB
    from common import grid_setting, my_inf
    from utils import _compute_macro_features
    from order_generator import (
        OrderGeneratorRegistry, get_order_generator, 
        create_custom_generator, create_context_from_placedb
    )
    
    # BigBlue2/BigBlue4 特殊处理
    def _get_placedb_in_subprocess(dataset):
        if dataset in {"bigblue2", "bigblue4"}:
            eaplace_root = str(get_eaplace_root())
            if os.path.isdir(eaplace_root):
                if eaplace_root not in sys.path:
                    sys.path.insert(0, eaplace_root)
                from placedb import PlaceDB as EAPlaceDB
                
                cwd = os.getcwd()
                os.chdir(eaplace_root)
                try:
                    eaplace_db = EAPlaceDB(dataset)
                finally:
                    os.chdir(cwd)
                
                # 构建 BigBlue placedb
                class BigBluePlaceDB:
                    pass
                placedb = BigBluePlaceDB()
                placedb.benchmark = eaplace_db.benchmark
                placedb.max_height = eaplace_db.height
                placedb.max_width = eaplace_db.width
                placedb.node_info = {}
                placedb.net_info = {}
                placedb.port_info = {}
                
                macro_nodes = [n for n, info in eaplace_db.node_info.items() if info.get("macro")]
                for idx, node_name in enumerate(macro_nodes):
                    info = eaplace_db.node_info[node_name]
                    placedb.node_info[node_name] = {"id": idx, "x": info["x"], "y": info["y"]}
                
                net_id = 0
                for net_name, net in eaplace_db.net_info.items():
                    nodes = {}
                    for pin_id in net["pins"]:
                        pin = eaplace_db.pin_info[pin_id]
                        node_name = pin["node"]
                        if node_name not in placedb.node_info or node_name in nodes:
                            continue
                        nodes[node_name] = {"x_offset": pin["x"], "y_offset": pin["y"]}
                    if len(nodes) <= 1:
                        continue
                    placedb.net_info[net_id] = {"nodes": nodes, "ports": {}, "id": net_id}
                    net_id += 1
                
                placedb.node_cnt = len(placedb.node_info)
                placedb.net_cnt = len(placedb.net_info)
                return placedb
        return PlaceDB(dataset)
    
    try:
        placedb = _get_placedb_in_subprocess(dataset)
        _compute_macro_features(placedb)
        grid_num = grid_setting[dataset]["grid_num"]
        grid_size = grid_setting[dataset]["grid_size"]
        
        # 获取或创建生成器
        if is_custom:
            generator = create_custom_generator(f"_temp_{sample_idx}", "", custom_code)
        else:
            generator = get_order_generator(generator_name)
        
        # 使用预生成的初始布局进行贪心放置
        placed_macros, hpwl, _ = _greedy_placer_with_generator(
            placedb, grid_num, grid_size, place_record, generator
        )
        
        return hpwl
    except Exception as e:
        return my_inf


def _random_guiding(placedb, grid_num: int, grid_size: GridSize) -> Dict:
    """生成随机初始位置"""
    place_record = {}
    for node_id in placedb.node_info.keys():
        x = placedb.node_info[node_id]["x"]
        y = placedb.node_info[node_id]["y"]
        scaled_x, scaled_y = scale_macro_to_grid(x, y, grid_size)
        
        idx_x = random.randint(0, grid_num - 1)
        idx_y = random.randint(0, grid_num - 1)
        
        center_loc_x, center_loc_y = grid_cell_center(idx_x, idx_y, x, y, grid_size)
        
        place_record[node_id] = {
            "scaled_x": scaled_x, "scaled_y": scaled_y,
            "loc_x": idx_x, "loc_y": idx_y,
            "x": x, "y": y,
            "center_loc_x": center_loc_x, "center_loc_y": center_loc_y,
        }
    return place_record


def _greedy_placer_with_generator(
    placedb, grid_num: int, grid_size: GridSize,
    place_record: Dict, generator: OrderGenerator
) -> Tuple[Dict, float, List[str]]:
    """使用统一接口的贪心放置器"""
    from order_generator import create_context_from_placedb
    
    ctx = create_context_from_placedb(placedb, grid_num, grid_size)
    grid_size_x, grid_size_y = split_grid_size(grid_size)
    
    placed_macros = {}
    hpwl_info_for_each_net = {}
    hpwl = 0
    placement_order = []
    
    # 静态方法一次生成完整顺序
    if generator.is_static:
        full_order = generator.generate_order(ctx)
    else:
        full_order = None
    
    while ctx.remaining_macros:
        # 选择下一个macro
        if generator.is_static:
            node_id = None
            for nid in full_order:
                if nid in ctx.remaining_macros:
                    node_id = nid
                    break
        else:
            ctx.placed_macros = placed_macros
            ctx.hpwl_info = hpwl_info_for_each_net
            node_id = generator.select_next(ctx)
        
        if node_id is None:
            break
        
        ctx.remaining_macros.remove(node_id)
        placement_order.append(node_id)
        
        # 贪心放置逻辑
        x = placedb.node_info[node_id]["x"]
        y = placedb.node_info[node_id]["y"]
        scaled_x, scaled_y = scale_macro_to_grid(x, y, grid_size)
        
        position_mask = np.ones((grid_num, grid_num)) * my_inf
        position_mask[:grid_num - scaled_x + 1, :grid_num - scaled_y + 1] = 1
        
        for key1 in placed_macros.keys():
            bottom_left_x = max(0, placed_macros[key1]["loc_x"] - scaled_x + 1)
            bottom_left_y = max(0, placed_macros[key1]["loc_y"] - scaled_y + 1)
            top_right_x = min(grid_num, placed_macros[key1]["loc_x"] + placed_macros[key1]["scaled_x"])
            top_right_y = min(grid_num, placed_macros[key1]["loc_y"] + placed_macros[key1]["scaled_y"])
            position_mask[int(bottom_left_x):int(top_right_x), 
                         int(bottom_left_y):int(top_right_y)] = my_inf
        
        loc_x_ls = np.where(position_mask == 1)[0]
        if len(loc_x_ls) == 0:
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
        placed_macros[node_id] = {
            "scaled_x": scaled_x, "scaled_y": scaled_y,
            "loc_x": chosen_loc_x, "loc_y": chosen_loc_y,
            "x": x, "y": y,
            "center_loc_x": center_loc_x, "center_loc_y": center_loc_y,
        }
    
    return placed_macros, hpwl, placement_order


# ============================================================================
# 单策略评估（样本级并行）- 使用预生成布局
# ============================================================================

def evaluate_generator(
    generator_name: str,
    dataset: str,
    n_samples: int = 100,
    n_workers: int = None,
    is_custom: bool = False,
    custom_code: str = None,
    description: str = "",
    initial_layouts: List[Dict] = None,
    base_seed: int = 0
) -> EvaluationResult:
    """
    评估单个生成器（样本级并行，使用预生成的初始布局）
    
    Args:
        generator_name: 生成器名称
        dataset: 数据集名称
        n_samples: 采样数量
        n_workers: 并行进程数
        is_custom: 是否是自定义生成器
        custom_code: 自定义代码（如果is_custom=True）
        description: 描述
        initial_layouts: 预生成的初始布局列表（如果为None则自动加载/生成）
        base_seed: 基础随机种子（用于加载布局）
    
    Returns:
        EvaluationResult
    """
    if n_workers is None:
        n_workers = min(cpu_count(), 16)
    
    start_time = time.time()
    
    # 获取或创建预生成布局
    if initial_layouts is None:
        initial_layouts = get_or_create_layouts(dataset, n_samples, base_seed)
    
    # 确保布局数量足够
    if len(initial_layouts) < n_samples:
        print(f"⚠ 布局数量不足 ({len(initial_layouts)} < {n_samples})，重新生成...")
        initial_layouts = generate_initial_layouts(dataset, n_samples, base_seed=base_seed)
    
    # 获取生成器信息
    if is_custom:
        is_static = False  # 自定义生成器默认为动态
        gen_description = description
    else:
        try:
            gen = get_order_generator(generator_name)
            is_static = gen.is_static
            gen_description = gen.description
        except:
            is_static = True
            gen_description = description
    
    # 准备参数 - 包含预生成的布局
    args_list = [
        (i, generator_name, dataset, is_custom, custom_code, initial_layouts[i])
        for i in range(n_samples)
    ]
    
    # 并行评估
    with Pool(n_workers) as pool:
        hpwl_list = pool.map(_evaluate_single_sample, args_list)
    
    time_cost = time.time() - start_time
    
    # 过滤非法解
    valid_hpwl_list = [h for h in hpwl_list if h < my_inf * 0.9]
    valid_ratio = len(valid_hpwl_list) / len(hpwl_list) if hpwl_list else 0
    
    if len(valid_hpwl_list) == 0:
        return EvaluationResult(
            strategy=generator_name,
            description=gen_description,
            is_static=is_static,
            hpwl_list=hpwl_list,
            valid_hpwl_list=[],
            mean=float('inf'),
            std=0,
            min_val=float('inf'),
            max_val=float('inf'),
            median=float('inf'),
            q25=float('inf'),
            q75=float('inf'),
            valid_ratio=0,
            n_samples=n_samples,
            time_cost=time_cost,
            code=custom_code
        )
    
    valid_arr = np.array(valid_hpwl_list)
    
    return EvaluationResult(
        strategy=generator_name,
        description=gen_description,
        is_static=is_static,
        hpwl_list=hpwl_list,
        valid_hpwl_list=valid_hpwl_list,
        mean=np.mean(valid_arr),
        std=np.std(valid_arr),
        min_val=np.min(valid_arr),
        max_val=np.max(valid_arr),
        median=np.median(valid_arr),
        q25=np.percentile(valid_arr, 25),
        q75=np.percentile(valid_arr, 75),
        valid_ratio=valid_ratio,
        n_samples=n_samples,
        time_cost=time_cost,
        code=custom_code
    )


# ============================================================================
# 策略级并行Wrapper（用于ThreadPoolExecutor）
# ============================================================================

# 全局变量：存储共享的初始布局（用于多策略并行评估）
_SHARED_LAYOUTS: List[Dict] = []


def _evaluate_generator_wrapper(args) -> EvaluationResult:
    """评估生成器的wrapper函数（使用共享的初始布局）"""
    generator_name, dataset, n_samples, n_workers_per_strategy, is_custom, custom_code, description = args
    
    # 使用全局共享的初始布局
    global _SHARED_LAYOUTS
    
    return evaluate_generator(
        generator_name=generator_name,
        dataset=dataset,
        n_samples=n_samples,
        n_workers=n_workers_per_strategy,
        is_custom=is_custom,
        custom_code=custom_code,
        description=description,
        initial_layouts=_SHARED_LAYOUTS if _SHARED_LAYOUTS else None
    )


# ============================================================================
# 两层并行评估所有策略（使用共享初始布局）
# ============================================================================

def evaluate_all_generators_parallel(
    dataset: str,
    builtin_generators: List[str] = None,
    custom_generators: List[Dict] = None,
    n_samples: int = 100,
    n_workers: int = None,
    parallel_strategies: bool = True,
    base_seed: int = 0,
    initial_layouts: List[Dict] = None,
    verbose: bool = True
) -> List[EvaluationResult]:
    """
    两层并行评估所有生成器（所有策略共享相同的初始布局）
    
    Args:
        dataset: 数据集名称
        builtin_generators: 内置生成器名称列表
        custom_generators: 自定义生成器列表 [{"name": ..., "code": ..., "description": ...}, ...]
        n_samples: 每个策略的采样数量
        n_workers: 总并行进程数
        parallel_strategies: 是否策略级并行
        base_seed: 基础随机种子（用于生成初始布局）
        initial_layouts: 预生成的初始布局（如果提供则直接使用，否则自动生成）
        verbose: 是否输出详细信息
    
    Returns:
        所有策略的评估结果列表
    """
    global _SHARED_LAYOUTS
    
    if n_workers is None:
        n_workers = min(cpu_count(), 32)
    
    if builtin_generators is None:
        builtin_generators = []
    
    if custom_generators is None:
        custom_generators = []
    
    total_strategies = len(builtin_generators) + len(custom_generators)
    
    if total_strategies == 0:
        if verbose:
            print("没有要评估的策略！")
        return []
    
    if verbose:
        print(f"\n{'=' * 70}")
        print(f"评估 {total_strategies} 个策略 (samples={n_samples}, workers={n_workers})")
        print(f"{'=' * 70}")
    
    # ===================================================================
    # 使用传入的布局或自动生成
    # ===================================================================
    if initial_layouts is not None:
        _SHARED_LAYOUTS = initial_layouts
    else:
        _SHARED_LAYOUTS = get_or_create_layouts(dataset, n_samples, base_seed)
    
    if not parallel_strategies or total_strategies <= 1:
        # 串行模式（但样本级仍然并行）
        results = []
        
        for i, gen_name in enumerate(builtin_generators):
            result = evaluate_generator(
                gen_name, dataset, n_samples, n_workers,
                is_custom=False,
                initial_layouts=_SHARED_LAYOUTS
            )
            results.append(result)
            if verbose:
                print(f"  [{i+1}/{total_strategies}] {gen_name:<25} "
                      f"min={result.min_val:>10,.0f} mean={result.mean:>10,.0f} ({result.time_cost:.1f}s)")
        
        for j, custom in enumerate(custom_generators):
            result = evaluate_generator(
                custom['name'], dataset, n_samples, n_workers,
                is_custom=True, custom_code=custom['code'],
                description=custom.get('description', ''),
                initial_layouts=_SHARED_LAYOUTS
            )
            results.append(result)
            if verbose:
                print(f"  [{len(builtin_generators)+j+1}/{total_strategies}] {custom['name']:<25} "
                      f"min={result.min_val:>10,.0f} mean={result.mean:>10,.0f} ({result.time_cost:.1f}s)")
        
        return results
    
    # ===================================================================
    # 两层并行模式
    # ===================================================================
    n_parallel_strategies = min(total_strategies, max(2, n_workers // 4))
    n_workers_per_strategy = max(1, n_workers // n_parallel_strategies)
    
    print(f"\n模式: 两层并行")
    print(f"  第一层（策略级）: {n_parallel_strategies} 个并行")
    print(f"  第二层（样本级）: {n_workers_per_strategy} 进程/策略")
    print(f"{'=' * 70}")
    
    results = []
    start_time = time.time()
    
    # 准备任务
    tasks = []
    
    for gen_name in builtin_generators:
        tasks.append((gen_name, dataset, n_samples, n_workers_per_strategy, False, None, ""))
    
    for custom in custom_generators:
        tasks.append((
            custom['name'], dataset, n_samples, n_workers_per_strategy,
            True, custom['code'], custom.get('description', '')
        ))
    
    # ThreadPoolExecutor进行策略级并行
    with ThreadPoolExecutor(max_workers=n_parallel_strategies) as executor:
        futures = {
            executor.submit(_evaluate_generator_wrapper, task): task[0]
            for task in tasks
        }
        
        completed = 0
        for future in as_completed(futures):
            gen_name = futures[future]
            completed += 1
            try:
                result = future.result()
                results.append(result)
                if verbose:
                    print(f"  [{completed}/{total_strategies}] {gen_name:<25} "
                          f"min={result.min_val:>10,.0f} mean={result.mean:>10,.0f} ({result.time_cost:.1f}s)")
            except Exception as e:
                if verbose:
                    print(f"  [{completed}/{total_strategies}] {gen_name}: 失败 - {e}")
    
    total_time = time.time() - start_time
    
    if verbose:
        print(f"{'=' * 70}")
        print(f"✓ 完成! 总耗时: {total_time:.1f}s, 策略数: {len(results)}")
    
    return results


# ============================================================================
# 评估所有内置策略
# ============================================================================

def evaluate_all_builtin(dataset: str, n_samples: int = 50, n_workers: int = None, base_seed: int = 0) -> List[EvaluationResult]:
    """评估所有内置策略（共享初始布局）"""
    all_generators = OrderGeneratorRegistry.list_all()
    
    return evaluate_all_generators_parallel(
        dataset=dataset,
        builtin_generators=all_generators,
        custom_generators=[],
        n_samples=n_samples,
        n_workers=n_workers,
        parallel_strategies=True,
        base_seed=base_seed
    )


# ============================================================================
# 潜力得分计算
# ============================================================================

def compute_potential_score(result: EvaluationResult, min_valid_ratio: float = 0.5) -> float:
    """计算策略的潜力得分（越小越好）"""
    if result.valid_ratio < min_valid_ratio:
        return float('inf')
    
    score = (
        0.5 * result.min_val +
        0.3 * result.mean +
        0.1 * result.std +
        0.1 * result.q25
    )
    
    if result.valid_ratio < 0.9:
        score *= (1 + (0.9 - result.valid_ratio))
    
    return score


def print_summary(results: List[EvaluationResult], min_valid_ratio: float = 0.5):
    """打印评估结果摘要"""
    print("\n" + "=" * 100)
    print("评估结果摘要")
    print("=" * 100)
    
    # 计算潜力得分并排序
    scored_results = []
    for r in results:
        score = compute_potential_score(r, min_valid_ratio)
        scored_results.append((r, score))
    
    scored_results.sort(key=lambda x: x[1])
    
    print(f"\n{'策略':<30} {'类型':<6} {'均值':>12} {'标准差':>10} {'最小值':>12} "
          f"{'有效率':>8} {'潜力得分':>12} {'耗时':>8}")
    print("-" * 120)
    
    best_score = scored_results[0][1] if scored_results[0][1] < float('inf') else 1
    
    for r, score in scored_results:
        type_str = "静态" if r.is_static else "动态"
        
        if r.valid_ratio < min_valid_ratio:
            status = "❌"
        elif score == scored_results[0][1]:
            status = "★"
        else:
            gap = (score / best_score - 1) * 100 if best_score > 0 else 0
            status = f"+{gap:.1f}%"
        
        print(f"{r.strategy:<30} {type_str:<6} {r.mean:>12,.0f} {r.std:>10,.0f} "
              f"{r.min_val:>12,.0f} {r.valid_ratio:>7.1%} {score:>12,.0f} "
              f"{r.time_cost:>7.1f}s {status}")
    
    print("-" * 120)
    
    # Top 3 推荐
    valid_scored = [(r, s) for r, s in scored_results if s < float('inf')]
    if valid_scored:
        print("\n【Top 3 推荐】")
        for i, (r, s) in enumerate(valid_scored[:3]):
            print(f"  {i+1}. {r.strategy}: min={r.min_val:,.0f}, mean={r.mean:,.0f}")


# ============================================================================
# 主函数
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='统一高并行评估器（共享初始布局）')
    parser.add_argument('--dataset', type=str, default='adaptec1',
                        help='数据集名称')
    parser.add_argument('--n_samples', type=int, default=100,
                        help='每个策略的采样数量')
    parser.add_argument('--n_workers', type=int, default=None,
                        help='并行进程数（默认自动）')
    parser.add_argument('--base_seed', type=int, default=0,
                        help='基础随机种子（用于生成初始布局）')
    parser.add_argument('--generators', nargs='+', default=None,
                        help='要评估的生成器列表，默认评估全部')
    parser.add_argument('--generate_layouts', action='store_true',
                        help='仅生成初始布局（不评估）')
    add_path_arguments(parser)
    args = parser.parse_args()
    configure_paths(args)
    
    if args.generate_layouts:
        # 仅生成初始布局
        layouts = generate_initial_layouts(
            args.dataset, 
            args.n_samples, 
            base_seed=args.base_seed
        )
        print(f"\n生成完成！共 {len(layouts)} 个初始布局")
    elif args.generators is None:
        # 评估所有内置策略（共享初始布局）
        results = evaluate_all_builtin(
            args.dataset, 
            args.n_samples, 
            args.n_workers,
            args.base_seed
        )
        print_summary(results)
    else:
        # 评估指定策略（共享初始布局）
        results = evaluate_all_generators_parallel(
            dataset=args.dataset,
            builtin_generators=args.generators,
            n_samples=args.n_samples,
            n_workers=args.n_workers,
            base_seed=args.base_seed
        )
        print_summary(results)
