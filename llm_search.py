"""
============================================================================
LLM搜索框架 - 自动生成和评估排序策略 (LLM Search Framework)
============================================================================

用于通过LLM自动生成、评估和优化macro放置顺序策略

工作流程:
1. 提供策略模板和约束给LLM
2. LLM生成compute_priority函数代码
3. 自动验证代码正确性
4. 使用高并行评估器在benchmark上快速评估
5. 保留优秀策略，迭代优化

作者: Mo
日期: 2026.01
============================================================================
"""

from paths import add_path_arguments, configure_paths

import json
import time
import traceback
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, field
import random
import numpy as np

from order_generator import (
    PlacementContext,
    OrderGenerator,
    CustomOrderGenerator,
    OrderGeneratorRegistry,
    create_custom_generator
)

# 使用新的高并行评估器
from evaluate_unified import (
    evaluate_generator,
    evaluate_all_generators_parallel,
    EvaluationResult,
    compute_potential_score,
    print_summary,
    get_or_create_layouts,
    generate_initial_layouts
)

from place_db import PlaceDB
from common import grid_setting, my_inf
from utils import _compute_macro_features


# ============================================================================
# LLM Prompt 模板
# ============================================================================

SYSTEM_PROMPT = """You are an expert in VLSI placement optimization. Your task is to design creative and effective macro placement ordering strategies.

## Context
In macro placement, the ORDER in which macros are placed significantly affects the final HPWL (Half-Perimeter Wire Length). We use a greedy placer that places one macro at a time, choosing the location that minimizes incremental HPWL.

## Your Task
Generate a Python function `compute_priority(node_id, ctx)` that computes a priority score for each unplaced macro. The macro with the LOWEST score will be placed next.

## Available APIs

### ctx: PlacementContext
- `ctx.get_node_attr(node_id, 'area', default=0)` - Get macro area
- `ctx.get_node_attr(node_id, 'degree', default=0)` - Get connectivity degree (number of connected nets)
- `ctx.get_node_attr(node_id, 'x', default=0)` - Get macro width
- `ctx.get_node_attr(node_id, 'y', default=0)` - Get macro height
- `ctx.placed_macros` - Dict of already placed macros {node_id: {loc_x, loc_y, center_loc_x, center_loc_y, ...}}
- `ctx.remaining_macros` - Set of unplaced macro IDs
- `ctx.get_shared_nets(node_a, node_b)` - Get list of nets shared by two macros
- `ctx.node_nets.get(node_id, [])` - Get list of nets connected to a macro
- `ctx.hpwl_info` - Dict of current bounding boxes for each net {net_id: {x_min, x_max, y_min, y_max}}
- `ctx.grid_num` - Number of grid cells
- `ctx.grid_size` - Size of each grid cell, either a scalar or `(x_step, y_step)`

### Available imports
- math (for math.sqrt, math.log, etc.)
- np (numpy, for np.mean, np.sum, etc.)

## Example Strategies

1. Area-first (largest first):
```python
def compute_priority(node_id, ctx):
    return -ctx.get_node_attr(node_id, 'area', 0)
```

2. Degree-first with connectivity bonus:
```python
def compute_priority(node_id, ctx):
    degree = ctx.get_node_attr(node_id, 'degree', 0)
    connectivity = 0
    if ctx.placed_macros:
        for pid in ctx.placed_macros:
            connectivity += len(ctx.get_shared_nets(node_id, pid))
    return -(degree * 10 + connectivity * 5)
```

3. Spring potential model:
```python
def compute_priority(node_id, ctx):
    if not ctx.placed_macros:
        return -ctx.get_node_attr(node_id, 'degree', 0) * 100
    
    potential = 0
    for placed_id in ctx.placed_macros:
        shared = len(ctx.get_shared_nets(node_id, placed_id))
        if shared > 0:
            potential -= shared * 10
    return potential
```

## Requirements
- Return a single float value (lower = higher priority to place)
- Handle edge case when ctx.placed_macros is empty
- Be creative! Try combining multiple factors
- Consider both static properties (area, degree) and dynamic context (placed macros, connectivity)
"""

USER_PROMPT_TEMPLATE = """Generate a NEW and CREATIVE macro placement ordering strategy.

Previous best strategies and their performance:
{previous_results}

Requirements:
1. Must be DIFFERENT from previous strategies
2. Should potentially improve upon the best result
3. Consider novel combinations of factors

Respond with ONLY the Python code for compute_priority function, no explanation needed.
Format:
```python
def compute_priority(node_id, ctx):
    # Your code here
    return score
```
"""


# ============================================================================
# 策略评估器（使用高并行评估）
# ============================================================================

@dataclass
class StrategyResult:
    """策略评估结果"""
    name: str
    code: str
    description: str
    mean_hpwl: float
    min_hpwl: float
    std_hpwl: float
    valid_ratio: float
    eval_time: float
    error: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "code": self.code,
            "description": self.description,
            "mean_hpwl": self.mean_hpwl,
            "min_hpwl": self.min_hpwl,
            "std_hpwl": self.std_hpwl,
            "valid_ratio": self.valid_ratio,
            "eval_time": self.eval_time,
            "error": self.error
        }


class StrategyEvaluator:
    """策略快速评估器（使用高并行 + 共享初始布局）"""
    
    def __init__(self, dataset: str, n_samples: int = 100, n_workers: int = None, 
                 base_seed: int = 0, initial_layouts: List = None):
        self.dataset = dataset
        self.n_samples = n_samples
        self.n_workers = n_workers
        self.base_seed = base_seed
        
        # 预生成/加载共享的初始布局
        if initial_layouts is not None:
            self.initial_layouts = initial_layouts
        else:
            self.initial_layouts = get_or_create_layouts(dataset, n_samples, base_seed)
        
        # 只加载一次用于验证
        self.placedb = PlaceDB(dataset)
        _compute_macro_features(self.placedb)
        
        self.grid_num = grid_setting[dataset]["grid_num"]
        self.grid_size = grid_setting[dataset]["grid_size"]
    
    def validate_code(self, code: str) -> Optional[str]:
        """
        验证代码是否有语法错误
        
        Returns:
            None if valid, error message otherwise
        """
        try:
            # 构建完整的函数代码再编译（因为代码体包含return语句）
            func_code = f"""
def _test_fn(node_id, ctx):
{chr(10).join('    ' + line for line in code.strip().split(chr(10)))}
"""
            compile(func_code, '<string>', 'exec')
            
            # 尝试创建生成器
            test_gen = create_custom_generator("_test", "test", code)
            
            # 简单测试：创建一个上下文并调用
            from order_generator import create_context_from_placedb
            ctx = create_context_from_placedb(
                self.placedb, self.grid_num, self.grid_size
            )
            
            # 尝试选择第一个macro
            test_node = list(ctx.remaining_macros)[0]
            priority = test_gen.compute_priority(test_node, ctx)
            
            if not isinstance(priority, (int, float)):
                return f"compute_priority should return a number, got {type(priority)}"
            
            return None
        except Exception as e:
            return str(e)
    
    def evaluate(self, name: str, code: str, description: str = "") -> StrategyResult:
        """使用高并行评估器评估一个策略（使用共享的初始布局）"""
        
        # 验证代码
        error = self.validate_code(code)
        if error:
            return StrategyResult(
                name=name, code=code, description=description,
                mean_hpwl=float('inf'), min_hpwl=float('inf'),
                std_hpwl=0, valid_ratio=0, eval_time=0, error=error
            )
        
        # 使用高并行评估器（传入共享的初始布局）
        try:
            eval_result = evaluate_generator(
                generator_name=name,
                dataset=self.dataset,
                n_samples=self.n_samples,
                n_workers=self.n_workers,
                is_custom=True,
                custom_code=code,
                description=description,
                initial_layouts=self.initial_layouts  # 使用共享布局
            )
            
            return StrategyResult(
                name=name,
                code=code,
                description=description,
                mean_hpwl=eval_result.mean,
                min_hpwl=eval_result.min_val,
                std_hpwl=eval_result.std,
                valid_ratio=eval_result.valid_ratio,
                eval_time=eval_result.time_cost
            )
        except Exception as e:
            return StrategyResult(
                name=name, code=code, description=description,
                mean_hpwl=float('inf'), min_hpwl=float('inf'),
                std_hpwl=0, valid_ratio=0, eval_time=0, error=str(e)
            )


# ============================================================================
# LLM 搜索管理器
# ============================================================================

class LLMSearchManager:
    """LLM策略搜索管理器（使用高并行评估 + 共享初始布局）"""
    
    def __init__(self, dataset: str, n_samples: int = 100, n_workers: int = None, 
                 base_seed: int = 0):
        self.dataset = dataset
        self.n_samples = n_samples
        self.n_workers = n_workers
        self.base_seed = base_seed
        
        # 预生成共享的初始布局（所有策略使用相同条件评估）
        print(f">>> 准备共享初始布局 (n={n_samples}, seed={base_seed})...")
        self.initial_layouts = get_or_create_layouts(dataset, n_samples, base_seed)
        print(f">>> ✓ 共享布局就绪")
        
        # 创建评估器（传入共享布局）
        self.evaluator = StrategyEvaluator(
            dataset, n_samples, n_workers, base_seed,
            initial_layouts=self.initial_layouts
        )
        
        self.results: List[StrategyResult] = []
        self.best_result: Optional[StrategyResult] = None
    
    def get_prompt(self) -> str:
        """生成LLM提示"""
        if not self.results:
            previous = "No previous strategies yet."
        else:
            # 按min_hpwl排序，取top 5
            sorted_results = sorted(self.results, key=lambda x: x.min_hpwl)[:5]
            previous = "\n".join([
                f"- {r.name}: min_hpwl={r.min_hpwl:.0f}, mean={r.mean_hpwl:.0f}"
                for r in sorted_results
            ])
        
        return USER_PROMPT_TEMPLATE.format(previous_results=previous)
    
    def parse_llm_response(self, response: str) -> Optional[str]:
        """从LLM响应中提取代码"""
        # 尝试提取```python ... ```块
        import re
        
        pattern = r'```python\s*\ndef compute_priority\(node_id,\s*ctx\):(.*?)```'
        match = re.search(pattern, response, re.DOTALL)
        
        if match:
            code_body = match.group(1)
            return code_body.strip()
        
        # 尝试直接提取def语句
        pattern2 = r'def compute_priority\(node_id,\s*ctx\):(.*?)(?=\ndef |\Z)'
        match2 = re.search(pattern2, response, re.DOTALL)
        
        if match2:
            return match2.group(1).strip()
        
        return None
    
    def add_and_evaluate(self, name: str, code: str, description: str = "") -> StrategyResult:
        """添加并评估一个策略（使用高并行评估）"""
        result = self.evaluator.evaluate(name, code, description)
        self.results.append(result)
        
        if result.error is None:
            if self.best_result is None or result.min_hpwl < self.best_result.min_hpwl:
                self.best_result = result
                print(f"  ★ New best: {name} (min_hpwl={result.min_hpwl:.0f})")
        
        return result
    
    def evaluate_builtin_strategies(self, parallel: bool = True):
        """评估所有内置策略作为baseline（使用共享初始布局）"""
        all_generators = OrderGeneratorRegistry.list_all()
        print(f"\n>>> 评估 {len(all_generators)} 个内置策略...")
        
        if parallel:
            # 使用高并行评估器（传入已有的共享布局，避免重复生成）
            eval_results = evaluate_all_generators_parallel(
                dataset=self.dataset,
                builtin_generators=all_generators,
                custom_generators=[],
                n_samples=self.n_samples,
                n_workers=self.n_workers,
                parallel_strategies=True,
                base_seed=self.base_seed,
                initial_layouts=self.initial_layouts,  # 直接传入已有布局
                verbose=True
            )
            
            # 转换为StrategyResult格式
            for er in eval_results:
                result = StrategyResult(
                    name=er.strategy,
                    code=f"# Built-in: {er.strategy}",
                    description=er.description,
                    mean_hpwl=er.mean,
                    min_hpwl=er.min_val,
                    std_hpwl=er.std,
                    valid_ratio=er.valid_ratio,
                    eval_time=er.time_cost
                )
                self.results.append(result)
                
                if self.best_result is None or result.min_hpwl < self.best_result.min_hpwl:
                    self.best_result = result
        else:
            # 串行模式（也使用共享布局）
            for gen_name in all_generators:
                try:
                    eval_result = evaluate_generator(
                        generator_name=gen_name,
                        dataset=self.dataset,
                        n_samples=self.n_samples,
                        n_workers=self.n_workers,
                        is_custom=False,
                        initial_layouts=self.initial_layouts  # 共享布局
                    )
                    
                    result = StrategyResult(
                        name=gen_name,
                        code=f"# Built-in: {gen_name}",
                        description=eval_result.description,
                        mean_hpwl=eval_result.mean,
                        min_hpwl=eval_result.min_val,
                        std_hpwl=eval_result.std,
                        valid_ratio=eval_result.valid_ratio,
                        eval_time=eval_result.time_cost
                    )
                    
                    self.results.append(result)
                    
                    if self.best_result is None or result.min_hpwl < self.best_result.min_hpwl:
                        self.best_result = result
                    
                    print(f"  {gen_name:<25} min={result.min_hpwl:>10,.0f} mean={result.mean_hpwl:>10,.0f}")
                    
                except Exception as e:
                    print(f"  {gen_name:<25} Error: {e}")
    
    def run_search(self, 
                   llm_generate_fn: Callable[[str, str], str],
                   n_iterations: int = 10,
                   evaluate_builtins: bool = True) -> List[StrategyResult]:
        """
        运行LLM搜索
        
        Args:
            llm_generate_fn: LLM生成函数 (system_prompt, user_prompt) -> response
            n_iterations: 搜索迭代次数
            evaluate_builtins: 是否先评估内置策略
        
        Returns:
            所有评估结果
        """
        if evaluate_builtins:
            self.evaluate_builtin_strategies(parallel=True)
        
        print("\n" + "=" * 60)
        print(f"Starting LLM search ({n_iterations} iterations)...")
        print("=" * 60)
        
        for i in range(n_iterations):
            print(f"\n--- Iteration {i+1}/{n_iterations} ---")
            
            # 生成提示
            user_prompt = self.get_prompt()
            
            # 调用LLM
            try:
                response = llm_generate_fn(SYSTEM_PROMPT, user_prompt)
            except Exception as e:
                print(f"  LLM error: {e}")
                continue
            
            # 解析代码
            code = self.parse_llm_response(response)
            if code is None:
                print(f"  Failed to parse code from LLM response")
                continue
            
            # 评估（使用高并行）
            name = f"llm_gen_{i+1}"
            result = self.add_and_evaluate(name, code, f"LLM generated iteration {i+1}")
            
            if result.error:
                print(f"  {name}: Error - {result.error[:50]}...")
            else:
                print(f"  {name}: min={result.min_hpwl:.0f}, mean={result.mean_hpwl:.0f}, "
                      f"valid={result.valid_ratio:.1%}")
        
        return self.results
    
    def get_best_strategies(self, top_k: int = 5) -> List[StrategyResult]:
        """获取最佳策略"""
        valid_results = [r for r in self.results if r.error is None and r.min_hpwl < float('inf')]
        return sorted(valid_results, key=lambda x: x.min_hpwl)[:top_k]
    
    def save_results(self, filepath: str):
        """保存结果到JSON"""
        data = {
            "dataset": self.dataset,
            "n_samples": self.evaluator.n_samples,
            "best": self.best_result.to_dict() if self.best_result else None,
            "all_results": [r.to_dict() for r in self.results]
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Results saved to {filepath}")
    
    def load_results(self, filepath: str):
        """从JSON加载结果"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        for r_dict in data.get("all_results", []):
            result = StrategyResult(**r_dict)
            self.results.append(result)
            
            if result.error is None:
                if self.best_result is None or result.min_hpwl < self.best_result.min_hpwl:
                    self.best_result = result


# ============================================================================
# 示例：手动添加策略
# ============================================================================

EXAMPLE_STRATEGIES = [
    {
        "name": "weighted_connectivity",
        "description": "Weighted connectivity with progress-based adaptation",
        "code": """
degree = ctx.get_node_attr(node_id, 'degree', 0)
area = ctx.get_node_attr(node_id, 'area', 0)

if not ctx.placed_macros:
    return -(degree * area)

connectivity = 0
for pid in ctx.placed_macros:
    shared = len(ctx.get_shared_nets(node_id, pid))
    connectivity += shared

progress = len(ctx.placed_macros) / (len(ctx.placed_macros) + len(ctx.remaining_macros))
weight = 0.3 + 0.7 * progress

return -(degree * (1 - weight) + connectivity * weight * 10)
"""
    },
    {
        "name": "bbox_expansion",
        "description": "Minimize bounding box expansion",
        "code": """
if not ctx.placed_macros:
    return -ctx.get_node_attr(node_id, 'degree', 0) * 100

expansion_penalty = 0
for net_id in ctx.node_nets.get(node_id, []):
    if net_id in ctx.hpwl_info:
        bbox = ctx.hpwl_info[net_id]
        current_size = (bbox['x_max'] - bbox['x_min']) + (bbox['y_max'] - bbox['y_min'])
        expansion_penalty -= current_size * 0.01
    else:
        expansion_penalty -= 50

return expansion_penalty - ctx.get_node_attr(node_id, 'degree', 0) * 5
"""
    },
    {
        "name": "cluster_aware",
        "description": "Cluster-aware placement with centroid tracking",
        "code": """
if not ctx.placed_macros:
    return -(ctx.get_node_attr(node_id, 'degree', 0) * ctx.get_node_attr(node_id, 'area', 0))

# Compute weighted centroid
cx, cy, total_w = 0, 0, 0
for pid in ctx.placed_macros:
    shared = len(ctx.get_shared_nets(node_id, pid))
    if shared > 0:
        pos = ctx.placed_macros[pid]
        cx += pos.get('center_loc_x', 0) * shared
        cy += pos.get('center_loc_y', 0) * shared
        total_w += shared

if total_w == 0:
    return -(ctx.get_node_attr(node_id, 'degree', 0) * 10)

# Prefer macros that are strongly connected to the cluster
return -(total_w * 10 + ctx.get_node_attr(node_id, 'degree', 0) * 5)
"""
    }
]


def demo_manual_search(dataset: str = "adaptec1", n_workers: int = 8, base_seed: int = 0):
    """演示手动添加策略并评估（使用共享初始布局）"""
    print("=" * 70)
    print(f"LLM Strategy Search Demo")
    print(f"Dataset: {dataset} | Workers: {n_workers} | Seed: {base_seed}")
    print("=" * 70)
    
    import time
    start_time = time.time()
    
    # 创建管理器（会预生成共享的初始布局）
    manager = LLMSearchManager(
        dataset, n_samples=100, n_workers=n_workers, base_seed=base_seed
    )
    
    # 评估内置策略（所有策略使用相同的初始布局）
    manager.evaluate_builtin_strategies()
    builtin_time = time.time() - start_time
    
    # 添加示例策略（也使用相同的初始布局）
    print(f"\n>>> 评估 {len(EXAMPLE_STRATEGIES)} 个自定义策略...")
    
    custom_start = time.time()
    for i, strategy in enumerate(EXAMPLE_STRATEGIES):
        result = manager.add_and_evaluate(
            strategy["name"],
            strategy["code"],
            strategy["description"]
        )
        
        if result.error:
            print(f"  [{i+1}/{len(EXAMPLE_STRATEGIES)}] {strategy['name']:<25} Error: {result.error[:30]}...")
        else:
            print(f"  [{i+1}/{len(EXAMPLE_STRATEGIES)}] {strategy['name']:<25} "
                  f"min={result.min_hpwl:>10,.0f} mean={result.mean_hpwl:>10,.0f}")
    
    custom_time = time.time() - custom_start
    
    # 输出排名
    print("\n" + "=" * 70)
    print("Top 10 Strategies (sorted by min HPWL):")
    print("=" * 70)
    
    for i, r in enumerate(manager.get_best_strategies(10)):
        category = "[B]" if r.name not in [s["name"] for s in EXAMPLE_STRATEGIES] else "[C]"
        print(f"{i+1:2d}. {r.name:<25} min={r.min_hpwl:>10,.0f} mean={r.mean_hpwl:>10,.0f} {category}")
    
    # 统计
    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"✓ 完成! 总耗时: {total_time:.1f}s | 策略数: {len(manager.results)} | "
          f"平均: {total_time / len(manager.results):.2f}s/策略")
    print("=" * 70)
    
    # 保存结果
    manager.save_results(f"llm_search_results_{dataset}.json")
    
    return manager


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='LLM策略搜索（共享初始布局）')
    parser.add_argument('--dataset', type=str, default='adaptec1',
                        help='数据集名称')
    parser.add_argument('--n_samples', type=int, default=100,
                        help='每个策略的采样数量')
    parser.add_argument('--n_workers', type=int, default=8,
                        help='并行工作进程数')
    parser.add_argument('--base_seed', type=int, default=0,
                        help='基础随机种子（用于生成初始布局）')
    parser.add_argument('--demo', action='store_true', 
                        help='运行演示（评估内置+示例策略）')
    add_path_arguments(parser)
    args = parser.parse_args()
    configure_paths(args)
    
    if args.demo:
        demo_manual_search(args.dataset, args.n_workers, args.base_seed)
    else:
        print("Use --demo to run the demonstration")
        print("\nTo use with LLM API, integrate like:")
        print("""
from llm_search import LLMSearchManager, SYSTEM_PROMPT

def my_llm_fn(system_prompt, user_prompt):
    # Call your LLM API here
    response = call_openai(system_prompt, user_prompt)
    return response

# Create manager with shared initial layouts
# All strategies will be evaluated on the SAME initial conditions
manager = LLMSearchManager("adaptec1", n_samples=100, n_workers=8, base_seed=42)

# Evaluate built-in strategies (using shared layouts)
manager.evaluate_builtin_strategies()

# Run LLM search (new strategies also use the same layouts)
results = manager.run_search(my_llm_fn, n_iterations=20)
manager.save_results("results.json")

# Get best strategies
for r in manager.get_best_strategies(10):
    print(f"{r.name}: min={r.min_hpwl:.0f}, mean={r.mean_hpwl:.0f}")
""")
