"""
============================================================================
进化搜索框架 - 排序方法的种群进化 (Evolutionary Search Framework)
============================================================================

将排序方法搜索视为种群进化过程：
1. 每个排序方法作为种群个体
2. 评估后保存到本地JSON文件
3. 选择Top-K输入LLM生成新个体
4. 迭代进化
5. 最终并行运行EA优化

作者: Mo
日期: 2026.01
============================================================================
"""

from paths import add_path_arguments, configure_paths

import os
import json
import time
import random
import signal
import argparse
import numpy as np
from typing import List, Dict, Optional, Callable, Tuple
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
from multiprocessing import Pool, cpu_count, Process, Queue

from order_generator import (
    OrderGeneratorRegistry,
    create_custom_generator
)
from evaluate_unified import (
    evaluate_generator,
    evaluate_all_generators_parallel,
    get_or_create_layouts,
    EvaluationResult
)
from EA_unified import run_ea_unified, run_experiment_with_custom_generator


# ============================================================================
# 超时评估辅助函数（必须在模块级别定义以支持multiprocessing）
# ============================================================================

def _evaluate_with_timeout_wrapper(
    is_builtin: bool,
    name: str,
    code: str,
    description: str,
    dataset: str,
    n_samples: int,
    n_workers: int,
    initial_layouts: list
) -> dict:
    """
    在子进程中运行评估的包装函数
    
    返回字典格式的结果以便于序列化
    """
    from evaluate_unified import evaluate_generator
    
    try:
        if is_builtin:
            result = evaluate_generator(
                name,
                dataset,
                n_samples=n_samples,
                n_workers=n_workers,
                is_custom=False,
                initial_layouts=initial_layouts
            )
        else:
            result = evaluate_generator(
                name,
                dataset,
                n_samples=n_samples,
                n_workers=n_workers,
                is_custom=True,
                custom_code=code,
                description=description,
                initial_layouts=initial_layouts
            )
        
        return {
            'mean': result.mean,
            'min_val': result.min_val,
            'std': result.std,
            'valid_ratio': result.valid_ratio,
            'time_cost': result.time_cost
        }
    except Exception as e:
        return {
            'mean': float('inf'),
            'min_val': float('inf'),
            'std': 0,
            'valid_ratio': 0.0,
            'time_cost': 0,
            'error': str(e)
        }


# ============================================================================
# 数据结构
# ============================================================================

@dataclass
class Individual:
    """种群个体 - 一个排序策略"""
    name: str
    code: str
    description: str
    is_builtin: bool
    generation: int  # 第几代
    
    # 评估结果
    mean_hpwl: float = float('inf')
    min_hpwl: float = float('inf')
    std_hpwl: float = 0.0
    valid_ratio: float = 0.0
    eval_time: float = 0.0
    
    # EA优化结果（可选）
    ea_best_hpwl: Optional[float] = None
    ea_time: Optional[float] = None
    
    def fitness(self) -> float:
        """适应度（越小越好）"""
        if self.valid_ratio < 0.5:
            return float('inf')
        return self.min_hpwl
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, d: Dict) -> 'Individual':
        return cls(**d)


@dataclass
class Population:
    """种群"""
    dataset: str
    individuals: List[Individual]
    generation: int = 0
    base_seed: int = 0
    
    def add(self, individual: Individual):
        """添加个体（避免重复）"""
        existing_names = {ind.name for ind in self.individuals}
        if individual.name not in existing_names:
            self.individuals.append(individual)
    
    def get_top_k(self, k: int = 5) -> List[Individual]:
        """获取适应度最好的k个个体"""
        valid = [ind for ind in self.individuals if ind.valid_ratio >= 0.5]
        valid.sort(key=lambda x: x.fitness())
        return valid[:k]
    
    def get_best(self) -> Optional[Individual]:
        """获取最佳个体"""
        top = self.get_top_k(1)
        return top[0] if top else None
    
    def save(self, filepath: str):
        """保存种群到JSON文件"""
        data = {
            "dataset": self.dataset,
            "generation": self.generation,
            "base_seed": self.base_seed,
            "n_individuals": len(self.individuals),
            "individuals": [ind.to_dict() for ind in self.individuals]
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"✓ 种群已保存到: {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'Population':
        """从JSON文件加载种群"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        individuals = [Individual.from_dict(d) for d in data["individuals"]]
        pop = cls(
            dataset=data["dataset"],
            individuals=individuals,
            generation=data["generation"],
            base_seed=data.get("base_seed", 0)
        )
        print(f"✓ 已加载种群: {len(individuals)} 个个体, 第 {pop.generation} 代")
        return pop


# ============================================================================
# LLM Prompt 模板
# ============================================================================

EVOLUTION_SYSTEM_PROMPT = """You are an expert in VLSI macro placement optimization. Your task is to evolve and improve macro placement ordering strategies through creative mutations and combinations.

## Background
In macro placement, the ORDER in which macros are placed significantly affects the final HPWL (Half-Perimeter Wire Length). We use a greedy placer that places one macro at a time.

## Strategy Types
There are TWO types of ordering strategies:

### 1. Static Strategy (is_static = True)
- Generates a complete ordering at once based on macro attributes
- Implements `generate_order(self, ctx)` method that returns a sorted list of node IDs
- Example: Sort all macros by area, degree, or combined metrics

### 2. Dynamic Strategy (is_static = False)  
- Selects the next macro to place based on current placement state
- Implements `compute_priority(self, node_id, ctx)` and `select_next(self, ctx)` methods
- Can adapt to placement progress (e.g., connectivity to already placed macros)

## Available APIs

### ctx: PlacementContext
- `ctx.get_node_attr(node_id, 'area', default=0)` - Get macro area
- `ctx.get_node_attr(node_id, 'degree', default=0)` - Get connectivity degree  
- `ctx.get_node_attr(node_id, 'x', default=0)` - Get macro width
- `ctx.get_node_attr(node_id, 'y', default=0)` - Get macro height
- `ctx.node_info` - Dict of all macro info {node_id: {area, degree, x, y, ...}}
- `ctx.remaining_macros` - Set of unplaced macro IDs
- `ctx.placed_macros` - Dict of placed macros {node_id: {loc_x, loc_y, center_loc_x, center_loc_y, ...}}
- `ctx.get_shared_nets(node_a, node_b)` - Get list of shared nets between two macros
- `ctx.node_nets.get(node_id, [])` - Get list of nets connected to a macro
- `ctx.net_info` - Dict of net info {net_id: {nodes: {...}}}
- `ctx.hpwl_info` - Current bounding boxes for each net
- `ctx.grid_num`, `ctx.grid_size` - Grid parameters (`grid_size` can be scalar or `(x_step, y_step)`)

### Base Classes
- Static strategies inherit from `OrderGenerator`
- Dynamic strategies inherit from `DynamicOrderGenerator`

### Available imports
- math (math.sqrt, math.log, math.exp, math.ceil, etc.)
- random
- numpy as np

## Requirements
- Return a COMPLETE class definition
- For static: set `is_static = True` and implement `generate_order()`
- For dynamic: set `is_static = False` and implement `compute_priority()` + `select_next()`
- Use <CODE_SNIPPET></CODE_SNIPPET> to wrap the class code
- Be creative and try novel combinations!
"""

EVOLUTION_USER_PROMPT = """Based on the evaluation results for dataset '{dataset}', here are the TOP {top_k} performing strategies:

{top_strategies}

The BEST strategy achieved min_hpwl={best_min:.0f}, mean_hpwl={best_mean:.0f}

Your task: Generate a NEW strategy class that could potentially outperform these.
Consider:
1. What made the best strategies successful?
2. Are there unexplored combinations of factors?
3. Could dynamic adaptation (based on placement progress) help?
4. Would a static or dynamic approach work better?

Respond with a COMPLETE Python class definition:

For STATIC strategy:
```
<CODE_SNIPPET>
class NewStrategy(OrderGenerator):
    name = "new_strategy"
    description = "Description of your strategy"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        # Your sorting logic here
        return sorted(nodes, key=lambda x: your_key_function(x), reverse=True)
</CODE_SNIPPET>
```

For DYNAMIC strategy:
```
<CODE_SNIPPET>
class NewStrategy(DynamicOrderGenerator):
    name = "new_strategy"
    description = "Description of your strategy"
    is_static = False
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        # Your priority logic here (lower = higher priority)
        return score
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))
</CODE_SNIPPET>
```
"""

# 消融实验用 Prompt - 不包含历史策略信息
EVOLUTION_USER_PROMPT_ABLATION = """Your task is to design a macro placement ordering strategy for dataset '{dataset}'.

The goal is to minimize HPWL (Half-Perimeter Wire Length) by determining the optimal order to place macros.

You should create a strategy class that determines how to order macros for placement.
Consider factors like:
1. Macro attributes: area, degree (connectivity), width, height
2. Static vs dynamic approaches
3. Connectivity patterns between macros
4. Placement progress adaptation

Respond with a COMPLETE Python class definition:

For STATIC strategy:
```
<CODE_SNIPPET>
class NewStrategy(OrderGenerator):
    name = "new_strategy"
    description = "Description of your strategy"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        # Your sorting logic here
        return sorted(nodes, key=lambda x: your_key_function(x), reverse=True)
</CODE_SNIPPET>
```

For DYNAMIC strategy:
```
<CODE_SNIPPET>
class NewStrategy(DynamicOrderGenerator):
    name = "new_strategy"
    description = "Description of your strategy"
    is_static = False
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        # Your priority logic here (lower = higher priority)
        return score
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))
</CODE_SNIPPET>
```
"""


# ============================================================================
# 进化搜索管理器
# ============================================================================

class EvolutionarySearchManager:
    """进化搜索管理器"""
    
    def __init__(
        self,
        dataset: str,
        n_samples: int = 100,
        n_workers: int = 8,
        base_seed: int = 42,
        save_dir: str = "evolution_results",
        llm_generate_fn: Callable[[str, str], str] = None,
        eval_timeout: int = 1800,  # 评估超时时间（秒），默认30分钟
        ablation_no_history: bool = False,  # 消融实验：不使用历史策略信息
        stats_dir: str = None  # 实验统计数据保存目录，默认与 save_dir 相同
    ):
        self.dataset = dataset
        self.ablation_no_history = ablation_no_history
        self.n_samples = n_samples
        self.n_workers = n_workers
        self.base_seed = base_seed
        self.save_dir = save_dir
        self.llm_generate_fn = llm_generate_fn
        self.eval_timeout = eval_timeout
        self.stats_dir = stats_dir or save_dir
        
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(self.stats_dir, exist_ok=True)
        
        # 预生成共享初始布局
        print(f"\n{'='*70}")
        print(f"进化搜索初始化")
        print(f"Dataset: {dataset} | Workers: {n_workers} | Seed: {base_seed}")
        print(f"{'='*70}")
        
        print(f">>> 准备共享初始布局 (n={n_samples}, seed={base_seed})...")
        self.initial_layouts = get_or_create_layouts(dataset, n_samples, base_seed)
        print(f">>> ✓ 共享布局就绪 ({len(self.initial_layouts)} 个样本)")
        
        # 初始化种群
        self.population = Population(
            dataset=dataset,
            individuals=[],
            generation=0,
            base_seed=base_seed
        )
        
        # 种群文件路径
        self.population_file = os.path.join(
            save_dir, f"population_{dataset}_seed{base_seed}.json"
        )
        
        # ====== 实验统计数据 ======
        # LLM 调用统计
        self.llm_stats = {
            'total_calls': 0,
            'total_prompt_tokens': 0,
            'total_completion_tokens': 0,
            'total_tokens': 0,
            'total_inference_time': 0.0,
            'per_call': []  # 每次调用的详细记录
        }
        # 每代收敛曲线数据
        self.generation_history = []  # [{generation, best_fitness, best_name, pop_size, timestamp}]
        # 个体评估日志
        self.eval_log = []  # [{name, generation, eval_time, min_hpwl, mean_hpwl, valid_ratio}]
        # 统计文件路径
        self.stats_file = os.path.join(
            self.stats_dir, f"experiment_stats_{dataset}_seed{base_seed}.json"
        )
    
    def _evaluate_individual(self, individual: Individual, timeout: int = None) -> Individual:
        """
        评估单个个体（带超时限制）
        
        Args:
            individual: 要评估的个体
            timeout: 超时时间（秒），默认使用 self.eval_timeout
        """
        if timeout is None:
            timeout = self.eval_timeout
        
        start_time = time.time()
        
        def _do_evaluate():
            """实际评估逻辑"""
            if individual.is_builtin:
                return evaluate_generator(
                    individual.name,
                    self.dataset,
                    n_samples=self.n_samples,
                    n_workers=max(1, self.n_workers // 2),
                    is_custom=False,
                    initial_layouts=self.initial_layouts
                )
            else:
                return evaluate_generator(
                    individual.name,
                    self.dataset,
                    n_samples=self.n_samples,
                    n_workers=max(1, self.n_workers // 2),
                    is_custom=True,
                    custom_code=individual.code,
                    description=individual.description,
                    initial_layouts=self.initial_layouts
                )
        
        try:
            # 使用 ProcessPoolExecutor 实现超时
            with ProcessPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_evaluate_with_timeout_wrapper,
                    individual.is_builtin,
                    individual.name,
                    individual.code,
                    individual.description,
                    self.dataset,
                    self.n_samples,
                    max(1, self.n_workers // 2),
                    self.initial_layouts
                )
                
                try:
                    result = future.result(timeout=timeout)
                    
                    individual.mean_hpwl = result['mean']
                    individual.min_hpwl = result['min_val']
                    individual.std_hpwl = result['std']
                    individual.valid_ratio = result['valid_ratio']
                    individual.eval_time = result['time_cost']
                    
                except FuturesTimeoutError:
                    elapsed = time.time() - start_time
                    print(f"\n  ⏱ 评估超时 [{individual.name}]: {elapsed:.0f}s > {timeout}s，放弃该策略")
                    individual.mean_hpwl = float('inf')
                    individual.min_hpwl = float('inf')
                    individual.std_hpwl = 0
                    individual.valid_ratio = 0.0
                    individual.eval_time = elapsed
                    # 取消正在运行的任务
                    future.cancel()
            
        except Exception as e:
            print(f"  ✗ 评估失败 [{individual.name}]: {e}")
            individual.mean_hpwl = float('inf')
            individual.min_hpwl = float('inf')
            individual.std_hpwl = 0
            individual.valid_ratio = 0.0
        
        # 记录评估日志
        wall_time = time.time() - start_time
        self.eval_log.append({
            'name': individual.name,
            'generation': individual.generation,
            'eval_time': individual.eval_time,
            'wall_time': wall_time,
            'min_hpwl': individual.min_hpwl,
            'mean_hpwl': individual.mean_hpwl,
            'std_hpwl': individual.std_hpwl,
            'valid_ratio': individual.valid_ratio,
            'is_builtin': individual.is_builtin,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        })
        
        return individual
    
    def initialize_population(self, include_builtins: bool = True):
        """初始化种群（使用内置策略）"""
        print(f"\n>>> 初始化种群...")
        
        if include_builtins:
            builtin_names = OrderGeneratorRegistry.list_all()
            print(f"  添加 {len(builtin_names)} 个内置策略")
            
            for name in builtin_names:
                gen = OrderGeneratorRegistry.get(name)
                individual = Individual(
                    name=name,
                    code="",  # 内置策略没有代码
                    description=gen.description,
                    is_builtin=True,
                    generation=0
                )
                self.population.add(individual)
        
        # 评估所有个体
        print(f"\n>>> 评估 {len(self.population.individuals)} 个初始个体...")
        
        start_time = time.time()
        for i, ind in enumerate(self.population.individuals):
            if ind.mean_hpwl == float('inf'):  # 还未评估
                print(f"  [{i+1}/{len(self.population.individuals)}] 评估 {ind.name}...", end=" ")
                self._evaluate_individual(ind)
                print(f"min={ind.min_hpwl:,.0f}, mean={ind.mean_hpwl:,.0f}")
        
        eval_time = time.time() - start_time
        print(f">>> ✓ 初始评估完成 (耗时: {eval_time:.1f}s)")
        
        # 记录 Generation 0 的收敛数据
        best = self.population.get_best()
        self.generation_history.append({
            'generation': 0,
            'best_fitness': best.fitness() if best else float('inf'),
            'best_min_hpwl': best.min_hpwl if best else float('inf'),
            'best_mean_hpwl': best.mean_hpwl if best else float('inf'),
            'best_name': best.name if best else None,
            'pop_size': len(self.population.individuals),
            'valid_count': len([ind for ind in self.population.individuals if ind.valid_ratio >= 0.5]),
            'eval_time': eval_time,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        })
        
        # 保存种群
        self.population.save(self.population_file)
        self._save_stats()
    
    def _format_top_strategies(self, top_k: int = 5) -> str:
        """格式化Top-K策略用于LLM prompt"""
        top = self.population.get_top_k(top_k)
        
        lines = []
        for i, ind in enumerate(top):
            lines.append(f"\n### Strategy {i+1}: {ind.name}")
            lines.append(f"- min_hpwl: {ind.min_hpwl:,.0f}")
            lines.append(f"- mean_hpwl: {ind.mean_hpwl:,.0f}")
            lines.append(f"- valid_ratio: {ind.valid_ratio:.1%}")
            lines.append(f"- Description: {ind.description}")
            
            # 获取代码：如果是内置策略，从注册表动态获取
            code = ind.code
            if ind.is_builtin and not code:
                try:
                    gen = OrderGeneratorRegistry.get(ind.name)
                    code = gen.get_priority_code()
                except Exception:
                    pass
            
            if code:
                lines.append(f"- Code:\n```python\n{code}\n```")
        
        return "\n".join(lines)
    
    def _parse_llm_response(self, response: str) -> Optional[str]:
        """解析LLM响应，提取类定义代码"""
        import re
        
        # 方法1: 尝试提取 <CODE_SNIPPET>...</CODE_SNIPPET> 之间的内容
        snippet_pattern = r'<CODE_SNIPPET>\s*(.*?)\s*</CODE_SNIPPET>'
        snippet_match = re.search(snippet_pattern, response, re.DOTALL)
        
        if snippet_match:
            code = snippet_match.group(1).strip()
            # 检查是否包含类定义
            if 'class ' in code:
                return code
            # 兼容旧格式：如果只有函数定义，包装成类
            if 'def compute_priority' in code or 'def generate_order' in code:
                return self._wrap_function_as_class(code)
            return code
        
        # 方法2: 尝试提取 ```python ... ``` 代码块中的类
        python_pattern = r'```python\s*(class\s+\w+.*?)```'
        python_match = re.search(python_pattern, response, re.DOTALL)
        
        if python_match:
            return python_match.group(1).strip()
        
        # 方法3: 尝试直接提取类定义
        class_pattern = r'(class\s+\w+\s*\([^)]+\)\s*:.*?)(?=\nclass\s|\Z)'
        class_match = re.search(class_pattern, response, re.DOTALL)
        
        if class_match:
            return class_match.group(1).strip()
        
        return None
    
    def _wrap_function_as_class(self, code: str) -> str:
        """将函数定义包装成动态策略类（向后兼容）"""
        # 确定是静态还是动态
        if 'def generate_order' in code:
            class_template = '''class EvolvedStaticStrategy(OrderGenerator):
    name = "evolved_static"
    description = "LLM evolved static strategy"
    is_static = True
    
{method_code}'''
        else:
            class_template = '''class EvolvedDynamicStrategy(DynamicOrderGenerator):
    name = "evolved_dynamic"
    description = "LLM evolved dynamic strategy"
    is_static = False
    
{method_code}
    
    def select_next(self, ctx):
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))'''
        
        # 添加self参数和缩进
        lines = code.strip().split('\n')
        indented_lines = []
        for line in lines:
            if line.strip():
                indented_lines.append('    ' + line)
            else:
                indented_lines.append('')
        
        method_code = '\n'.join(indented_lines)
        return class_template.format(method_code=method_code)
    
    def _extract_class_info(self, code: str) -> dict:
        """从类定义中提取信息"""
        import re
        
        info = {
            'class_name': None,
            'name': None,
            'description': None,
            'is_static': None,
            'base_class': None
        }
        
        # 提取类名和基类
        class_match = re.search(r'class\s+(\w+)\s*\((\w+)\)', code)
        if class_match:
            info['class_name'] = class_match.group(1)
            info['base_class'] = class_match.group(2)
        
        # 提取name属性
        name_match = re.search(r'name\s*=\s*["\']([^"\']+)["\']', code)
        if name_match:
            info['name'] = name_match.group(1)
        
        # 提取description属性
        desc_match = re.search(r'description\s*=\s*["\']([^"\']+)["\']', code)
        if desc_match:
            info['description'] = desc_match.group(1)
        
        # 提取is_static属性
        static_match = re.search(r'is_static\s*=\s*(True|False)', code)
        if static_match:
            info['is_static'] = static_match.group(1) == 'True'
        elif info['base_class'] == 'DynamicOrderGenerator':
            info['is_static'] = False
        elif info['base_class'] == 'OrderGenerator':
            info['is_static'] = True
        
        return info
    
    def _validate_code(self, code: str) -> Optional[str]:
        """验证类定义代码是否有语法错误"""
        try:
            import math
            import random
            
            # 编译检查语法
            compile(code, '<string>', 'exec')
            
            # 尝试执行代码（需要提供基类）
            # 创建模拟的基类
            exec_globals = {
                "math": math,
                "random": random,
                "np": np,
                "List": List,
                "Optional": Optional,
                "Dict": Dict,
            }
            
            # 添加基类定义
            base_class_code = '''
class PlacementContext:
    pass

class OrderGenerator:
    name = "base"
    description = "Base"
    is_static = True
    def generate_order(self, ctx): pass
    def select_next(self, ctx): pass
    def compute_priority(self, node_id, ctx): pass

class DynamicOrderGenerator(OrderGenerator):
    is_static = False
'''
            exec(base_class_code, exec_globals)
            
            # 执行用户代码
            exec(code, exec_globals)
            
            return None  # 无错误
        except SyntaxError as e:
            return f"SyntaxError: {e}"
        except Exception as e:
            return f"Error: {e}"
    
    def generate_new_individuals(self, n_new: int = 4, top_k: int = 5) -> List[Individual]:
        """使用LLM生成新个体"""
        if self.llm_generate_fn is None:
            print("  ⚠ 未配置LLM生成函数，使用模拟生成")
            return self._generate_mock_individuals(n_new)
        
        print(f"\n>>> 使用LLM生成 {n_new} 个新个体...")
        
        # 准备prompt
        top = self.population.get_top_k(top_k)
        if not top:
            print("  ⚠ 没有有效的Top-K策略")
            return []
        
        best = top[0]
        top_strategies = self._format_top_strategies(top_k)
        
        # 选择使用的 prompt（消融实验或正常模式）
        if self.ablation_no_history:
            user_prompt = EVOLUTION_USER_PROMPT_ABLATION.format(
                dataset=self.dataset
            )
            print("  [消融模式] 不使用历史策略信息")
        else:
            user_prompt = EVOLUTION_USER_PROMPT.format(
                dataset=self.dataset,
                top_k=len(top),
                top_strategies=top_strategies,
                best_min=best.min_hpwl,
                best_mean=best.mean_hpwl
            )
        # ser_prompt = " "
        
        new_individuals = []
        generation = self.population.generation + 1
        
        # 并行调用LLM（如果支持）
        for i in range(n_new):
            try:
                print(f"  调用LLM生成个体 {i+1}/{n_new}...", end=" ")
                llm_result = self.llm_generate_fn(EVOLUTION_SYSTEM_PROMPT, user_prompt)
                
                # 兼容新旧返回格式（dict 或 str）
                if isinstance(llm_result, dict):
                    response = llm_result['content']
                    usage = llm_result.get('usage', {})
                    inference_time = llm_result.get('inference_time', 0.0)
                    
                    # 累计 LLM 统计
                    self.llm_stats['total_calls'] += 1
                    self.llm_stats['total_prompt_tokens'] += usage.get('prompt_tokens', 0)
                    self.llm_stats['total_completion_tokens'] += usage.get('completion_tokens', 0)
                    self.llm_stats['total_tokens'] += usage.get('total_tokens', 0)
                    self.llm_stats['total_inference_time'] += inference_time
                    self.llm_stats['per_call'].append({
                        'call_index': self.llm_stats['total_calls'],
                        'generation': generation,
                        'individual_index': i + 1,
                        'prompt_tokens': usage.get('prompt_tokens', 0),
                        'completion_tokens': usage.get('completion_tokens', 0),
                        'total_tokens': usage.get('total_tokens', 0),
                        'inference_time': inference_time,
                        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
                    })
                    
                    print(f"[tokens: {usage.get('total_tokens', 0)}, time: {inference_time:.1f}s] ", end="")
                else:
                    response = llm_result
                
                code = self._parse_llm_response(response)
                if code is None:
                    print("✗ 解析失败")
                    continue
                
                # 验证代码
                error = self._validate_code(code)
                if error:
                    print(f"✗ 代码无效: {error}")
                    continue
                
                # 提取类信息
                class_info = self._extract_class_info(code)
                
                # 创建个体
                name = class_info.get('name') or f"evolved_gen{generation}_{i+1}"
                description = class_info.get('description') or f"LLM evolved strategy (gen {generation}, #{i+1})"
                
                individual = Individual(
                    name=name,
                    code=code,
                    description=description,
                    is_builtin=False,
                    generation=generation
                )
                
                new_individuals.append(individual)
                is_static = class_info.get('is_static', False)
                strategy_type = "static" if is_static else "dynamic"
                print(f"✓ [{strategy_type}] {name}")
                
            except Exception as e:
                print(f"✗ LLM调用失败: {e}")
        
        print(f">>> 成功生成 {len(new_individuals)} 个新个体")
        return new_individuals
    
    def _generate_mock_individuals(self, n_new: int = 4) -> List[Individual]:
        """模拟生成新个体（用于测试）"""
        print(f"  [模拟模式] 生成 {n_new} 个变异个体...")
        
        generation = self.population.generation + 1
        new_individuals = []
        
        # 预定义的变异策略（类格式）
        mock_strategies = [
            {
                "name": f"evolved_gen{generation}_area_conn",
                "description": "Area + Connectivity weighted dynamic strategy",
                "code": f'''class EvolvedAreaConn(DynamicOrderGenerator):
    name = "evolved_gen{generation}_area_conn"
    description = "Area + Connectivity weighted dynamic strategy"
    is_static = False
    
    def compute_priority(self, node_id: str, ctx) -> float:
        area = ctx.get_node_attr(node_id, 'area', 0)
        degree = ctx.get_node_attr(node_id, 'degree', 0)
        
        if not ctx.placed_macros:
            return -(area * degree)
        
        connectivity = 0
        for pid in ctx.placed_macros:
            connectivity += len(ctx.get_shared_nets(node_id, pid))
        
        return -(area * 0.001 + degree * 5 + connectivity * 20)
    
    def select_next(self, ctx):
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))'''
            },
            {
                "name": f"evolved_gen{generation}_progress",
                "description": "Progress-adaptive dynamic strategy",
                "code": f'''class EvolvedProgress(DynamicOrderGenerator):
    name = "evolved_gen{generation}_progress"
    description = "Progress-adaptive dynamic strategy"
    is_static = False
    
    def compute_priority(self, node_id: str, ctx) -> float:
        degree = ctx.get_node_attr(node_id, 'degree', 0)
        area = ctx.get_node_attr(node_id, 'area', 0)
        
        if not ctx.placed_macros:
            return -(degree * 100 + area * 0.01)
        
        n_placed = len(ctx.placed_macros)
        n_total = n_placed + len(ctx.remaining_macros)
        progress = n_placed / n_total
        
        # Early: prioritize high degree; Late: prioritize connectivity
        connectivity = sum(len(ctx.get_shared_nets(node_id, pid)) for pid in ctx.placed_macros)
        
        early_weight = 1 - progress
        late_weight = progress
        
        return -(degree * early_weight * 50 + connectivity * late_weight * 30 + area * 0.001)
    
    def select_next(self, ctx):
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))'''
            },
            {
                "name": f"evolved_gen{generation}_static_hybrid",
                "description": "Static hybrid sorting by degree*log(area)",
                "code": f'''class EvolvedStaticHybrid(OrderGenerator):
    name = "evolved_gen{generation}_static_hybrid"
    description = "Static hybrid sorting by degree*log(area)"
    is_static = True
    
    def generate_order(self, ctx) -> list:
        import math
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        
        def hybrid_score(node_id):
            degree = ctx.get_node_attr(node_id, 'degree', 0)
            area = ctx.get_node_attr(node_id, 'area', 1)
            return degree * math.log(area + 1)
        
        return sorted(nodes, key=hybrid_score, reverse=True)'''
            },
            {
                "name": f"evolved_gen{generation}_cluster",
                "description": "Cluster-aware dynamic strategy with centroid tracking",
                "code": f'''class EvolvedCluster(DynamicOrderGenerator):
    name = "evolved_gen{generation}_cluster"
    description = "Cluster-aware dynamic strategy with centroid tracking"
    is_static = False
    
    def compute_priority(self, node_id: str, ctx) -> float:
        if not ctx.placed_macros:
            return -(ctx.get_node_attr(node_id, 'degree', 0) * ctx.get_node_attr(node_id, 'area', 0))
        
        # Compute connectivity to placed cluster
        total_conn = 0
        for pid in ctx.placed_macros:
            shared = len(ctx.get_shared_nets(node_id, pid))
            if shared > 0:
                total_conn += shared
        
        if total_conn == 0:
            return -(ctx.get_node_attr(node_id, 'degree', 0) * 10)
        
        return -(total_conn * 15 + ctx.get_node_attr(node_id, 'degree', 0) * 5)
    
    def select_next(self, ctx):
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))'''
            }
        ]
        
        for i, strategy in enumerate(mock_strategies[:n_new]):
            individual = Individual(
                name=strategy["name"],
                code=strategy["code"].strip(),
                description=strategy["description"],
                is_builtin=False,
                generation=generation
            )
            new_individuals.append(individual)
        
        return new_individuals
    
    def _save_stats(self):
        """保存实验统计数据到JSON文件"""
        stats = {
            'dataset': self.dataset,
            'base_seed': self.base_seed,
            'n_samples': self.n_samples,
            'n_workers': self.n_workers,
            'eval_timeout': self.eval_timeout,
            'ablation_no_history': self.ablation_no_history,
            'llm_stats': {
                'total_calls': self.llm_stats['total_calls'],
                'total_prompt_tokens': self.llm_stats['total_prompt_tokens'],
                'total_completion_tokens': self.llm_stats['total_completion_tokens'],
                'total_tokens': self.llm_stats['total_tokens'],
                'total_inference_time': self.llm_stats['total_inference_time'],
                'per_call': self.llm_stats['per_call']
            },
            'generation_history': self.generation_history,
            'eval_log': self.eval_log,
            'save_time': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        with open(self.stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False, default=str)
    
    def evolve_one_generation(self, n_new: int = 4, top_k: int = 5):
        """进化一代"""
        self.population.generation += 1
        gen = self.population.generation
        
        print(f"\n{'='*70}")
        print(f"第 {gen} 代进化")
        print(f"{'='*70}")
        
        # 生成新个体
        new_individuals = self.generate_new_individuals(n_new, top_k)
        
        if not new_individuals:
            print("  ⚠ 没有生成新个体，跳过本代")
            # 仍记录收敛数据
            best = self.population.get_best()
            self.generation_history.append({
                'generation': gen,
                'best_fitness': best.fitness() if best else float('inf'),
                'best_min_hpwl': best.min_hpwl if best else float('inf'),
                'best_mean_hpwl': best.mean_hpwl if best else float('inf'),
                'best_name': best.name if best else None,
                'pop_size': len(self.population.individuals),
                'valid_count': len([ind for ind in self.population.individuals if ind.valid_ratio >= 0.5]),
                'new_individuals': 0,
                'eval_time': 0,
                'llm_tokens_this_gen': 0,
                'llm_time_this_gen': 0,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            })
            self._save_stats()
            return
        
        # 评估新个体
        print(f"\n>>> 评估 {len(new_individuals)} 个新个体...")
        
        gen_eval_start = time.time()
        for i, ind in enumerate(new_individuals):
            print(f"  [{i+1}/{len(new_individuals)}] 评估 {ind.name}...", end=" ")
            self._evaluate_individual(ind)
            print(f"min={ind.min_hpwl:,.0f}, mean={ind.mean_hpwl:,.0f}, valid={ind.valid_ratio:.1%}, eval_time={ind.eval_time:.1f}s")
            
            # 添加到种群
            self.population.add(ind)
        gen_eval_time = time.time() - gen_eval_start
        
        # 记录本代收敛数据
        best = self.population.get_best()
        self.generation_history.append({
            'generation': gen,
            'best_fitness': best.fitness() if best else float('inf'),
            'best_min_hpwl': best.min_hpwl if best else float('inf'),
            'best_mean_hpwl': best.mean_hpwl if best else float('inf'),
            'best_name': best.name if best else None,
            'pop_size': len(self.population.individuals),
            'valid_count': len([ind for ind in self.population.individuals if ind.valid_ratio >= 0.5]),
            'new_individuals': len(new_individuals),
            'eval_time': gen_eval_time,
            'llm_tokens_this_gen': sum(
                c.get('total_tokens', 0) for c in self.llm_stats['per_call']
                if c.get('generation') == gen
            ),
            'llm_time_this_gen': sum(
                c.get('inference_time', 0) for c in self.llm_stats['per_call']
                if c.get('generation') == gen
            ),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        })
        
        # 保存种群和统计数据
        self.population.save(self.population_file)
        self._save_stats()
        
        # 打印当前Top-5
        print(f"\n>>> 当前Top-5策略:")
        for i, ind in enumerate(self.population.get_top_k(5)):
            print(f"  {i+1}. {ind.name:<30} min={ind.min_hpwl:>12,.0f} mean={ind.mean_hpwl:>12,.0f}")
    
    def run_evolution(self, n_generations: int = 3, n_new_per_gen: int = 4, top_k: int = 5):
        """运行完整进化过程"""
        print(f"\n{'='*70}")
        print(f"开始进化搜索")
        print(f"代数: {n_generations} | 每代新个体: {n_new_per_gen} | Top-K: {top_k}")
        print(f"{'='*70}")
        
        start_time = time.time()
        
        # 初始化种群（如果还没有）
        if not self.population.individuals:
            self.initialize_population()
        
        # 进化循环
        for gen in range(n_generations):
            self.evolve_one_generation(n_new_per_gen, top_k)
        
        total_time = time.time() - start_time
        
        print(f"\n{'='*70}")
        print(f"✓ 进化完成! 总耗时: {total_time:.1f}s")
        print(f"  种群大小: {len(self.population.individuals)}")
        print(f"  最佳个体: {self.population.get_best().name if self.population.get_best() else 'None'}")
        
        # 打印 LLM 调用统计
        if self.llm_stats['total_calls'] > 0:
            print(f"\n  --- LLM 调用统计 ---")
            print(f"  总调用次数: {self.llm_stats['total_calls']}")
            print(f"  Prompt tokens:     {self.llm_stats['total_prompt_tokens']:,}")
            print(f"  Completion tokens: {self.llm_stats['total_completion_tokens']:,}")
            print(f"  Total tokens:      {self.llm_stats['total_tokens']:,}")
            print(f"  总推理时间: {self.llm_stats['total_inference_time']:.1f}s")
            avg_time = self.llm_stats['total_inference_time'] / self.llm_stats['total_calls']
            print(f"  平均每次推理: {avg_time:.1f}s")
        
        # 打印收敛曲线摘要
        if self.generation_history:
            print(f"\n  --- 收敛曲线 ---")
            for gh in self.generation_history:
                print(f"  Gen {gh['generation']:>2}: best_min_hpwl={gh['best_min_hpwl']:>12,.0f} "
                      f"({gh['best_name']}) pop={gh['pop_size']}")
        
        print(f"{'='*70}")
        
        # 保存最终统计
        self._save_stats()
    
    def run_final_ea_optimization(
        self,
        top_k: int = 4,
        init_round: int = 100,
        stop_round: int = 3000,
        n_parallel: int = None
    ) -> List[Tuple[Individual, float]]:
        """对Top-K策略并行运行EA优化"""
        top = self.population.get_top_k(top_k)
        
        if not top:
            print("⚠ 没有有效的策略可用于EA优化")
            return []
        
        print(f"\n{'='*70}")
        print(f"最终EA优化")
        print(f"策略数: {len(top)} | Init: {init_round} | EA轮数: {stop_round}")
        print(f"{'='*70}")
        
        if n_parallel is None:
            n_parallel = min(len(top), max(1, self.n_workers // 2))
        
        results = []
        start_time = time.time()
        
        # 并行运行EA
        def run_ea_for_individual(ind: Individual) -> Tuple[Individual, float]:
            print(f"  >>> EA优化: {ind.name}...")
            ea_start = time.time()
            
            try:
                if ind.is_builtin:
                    best_hpwl = run_ea_unified(
                        dataset=self.dataset,
                        seed=self.base_seed,
                        order_generator_name=ind.name,
                        init_round=init_round,
                        stop_round=stop_round,
                        save_dir=os.path.join(self.save_dir, "ea_results"),
                        verbose=False
                    )
                else:
                    best_hpwl = run_experiment_with_custom_generator(
                        dataset=self.dataset,
                        seed=self.base_seed,
                        custom_name=ind.name,
                        custom_description=ind.description,
                        custom_code=ind.code,
                        init_round=init_round,
                        stop_round=stop_round,
                        verbose=False
                    )
                
                ind.ea_best_hpwl = best_hpwl
                ind.ea_time = time.time() - ea_start
                
                print(f"  <<< {ind.name}: EA HPWL = {best_hpwl:,.0f} ({ind.ea_time:.1f}s)")
                
                return (ind, best_hpwl)
                
            except Exception as e:
                print(f"  ✗ {ind.name}: EA失败 - {e}")
                return (ind, float('inf'))
        
        # 使用ThreadPoolExecutor并行执行
        with ThreadPoolExecutor(max_workers=n_parallel) as executor:
            futures = {executor.submit(run_ea_for_individual, ind): ind for ind in top}
            
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
        
        # 按EA结果排序
        results.sort(key=lambda x: x[1])
        
        total_time = time.time() - start_time
        
        print(f"\n{'='*70}")
        print(f"EA优化结果 (按HPWL排序)")
        print(f"{'='*70}")
        
        for i, (ind, hpwl) in enumerate(results):
            print(f"  {i+1}. {ind.name:<30} EA_HPWL={hpwl:>12,.0f}")
        
        # 保存最终结果
        self.population.save(self.population_file)
        
        # 保存最终排名
        best_ind, best_hpwl = results[0] if results else (None, float('inf'))
        
        # 最佳策略的placement文件路径
        best_placement_file = None
        if best_ind:
            ea_placement_dir = os.path.join(self.save_dir, "ea_results", "placement")
            best_placement_file = os.path.join(
                ea_placement_dir, 
                f"{self.dataset}_seed_{self.base_seed}_{best_ind.name}.csv"
            )
            
            # 复制最佳布局到显眼位置
            if os.path.exists(best_placement_file):
                import shutil
                final_placement_file = os.path.join(
                    self.save_dir, 
                    f"BEST_placement_{self.dataset}_{best_ind.name}.csv"
                )
                shutil.copy(best_placement_file, final_placement_file)
                print(f"\n✓ 最佳布局已复制到: {final_placement_file}")
        
        final_results = {
            "dataset": self.dataset,
            "base_seed": self.base_seed,
            "ea_init_round": init_round,
            "ea_stop_round": stop_round,
            "total_time": total_time,
            "best_strategy": {
                "name": best_ind.name if best_ind else None,
                "ea_hpwl": best_hpwl,
                "placement_file": best_placement_file,
                "is_builtin": best_ind.is_builtin if best_ind else None,
                "code": best_ind.code if best_ind and not best_ind.is_builtin else None
            },
            "rankings": [
                {
                    "rank": i+1,
                    "name": ind.name,
                    "ea_hpwl": hpwl,
                    "eval_min_hpwl": ind.min_hpwl,
                    "eval_mean_hpwl": ind.mean_hpwl,
                    "is_builtin": ind.is_builtin,
                    "code": ind.code if not ind.is_builtin else None,
                    "placement_file": os.path.join(
                        self.save_dir, "ea_results", "placement",
                        f"{self.dataset}_seed_{self.base_seed}_{ind.name}.csv"
                    )
                }
                for i, (ind, hpwl) in enumerate(results)
            ]
        }
        
        final_file = os.path.join(self.save_dir, f"final_results_{self.dataset}.json")
        with open(final_file, 'w', encoding='utf-8') as f:
            json.dump(final_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ 最终结果已保存到: {final_file}")
        print(f"✓ 总耗时: {total_time:.1f}s")
        
        if best_ind:
            print(f"\n{'='*70}")
            print(f"🏆 最佳策略: {best_ind.name}")
            print(f"   EA HPWL: {best_hpwl:,.0f}")
            if best_placement_file and os.path.exists(best_placement_file):
                print(f"   布局文件: {best_placement_file}")
            print(f"{'='*70}")
        
        return results


# ============================================================================
# 主函数
# ============================================================================

def run_full_evolution(
    dataset: str = "adaptec1",
    n_samples: int = 100,
    n_workers: int = 8,
    base_seed: int = 42,
    n_generations: int = 3,
    n_new_per_gen: int = 4,
    top_k_evolve: int = 5,
    top_k_ea: int = 4,
    ea_init_round: int = 100,
    ea_stop_round: int = 3000,
    llm_generate_fn: Callable = None,
    save_dir: str = "evolution_results",
    eval_timeout: int = 1800,  # 评估超时时间（秒）
    ablation_no_history: bool = False,  # 消融实验：不使用历史策略信息
    stats_dir: str = None  # 实验统计数据保存目录
):
    """
    运行完整的进化搜索流程
    
    Args:
        dataset: 数据集名称
        n_samples: 评估采样数
        n_workers: 并行工作进程数
        base_seed: 随机种子
        n_generations: 进化代数
        n_new_per_gen: 每代生成的新个体数
        top_k_evolve: 用于进化的Top-K
        top_k_ea: 最终EA优化的Top-K
        ea_init_round: EA初始化轮数
        ea_stop_round: EA迭代轮数
        llm_generate_fn: LLM生成函数
        save_dir: 保存目录
        eval_timeout: 单个策略评估超时时间（秒），默认1800秒（30分钟）
    
    Returns:
        最终EA优化结果列表
    """
    manager = EvolutionarySearchManager(
        dataset=dataset,
        n_samples=n_samples,
        n_workers=n_workers,
        base_seed=base_seed,
        save_dir=save_dir,
        llm_generate_fn=llm_generate_fn,
        eval_timeout=eval_timeout,
        ablation_no_history=ablation_no_history,
        stats_dir=stats_dir
    )
    
    # 进化搜索
    manager.run_evolution(
        n_generations=n_generations,
        n_new_per_gen=n_new_per_gen,
        top_k=top_k_evolve
    )
    
    # 最终EA优化
    results = manager.run_final_ea_optimization(
        top_k=top_k_ea,
        init_round=ea_init_round,
        stop_round=ea_stop_round
    )
    
    return results


def main():
    parser = argparse.ArgumentParser(description='进化搜索框架')
    parser.add_argument('--dataset', type=str, default='adaptec1',
                        help='数据集名称')
    parser.add_argument('--n_samples', type=int, default=100,
                        help='评估采样数')
    parser.add_argument('--n_workers', type=int, default=8,
                        help='并行工作进程数')
    parser.add_argument('--base_seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--n_generations', type=int, default=3,
                        help='进化代数')
    parser.add_argument('--n_new_per_gen', type=int, default=4,
                        help='每代新个体数')
    parser.add_argument('--top_k_evolve', type=int, default=5,
                        help='进化用Top-K')
    parser.add_argument('--top_k_ea', type=int, default=4,
                        help='EA优化用Top-K')
    parser.add_argument('--ea_init_round', type=int, default=100,
                        help='EA初始化轮数')
    parser.add_argument('--ea_stop_round', type=int, default=3000,
                        help='EA迭代轮数')
    parser.add_argument('--save_dir', type=str, default='evolution_results',
                        help='保存目录')
    parser.add_argument('--demo', action='store_true',
                        help='演示模式（使用模拟LLM）')
    
    add_path_arguments(parser)
    args = parser.parse_args()
    configure_paths(args)
    
    if args.demo:
        # 演示模式：使用较少的参数快速测试
        print("\n" + "="*70)
        print("演示模式 - 使用模拟LLM")
        print("="*70)
        
        results = run_full_evolution(
            dataset=args.dataset,
            n_samples=30,  # 减少采样
            n_workers=args.n_workers,
            base_seed=args.base_seed,
            n_generations=2,  # 减少代数
            n_new_per_gen=2,  # 减少新个体
            top_k_evolve=3,
            top_k_ea=2,
            ea_init_round=30,  # 减少EA轮数
            ea_stop_round=100,
            llm_generate_fn=None,  # 使用模拟
            save_dir=args.save_dir
        )
    else:
        results = run_full_evolution(
            dataset=args.dataset,
            n_samples=args.n_samples,
            n_workers=args.n_workers,
            base_seed=args.base_seed,
            n_generations=args.n_generations,
            n_new_per_gen=args.n_new_per_gen,
            top_k_evolve=args.top_k_evolve,
            top_k_ea=args.top_k_ea,
            ea_init_round=args.ea_init_round,
            ea_stop_round=args.ea_stop_round,
            llm_generate_fn=None,  # 需要用户提供
            save_dir=args.save_dir
        )
    
    # 打印最终结果摘要
    if results:
        print("\n进化搜索完成!")
    else:
        print("\n⚠ 没有有效的EA优化结果")


if __name__ == "__main__":
    main()
