"""
============================================================================
统一的顺序生成器接口 (Unified Order Generator Interface)
============================================================================

目的: 
- 将所有排序策略统一为相同的输入/输出接口
- 便于LLM搜索和自动生成新的排序策略
- 便于实验对比和模块化管理

接口规范:
-----------
输入 (PlacementContext):
    - node_info: Dict[str, Dict]  # 所有macro的静态信息
        - node_id -> {x, y, area, degree, net_area, scaled_x, scaled_y, ...}
    - net_info: Dict[str, Dict]   # 所有net的信息
        - net_id -> {nodes: {node_id: {x_offset, y_offset}}, ...}
    - placed_macros: Dict[str, Dict]  # 已放置的macros（动态方法使用）
        - node_id -> {loc_x, loc_y, center_loc_x, center_loc_y, ...}
    - remaining_macros: Set[str]  # 剩余未放置的macros
    - hpwl_info: Dict[str, Dict]  # 每个net的当前边界框
    - grid_num: int               # 网格数量
    - grid_size: float | (float, float)  # 网格大小
    - connectivity: Dict          # 预计算的连接图 (可选)

输出:
    - 静态方法: List[str]  # 完整的放置顺序
    - 动态方法: str        # 下一个要放置的macro ID

作者: Mo
日期: 2026.01
============================================================================
"""

import math
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Set, Optional, Any, Callable
import random

from common import GridSize, scale_macro_to_grid


@dataclass
class PlacementContext:
    """
    放置上下文 - 统一的输入数据结构
    
    包含排序策略所需的所有信息
    """
    # ========== 静态信息 (初始化时确定) ==========
    node_info: Dict[str, Dict]      # macro静态属性
    net_info: Dict[str, Dict]       # net连接信息
    grid_num: int                   # 网格数量
    grid_size: GridSize             # 网格大小
    
    # ========== 动态信息 (放置过程中更新) ==========
    placed_macros: Dict[str, Dict] = field(default_factory=dict)   # 已放置的macros
    remaining_macros: Set[str] = field(default_factory=set)        # 剩余的macros
    hpwl_info: Dict[str, Dict] = field(default_factory=dict)       # 当前每个net的边界框
    
    # ========== 预计算信息 (可选，用于加速) ==========
    connectivity: Dict = field(default_factory=dict)  # {(node_i, node_j): [net_ids]}
    node_nets: Dict = field(default_factory=dict)     # {node_id: [net_ids]}
    build_pair_connectivity: bool = True
    placed_net_counts: Optional[Dict] = None
    
    def __post_init__(self):
        """初始化后处理"""
        if not self.remaining_macros:
            self.remaining_macros = set(self.node_info.keys())
        
        # 预计算连接图（如果没有提供）
        if not self.connectivity:
            self._build_connectivity()
    
    def _build_connectivity(self):
        """构建连接图"""
        for net_id, net_data in self.net_info.items():
            nodes_in_net = list(net_data["nodes"].keys())
            
            for node_id in nodes_in_net:
                if node_id not in self.node_nets:
                    self.node_nets[node_id] = []
                self.node_nets[node_id].append(net_id)
            
            if not self.build_pair_connectivity:
                continue

            for i, node_i in enumerate(nodes_in_net):
                for node_j in nodes_in_net[i+1:]:
                    pair = tuple(sorted([node_i, node_j]))
                    if pair not in self.connectivity:
                        self.connectivity[pair] = []
                    self.connectivity[pair].append(net_id)
    
    def get_node_attr(self, node_id: str, attr: str, default=0):
        """安全获取节点属性"""
        return self.node_info.get(node_id, {}).get(attr, default)
    
    def get_shared_nets(self, node_a: str, node_b: str) -> List[str]:
        """获取两个节点共享的net列表"""
        pair = tuple(sorted([node_a, node_b]))
        return self.connectivity.get(pair, [])
    
    def copy_for_next_step(self) -> 'PlacementContext':
        """创建副本用于下一步（避免修改原数据）"""
        return PlacementContext(
            node_info=self.node_info,
            net_info=self.net_info,
            grid_num=self.grid_num,
            grid_size=self.grid_size,
            placed_macros=dict(self.placed_macros),
            remaining_macros=set(self.remaining_macros),
            hpwl_info=dict(self.hpwl_info),
            connectivity=self.connectivity,
            node_nets=self.node_nets
        )


class OrderGenerator(ABC):
    """
    顺序生成器的抽象基类
    
    所有排序策略都必须继承此类并实现相应方法
    """
    
    # 策略元信息
    name: str = "base"
    description: str = "Base order generator"
    is_static: bool = True  # True=静态排序（一次生成完整序列），False=动态排序（逐步选择）
    
    @abstractmethod
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        """
        生成完整的放置顺序（静态方法）
        
        Args:
            ctx: PlacementContext - 放置上下文
        
        Returns:
            List[str]: 完整的放置顺序（macro ID列表）
        """
        pass
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        """
        选择下一个要放置的macro（动态方法）
        
        默认实现：对于静态方法，直接返回序列中第一个未放置的
        动态方法应该重写此函数
        
        Args:
            ctx: PlacementContext - 放置上下文
        
        Returns:
            str: 下一个要放置的macro ID，如果没有则返回None
        """
        if not ctx.remaining_macros:
            return None
        
        # 默认：使用静态顺序
        order = self.generate_order(ctx)
        for node_id in order:
            if node_id in ctx.remaining_macros:
                return node_id
        
        return None
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        """
        计算单个节点的优先级分数
        
        这是一个可选方法，用于更细粒度的控制
        
        Args:
            node_id: macro ID
            ctx: PlacementContext
        
        Returns:
            float: 优先级分数（越高越优先，或越低越优先取决于具体实现）
        """
        raise NotImplementedError("Subclass should implement compute_priority")
    
    def get_priority_code(self) -> str:
        """
        获取该策略的优先级计算代码（用于LLM学习）
        
        Returns:
            str: compute_priority函数体的代码字符串
        """
        return ""  # 默认返回空，子类可覆盖


# ============================================================================
# 静态排序策略
# ============================================================================

class AreaDescOrder(OrderGenerator):
    """按面积降序排列"""
    name = "area_desc"
    description = "Sort macros by area in descending order (largest first)"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        return sorted(nodes, key=lambda x: ctx.get_node_attr(x, 'area', 0), reverse=True)
    
    def get_priority_code(self) -> str:
        return """
class AreaDescOrder(OrderGenerator):
    name = "area_desc"
    description = "Sort macros by area in descending order (largest first)"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        return sorted(nodes, key=lambda x: ctx.get_node_attr(x, 'area', 0), reverse=True)
        """


class AreaAscOrder(OrderGenerator):
    """按面积升序排列"""
    name = "area_asc"
    description = "Sort macros by area in ascending order (smallest first)"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        return sorted(nodes, key=lambda x: ctx.get_node_attr(x, 'area', 0), reverse=False)
    
    def get_priority_code(self) -> str:
        return """
class AreaAscOrder(OrderGenerator):
    name = "area_asc"
    description = "Sort macros by area in ascending order (smallest first)"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        return sorted(nodes, key=lambda x: ctx.get_node_attr(x, 'area', 0), reverse=False)
        """


class DegreeDescOrder(OrderGenerator):
    """按连接度降序排列"""
    name = "degree_desc"
    description = "Sort macros by connectivity degree in descending order (most connected first)"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        return sorted(nodes, key=lambda x: ctx.get_node_attr(x, 'degree', 0), reverse=True)
    
    def get_priority_code(self) -> str:
        return """
class DegreeDescOrder(OrderGenerator):
    name = "degree_desc"
    description = "Sort macros by connectivity degree in descending order (most connected first)"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        return sorted(nodes, key=lambda x: ctx.get_node_attr(x, 'degree', 0), reverse=True)
        """


class DegreeAscOrder(OrderGenerator):
    """按连接度升序排列"""
    name = "degree_asc"
    description = "Sort macros by connectivity degree in ascending order (least connected first)"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        return sorted(nodes, key=lambda x: ctx.get_node_attr(x, 'degree', 0), reverse=False)
    
    def get_priority_code(self) -> str:
        return """
class DegreeAscOrder(OrderGenerator):
    name = "degree_asc"
    description = "Sort macros by connectivity degree in ascending order (least connected first)"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        return sorted(nodes, key=lambda x: ctx.get_node_attr(x, 'degree', 0), reverse=False)
        """


class NetAreaDescOrder(OrderGenerator):
    """按net_area降序排列（连接度*面积）"""
    name = "net_area_desc"
    description = "Sort macros by net_area (degree * area) in descending order"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        
        def get_net_area(node_id):
            degree = ctx.get_node_attr(node_id, 'degree', 0)
            area = ctx.get_node_attr(node_id, 'area', 0)
            return degree * area
        
        return sorted(nodes, key=get_net_area, reverse=True)
    
    def get_priority_code(self) -> str:
        return """
class NetAreaDescOrder(OrderGenerator):
    name = "net_area_desc"
    description = "Sort macros by net_area (degree * area) in descending order"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        
        def get_net_area(node_id):
            degree = ctx.get_node_attr(node_id, 'degree', 0)
            area = ctx.get_node_attr(node_id, 'area', 0)
            return degree * area
        
        return sorted(nodes, key=get_net_area, reverse=True)
        """


class NetAreaAscOrder(OrderGenerator):
    """按net_area升序排列"""
    name = "net_area_asc"
    description = "Sort macros by net_area (degree * area) in ascending order"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        
        def get_net_area(node_id):
            degree = ctx.get_node_attr(node_id, 'degree', 0)
            area = ctx.get_node_attr(node_id, 'area', 0)
            return degree * area
        
        return sorted(nodes, key=get_net_area, reverse=False)
    
    def get_priority_code(self) -> str:
        return """
class NetAreaAscOrder(OrderGenerator):
    name = "net_area_asc"
    description = "Sort macros by net_area (degree * area) in ascending order"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        
        def get_net_area(node_id):
            degree = ctx.get_node_attr(node_id, 'degree', 0)
            area = ctx.get_node_attr(node_id, 'area', 0)
            return degree * area
        
        return sorted(nodes, key=get_net_area, reverse=False)
        """


class AreaDegreeDescOrder(OrderGenerator):
    """先按面积排序，面积相同按连接度排序"""
    name = "area_degree_desc"
    description = "Sort by area first, then by degree (both descending)"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        return sorted(nodes, 
                     key=lambda x: (ctx.get_node_attr(x, 'area', 0), 
                                   ctx.get_node_attr(x, 'degree', 0)), 
                     reverse=True)
    
    def get_priority_code(self) -> str:
        return """
class AreaDegreeDescOrder(OrderGenerator):
    name = "area_degree_desc"
    description = "Sort by area first, then by degree (both descending)"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        return sorted(nodes, 
                     key=lambda x: (ctx.get_node_attr(x, 'area', 0), 
                                   ctx.get_node_attr(x, 'degree', 0)), 
                     reverse=True)
        """


class DegreeAreaDescOrder(OrderGenerator):
    """先按连接度排序，连接度相同按面积排序"""
    name = "degree_area_desc"
    description = "Sort by degree first, then by area (both descending)"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        return sorted(nodes, 
                     key=lambda x: (ctx.get_node_attr(x, 'degree', 0), 
                                   ctx.get_node_attr(x, 'area', 0)), 
                     reverse=True)
    
    def get_priority_code(self) -> str:
        return """
class DegreeAreaDescOrder(OrderGenerator):
    name = "degree_area_desc"
    description = "Sort by degree first, then by area (both descending)"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        return sorted(nodes, 
                     key=lambda x: (ctx.get_node_attr(x, 'degree', 0), 
                                   ctx.get_node_attr(x, 'area', 0)), 
                     reverse=True)
        """

class RandomOrder(OrderGenerator):
    """随机顺序"""
    name = "random"
    description = "Random order"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        random.shuffle(nodes)
        return nodes
    
    def get_priority_code(self) -> str:
        return """
class RandomOrder(OrderGenerator):
    name = "random"
    description = "Random order"
    is_static = True
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        random.shuffle(nodes)
        return nodes
        """



# ============================================================================
# 动态排序策略
# ============================================================================

class DynamicOrderGenerator(OrderGenerator):
    """动态排序的基类"""
    is_static = False
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        """
        动态方法生成完整顺序需要模拟整个放置过程
        这里提供一个默认实现
        """
        order = []
        ctx_copy = ctx.copy_for_next_step()
        
        while ctx_copy.remaining_macros:
            next_node = self.select_next(ctx_copy)
            if next_node is None:
                break
            order.append(next_node)
            ctx_copy.remaining_macros.remove(next_node)
            # 注意：真实的动态方法还需要更新placed_macros和hpwl_info
            # 这里简化处理，只移除remaining
        
        return order
    
    @abstractmethod
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        """动态方法必须实现此函数"""
        pass


class DynamicConnectivityOrder(DynamicOrderGenerator):
    """动态连接度：优先放置与已放置macros连接最多的"""
    name = "dynamic_connectivity"
    description = "Prioritize macros most connected to already placed ones"
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        """连接度越高，优先级越高（返回负值使得排序时优先）"""
        if not ctx.placed_macros:
            return -ctx.get_node_attr(node_id, 'degree', 0)
        
        connectivity_score = 0
        for placed_id in ctx.placed_macros:
            shared_nets = ctx.get_shared_nets(node_id, placed_id)
            connectivity_score += len(shared_nets)
        
        return -connectivity_score  # 负值，因为我们选最小的
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))
    
    def get_priority_code(self) -> str:
        return """
class DynamicConnectivityOrder(DynamicOrderGenerator):
    name = "dynamic_connectivity"
    description = "Prioritize macros most connected to already placed ones"
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        if not ctx.placed_macros:
            return -ctx.get_node_attr(node_id, 'degree', 0)
        
        connectivity_score = 0
        for placed_id in ctx.placed_macros:
            shared_nets = ctx.get_shared_nets(node_id, placed_id)
            connectivity_score += len(shared_nets)
        
        return -connectivity_score  
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))
        """


class SpringPotentialOrder(DynamicOrderGenerator):
    """弹簧势能模型"""
    name = "spring_potential"
    description = "Spring potential model: nets as springs, minimize potential energy"
    
    def __init__(self, spring_constant: float = 1.0):
        self.spring_constant = spring_constant
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        if not ctx.placed_macros:
            return -ctx.get_node_attr(node_id, 'degree', 0) * 100
        
        # 计算已放置macros的加权质心
        weighted_cx, weighted_cy = 0, 0
        total_weight = 0
        
        for placed_id in ctx.placed_macros:
            shared_nets = ctx.get_shared_nets(node_id, placed_id)
            weight = len(shared_nets)
            if weight > 0:
                placed_pos = ctx.placed_macros[placed_id]
                weighted_cx += placed_pos.get("center_loc_x", 0) * weight
                weighted_cy += placed_pos.get("center_loc_y", 0) * weight
                total_weight += weight
        
        if total_weight == 0:
            return -(ctx.get_node_attr(node_id, 'degree', 0) * 10 + 
                    ctx.get_node_attr(node_id, 'area', 0) * 0.0001)
        
        # 计算弹簧势能
        total_potential = 0
        for placed_id in ctx.placed_macros:
            shared_nets = ctx.get_shared_nets(node_id, placed_id)
            if shared_nets:
                k = self.spring_constant * len(shared_nets)
                total_potential -= k * 10
        
        return total_potential
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))
    
    def get_priority_code(self) -> str:
        return """
class SpringPotentialOrder(DynamicOrderGenerator):
    name = "spring_potential"
    description = "Spring potential model: nets as springs, minimize potential energy"
    
    def __init__(self, spring_constant: float = 1.0):
        self.spring_constant = spring_constant
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        if not ctx.placed_macros:
            return -ctx.get_node_attr(node_id, 'degree', 0) * 100
        
        weighted_cx, weighted_cy = 0, 0
        total_weight = 0
        
        for placed_id in ctx.placed_macros:
            shared_nets = ctx.get_shared_nets(node_id, placed_id)
            weight = len(shared_nets)
            if weight > 0:
                placed_pos = ctx.placed_macros[placed_id]
                weighted_cx += placed_pos.get("center_loc_x", 0) * weight
                weighted_cy += placed_pos.get("center_loc_y", 0) * weight
                total_weight += weight
        
        if total_weight == 0:
            return -(ctx.get_node_attr(node_id, 'degree', 0) * 10 + 
                    ctx.get_node_attr(node_id, 'area', 0) * 0.0001)
        
        total_potential = 0
        for placed_id in ctx.placed_macros:
            shared_nets = ctx.get_shared_nets(node_id, placed_id)
            if shared_nets:
                k = self.spring_constant * len(shared_nets)
                total_potential -= k * 10
        
        return total_potential
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))
        """


class FieldPotentialOrder(DynamicOrderGenerator):
    """势能场模型"""
    name = "field_potential"
    description = "Field potential model: placed macros generate attractive field"
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        if not ctx.placed_macros:
            return -ctx.get_node_attr(node_id, 'degree', 0) * 100
        
        field_energy = 0
        for placed_id in ctx.placed_macros:
            shared_nets = ctx.get_shared_nets(node_id, placed_id)
            if shared_nets:
                field_energy -= len(shared_nets) * 10
        
        field_energy -= ctx.get_node_attr(node_id, 'degree', 0) * 5
        return field_energy
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))
    
    def get_priority_code(self) -> str:
        return """
class FieldPotentialOrder(DynamicOrderGenerator):
    name = "field_potential"
    description = "Field potential model: placed macros generate attractive field"
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        if not ctx.placed_macros:
            return -ctx.get_node_attr(node_id, 'degree', 0) * 100
        
        field_energy = 0
        for placed_id in ctx.placed_macros:
            shared_nets = ctx.get_shared_nets(node_id, placed_id)
            if shared_nets:
                field_energy -= len(shared_nets) * 10
        
        field_energy -= ctx.get_node_attr(node_id, 'degree', 0) * 5
        return field_energy
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))"""


class GradientForceOrder(DynamicOrderGenerator):
    """梯度下降力模型"""
    name = "gradient_force"
    description = "Gradient descent: prioritize macros that reduce HPWL most"
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        if not ctx.placed_macros:
            return -ctx.get_node_attr(node_id, 'degree', 0) * 100
        
        delta_hpwl = 0
        node_nets = ctx.node_nets.get(node_id, [])
        
        for net_id in node_nets:
            if net_id in ctx.hpwl_info:
                bbox = ctx.hpwl_info[net_id]
                current_hpwl = (bbox["x_max"] - bbox["x_min"]) + (bbox["y_max"] - bbox["y_min"])
                delta_hpwl += current_hpwl * 0.1
            else:
                delta_hpwl -= 100
        
        force = -delta_hpwl
        force -= ctx.get_node_attr(node_id, 'degree', 0) * 10
        return force
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))
    
    def get_priority_code(self) -> str:
        return """
class GradientForceOrder(DynamicOrderGenerator):
    name = "gradient_force"
    description = "Gradient descent: prioritize macros that reduce HPWL most"
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        if not ctx.placed_macros:
            return -ctx.get_node_attr(node_id, 'degree', 0) * 100
        
        delta_hpwl = 0
        node_nets = ctx.node_nets.get(node_id, [])
        
        for net_id in node_nets:
            if net_id in ctx.hpwl_info:
                bbox = ctx.hpwl_info[net_id]
                current_hpwl = (bbox["x_max"] - bbox["x_min"]) + (bbox["y_max"] - bbox["y_min"])
                delta_hpwl += current_hpwl * 0.1
            else:
                delta_hpwl -= 100
        
        force = -delta_hpwl
        force -= ctx.get_node_attr(node_id, 'degree', 0) * 10
        return force
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))"""

class EntropyOrder(DynamicOrderGenerator):
    """熵模型"""
    name = "entropy"
    description = "Entropy model: prioritize macros that reduce uncertainty most"
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        if not ctx.placed_macros:
            return -ctx.get_node_attr(node_id, 'degree', 0) * 100
        
        determined_connections = 0
        undetermined_connections = 0
        
        for net_id in ctx.node_nets.get(node_id, []):
            nodes_in_net = ctx.net_info[net_id]["nodes"].keys()
            if ctx.placed_net_counts is None:
                placed_in_net = sum(1 for n in nodes_in_net if n in ctx.placed_macros)
            else:
                placed_in_net = ctx.placed_net_counts.get(net_id, 0)
            unplaced_in_net = len(nodes_in_net) - placed_in_net - 1
            
            if placed_in_net > 0:
                determined_connections += placed_in_net
            undetermined_connections += unplaced_in_net
        
        if undetermined_connections > 0:
            entropy_reduction = determined_connections / (undetermined_connections + 1)
        else:
            entropy_reduction = determined_connections
        
        priority = entropy_reduction * ctx.get_node_attr(node_id, 'degree', 0)
        return -priority
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))
    
    def get_priority_code(self) -> str:
        return """
class EntropyOrder(DynamicOrderGenerator):
    name = "entropy"
    description = "Entropy model: prioritize macros that reduce uncertainty most"
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        if not ctx.placed_macros:
            return -ctx.get_node_attr(node_id, 'degree', 0) * 100
        
        determined_connections = 0
        undetermined_connections = 0
        
        for net_id in ctx.node_nets.get(node_id, []):
            nodes_in_net = ctx.net_info[net_id]["nodes"].keys()
            placed_in_net = sum(1 for n in nodes_in_net if n in ctx.placed_macros)
            unplaced_in_net = len(nodes_in_net) - placed_in_net - 1
            
            if placed_in_net > 0:
                determined_connections += placed_in_net
            undetermined_connections += unplaced_in_net
        
        if undetermined_connections > 0:
            entropy_reduction = determined_connections / (undetermined_connections + 1)
        else:
            entropy_reduction = determined_connections
        
        priority = entropy_reduction * ctx.get_node_attr(node_id, 'degree', 0)
        return -priority
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))"""


class HamiltonianOrder(DynamicOrderGenerator):
    """哈密顿动力学模型"""
    name = "hamiltonian"
    description = "Hamiltonian dynamics: H = T + V, minimize total energy"
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        if not ctx.placed_macros:
            return -ctx.get_node_attr(node_id, 'degree', 0) * 100
        
        # 势能部分（使用弹簧势能）
        V = SpringPotentialOrder().compute_priority(node_id, ctx)
        
        # 动能部分
        x = ctx.get_node_attr(node_id, 'x', 0)
        y = ctx.get_node_attr(node_id, 'y', 0)
        scaled_x, scaled_y = scale_macro_to_grid(x, y, ctx.grid_size)
        
        available_positions = (ctx.grid_num - scaled_x) * (ctx.grid_num - scaled_y)
        available_positions -= len(ctx.placed_macros) * scaled_x * scaled_y
        available_positions = max(1, available_positions)
        
        T = 1000 / available_positions
        H = T + V
        
        return H
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))
    
    def get_priority_code(self) -> str:
        return """
class HamiltonianOrder(DynamicOrderGenerator):
    name = "hamiltonian"
    description = "Hamiltonian dynamics: H = T + V, minimize total energy"
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        if not ctx.placed_macros:
            return -ctx.get_node_attr(node_id, 'degree', 0) * 100
        
        # 势能部分（使用弹簧势能）
        V = SpringPotentialOrder().compute_priority(node_id, ctx)
        
        # 动能部分
        x = ctx.get_node_attr(node_id, 'x', 0)
        y = ctx.get_node_attr(node_id, 'y', 0)
        scaled_x, scaled_y = scale_macro_to_grid(x, y, ctx.grid_size)
        
        available_positions = (ctx.grid_num - scaled_x) * (ctx.grid_num - scaled_y)
        available_positions -= len(ctx.placed_macros) * scaled_x * scaled_y
        available_positions = max(1, available_positions)
        
        T = 1000 / available_positions
        H = T + V
        
        return H
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))"""


class DynamicUrgencyOrder(DynamicOrderGenerator):
    """紧迫性模型"""
    name = "dynamic_urgency"
    description = "Urgency model: degree / available_positions"
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        x = ctx.get_node_attr(node_id, 'x', 0)
        y = ctx.get_node_attr(node_id, 'y', 0)
        scaled_x, scaled_y = scale_macro_to_grid(x, y, ctx.grid_size)
        
        # 估算可用位置
        available = (ctx.grid_num - scaled_x + 1) * (ctx.grid_num - scaled_y + 1)
        available -= len(ctx.placed_macros) * 4  # 简化估计
        available = max(1, available)
        
        urgency = ctx.get_node_attr(node_id, 'degree', 0) / math.sqrt(available)
        urgency += ctx.get_node_attr(node_id, 'area', 0) / available * 0.001
        
        return -urgency
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))
    
    def get_priority_code(self) -> str:
        return """
class DynamicUrgencyOrder(DynamicOrderGenerator):
    name = "dynamic_urgency"
    description = "Urgency model: degree / available_positions"
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        x = ctx.get_node_attr(node_id, 'x', 0)
        y = ctx.get_node_attr(node_id, 'y', 0)
        scaled_x, scaled_y = scale_macro_to_grid(x, y, ctx.grid_size)
        
        # 估算可用位置
        available = (ctx.grid_num - scaled_x + 1) * (ctx.grid_num - scaled_y + 1)
        available -= len(ctx.placed_macros) * 4  # 简化估计
        available = max(1, available)
        
        urgency = ctx.get_node_attr(node_id, 'degree', 0) / math.sqrt(available)
        urgency += ctx.get_node_attr(node_id, 'area', 0) / available * 0.001
        
        return -urgency
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))"""


# ============================================================================
# 注册表和工厂
# ============================================================================

class OrderGeneratorRegistry:
    """顺序生成器注册表"""
    
    _generators: Dict[str, OrderGenerator] = {}
    
    @classmethod
    def register(cls, generator: OrderGenerator):
        """注册一个生成器"""
        cls._generators[generator.name] = generator
    
    @classmethod
    def get(cls, name: str) -> OrderGenerator:
        """获取生成器"""
        if name not in cls._generators:
            raise ValueError(f"Unknown order generator: {name}. "
                           f"Available: {list(cls._generators.keys())}")
        return cls._generators[name]
    
    @classmethod
    def list_all(cls) -> List[str]:
        """列出所有可用的生成器"""
        return list(cls._generators.keys())
    
    @classmethod
    def list_static(cls) -> List[str]:
        """列出静态生成器"""
        return [name for name, gen in cls._generators.items() if gen.is_static]
    
    @classmethod
    def list_dynamic(cls) -> List[str]:
        """列出动态生成器"""
        return [name for name, gen in cls._generators.items() if not gen.is_static]
    
    @classmethod
    def describe_all(cls) -> str:
        """描述所有生成器"""
        lines = ["Available Order Generators:", "=" * 50]
        
        lines.append("\n[Static Methods]")
        for name in cls.list_static():
            gen = cls._generators[name]
            lines.append(f"  - {name}: {gen.description}")
        
        lines.append("\n[Dynamic Methods]")
        for name in cls.list_dynamic():
            gen = cls._generators[name]
            lines.append(f"  - {name}: {gen.description}")
        
        return "\n".join(lines)


# 注册所有内置生成器
def _register_builtin_generators():
    """注册所有内置的生成器"""
    generators = [
        # 静态方法
        AreaDescOrder(),
        # AreaAscOrder(),
        DegreeDescOrder(),
        # DegreeAscOrder(),
        NetAreaDescOrder(),
        # NetAreaAscOrder(),
        AreaDegreeDescOrder(),
        DegreeAreaDescOrder(),
        # RandomOrder(),
        
        # 动态方法
        # DynamicConnectivityOrder(),
        SpringPotentialOrder(),
        FieldPotentialOrder(),
        # GradientForceOrder(),
        EntropyOrder(),
        HamiltonianOrder(),
        # DynamicUrgencyOrder(),
    ]
    
    for gen in generators:
        OrderGeneratorRegistry.register(gen)


_register_builtin_generators()


# ============================================================================
# LLM生成的自定义策略模板
# ============================================================================

class CustomOrderGenerator(OrderGenerator):
    """
    自定义顺序生成器模板
    
    用于LLM生成的策略。只需实现compute_priority方法即可。
    
    示例LLM提示:
    -------------
    请生成一个新的macro排序策略。你需要实现compute_priority函数。
    
    输入:
    - node_id: str - 待评估的macro ID
    - ctx: PlacementContext - 包含以下信息:
        - ctx.get_node_attr(node_id, 'area') - macro面积
        - ctx.get_node_attr(node_id, 'degree') - 连接度
        - ctx.placed_macros - 已放置的macros字典
        - ctx.remaining_macros - 剩余待放置的macros集合
        - ctx.get_shared_nets(node_a, node_b) - 获取两个macro共享的nets
    
    输出:
    - float: 优先级分数，越小越优先放置
    
    示例:
    ```python
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        area = ctx.get_node_attr(node_id, 'area', 0)
        degree = ctx.get_node_attr(node_id, 'degree', 0)
        return -(area * degree)  # 面积*连接度越大越优先
    ```
    """
    name = "custom"
    description = "Custom order generator (template for LLM-generated strategies)"
    is_static = False
    
    def __init__(self, name: str, description: str, 
                 priority_fn: Callable[[str, PlacementContext], float],
                 is_static: bool = False):
        self.name = name
        self.description = description
        self.is_static = is_static
        self._priority_fn = priority_fn
    
    def compute_priority(self, node_id: str, ctx: PlacementContext) -> float:
        return self._priority_fn(node_id, ctx)
    
    def generate_order(self, ctx: PlacementContext) -> List[str]:
        nodes = list(ctx.remaining_macros) if ctx.remaining_macros else list(ctx.node_info.keys())
        return sorted(nodes, key=lambda x: self.compute_priority(x, ctx))
    
    def select_next(self, ctx: PlacementContext) -> Optional[str]:
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))


def create_custom_generator(name: str, description: str, priority_code: str) -> OrderGenerator:
    """
    从代码字符串创建自定义生成器
    
    支持两种代码格式:
    1. 完整类定义 - 继承自 OrderGenerator 或 DynamicOrderGenerator
    2. 函数体代码 - 旧格式，仅包含 compute_priority 函数体
    
    Args:
        name: 策略名称
        description: 策略描述
        priority_code: 类定义代码或compute_priority函数体
        
    Returns:
        OrderGenerator实例
    
    Example (新格式 - 类定义):
        >>> code = '''
        ... class MyStrategy(DynamicOrderGenerator):
        ...     name = "my_strategy"
        ...     description = "My custom strategy"
        ...     is_static = False
        ...     
        ...     def compute_priority(self, node_id: str, ctx) -> float:
        ...         return -ctx.get_node_attr(node_id, 'degree', 0)
        ...     
        ...     def select_next(self, ctx):
        ...         if not ctx.remaining_macros:
        ...             return None
        ...         return min(ctx.remaining_macros, key=lambda x: self.compute_priority(x, ctx))
        ... '''
        >>> gen = create_custom_generator("my_strategy", "My custom strategy", code)
    
    Example (旧格式 - 函数体):
        >>> code = '''
        ... area = ctx.get_node_attr(node_id, 'area', 0)
        ... degree = ctx.get_node_attr(node_id, 'degree', 0)
        ... return -(area * 0.5 + degree * 100)
        ... '''
        >>> gen = create_custom_generator("my_strategy", "My custom strategy", code)
    """
    code = priority_code.strip()
    
    # 检测是否为类定义格式
    if code.startswith("class "):
        return _create_generator_from_class_code(name, description, code)
    else:
        return _create_generator_from_function_code(name, description, code)


def _create_generator_from_class_code(name: str, description: str, class_code: str) -> OrderGenerator:
    """从完整类定义创建生成器"""
    import re
    from typing import Optional, List, Dict, Set, Any, Tuple
    
    # 准备执行环境 - 包含所有必要的导入
    exec_globals = {
        # 基础模块
        "math": math,
        "np": np,
        "random": random,
        # 类型注解
        "Optional": Optional,
        "List": List,
        "Dict": Dict,
        "Set": Set,
        "Any": Any,
        "Tuple": Tuple,
        # 基类
        "OrderGenerator": OrderGenerator,
        "DynamicOrderGenerator": DynamicOrderGenerator,
        "PlacementContext": PlacementContext,
    }
    
    local_vars = {}
    
    try:
        exec(class_code, exec_globals, local_vars)
    except Exception as e:
        raise ValueError(f"执行类代码失败: {e}\n代码:\n{class_code}")
    
    # 找到定义的类
    generator_class = None
    for var_name, var_value in local_vars.items():
        if isinstance(var_value, type) and issubclass(var_value, OrderGenerator):
            generator_class = var_value
            break
    
    if generator_class is None:
        raise ValueError(f"未找到 OrderGenerator 子类，定义的变量: {list(local_vars.keys())}")
    
    # 实例化
    try:
        instance = generator_class()
        return instance
    except Exception as e:
        raise ValueError(f"实例化类失败: {e}")


def _create_generator_from_function_code(name: str, description: str, func_code: str) -> OrderGenerator:
    """从函数体代码创建生成器（旧格式兼容）"""
    # 构建完整的函数
    full_func_code = f"""
def _priority_fn(node_id, ctx):
{chr(10).join('    ' + line for line in func_code.strip().split(chr(10)))}
"""
    
    # 执行代码创建函数
    local_vars = {}
    exec(full_func_code, {"math": math, "np": np}, local_vars)
    priority_fn = local_vars["_priority_fn"]
    
    return CustomOrderGenerator(name, description, priority_fn)


# ============================================================================
# 便捷函数
# ============================================================================

def get_order_generator(name: str) -> OrderGenerator:
    """获取指定名称的顺序生成器"""
    return OrderGeneratorRegistry.get(name)


def generate_order(ctx: PlacementContext, method: str = "net_area_desc") -> List[str]:
    """使用指定方法生成放置顺序"""
    generator = get_order_generator(method)
    return generator.generate_order(ctx)


def select_next_macro(ctx: PlacementContext, method: str = "spring_potential") -> Optional[str]:
    """使用指定方法选择下一个要放置的macro"""
    generator = get_order_generator(method)
    return generator.select_next(ctx)


# ============================================================================
# 与现有代码的兼容接口
# ============================================================================

def create_context_from_placedb(placedb, grid_num: int, grid_size: GridSize,
                                 placed_macros: Dict = None,
                                 hpwl_info: Dict = None, *,
                                 build_pair_connectivity: bool = True) -> PlacementContext:
    """
    从PlaceDB创建PlacementContext
    
    用于与现有代码兼容
    """
    return PlacementContext(
        node_info=dict(placedb.node_info),
        net_info=dict(placedb.net_info),
        grid_num=grid_num,
        grid_size=grid_size,
        placed_macros=placed_macros or {},
        hpwl_info=hpwl_info or {},
        build_pair_connectivity=build_pair_connectivity,
    )


def rank_macros_unified(placedb, grid_num: int, grid_size: GridSize,
                        strategy: str = "net_area_desc") -> List[str]:
    """
    统一的排序接口（替代原来的rank_macros）
    """
    ctx = create_context_from_placedb(placedb, grid_num, grid_size)
    return generate_order(ctx, strategy)


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == "__main__":
    print(OrderGeneratorRegistry.describe_all())
    
    print("\n" + "=" * 50)
    print("Testing custom generator creation...")
    
    # 测试自定义生成器
    custom_code = """
area = ctx.get_node_attr(node_id, 'area', 0)
degree = ctx.get_node_attr(node_id, 'degree', 0)
# 综合考虑面积和连接度，但给连接度更高权重
score = area * 0.001 + degree * 10
# 如果有已放置的macros，考虑连接性
if ctx.placed_macros:
    connectivity = sum(len(ctx.get_shared_nets(node_id, pid)) for pid in ctx.placed_macros)
    score += connectivity * 5
return -score
"""
    
    custom_gen = create_custom_generator(
        "llm_generated_v1",
        "LLM generated strategy: weighted area + degree + connectivity",
        custom_code
    )
    
    OrderGeneratorRegistry.register(custom_gen)
    print(f"Registered custom generator: {custom_gen.name}")
    print(f"Total generators: {len(OrderGeneratorRegistry.list_all())}")
