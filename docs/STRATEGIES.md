# Ordering strategy interface

`OrderGenerator` supports static and dynamic strategies. `PlacementContext` provides:

| Field / method | Meaning |
| --- | --- |
| `node_info` | Macro attributes; `x` and `y` are width and height |
| `get_node_attr(id, name, default)` | Safe attribute lookup, e.g. area and degree |
| `remaining_macros` | IDs still to place |
| `placed_macros` | Placed locations and macro dimensions |
| `node_nets` / `net_info` | Macro-to-net incidence and net pins |
| `get_shared_nets(a, b)` | Nets shared by two macros |
| `hpwl_info` | Current per-net bounding boxes |
| `grid_num` / `grid_size` | Grid count and scalar or two-axis step |

## Static example

```python
class AreaFirst(OrderGenerator):
    name = "area_first_example"
    description = "Place larger macros first"
    is_static = True

    def generate_order(self, ctx):
        return sorted(ctx.remaining_macros,
                      key=lambda n: (-ctx.get_node_attr(n, "area", 0), n))
```

## Dynamic example

```python
class ConnectedFirst(DynamicOrderGenerator):
    name = "connected_first_example"
    description = "Prioritize connections to already placed macros"
    is_static = False

    def compute_priority(self, node_id, ctx):
        shared = sum(len(ctx.get_shared_nets(node_id, placed))
                     for placed in ctx.placed_macros)
        return -(shared * 10 + ctx.get_node_attr(node_id, "degree", 0))

    def select_next(self, ctx):
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros,
                   key=lambda n: (self.compute_priority(n, ctx), n))
```

For LLM responses, wrap the complete class in `<CODE_SNIPPET>...</CODE_SNIPPET>`. The evaluator injects `OrderGenerator`, `DynamicOrderGenerator`, `PlacementContext`, `math`, `np`, `random` and common typing names. The class should have a unique `name`, a `description`, and a constructor requiring no arguments. Return a complete permutation for static strategies and a remaining macro ID at each dynamic step.

`create_custom_generator(name, description, code)` also accepts a legacy priority-function body. Complete classes should begin with `class`; the full-class loader does not accept arbitrary standalone scripts. See `examples/connected_first.py` for a loadable class snippet.

Keep strategy names unique across a search because population deduplication uses names. Stored code is executed during evaluation and replay; use trusted code in an isolated experiment environment.
