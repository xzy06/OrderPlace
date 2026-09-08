class ConnectedFirst(DynamicOrderGenerator):
    """Loadable class snippet for create_custom_generator; not a standalone script."""

    name = "connected_first_example"
    description = "Prioritize shared nets with placed macros"
    is_static = False

    def compute_priority(self, node_id, ctx):
        shared = sum(len(ctx.get_shared_nets(node_id, placed))
                     for placed in ctx.placed_macros)
        return -(shared * 10 + ctx.get_node_attr(node_id, "degree", 0))

    def select_next(self, ctx):
        if not ctx.remaining_macros:
            return None
        return min(ctx.remaining_macros,
                   key=lambda node: (self.compute_priority(node, ctx), node))
