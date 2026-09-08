from typing import Tuple, Union


GridSize = Union[int, float, Tuple[float, float]]


grid_setting = {"adaptec1": {"grid_num": 160, "grid_size": 72}, "adaptec2": {"grid_num": 158, "grid_size": 96}, "adaptec3": {"grid_num": 113, "grid_size": 216}, "adaptec4": {"grid_num": 108, "grid_size": 216}, "bigblue1": {"grid_num": 160, "grid_size": 72}, "bigblue2": {"grid_num": 376, "grid_size": 50}, "bigblue3": {"grid_num": 234, "grid_size": 119}, "bigblue4": {"grid_num": 273, "grid_size": 119},"ariane":{"grid_num": 357, "grid_size": 1},
                # superblue uses DB units that are 1000x the tuple values used in paper/config tables.
                "superblue1": {"grid_num": 84, "grid_size": (535000,196000)},"superblue3": {"grid_num": 84, "grid_size": (608000,197000)},
                "superblue4": {"grid_num": 84, "grid_size": (354000,197000)},"superblue5": {"grid_num": 84, "grid_size": (589000,271000)},
                "superblue7": {"grid_num": 84, "grid_size": (379000,339000)},"superblue10": {"grid_num": 84, "grid_size": (518000,369000)},
                "superblue16": {"grid_num": 84, "grid_size": (353000,192000)},"superblue18": {"grid_num": 84, "grid_size": (289000,192000)},}

                # "superblue1": {"grid_num": 84, "grid_size": (535,196)},"superblue3": {"grid_num": 84, "grid_size": (608,197)},
                # "superblue4": {"grid_num": 84, "grid_size": (354,197)},"superblue5": {"grid_num": 84, "grid_size": (589,271)},
                # "superblue7": {"grid_num": 84, "grid_size": (379,339)},"superblue10": {"grid_num": 84, "grid_size": (518,369)},
                # "superblue16": {"grid_num": 84, "grid_size": (353,192)},"superblue18": {"grid_num": 84, "grid_size": (289,192)},}


my_inf = 999999999999


def split_grid_size(grid_size: GridSize) -> Tuple[float, float]:
    if isinstance(grid_size, (tuple, list)):
        if len(grid_size) != 2:
            raise ValueError(f"grid_size tuple must have length 2, got {grid_size}")
        return float(grid_size[0]), float(grid_size[1])
    step = float(grid_size)
    return step, step


def scale_macro_to_grid(width: float, height: float, grid_size: GridSize) -> Tuple[int, int]:
    grid_size_x, grid_size_y = split_grid_size(grid_size)
    return int(-(-width // grid_size_x)), int(-(-height // grid_size_y))


def grid_cell_center(
    loc_x: int,
    loc_y: int,
    width: float,
    height: float,
    grid_size: GridSize,
) -> Tuple[float, float]:
    grid_size_x, grid_size_y = split_grid_size(grid_size)
    return grid_size_x * loc_x + 0.5 * width, grid_size_y * loc_y + 0.5 * height


def grid_cell_bottom_left(
    loc_x: int,
    loc_y: int,
    grid_size: GridSize,
    offset_x: float = 0,
    offset_y: float = 0,
) -> Tuple[float, float]:
    grid_size_x, grid_size_y = split_grid_size(grid_size)
    return grid_size_x * loc_x + offset_x, grid_size_y * loc_y + offset_y


def grid_indices_from_coords(x: float, y: float, grid_size: GridSize) -> Tuple[float, float]:
    grid_size_x, grid_size_y = split_grid_size(grid_size)
    return x / grid_size_x, y / grid_size_y