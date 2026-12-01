"""Explicit geometry and polling quotas; no GPU dependency."""
import math


def quota(blocks, fraction):
    if blocks < 1 or not 0 < fraction <= 1:
        raise ValueError('Positive block count and 0 < fraction <= 1 required')
    return max(1, math.ceil(blocks * fraction))


def attention_grid(tokens, height, width, world, axis='height'):
    """UNet spatial token count and original image aspect ratio determine grid."""
    total = tokens * world
    h = math.isqrt(total * height // width)
    # Integer aspect arithmetic may round by one for non-square video grids.
    for candidate in range(max(1, h-2), h+3):
        if total % candidate == 0:
            w = total // candidate
            if candidate * width == w * height:
                if axis == 'height' and candidate % world == 0:
                    return candidate // world, w
                if axis == 'width' and w % world == 0:
                    return candidate, w // world
    raise ValueError(f'Cannot recover spatial grid: {tokens=}, {height=}, {width=}, {world=}, {axis=}')


def block_map(height, width, size):
    """Spatial indices per clipped tile; -1 is padding, never a real pixel."""
    if min(height, width, size) < 1:
        raise ValueError('Positive dimensions required')
    bh, bw = min(size, height), min(size, width)
    rows = []
    for r in range(0, height, bh):
        for c in range(0, width, bw):
            rows.append([(r+i)*width+c+j if r+i < height and c+j < width else -1
                         for i in range(bh) for j in range(bw)])
    return rows, bh, bw
