# JPEG zigzag order for the 64 coefficients of one 8x8 block.
#
# dct_utils.read_dct stores the coefficients in row order: index = row * 8 + column,
# so index 0 is the DC value (top-left) and index 63 is the highest frequency (bottom-right).
# The zigzag order walks the block diagonal by diagonal, starting at the top-left corner,
# so it goes from the lowest frequencies to the highest ones.
#
# ZIGZAG[i] is the row-order index of the i-th coefficient in zigzag order.
# ZIGZAG[:k] are the k lowest-frequency coefficients.


def zigzag_order(size=8):
    positions = [(row, column) for row in range(size) for column in range(size)]
    # one diagonal = all positions with the same row + column;
    # odd diagonals are walked downwards, even diagonals upwards
    positions.sort(key=lambda p: (p[0] + p[1], p[0] if (p[0] + p[1]) % 2 else -p[0]))
    return [row * size + column for row, column in positions]


ZIGZAG = zigzag_order()
