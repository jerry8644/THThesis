"""Only connect existing production functions here; never implement algorithms here.

Example after a real feature exists:
    from formal.some_module import actual_function
    IMPLEMENTATIONS["quantize_half_even"] = actual_function

A thin adapter may rename arguments/normalize outputs. It must call production code.
No constant answers, duplicate algorithms, or fake proof acceptance are allowed.
"""
IMPLEMENTATIONS = {}
