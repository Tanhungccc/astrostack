"""Prototype Siril rejection formulas against siril-master/src/tests/rejection_test.c vectors."""
import numpy as np

set1 = np.array([145, 125, 190, 135, 220, 130, 210, 3, 165, 165, 150, 350,
                 170, 180, 195, 440, 215, 135, 410, 40, 140, 175], dtype=np.float32)

def percentile_ref(stack, plow, phigh):
    v = stack.copy()
    m = np.median(v)
    if m == 0.0:
        return m, (0, 0)
    rej_low = m - v > m * np.float32(plow)
    rej_high = v - m > m * np.float32(phigh)
    kept = ~(rej_low | rej_high)
    if kept.sum() == 0:
        return m, (int(rej_low.sum()), int(rej_high.sum()))
    return v[kept].sum(dtype=np.float64) / kept.sum(), (int(rej_low.sum()), int(rej_high.sum()))

mean, rej = percentile_ref(set1, 0.3, 0.4)
print("percentile 0.3/0.4:", float(mean), rej, "expected mean=167.352936 rej=(2,3)")
mean, rej = percentile_ref(set1, 1.0, 1.0)
print("percentile 1.0/1.0:", float(mean), rej, "expected mean=152.0 rej=(0,3)")
