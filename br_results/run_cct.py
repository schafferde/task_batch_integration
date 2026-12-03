import numpy as np
from scipy.special import betainc


def cauchy_combination_test(
    p_values,
    weights=None,
    clip_min=1e-15,
    clip_max=1.0 - 1e-15,
):
    """
    Compute the Cauchy combination test statistic and combined p-value.

    Parameters
    ----------
    p_values : array-like of float
        1D array of input p-values in (0, 1].
    weights : array-like of float, optional
        Non-negative weights. If None, equal weights (1 / k) are used.
        Weights are normalized to sum to 1.
    clip_min : float, optional
        Lower bound to clip p-values so tan(pi * (0.5 - p)) does not overflow.
        Default is 1e-15.
    clip_max : float, optional
        Upper bound to clip p-values near 1. Default is 1 - 1e-15.

    Returns
    -------
    stat : float
        Cauchy combination test statistic T.
    p_combined : float
        Combined p-value in [0, 1].
    """
    p = np.asarray(p_values, dtype=np.float64).ravel()
    if p.size == 0:
        raise ValueError("p_values must be non-empty.")
    if np.any(np.isnan(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("All p_values must be in [0, 1] and not NaN.")

    k = p.size
    if weights is None:
        w = np.full(k, 1.0 / k, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.shape != p.shape:
            raise ValueError("weights must have the same shape as p_values.")
        if np.any(np.isnan(w)) or np.any(w < 0.0):
            raise ValueError("All weights must be non-negative and not NaN.")
        w_sum = np.sum(w)
        if w_sum <= 0.0:
            raise ValueError("Sum of weights must be positive.")
        w = w / w_sum

    # Clip extreme values to prevent tan() overflow when p -> 0
    p_clipped = np.clip(p, clip_min, clip_max)

    # Transform p-values via tan(pi * (0.5 - p))
    t_terms = w * np.tan(np.pi * (0.5 - p_clipped))
    stat = float(np.sum(t_terms))

    # For very large positive T, 0.5 - arctan(T)/pi suffers catastrophic cancellation.
    # Using arctan(T) + arctan(1/T) = pi/2 for T > 0 gives:
    # P(Cauchy(0, 1) >= T) = arctan(1/T) / pi for large T.
    if stat > 1e12:
        p_combined = float(np.arctan(1.0 / stat) / np.pi)
    else:
        p_combined = float(0.5 - np.arctan(stat) / np.pi)

    p_combined = float(np.clip(p_combined, 0.0, 1.0))
    return stat, p_combined


if __name__ == "__main__":
    # Example 1: Equal weights across correlated tests
    rna_scale_pvals = [0.0005841296453649944, 0.00018793286893589034, 0.017968274315676203, 5.112410439845975e-07, 7.643217848702105e-07, 1.4518331396248614e-05]
    stat, p_comb = cauchy_combination_test(rna_scale_pvals)
    print(f"RNA scale combined p = {p_comb:.6e}")

    rna_center_pvals = [0.00031453202952121405, 0.0008390890192865362, 0.07626445554807776, 1.511510829912976e-05, 8.036941835657587e-07, 0.24153825546436075]
    stat, p_comb = cauchy_combination_test(rna_center_pvals)
    print(f"RNA center combined p = {p_comb:.6e}")

    atac_scale_pvals = [0.0024296465249418094, 0.00881596342884612, 0.005996236305474258, 0.016100226315839437, 0.0014570904023091858, 0.0002052340695627178]
    stat, p_comb = cauchy_combination_test(atac_scale_pvals)
    print(f"ATAC scale combined p = {p_comb:.6e}")

    atac_center_pvals = [0.0011038982049603402, 2.4578807228484474e-06, 0.01617251551482516, 0.7581495381270779, 0.08378605504408776, 8.75739184832834e-05]
    stat, p_comb = cauchy_combination_test(atac_center_pvals)
    print(f"ATAC center combined p = {p_comb:.6e}")

