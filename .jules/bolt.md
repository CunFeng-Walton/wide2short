# Bolt's performance notes

## 2025-03-30: spectral residual scaling

[Handcrafted saliency](../reframe/saliency/backends/handcrafted.py) needs the
original direction of each complex DFT coefficient, not its phase angle.
Computing `cv2.phase` and then `np.cos` and `np.sin` repeats trigonometry
across the entire frequency grid.

For magnitude `M`, the direction is `(real / M, imag / M)` when `M` is nonzero.
Scale both components by `np.exp(spectral_residual) / (magnitude + 1e-6)` instead.
The epsilon avoids division by zero and affects very small coefficients.
Check the resulting maps, not just the runtime, when changing that guard.
