---
orphan: true
---

# SPECTUB all-views-cache interference

Separately configured STIR/SIRF `SPECTUB` acquisition matrices can share cached
views, corrupting `ResidualCorrection` updates. Disable all-views caching on
every participating matrix (both the fast model and any separate accurate
SPECTUB model):

```python
matrix.set_keep_all_views_in_cache(False)
```

In SIRF 3.10.1 / STIR 6.4 with SIMIND V8.0 (tested 2026-10-09), disabling this
cache reduced the maximum first-update residual error against a fresh
projection from `0.0222821` to `1.55e-6`.
