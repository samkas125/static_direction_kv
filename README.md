# Static Direction Selection for Compressed Key Caches

Code for the preprint by Aashka Shah\* and Samatva Kasat\* (Carnegie Mellon University, \*equal contribution).

## The idea

A low-rank key cache stores only some directions of each key. The usual choice is the leading directions of a fitted basis, which minimizes *average* error. Retrieval depends on something narrower: how the errors in one query-key score add up, since errors from different omitted directions can reinforce or cancel.

We measure this on calibration data. If `c_i` is the contribution of direction `i` to an attention score and `u` marks the omitted directions, the expected squared score error is

```
L(u) = uᵀ G u,    G = E[c cᵀ]
```

Our selector, **A0**, greedily swaps a few retained directions for omitted ones to reduce `L`, without letting the calibration loss on prose or code rise. The swaps are computed once, offline. Storage, projection width and bit depths stay fixed.

