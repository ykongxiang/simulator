# Upstream software

This simulator implements the reaction system and explicit tau-leaping semantics
used by dyngen 1.1.1 and GillespieSSA2 0.3.0. The R exporter calls those packages
and inspects their reaction representation. Their sources and datasets are not
bundled here.

- dyngen: <https://github.com/dynverse/dyngen>
- GillespieSSA2: <https://github.com/rcannood/GillespieSSA2>
- CuPy: <https://github.com/cupy/cupy>
- NVIDIA CUDA/cuRAND: <https://developer.nvidia.com/curand>

Installations and use of these dependencies remain subject to their respective
licenses. No license grant for this repository's own source is specified yet.
