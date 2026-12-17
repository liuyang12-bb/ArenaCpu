# Philly trace excerpt for Task 4.20

Source: Microsoft Research, Project Fiddle, [Philly traces](https://github.com/msr-fiddle/philly-traces/tree/29a1b87fa2d9ed80b83c9e3a37f3a88d382b031d),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [original license](https://github.com/msr-fiddle/philly-traces/blob/29a1b87fa2d9ed80b83c9e3a37f3a88d382b031d/LICENSE) and
Jeon et al., [Analysis of Large-Scale Multi-Tenant GPU Clusters for DNN Training
Workloads](https://arxiv.org/abs/1901.05758), USENIX ATC 2019.

Changes made for this experiment include filtering jobs, sorting by submission,
selecting eight contiguous windows within the eligible sequence, replacing IDs with
local aliases, subtracting each window's first submission, calculating the duration
of the sole attempt and counting its GPUs. Each input row contains only those four
derived fields. The derived trace excerpts retain CC BY 4.0 attribution.
The simulated hardware, models and resource profiles are supplied separately.
