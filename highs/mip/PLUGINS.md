# The cuts that come with the solver

[`HighsPlugins.cpp`](HighsPlugins.cpp) lists these six in the order in which they
run. The option `mip_plugins=-NAME` switches one off, and a
[plug-in](../../plugins/README.md) can add another. Each card says what a part is
for and which forms it has to handle, so that a new version can be held against
it. CUT numbers are entries in the
[catalog of experiments](https://github.com/mark-lawrenson/mip-testbench/blob/main/experiments/directions/cuts.md).

`unit_tests cuts-in-log-hold` tests the cuts of `tableau`, `path` and `mod_k` one
by one on drawn models. The others have no such test here yet.

## subtour

| | |
| --- | --- |
| Code | `HighsSubtourSeparator.cpp` |
| Purpose | Tours and vehicle routes whose order is kept by times and a big-M |
| Handles | Rows `t_j >= t_i + w` that one binary or several switch on. Places with one time, or with one for each vehicle. Tours in which at most one arc enters each place, or at most one leaves it |
| Leaves alone | Models in which no cycle of three places is possible |
| Runs | At the root, before the others, until it finds no violated row |
| Worth | 0.53 (0.46 to 0.62) of the LP iterations on 400 drawn tours |
| History | CUT-79. Rows for single cycles alone were far too weak |

## tableau

| | |
| --- | --- |
| Code | `HighsTableauSeparator.cpp` |
| Purpose | Any model: rounds a row of the simplex tableau |
| Handles | Rows in which an integer column is basic and has a fractional value |
| Runs | At the root and at the nodes |
| Worth | Not measured alone |
| History | From HiGHS |

## path

| | |
| --- | --- |
| Code | `HighsPathSeparator.cpp` |
| Purpose | Flows and stocks: adds up rows along a path of continuous columns, and rounds the sum |
| Handles | Paths of up to six rows, through columns that are strictly between their bounds |
| Runs | At the root and at the nodes |
| Worth | Not measured alone. Switched off at the nodes, it cost one model of three 13% more LP iterations and the others nothing |
| History | From HiGHS. CUT-65 and CUT-76 made it faster with the same cuts, since almost all rows that it tries give none |

## mod_k

| | |
| --- | --- |
| Code | `HighsModkSeparator.cpp` |
| Purpose | Models with small whole coefficients: adds up rows so that every coefficient can be divided by 2, 3, 5 or 7, and the side can't |
| Handles | Integer rows, and rows whose continuous columns are at a bound |
| Runs | At the root. At the nodes only with `mip_separation_by_yield=false` |
| Worth | Not measured alone at the root. At the nodes it hardly ever moved the bound |
| History | From HiGHS. CUT-10 took it off the nodes |

## machine_scheduling

| | |
| --- | --- |
| Code | `HighsMachineSchedSeparator.cpp` |
| Purpose | Jobs that one machine does one after the other |
| Handles | Rows of two start times, with coefficients 1 and -1, and one binary that decides the order of both jobs. At least three jobs of which each pair has such rows |
| Leaves alone | All groups of jobs but the largest one that it finds, and all release dates but the earliest |
| Runs | Once for each root and each worker. It is the only one of the six that writes outside the pool of cuts: binaries that say the same about two jobs go into the clique table |
| Worth | Not measured alone |
| History | From HiGHS. CUT-39 covers all groups and release dates. That took 0.28 of the LP iterations on drawn models and helped one real file, so it didn't land |

## network

| | |
| --- | --- |
| Code | `HighsNetworkCutSeparator.cpp` |
| Purpose | Networks in which an arc costs something to open |
| Handles | Nodes whose coefficients all have the same size, and arcs `flow <= capacity * open` with an integer column |
| Leaves alone | Models where fewer than half of the tested nodes are short, or fewer than half of the fractional columns are on arcs |
| Runs | At the root of the main model |
| Worth | 0.80 (0.71 to 0.91) of the LP iterations on the 35 drawn networks where it ran |
| History | CUT-05 |
