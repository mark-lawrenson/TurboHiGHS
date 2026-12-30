# The cuts and heuristics that come with the solver

[`HighsPlugins.cpp`](HighsPlugins.cpp) lists them. The option `mip_plugins=-NAME`
switches one off, and a [plug-in](../../plugins/README.md) can add another. With
`log_dev_level=1` the solver reports what each has cost and brought. CUT and HEUR
numbers are entries in the
[catalog of experiments](https://github.com/mark-lawrenson/mip-testbench/blob/main/experiments/DIRECTIONS.md).

## Cuts

These six run in the order of the list. Each card says what a part is for and
which forms it has to handle, so that a new version can be held against it.

`unit_tests cuts-in-log-hold` tests the cuts of `tableau`, `path` and `mod_k` one
by one on drawn models. The others have no such test here yet.

### subtour

| | |
| --- | --- |
| Code | `HighsSubtourSeparator.cpp` |
| Purpose | Tours and vehicle routes whose order is kept by times and a big-M |
| Handles | Rows `t_j >= t_i + w` that one binary or several switch on. Places with one time, or with one for each vehicle. Tours in which at most one arc enters each place, or at most one leaves it |
| Leaves alone | Models in which no cycle of three places is possible |
| Runs | At the root, before the others, until it finds no violated row |
| Worth | 0.53 (0.46 to 0.62) of the LP iterations on 400 drawn tours |
| History | CUT-79. Rows for single cycles alone were far too weak |

### tableau

| | |
| --- | --- |
| Code | `HighsTableauSeparator.cpp` |
| Purpose | Any model: rounds a row of the simplex tableau |
| Handles | Rows in which an integer column is basic and has a fractional value |
| Runs | At the root and at the nodes |
| Worth | Not measured alone |
| History | From HiGHS. CUT-93 ends a call at the first rows that have given fewer cuts for their work than whole rounds |

### path

| | |
| --- | --- |
| Code | `HighsPathSeparator.cpp` |
| Purpose | Flows and stocks: adds up rows along a path of continuous columns, and rounds the sum |
| Handles | Paths of up to six rows, through columns that are strictly between their bounds |
| Runs | At the root and at the nodes |
| Worth | Not measured alone. Switched off at the nodes, it cost one model of three 13% more LP iterations and the others nothing |
| History | From HiGHS. CUT-65 and CUT-76 made it faster with the same cuts, since almost all rows that it tries give none |

### mod_k

| | |
| --- | --- |
| Code | `HighsModkSeparator.cpp` |
| Purpose | Models with small whole coefficients: adds up rows so that every coefficient can be divided by 2, 3, 5 or 7, and the side can't |
| Handles | Integer rows, and rows whose continuous columns are at a bound |
| Runs | At the root. At the nodes only with `mip_separation_by_yield=false` |
| Worth | Not measured alone at the root. At the nodes it hardly ever moved the bound |
| History | From HiGHS. CUT-10 took it off the nodes |

### machine_scheduling

| | |
| --- | --- |
| Code | `HighsMachineSchedSeparator.cpp` |
| Purpose | Jobs that one machine does one after the other |
| Handles | Rows of two start times, with coefficients 1 and -1, and one binary that decides the order of both jobs. At least three jobs of which each pair has such rows |
| Leaves alone | All groups of jobs but the largest one that it finds, and all release dates but the earliest |
| Runs | Once for each root and each worker. It is the only one of the six that writes outside the pool of cuts: binaries that say the same about two jobs go into the clique table |
| Worth | Not measured alone |
| History | From HiGHS. CUT-39 covers all groups and release dates. That took 0.28 of the LP iterations on drawn models and helped one real file, so it didn't land |

### network

| | |
| --- | --- |
| Code | `HighsNetworkCutSeparator.cpp` |
| Purpose | Networks in which an arc costs something to open |
| Handles | Nodes whose coefficients all have the same size, and arcs `flow <= capacity * open` with an integer column |
| Leaves alone | Models where fewer than half of the tested nodes are short, or fewer than half of the fractional columns are on arcs |
| Runs | At the root of the main model |
| Worth | 0.80 (0.71 to 0.91) of the LP iterations on the 35 drawn networks where it ran |
| History | CUT-05 |

## Heuristics

Their code is in [`HighsPrimalHeuristics.cpp`](HighsPrimalHeuristics.cpp). The
steps of the root in [`HighsRootNode.cpp`](HighsRootNode.cpp) and
`HighsTreeSearch::runHeuristics` say when each one runs. All of them are from
HiGHS, and they take any model. None can make an answer wrong, because every
solution is tested on the model of the user.

| Name | What it does | When it runs |
| --- | --- | --- |
| `zi_round` | Moves fractional columns to whole values, one at a time, while all rows hold | After each LP of the root. Off by default |
| `randomized_rounding` | Rounds each column of the LP solution up or down at random. An LP then chooses the continuous columns | After the first LP of the root. As long as there is no solution, also after each round of cuts and before a dive |
| `shifting` | Rounds, and moves other columns where that breaks a row | At the root, with the two above. Off by default |
| `central_rounding` | Rounds points between the first LP solution and the analytic centre | Once at the root, as soon as the centre is known |
| `root_reduced_cost` | Tightens bounds as if the best solution were close to the bound of the root, and solves the smaller MIP that is left | At the end of the root |
| `rens` | Fixes the columns that are whole in the LP solution, and solves the smaller MIP | At the end of the root. As long as there is no solution, also before a dive |
| `rins` | Fixes the columns on which the LP and the best solution agree, and solves the smaller MIP | Before a dive, once there is a solution |
| `feasibility_pump` | Goes back and forth between points of the LP and rounded ones | At the end of the root, if there is no solution yet |

- Switching off `rins`, `rens` or `root_reduced_cost` didn't pay on long models.
  Without one of the last two they take 1.02 to 1.05 times as long (HEUR-17).
- The pump has two signs of its costs swapped, as in HiGHS, and moves away from the
  rounded point. With the right signs it hardly found more (HEUR-41).
- `zi_round` and `shifting` are weaker than those of SCIP, and even good ones didn't
  pay here (HEUR-42).

Four more have options of their own and no name in the list: the search before the
root (`mip_heuristic_run_early_search`), the lanes beside it and beside the tree
(`mip_heuristic_run_lanes`), Feasibility Jump, and the trivial solutions.
