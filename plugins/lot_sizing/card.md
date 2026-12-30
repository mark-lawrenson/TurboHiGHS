# Lot sizing

| | |
| --- | --- |
| Purpose | Goods are made in periods, each with a setup, and kept in stock until later periods need them |
| Cuts | The (l, S) inequalities of Barany, Van Roy and Wolsey (1984). The reasoning is in [`lot_sizing.cpp`](lot_sizing.cpp) |
| Runs | At the root, before the general cuts. Off unless `mip_plugins=lot_sizing` |
| Worth | Depends on the form, see below. On 93 models that the testbench drew for lot sizing it is no clear gain: 0.94 (0.85 to 1.04) of the LP iterations |
| Tested by | `plugins/check.sh lot_sizing BUILD` on the nine models below. It finds all five mistakes in `wrong/` |

## Forms that it handles

A period is an equation, `stock before + make + other goods - stock - goods that
leave = demand`, with coefficients of 1 or -1, or its negative. All its columns
are continuous and at least 0. A setup is a row of two columns,
`make <= most * setup`, in which the setup is an integer column.

| Model | Form | LP iterations |
| --- | --- | --- |
| 1 | More than enough capacity, shared by all items | 0.93 |
| 2 | Hardly enough capacity | 1.61 |
| 3 | Stock at the start, so that a demand is negative | 1.11 |
| 4 | No shared capacity: each item is a model of its own | 0.91 |
| 5 | Several lines in a period, and goods that can be sold or bought | 0.49 |
| 6 | The same with lines that are exactly alike | 0.58 |
| 7 | Balances with the other sign, and all rows and columns in any order | 0.75 |
| 8 | Items that are parts of other items | 1.03 |
| 9 | Late deliveries | 0.94 |

The last column is what a solve with the plug-in took over one without it: the
geometric mean of 12 drawn models of each form, with 4 items and 12 periods, one
seed and one thread. That is a first look. A figure between 0.8 and 1.2 says
nothing yet.

With one item and nothing that limits a period, the cuts say all there is to say:
the root closes without a tree, where a solve without them took up to 605 nodes.
But that can take more than a hundred LPs.

## What it leaves alone

- Models without a stock column, in which the balance is a sum of all that was
  made so far, or in which each unit is made for a certain period.
- Balances with other coefficients, such as two parts for each item or a loss in
  stock.
- Balances with integer columns, such as batches of a fixed size.
- Models in which some balances have one sign and some the other. It finds
  only pieces of the chain there, so the cuts are weak.
- A setup that a second one needs first, such as a start-up.
