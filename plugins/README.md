# Plug-ins

Each folder here adds something to the MIP solver for one kind of model. The
build finds it by itself, and nothing outside the folder has to change, so it
never clashes with an update of the solver. So far a plug-in can add cuts.
[`lot_sizing`](lot_sizing) is the example to start from.

The cuts that come with the solver are in the same list, and
[their cards](../highs/mip/PLUGINS.md) say what each of them is for.

## Add your own cuts

1. Copy `lot_sizing` to a folder with a name of letters, digits and underscores,
   and put the same name into `HIGHS_PLUGIN(...)` and the entry of the list below
   it, at the end of the `.cpp` file.
2. Write the two functions of
   [`HighsModelSeparator`](../highs/mip/HighsModelSeparator.h). `start` looks
   for the structure in the model, and `separate` offers rows that a solution of
   the LP violates. Both see the model as you wrote it, before presolve.
3. Put small models into `models/`, as `1.mps`, `2.mps` and so on: one for each
   form in which people write this kind of model. Those of `lot_sizing` have 40 to
   50 columns. The plug-in has to find a cut in each, so draw a few, and keep one
   that takes the solver more than the first LP.
4. Put mistakes into `wrong/`. Each is a patch that makes the code wrong in a
   way that could happen to you. `git add` your folder, make the mistake, and then

   ```sh
   git diff plugins/NAME/NAME.cpp > plugins/NAME/wrong/MISTAKE.patch
   git checkout plugins/NAME/NAME.cpp
   ```
5. Say in `card.md` what the plug-in handles, what it leaves alone and what it is
   worth: the LP iterations of a solve with it over those without it. Use models
   that you didn't look at while you wrote it, and ten or more of each form. On a
   single model the ratio can be 2 or 0.5 by luck.

Then build and test it:

```sh
cmake -S . -B build -DALL_TESTS=ON -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF
plugins/check.sh NAME build
```

The first line is needed once. After that the build notices new folders and files.
`check.sh` solves your models and tests every cut of the plug-in on its own. It
does the same with each mistake, and a mistake that it doesn't find means that
your models don't test enough.

The option `mip_plugins=NAME` switches a plug-in on, and `mip_plugins=-NAME`
switches it off. With `log_dev_level=1` the solver reports how often each one was
called, how many cuts it found and how long it took.

## Every solution has to satisfy every row

A row that cuts off a solution of your model is wrong, even if that solution
isn't the best one. The answer often stays right all the same, so the answer
doesn't tell you. Derive each row from rows of the model and write the reasoning
next to the code. It is safest if the row stays right whatever `start` has
missed, as in `lot_sizing`.

The option `mip_cut_log_file=FILE` writes all cuts of a solve and the model that
each belongs to, so that a program can test them.
[`HighsCutLog.h`](../highs/mip/HighsCutLog.h) describes the file.

## What the solver does with your rows

It rewrites them for the presolved model, chooses among all cuts those that go
into the LP, solves it and calls `separate` again with the new solution. After a
restart it calls `start` again. This happens at the root only, but the rows stay
in use for the whole search.

- The solver leaves out a row that treats two columns differently if presolve has
  merged them. The log counts such rows.
- While the plug-in is on, a model that falls into independent parts is solved as
  a whole. The solver also leaves out the small tree that it otherwise tries
  before the root (`mip_small_tree`), since that adds no cuts.

A cut that follows from the rows of the LP, whatever the model means, needs more:
derive it from [`HighsSeparator`](../highs/mip/HighsSeparator.h), as our own do.
It then works on the presolved model, and at the nodes too.
