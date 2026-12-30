// Cuts for lot sizing: goods are made in periods, each period with a setup, and
// kept in stock until the demand of a later period takes them. See card.md
#include <algorithm>
#include <cmath>
#include <vector>

#include "lp_data/HighsLp.h"
#include "mip/HighsModelSeparator.h"

namespace {

class LotSizing : public HighsModelSeparator {
  // What is made in a period with one setup: make <= most * setup
  struct Lot {
    HighsInt make;
    HighsInt setup;
    double most;
  };
  struct Period {
    double demand = 0;
    HighsInt stock = -1;        // what is left at its end, or -1 for the last
    std::vector<HighsInt> out;  // other columns that take goods away
    std::vector<Lot> lots;
  };
  // The periods of one product, in order
  using Item = std::vector<Period>;
  std::vector<Item> items;

  void find(const HighsLp& model, double sign);

  bool start(const HighsLp& model) override;
  void separate(const std::vector<double>& x, HighsModelRows& rows) override;
};

// Of what a lot of period t makes, the demand from t to `last` takes no more
// than its sum. The rest is still in stock after `last`, or has gone out. So
// for any lots up to `last`
//
//   sum of make  <=  sum of (demand from t to last) * setup  +  stock  +  out
//
// (Barany, Van Roy and Wolsey, 1984). This holds along any path of balances,
// so a stock that find() misses can only make a cut weaker. The lots that x
// violates most are those with make > demand * setup
void LotSizing::separate(const std::vector<double>& x, HighsModelRows& rows) {
  for (const Item& item : items) {
    for (size_t last = 0; last != item.size(); ++last) {
      std::vector<HighsInt> col;
      std::vector<double> value;
      auto add = [&](HighsInt j, double v) {
        col.push_back(j);
        value.push_back(v);
      };
      double violation = 0;
      double demand = 0;
      std::vector<HighsInt> out;  // since the first of the lots
      for (size_t t = last + 1; t-- != 0;) {
        demand += item[t].demand;
        out.insert(out.end(), item[t].out.begin(), item[t].out.end());
        for (const Lot& lot : item[t].lots) {
          const double needed = std::min(demand, lot.most);
          const double gain = x[lot.make] - needed * x[lot.setup];
          if (gain <= 1e-6) continue;
          violation += gain;
          add(lot.make, 1);
          add(lot.setup, -needed);
          for (HighsInt j : out) {
            violation -= x[j];
            add(j, -1);
          }
          out.clear();
        }
      }
      if (item[last].stock != -1) {
        violation -= x[item[last].stock];
        add(item[last].stock, -1);
      }
      if (violation > 1e-4) rows.addAtMost(col, value, 0);
    }
  }
}

// A period is an equation without integer columns
//
//   stock before + make + ... - stock - out = demand
//
// or its negative, in which all coefficients are 1 or -1 and all columns at
// least 0. The stock of a period is the stock before the next, so it leads from
// row to row
bool LotSizing::start(const HighsLp& model) {
  items.clear();
  for (const double sign : {1.0, -1.0}) find(model, sign);
  return !items.empty();
}

void LotSizing::find(const HighsLp& model, const double sign) {
  const HighsInt num_row = model.num_row_;
  const HighsInt num_col = model.num_col_;
  const HighsSparseMatrix& matrix = model.a_matrix_;
  auto integral = [&](HighsInt j) {
    return !model.integrality_.empty() &&
           model.integrality_[j] != HighsVarType::kContinuous;
  };
  // A column that is always 0 is as good as none
  auto absent = [&](HighsInt j) {
    return model.col_lower_[j] == 0 && model.col_upper_[j] == 0;
  };

  std::vector<HighsInt> length(num_row, 0);
  std::vector<bool> balance(num_row);
  for (HighsInt i = 0; i != num_row; ++i)
    balance[i] = model.row_lower_[i] == model.row_upper_[i];
  for (HighsInt j = 0; j != num_col; ++j) {
    if (absent(j)) continue;
    for (HighsInt k = matrix.start_[j]; k != matrix.start_[j + 1]; ++k) {
      ++length[matrix.index_[k]];
      if (integral(j) || model.col_lower_[j] < 0 ||
          std::fabs(matrix.value_[k]) != 1)
        balance[matrix.index_[k]] = false;
    }
  }

  // The rows make <= most * setup, or most * setup - make >= 0
  std::vector<Lot> lot(num_col, Lot{-1, -1, 0});
  std::vector<HighsInt> make(num_row, -1);
  std::vector<double> scale(num_row);
  for (const bool setup : {false, true})
    for (HighsInt j = 0; j != num_col; ++j) {
      if (integral(j) != setup || model.col_lower_[j] < 0 || absent(j))
        continue;
      for (HighsInt k = matrix.start_[j]; k != matrix.start_[j + 1]; ++k) {
        const HighsInt i = matrix.index_[k];
        if (length[i] != 2) continue;
        const bool at_most = model.row_upper_[i] == 0;
        if (!at_most && model.row_lower_[i] != 0) continue;
        const double value = at_most ? matrix.value_[k] : -matrix.value_[k];
        if (!setup && value > 0) {
          make[i] = j;
          scale[i] = value;
        } else if (setup && value < 0 && make[i] != -1) {
          lot[make[i]] = {make[i], j, -value / scale[i]};
        }
      }
    }

  // The columns that bring goods into each balance and that take them away. One
  // that does both, and has no setup, is a stock if both balances still need
  // one and it doesn't lead back, as late deliveries do
  std::vector<std::vector<HighsInt>> in(num_row), out(num_row);
  std::vector<HighsInt> stock(num_row, -1), next(num_row, -1),
      before(num_row, -1);
  for (HighsInt j = 0; j != num_col; ++j) {
    if (absent(j)) continue;
    HighsInt from = -1;
    HighsInt into = -1;
    for (HighsInt k = matrix.start_[j]; k != matrix.start_[j + 1]; ++k) {
      const HighsInt i = matrix.index_[k];
      if (!balance[i]) continue;
      const bool comes = sign * matrix.value_[k] > 0;
      (comes ? in : out)[i].push_back(j);
      (comes ? into : from) = i;
    }
    if (from == -1 || into == -1 || lot[j].make != -1 || next[from] != -1 ||
        before[into] != -1 || before[from] == into)
      continue;
    stock[from] = j;
    next[from] = into;
    before[into] = from;
  }

  for (HighsInt first = 0; first != num_row; ++first) {
    if (!balance[first] || before[first] != -1) continue;
    Item item;
    bool any_lot = false;
    for (HighsInt row = first; row != -1; row = next[row]) {
      Period period;
      period.demand = std::max(sign * model.row_upper_[row], 0.0);
      period.stock = stock[row];
      for (const HighsInt j : out[row])
        if (j != stock[row]) period.out.push_back(j);
      for (const HighsInt j : in[row])
        if (lot[j].make != -1) period.lots.push_back(lot[j]);
      any_lot = any_lot || !period.lots.empty();
      item.push_back(period);
    }
    if (any_lot) items.push_back(item);
  }
}

}  // namespace

HIGHS_PLUGIN(lot_sizing) {
  // Its name, whether it is on without the option mip_plugins, how to make one,
  // and that it needs the whole model. Off, because it is no clear gain: see
  // card.md
  plugins.separators.push_back(
      {"lot_sizing", false, makeModelSeparator<LotSizing>, true});
}
