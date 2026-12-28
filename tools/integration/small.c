// Solves small.mps through the C API: package consumers of adapter.py. Usage: small FILE THREADS
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "interfaces/highs_c_api.h"

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  void* highs = Highs_create();
  int ok = highs && Highs_setBoolOptionValue(highs, "output_flag", 0) == kHighsStatusOk &&
           Highs_setStringOptionValue(highs, "presolve", "off") == kHighsStatusOk &&
           Highs_setIntOptionValue(highs, "threads", atoi(argv[2])) == kHighsStatusOk &&
           Highs_readModel(highs, argv[1]) == kHighsStatusOk && Highs_run(highs) == kHighsStatusOk &&
           Highs_getModelStatus(highs) == kHighsModelStatusOptimal;
  double objective = ok ? Highs_getObjectiveValue(highs) : NAN;
  Highs_destroy(highs);
  printf("objective=%.9g\n", objective);
  return fabs(objective - 65) <= 1e-6 ? 0 : 1;
}
