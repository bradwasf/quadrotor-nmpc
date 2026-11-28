#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "ftq_case.h"

int ftq_rti(const double *x0, double *X, double *U, const double *XREF, const double *UREF,
            const double *W, const double *WN, const double *par, const double *lb,
            const double *ub, int max_ipm, double mu_tol, double lm, double *info);

static double now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return 1e6 * (double)ts.tv_sec + 1e-3 * (double)ts.tv_nsec;
}

static void run(const char *name, double offset, int cold, int failed, int last) {
  static double X[(FTQ_N + 1) * 17], U[FTQ_N * 4];
  double x0[17], info[4], sum = 0.0, worst = 0.0, ipm = 0.0;
  const double *W = failed ? CASE_W_FAIL : CASE_W, *WN = failed ? CASE_WN_FAIL : CASE_WN;
  const double *par = failed ? CASE_PAR_FAIL : CASE_PAR, *ub = failed ? CASE_UB_FAIL : CASE_UB;
  memcpy(X, CASE_XREF, sizeof(X));
  memcpy(U, CASE_UREF, sizeof(U));
  for (int it = 0; it < CASE_ITERATIONS + 20; ++it) {
    memcpy(x0, CASE_XREF, sizeof(x0));
    x0[0] += offset * sin(0.37 * it);
    x0[1] += offset * cos(0.23 * it);
    x0[2] += 0.4 * offset * sin(0.11 * it);
    if (cold) {
      memcpy(X, CASE_XREF, sizeof(X));
      memcpy(U, CASE_UREF, sizeof(U));
    }
    const double t0 = now_us();
    ftq_rti(x0, X, U, CASE_XREF, CASE_UREF, W, WN, par, CASE_LB, ub, CASE_MAX_IPM, CASE_MU_TOL,
            CASE_LM, info);
    const double dt = now_us() - t0;
    if (it >= 20) {
      sum += dt;
      ipm += info[0];
      if (dt > worst) worst = dt;
    }
  }
  printf("  \"%s\": {\"mean_us\": %.2f, \"max_us\": %.2f, \"mean_ipm_iterations\": %.2f}%s\n",
         name, sum / CASE_ITERATIONS, worst, ipm / CASE_ITERATIONS, last ? "" : ",");
}

int main(void) {
  printf("{\n");
  run("tracking, bounds inactive (warm start)", 0.02, 0, 0, 0);
  run("1.5 m offset, bounds active (cold start)", 1.5, 1, 0, 0);
  run("one rotor lost (cold start)", 0.5, 1, 1, 1);
  printf("}\n");
  return 0;
}
