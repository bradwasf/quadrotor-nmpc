#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ftq_model.h"

#ifndef FTQ_N
#define FTQ_N 20
#endif
#define N FTQ_N
#define NX 17
#define NE 16
#define NU 4
#define NI (N * NU)
#define PIN_WEIGHT 1e7
#define FRAC_TO_BOUNDARY 0.995

static struct {
  double A[N][NE * NE], B[N][NE * NU], d[N][NE];
  double Q[N + 1][NE * NE], q[N + 1][NE], R[N][NU], r[N][NU];
  double P[N + 1][NE * NE], p[N + 1][NE];
  double K[N][NU * NE], G[N][NU * NE], Lh[N][NU * NU], kff[N][NU];
  double Rt[N][NU], rt[N][NU];
  double dx[N + 1][NE], v[N][NU], dxn[N + 1][NE], vn[N][NU];
  double lo[NI], hi[NI], sl[NI], su[NI], ll[NI], lu[NI];
  double dv[NI], dsl[NI], dsu[NI], dll[NI], dlu[NI];
  int pinned[NI];
  double *w;
  casadi_int *iw;
  const double *arg[16];
  double *res[16];
} ws;

int ftq_init(void) {
  casadi_int sa, sr, si, sw, mi = 0, mw = 0;
  if (ws.w) return 0;
#define GROW(f) f##_work(&sa, &sr, &si, &sw); if (sa > 16 || sr > 16) return -1; \
  if (si > mi) mi = si; if (sw > mw) mw = sw;
  GROW(ftq_stage) GROW(ftq_cost) GROW(ftq_local) GROW(ftq_retract) GROW(ftq_predict)
#undef GROW
  ws.w = (double *)malloc(sizeof(double) * (size_t)(mw + 1));
  ws.iw = (casadi_int *)malloc(sizeof(casadi_int) * (size_t)(mi + 1));
  return (ws.w && ws.iw) ? 0 : -1;
}

static void mm(double *C, const double *A, const double *B, int n, int m, int p) {
  for (int j = 0; j < p; ++j) {
    double *c = C + n * j;
    for (int i = 0; i < n; ++i) c[i] = 0.0;
    for (int l = 0; l < m; ++l) {
      const double b = B[l + m * j], *a = A + n * l;
      for (int i = 0; i < n; ++i) c[i] += a[i] * b;
    }
  }
}

static void mtm(double *C, const double *A, const double *B, int n, int m, int p) {
  for (int j = 0; j < p; ++j)
    for (int i = 0; i < m; ++i) {
      double s = 0.0;
      const double *a = A + n * i, *b = B + n * j;
      for (int l = 0; l < n; ++l) s += a[l] * b[l];
      C[i + m * j] = s;
    }
}

static int chol(double *H) {
  for (int j = 0; j < NU; ++j) {
    double s = H[j + NU * j];
    for (int l = 0; l < j; ++l) s -= H[j + NU * l] * H[j + NU * l];
    if (!(s > 0.0)) return -1;
    s = sqrt(s);
    H[j + NU * j] = s;
    for (int i = j + 1; i < NU; ++i) {
      double t = H[i + NU * j];
      for (int l = 0; l < j; ++l) t -= H[i + NU * l] * H[j + NU * l];
      H[i + NU * j] = t / s;
    }
  }
  return 0;
}

static void chol_solve(const double *L, double *b) {
  for (int i = 0; i < NU; ++i) {
    for (int l = 0; l < i; ++l) b[i] -= L[i + NU * l] * b[l];
    b[i] /= L[i + NU * i];
  }
  for (int i = NU - 1; i >= 0; --i) {
    for (int l = i + 1; l < NU; ++l) b[i] -= L[l + NU * i] * b[l];
    b[i] /= L[i + NU * i];
  }
}

static int riccati_factor(void) {
  double PA[NE * NE], PB[NE * NU], GK[NE * NE];
  memcpy(ws.P[N], ws.Q[N], sizeof(ws.P[N]));
  for (int k = N - 1; k >= 0; --k) {
    double *H = ws.Lh[k], *G = ws.G[k], *K = ws.K[k], *P = ws.P[k];
    mm(PA, ws.P[k + 1], ws.A[k], NE, NE, NE);
    mm(PB, ws.P[k + 1], ws.B[k], NE, NE, NU);
    mtm(H, ws.B[k], PB, NE, NU, NU);
    for (int j = 0; j < NU; ++j) H[j + NU * j] += ws.Rt[k][j];
    mtm(G, ws.B[k], PA, NE, NU, NE);
    if (chol(H)) return -1;
    for (int c = 0; c < NE; ++c) {
      double *kc = K + NU * c;
      for (int j = 0; j < NU; ++j) kc[j] = -G[j + NU * c];
      chol_solve(H, kc);
    }
    mtm(P, ws.A[k], PA, NE, NE, NE);
    mtm(GK, G, K, NU, NE, NE);
    for (int i = 0; i < NE * NE; ++i) P[i] += ws.Q[k][i] + GK[i];
    for (int j = 0; j < NE; ++j)
      for (int i = 0; i < j; ++i) {
        const double s = 0.5 * (P[i + NE * j] + P[j + NE * i]);
        P[i + NE * j] = s;
        P[j + NE * i] = s;
      }
  }
  return 0;
}

static void rollout(double (*v)[NU], double (*dx)[NE]) {
  for (int k = 0; k < N; ++k) {
    double *xn = dx[k + 1];
    for (int i = 0; i < NE; ++i) xn[i] = ws.d[k][i];
    for (int l = 0; l < NE; ++l) {
      const double x = dx[k][l], *a = ws.A[k] + NE * l;
      for (int i = 0; i < NE; ++i) xn[i] += a[i] * x;
    }
    for (int l = 0; l < NU; ++l) {
      const double u = v[k][l], *b = ws.B[k] + NE * l;
      for (int i = 0; i < NE; ++i) xn[i] += b[i] * u;
    }
  }
}

static void riccati_solve(double (*v)[NU], double (*dx)[NE]) {
  double t[NE];
  memcpy(ws.p[N], ws.q[N], sizeof(ws.p[N]));
  for (int k = N - 1; k >= 0; --k) {
    double *kff = ws.kff[k], *p = ws.p[k];
    mm(t, ws.P[k + 1], ws.d[k], NE, NE, 1);
    for (int i = 0; i < NE; ++i) t[i] += ws.p[k + 1][i];
    mtm(kff, ws.B[k], t, NE, NU, 1);
    for (int j = 0; j < NU; ++j) kff[j] = -(kff[j] + ws.rt[k][j]);
    chol_solve(ws.Lh[k], kff);
    mtm(p, ws.A[k], t, NE, NE, 1);
    for (int i = 0; i < NE; ++i) {
      double s = ws.q[k][i];
      for (int j = 0; j < NU; ++j) s += ws.G[k][j + NU * i] * kff[j];
      p[i] += s;
    }
  }
  memcpy(dx[0], ws.dx[0], sizeof(ws.dx[0]));
  for (int k = 0; k < N; ++k) {
    for (int j = 0; j < NU; ++j) {
      double s = ws.kff[k][j];
      for (int i = 0; i < NE; ++i) s += ws.K[k][j + NU * i] * dx[k][i];
      v[k][j] = s;
    }
    double *xn = dx[k + 1];
    for (int i = 0; i < NE; ++i) xn[i] = ws.d[k][i];
    for (int l = 0; l < NE; ++l) {
      const double x = dx[k][l], *a = ws.A[k] + NE * l;
      for (int i = 0; i < NE; ++i) xn[i] += a[i] * x;
    }
    for (int l = 0; l < NU; ++l) {
      const double u = v[k][l], *b = ws.B[k] + NE * l;
      for (int i = 0; i < NE; ++i) xn[i] += b[i] * u;
    }
  }
}

static double max_step(const double *s, const double *ds) {
  double a = 1.0;
  for (int i = 0; i < NI; ++i)
    if (!ws.pinned[i] && ds[i] < 0.0 && -s[i] / ds[i] < a) a = -s[i] / ds[i];
  return a;
}

static int solve_qp(int max_ipm, double mu_tol, double *info) {
  double *v = &ws.v[0][0], *vn = &ws.vn[0][0];
  double *R = &ws.R[0][0], *r = &ws.r[0][0], *Rt = &ws.Rt[0][0], *rt = &ws.rt[0][0];
  int n_free = 0, feasible = 1;

  for (int i = 0; i < NI; ++i) {
    Rt[i] = R[i] + (ws.pinned[i] ? PIN_WEIGHT : 0.0);
    rt[i] = r[i] - (ws.pinned[i] ? PIN_WEIGHT * ws.lo[i] : 0.0);
    n_free += !ws.pinned[i];
  }
  if (riccati_factor()) return -1;
  riccati_solve(ws.vn, ws.dxn);
  for (int i = 0; i < NI; ++i)
    if (!ws.pinned[i] && (vn[i] < ws.lo[i] || vn[i] > ws.hi[i])) feasible = 0;
  info[1] = 0.0;
  if (feasible || n_free == 0) {
    memcpy(ws.v, ws.vn, sizeof(ws.v));
    memcpy(ws.dx, ws.dxn, sizeof(ws.dx));
    return 0;
  }

  double mu = 0.0;
  for (int i = 0; i < NI; ++i) {
    if (ws.pinned[i]) { v[i] = ws.lo[i]; continue; }
    const double m = 0.05 * (ws.hi[i] - ws.lo[i]);
    v[i] = fmin(fmax(vn[i], ws.lo[i] + m), ws.hi[i] - m);
    ws.sl[i] = v[i] - ws.lo[i];
    ws.su[i] = ws.hi[i] - v[i];
  }
  for (int i = 0; i < NI; ++i) {
    if (ws.pinned[i]) continue;
    const double g = Rt[i] * (vn[i] - v[i]);
    ws.lu[i] = fmax(g, 0.0) + 1e-2 / ws.su[i];
    ws.ll[i] = fmax(-g, 0.0) + 1e-2 / ws.sl[i];
    mu += ws.sl[i] * ws.ll[i] + ws.su[i] * ws.lu[i];
  }
  mu /= 2.0 * n_free;

  int it = 0;
  while (it < max_ipm && mu > mu_tol) {
    ++it;
    for (int i = 0; i < NI; ++i) {
      if (ws.pinned[i]) continue;
      const double gam = ws.ll[i] / ws.sl[i] + ws.lu[i] / ws.su[i];
      Rt[i] = R[i] + gam;
      rt[i] = r[i] - gam * v[i];
    }
    if (riccati_factor()) return -1;
    riccati_solve(ws.vn, ws.dxn);
    double mu_aff = 0.0;
    for (int i = 0; i < NI; ++i) {
      if (ws.pinned[i]) continue;
      ws.dv[i] = vn[i] - v[i];
      ws.dsl[i] = ws.dv[i];
      ws.dsu[i] = -ws.dv[i];
      ws.dll[i] = -ws.ll[i] - ws.ll[i] * ws.dsl[i] / ws.sl[i];
      ws.dlu[i] = -ws.lu[i] - ws.lu[i] * ws.dsu[i] / ws.su[i];
    }
    double ap = fmin(max_step(ws.sl, ws.dsl), max_step(ws.su, ws.dsu));
    double ad = fmin(max_step(ws.ll, ws.dll), max_step(ws.lu, ws.dlu));
    for (int i = 0; i < NI; ++i) {
      if (ws.pinned[i]) continue;
      mu_aff += (ws.sl[i] + ap * ws.dsl[i]) * (ws.ll[i] + ad * ws.dll[i])
              + (ws.su[i] + ap * ws.dsu[i]) * (ws.lu[i] + ad * ws.dlu[i]);
    }
    mu_aff /= 2.0 * n_free;
    const double sigma = pow(mu_aff / mu, 3.0);

    for (int i = 0; i < NI; ++i) {
      if (ws.pinned[i]) continue;
      const double gam = ws.ll[i] / ws.sl[i] + ws.lu[i] / ws.su[i];
      const double cl = ws.dsl[i] * ws.dll[i] - sigma * mu;
      const double cu = ws.dsu[i] * ws.dlu[i] - sigma * mu;
      rt[i] = r[i] - gam * v[i] + cl / ws.sl[i] - cu / ws.su[i];
      ws.dll[i] = cl;
      ws.dlu[i] = cu;
    }
    riccati_solve(ws.vn, ws.dxn);
    for (int i = 0; i < NI; ++i) {
      if (ws.pinned[i]) { v[i] = vn[i]; continue; }
      ws.dv[i] = vn[i] - v[i];
      ws.dsl[i] = ws.dv[i];
      ws.dsu[i] = -ws.dv[i];
      ws.dll[i] = -(ws.sl[i] * ws.ll[i] + ws.dll[i] + ws.ll[i] * ws.dsl[i]) / ws.sl[i];
      ws.dlu[i] = -(ws.su[i] * ws.lu[i] + ws.dlu[i] + ws.lu[i] * ws.dsu[i]) / ws.su[i];
    }
    ap = FRAC_TO_BOUNDARY * fmin(max_step(ws.sl, ws.dsl), max_step(ws.su, ws.dsu));
    ad = FRAC_TO_BOUNDARY * fmin(max_step(ws.ll, ws.dll), max_step(ws.lu, ws.dlu));
    mu = 0.0;
    for (int i = 0; i < NI; ++i) {
      if (ws.pinned[i]) continue;
      v[i] += ap * ws.dv[i];
      ws.sl[i] += ap * ws.dsl[i];
      ws.su[i] += ap * ws.dsu[i];
      ws.ll[i] += ad * ws.dll[i];
      ws.lu[i] += ad * ws.dlu[i];
      mu += ws.sl[i] * ws.ll[i] + ws.su[i] * ws.lu[i];
    }
    mu /= 2.0 * n_free;
  }
  rollout(ws.v, ws.dx);
  info[1] = mu;
  return it;
}

int ftq_rti(const double *x0, double *X, double *U, const double *XREF, const double *UREF,
            const double *W, const double *WN, const double *par, const double *lb,
            const double *ub, int max_ipm, double mu_tol, double lm, double *info) {
  double val, cost = 0.0, dummy_R[NU], dummy_r[NU];
  if (ftq_init()) return -1;

  for (int k = 0; k < N; ++k) {
    ws.arg[0] = X + NX * k; ws.arg[1] = U + NU * k; ws.arg[2] = X + NX * (k + 1); ws.arg[3] = par;
    ws.res[0] = ws.A[k]; ws.res[1] = ws.B[k]; ws.res[2] = ws.d[k];
    ftq_stage(ws.arg, ws.res, ws.iw, ws.w, 0);
    ws.arg[0] = X + NX * k; ws.arg[1] = U + NU * k; ws.arg[2] = XREF + NX * k;
    ws.arg[3] = UREF + NU * k; ws.arg[4] = W;
    ws.res[0] = ws.Q[k]; ws.res[1] = ws.q[k]; ws.res[2] = ws.R[k]; ws.res[3] = ws.r[k];
    ws.res[4] = &val;
    ftq_cost(ws.arg, ws.res, ws.iw, ws.w, 0);
    cost += val;
    for (int j = 0; j < NU; ++j) {
      const int i = NU * k + j;
      ws.R[k][j] += lm;
      ws.pinned[i] = (ub[j] - lb[j]) < 1e-9;
      ws.lo[i] = lb[j] - U[i];
      ws.hi[i] = ub[j] - U[i];
    }
  }
  ws.arg[0] = X + NX * N; ws.arg[1] = U + NU * (N - 1); ws.arg[2] = XREF + NX * N;
  ws.arg[3] = U + NU * (N - 1); ws.arg[4] = WN;
  ws.res[0] = ws.Q[N]; ws.res[1] = ws.q[N]; ws.res[2] = dummy_R; ws.res[3] = dummy_r;
  ws.res[4] = &val;
  ftq_cost(ws.arg, ws.res, ws.iw, ws.w, 0);
  cost += val;

  ws.arg[0] = X; ws.arg[1] = x0; ws.res[0] = ws.dx[0];
  ftq_local(ws.arg, ws.res, ws.iw, ws.w, 0);

  const int iters = solve_qp(max_ipm, mu_tol, info);
  info[0] = iters;
  info[3] = cost;
  if (iters < 0) return -1;

  double step = 0.0, sum = 0.0, xnew[NX];
  const double *dxf = &ws.dx[0][0], *v = &ws.v[0][0];
  for (int i = 0; i < (N + 1) * NE; ++i) { step = fmax(step, fabs(dxf[i])); sum += dxf[i]; }
  for (int i = 0; i < NI; ++i) { step = fmax(step, fabs(v[i])); sum += v[i]; }
  if (sum != sum || !(step < 1e12)) return -1;
  for (int k = 0; k <= N; ++k) {
    ws.arg[0] = X + NX * k; ws.arg[1] = ws.dx[k]; ws.res[0] = xnew;
    ftq_retract(ws.arg, ws.res, ws.iw, ws.w, 0);
    memcpy(X + NX * k, xnew, sizeof(xnew));
  }
  for (int i = 0; i < NI; ++i) U[i] = fmin(fmax(U[i] + v[i], lb[i % NU]), ub[i % NU]);
  info[2] = step;
  return 0;
}

void ftq_predict_state(const double *x, const double *u, double h, const double *par,
                       double *x_out) {
  if (ftq_init()) return;
  ws.arg[0] = x; ws.arg[1] = u; ws.arg[2] = &h; ws.arg[3] = par; ws.res[0] = x_out;
  ftq_predict(ws.arg, ws.res, ws.iw, ws.w, 0);
}

void ftq_last_step(double *dx, double *v) {
  memcpy(dx, ws.dx, sizeof(ws.dx));
  memcpy(v, ws.v, sizeof(ws.v));
}
