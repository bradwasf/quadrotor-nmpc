# Theory

Derivations behind the code. Equation numbers are the ones the source comments refer to.
Measured results are in [results.md](results.md).

Contents: [1 Vehicle model](#1-vehicle-model) · [2 Error-state EKF](#2-error-state-ekf) ·
[3 Planning and flatness](#3-planning-and-differential-flatness) ·
[4 Geometric control](#4-geometric-control-allocation-disturbance-observer) ·
[5 NMPC](#5-nonlinear-mpc) · [6 Rotor failure](#6-flight-after-losing-a-rotor) ·
[7 FDI](#7-fault-detection-and-isolation) · [8 Stability margins](#8-stability-margins) ·
[References](#references)

## 1. Vehicle model

### 1.1 Conventions

World frame $W$: east-north-up, $z$ up. Body frame $B$: $x$ forward, $y$ left, $z$ up (thrust
axis). Attitude is the Hamilton unit quaternion $q = (q_w, q_x, q_y, q_z)$ that maps body to
world, $v^W = R(q)\,v^B$. With body rates $\omega$ expressed in $B$:

```math
\dot q = \tfrac12\, q \otimes \begin{pmatrix}0\\ \omega\end{pmatrix} \tag{1.1}
```

Rotors are numbered 0 front-left, 1 rear-left, 2 rear-right, 3 front-right, at
$r_i = (\pm l_x, \pm l_y, 0)$. Rotor $i$ turns with angular velocity $s_i\Omega_i\,e_3$ in the
body frame, $s = (+1,-1,+1,-1)$, so diagonal pairs share a direction.

### 1.2 Rigid body

State $x = (p, v, q, \omega, \Omega) \in \mathbb{R}^{17}$: position and velocity in $W$,
attitude, body rates, four rotor speeds.

```math
\dot p = v, \qquad m\,\dot v = -m g\,e_3 + R(q)\,F^B \tag{1.2}
```

```math
J\dot\omega = \tau - \omega\times J\omega \tag{1.3}
```

$F^B$ and $\tau$ collect everything below. The accelerometer measures the specific force
$a^B = F^B/m$, which contains the aerodynamic forces (Martin and Salaün 2010).

### 1.3 Rotors

Thrust and drag torque are quadratic in rotor speed, scaled by an effectiveness
$\eta_i\in[0,1]$ ($\eta_i = 0$: propeller lost):

```math
f_i = \eta_i\,k_f\,\Omega_i^2, \qquad \tau_{d,i} = -s_i\,\kappa\,f_i\,e_3 \tag{1.4}
```

Rotor drag (H-force) is linear in the velocity of the rotor hub through the air and, in the
blade-element picture, proportional to rotor speed. Faessler et al. (2018) lump it into a
constant matrix $D = \mathrm{diag}(d_x, d_y, d_z)$. The truth model applies it per rotor at
the hub, scaled with rotor speed relative to hover:

```math
F_{h,i} = -\tfrac14\,\eta_i\,\frac{\Omega_i}{\Omega_h}\,D\,\big(v^B_{\rm air} + \omega\times r_i\big),
\qquad v^B_{\rm air} = R^\top (v - w) \tag{1.5}
```

with $w$ the wind. Applying the force at the hub matters: the term $\omega\times r_i$ is what
gives aerodynamic damping of body rotation. For pure yaw rate $r$ the four rotors produce
$\tau_z = -(d_y l_x^2 + d_x l_y^2)\,r$, which is the yaw damping that bounds the spin rate after
a rotor failure (section 6). The controllers use the lumped form (no $\Omega_i/\Omega_h$
factor); the difference is a deliberate model error.

Thrusts map to collective thrust and body torque through the allocation matrix

```math
\begin{pmatrix} T \\ \tau_x \\ \tau_y \\ \tau_z \end{pmatrix}
= G f, \qquad
G = \begin{pmatrix} 1 & 1 & 1 & 1 \\ y_0 & y_1 & y_2 & y_3 \\ -x_0 & -x_1 & -x_2 & -x_3 \\
-s_0\kappa & -s_1\kappa & -s_2\kappa & -s_3\kappa \end{pmatrix} \tag{1.6}
```

The rotors carry angular momentum $h = J_r \sum_i s_i \eta_i \Omega_i$ about $e_3$. Conservation
of total angular momentum $J\omega + h e_3$ adds a gyroscopic and a spin-up reaction torque:

```math
\tau_{\rm rot} = -\omega \times h\,e_3 - \dot h\,e_3 \tag{1.7}
```

Quadratic body drag and rotational drag:

```math
F_q = -c_q \circ \lVert v^B_{\rm air}\rVert\, v^B_{\rm air}, \qquad
\tau_q = -c_\omega \lVert\omega\rVert\,\omega \tag{1.8}
```

Motors are first-order lags with saturation:

```math
\dot\Omega_i = \frac{\mathrm{sat}(\Omega_{c,i};\,\Omega_{\min},\Omega_{\max}) - \Omega_i}{\tau_m} \tag{1.9}
```

Altogether $F^B = \sum_i (f_i e_3 + F_{h,i}) + F_q$ and
$\tau = \sum_i r_i\times(f_i e_3 + F_{h,i}) + \sum_i \tau_{d,i} + \tau_{\rm rot} + \tau_q$. The
model is integrated with classical RK4 at 1 kHz (`dynamics.py`).

### 1.4 Wind

Mean wind plus Dryden turbulence (MIL-F-8785C, low altitude). With unit-PSD white noise input
the forming filters are

```math
H_u(s) = \sigma_u\sqrt{\frac{2L_u}{V}}\,\frac{1}{1+\frac{L_u}{V}s}, \qquad
H_{v,w}(s) = \sigma\sqrt{\frac{L}{V}}\,\frac{1+\sqrt3\,\frac{L}{V}s}{\big(1+\frac{L}{V}s\big)^2} \tag{1.10}
```

with $L_w = h$, $L_u = L_v = h/(0.177+0.000823h)^{1.2}$, $\sigma_w = 0.1\,W_{20}$,
$\sigma_u=\sigma_v=\sigma_w/(0.177+0.000823h)^{0.4}$ ($h$ in feet). $V$ is the speed at which
the vehicle moves through the frozen field; it changes during a flight. The filters are
therefore realised with states of unit stationary variance, so that a change of
$T = L/V$ changes time constants only:

```math
\mathrm{d}\xi_u = -\tfrac{1}{T}\xi_u\,\mathrm{d}t + \sqrt{\tfrac{2}{T}}\,\mathrm{d}W,\qquad
\mathrm{d}\begin{pmatrix}\xi_0\\ \xi_1\end{pmatrix} =
\frac1T\begin{pmatrix}\xi_1\\ -\xi_0-2\xi_1\end{pmatrix}\mathrm{d}t +
\begin{pmatrix}0\\ 2/\sqrt{T}\end{pmatrix}\mathrm{d}W \tag{1.11}
```

with outputs $u_g = \sigma_u\xi_u$ and $v_g = \tfrac{\sigma}{2}(\xi_0+\sqrt3\,\xi_1)$. (A
first version used the textbook controllable form; with varying $V$ it produced gusts several
times too strong. A test now checks the output variance at three airspeeds.)

### 1.5 Parameters

| Parameter | Value | Source |
|---|---|---|
| mass $m$ | 0.752 kg | Agilicious "Kingfisher" (Foehn et al. 2022), public `kingfisher.yaml` |
| inertia $J$ | diag(2.5, 2.1, 4.3) g m² | same |
| arm $l_x, l_y$ | 0.075, 0.10 m | same |
| $k_f$ | 1.5625e-6 N s² | same |
| $\kappa$ | 0.022 m | same |
| motor time constant $\tau_m$ | 33 ms | same |
| rotor speed range | 150 to 2332 rad/s (8.5 N per rotor) | same (thrust_max) |
| rotor drag $D$ | (0.26, 0.28, 0.42) N s/m | same (aero_coeff_1) |
| rotor inertia $J_r$ | 1e-5 kg m² | estimate: 5-inch propeller + 2306-class bell |
| body drag $c_q$ | (0.008, 0.008, 0.03) N s²/m² | estimate, $\tfrac12\rho C_d A$ |
| rotational drag $c_\omega$ | 2e-5 N m s² | estimate |

Thrust-to-weight is 4.61. IMU noise densities are the ADIS16448 values published with the
EuRoC MAV dataset (Burri et al. 2016); gyro range ±2000 deg/s; position fixes at 50 Hz,
2 cm, 20 ms latency; 3-axis magnetometer at 100 Hz, 5 ms latency.

## 2. Error-state EKF

Following Solà (2017), local angular error.

### 2.1 States

Nominal state $\hat x = (\hat p, \hat v, \hat q, \hat b_g, \hat b_a)$. Error state
$\delta x = (\delta p, \delta v, \delta\theta, \delta b_g, \delta b_a)\in\mathbb{R}^{15}$ with

```math
p = \hat p + \delta p,\quad v = \hat v+\delta v,\quad q = \hat q\otimes \mathrm{Exp}(\delta\theta),
\quad b = \hat b + \delta b \tag{2.1}
```

IMU model: $\omega_m = \omega + b_g + n_g$, $a_m = a^B + b_a + n_a$, biases are random walks.

### 2.2 Propagation

Consecutive IMU samples are averaged (trapezoid),
$\bar\omega = \tfrac12(\omega_{m,k-1}+\omega_{m,k}) - \hat b_g$ and likewise $\bar a$:

```math
\hat q_{k} = \hat q_{k-1}\otimes \mathrm{Exp}(\bar\omega\,\Delta t) \tag{2.2}
```

```math
a^W = R\big(\hat q_{k-1}\otimes\mathrm{Exp}(\tfrac12\bar\omega\Delta t)\big)\,\bar a - g e_3,\quad
\hat v_k = \hat v_{k-1} + a^W\Delta t,\quad
\hat p_k = \hat p_{k-1} + \hat v_{k-1}\Delta t + \tfrac12 a^W\Delta t^2 \tag{2.3}
```

The mid-step attitude in (2.3) removes the first-order error of rotating the specific force
with a stale attitude, which is visible at 25 rad/s.

Error dynamics (Solà eq. 270):

```math
\dot{\delta p} = \delta v,\quad
\dot{\delta v} = -R[\bar a]_\times\delta\theta - R\,\delta b_a - R\,n_a,\quad
\dot{\delta\theta} = -[\bar\omega]_\times\delta\theta - \delta b_g - n_g \tag{2.4}
```

Discrete transition used in the code:

```math
F = \begin{pmatrix}
I & I\Delta t & 0 & 0 & 0\\
0 & I & -R[\bar a]_\times\Delta t & 0 & -R\Delta t\\
0 & 0 & \mathrm{Exp}(\bar\omega\Delta t)^\top & -I\Delta t & 0\\
0 & 0 & 0 & I & 0\\ 0&0&0&0&I\end{pmatrix},\qquad P \leftarrow FPF^\top + Q \tag{2.5}
```

```math
Q = \mathrm{diag}\big(0,\; N_a^2\Delta t,\; N_g^2\Delta t,\; N_{bg}^2\Delta t,\; N_{ba}^2\Delta t\big) \tag{2.6}
```

with $N$ the continuous noise densities. If a gyro axis reads its range limit the
corresponding attitude process noise is inflated by $(\tfrac12\omega_{\rm range})^2\Delta t$:
a clipped axis carries no rate information.

### 2.3 Update, injection, reset

For a measurement $z = h(x) + n$, $n\sim\mathcal N(0, R_m)$, with Jacobian $H$ with respect to
the error state:

```math
K = PH^\top(HPH^\top+R_m)^{-1},\quad \delta\hat x = K(z-h(\hat x)),\quad
P\leftarrow (I-KH)P(I-KH)^\top + KR_mK^\top \tag{2.7}
```

The error is injected through (2.1) and the covariance re-expressed about the new attitude:

```math
P \leftarrow GPG^\top,\qquad G = \mathrm{blkdiag}\big(I_6,\; I - \tfrac12[\delta\hat\theta]_\times,\; I_6\big) \tag{2.8}
```

### 2.4 Delayed measurements

A measurement arriving now was taken $\tau$ earlier. The filter keeps a short history of
$(\hat p, \hat R)$. The innovation is formed at the buffered state, and the *current* error
state is back-projected to the measurement time through the noise-free part of (2.4).

Position fix, $z = p(t-\tau) + n$:

```math
\delta p(t-\tau) \approx \delta p - \tau\,\delta v \;\Rightarrow\;
H_p = \begin{pmatrix} I & -\tau I & 0 & 0 & 0\end{pmatrix} \tag{2.9}
```

Magnetometer, $z = R(t-\tau)^\top m^W + n$ with $m^W$ the known field direction. At the
measurement time $\partial z/\partial\delta\theta = [\hat z]_\times$, $\hat z = \hat R_\tau^\top m^W$.
The homogeneous solution of (2.4) rotates the local error with the body,
$\delta\theta(t-\tau) = R_{\rm rel}\,\delta\theta(t)$ with
$R_{\rm rel} = \hat R_\tau^\top\hat R_t$, so

```math
H_m = \begin{pmatrix} 0 & 0 & [\hat z]_\times R_{\rm rel} & 0 & 0\end{pmatrix} \tag{2.10}
```

At 25 rad/s the body turns 7° during the 5 ms magnetometer latency; without $R_{\rm rel}$ the
update would be applied along the wrong axis. After every update the buffered attitudes are
corrected by the same world-frame rotation.

### 2.5 Consistency tests

With the true error $e$ expressed in the filter's own coordinates and innovation $\nu$ with
covariance $S$:

```math
\mathrm{NEES} = e^\top P^{-1}e \sim \chi^2_{15},\qquad \mathrm{NIS} = \nu^\top S^{-1}\nu\sim\chi^2_3 \tag{2.11}
```

Averaged over $M$ runs, $M\cdot\overline{\mathrm{NEES}}\sim\chi^2_{15M}$, which gives the
acceptance band used in `experiments/estimator.py` (Bar-Shalom et al. 2001).

## 3. Planning and differential flatness

### 3.1 Minimum snap

Each axis is a piecewise polynomial of degree 7. On segment $i$ of duration $T_i$:

```math
\sigma_i(t) = \sum_{n=0}^{7} c_{i,n}\,t^n \tag{3.1}
```

```math
J = \sum_i \int_0^{T_i}\big(\sigma_i^{(4)}\big)^2\mathrm{d}t = \sum_i c_i^\top Q_i c_i,\quad
(Q_i)_{mn} = \frac{m!}{(m-4)!}\frac{n!}{(n-4)!}\frac{T_i^{m+n-7}}{m+n-7}\ (m,n\ge4) \tag{3.2}
```

Richter, Bry and Roy (2016) change variables from coefficients to the derivatives
(position to jerk) at the segment ends, $d_i = A_i c_i$, and stack $d_{\rm seg} = M\,d$ where
$d$ lists each knot's derivatives once (continuity is built into $M$):

```math
J = d^\top \underbrace{M^\top A^{-\top} Q A^{-1} M}_{R}\, d,\qquad
d = \begin{pmatrix} d_F \\ d_P\end{pmatrix} \tag{3.3}
```

$d_F$ are fixed (all positions, end-point derivatives), $d_P$ free (interior velocity,
acceleration, jerk). Minimising over $d_P$ is an unconstrained QP:

```math
d_P^\star = -R_{PP}^{-1}R_{FP}^\top d_F \tag{3.4}
```

Time allocation: initial segment times from distance over a nominal speed, then the split is
optimised for minimum snap at fixed total time,

```math
\min_{T_i>0}\; J(T_1,\dots,T_n)\quad \text{s.t.}\ \textstyle\sum_i T_i = T_{\rm tot} \tag{3.5}
```

(L-BFGS on a softmax parametrisation). Finally the whole trajectory is time-scaled,
$\sigma(t)\to\sigma(t/k)$, $c_n \to c_n k^{-n}$, to hit a requested peak speed (3.6).

### 3.2 Flatness map

Flat outputs: position $\sigma(t)$ and a twist angle $\psi$. From (1.2) without drag the
mass-normalised thrust vector is

```math
t = \ddot\sigma + g e_3,\qquad c = \lVert t\rVert,\qquad z_B = t/c \tag{3.6}
```

Attitude is parametrised as swing then twist:

```math
q = q_{\rm swing}(z_B)\otimes q_z(\psi),\qquad
q_{\rm swing} = \frac{(1+z_{B,z},\; -z_{B,y},\; z_{B,x},\; 0)}{\lVert\cdot\rVert} \tag{3.7}
```

$q_{\rm swing}$ is the shortest rotation taking $e_3$ to $z_B$. The usual constructions that
fix a ZYX heading (Mellinger and Kumar 2011; Faessler et al. 2018) are singular at 90° of
roll or pitch; (3.7) is singular only for inverted thrust, which matters for a lap that banks
to 72° in every direction. Collective thrust:

```math
T = m\,c \tag{3.8}
```

Differentiating $\dot v = c\,z_B - g e_3$ gives $j = \dot c\,z_B + c\,\omega^W\times z_B$, so
with $\dot z_B = (j - (z_B\cdot j)z_B)/c$:

```math
\omega_x = -\dot z_B\cdot y_B,\qquad \omega_y = \dot z_B\cdot x_B \tag{3.9}
```

The angular velocity of the minimal rotation between a fixed vector $a$ and a moving unit
vector $b$ is $(a+b)\times\dot b/(1+a\cdot b)$. Projected on $z_B$ and adding the twist rate:

```math
\omega_z = \frac{e_3\cdot(\dot z_B\times z_B)}{1+e_3\cdot z_B} + \dot\psi \tag{3.10}
```

Angular acceleration is obtained by central differences of the analytic $\omega$ on the
5 ms reference grid, and torque and reference rotor speeds from

```math
\tau_{\rm ref} = J\dot\omega + \omega\times J\omega,\qquad
\Omega_{\rm ref} = \sqrt{G^{-1}(T,\tau_{\rm ref})^\top / k_f} \tag{3.11}
```

A test checks that $(q,\omega)$ from this map satisfy (1.1) and reproduce the acceleration.

## 4. Geometric control, allocation, disturbance observer

### 4.1 Tracking controller on SE(3)

After Lee, Leok and McClamroch (2010), with feed-forward from the flat map.

```math
e_p = p_{\rm ref}-\hat p,\qquad e_v = v_{\rm ref}-\hat v \tag{4.1}
```

```math
F_{\rm des} = m\big(a_{\rm ref} + K_p e_p + K_v e_v + g e_3 - \hat d\big) + R\,D\,R^\top\hat v \tag{4.2}
```

The last term cancels the modelled rotor drag, $\hat d$ is the disturbance estimate (4.8).
The desired attitude is the reference attitude tilted by the shortest rotation that takes its
thrust axis onto $b_3 = F_{\rm des}/\lVert F_{\rm des}\rVert$:

```math
R_d = \Big(I + [k]_\times + \frac{[k]_\times^2}{1+z_{\rm ref}\cdot b_3}\Big)R_{\rm ref},\qquad k = z_{\rm ref}\times b_3 \tag{4.3}
```

```math
e_R = \tfrac12\big(R_d^\top R - R^\top R_d\big)^\vee \tag{4.4}
```

```math
e_\omega = \omega - R^\top R_d\,\omega_{\rm ref} \tag{4.5}
```

```math
\tau = J\big(-K_R e_R - K_\omega e_\omega + R^\top R_d\,\dot\omega_{\rm ref} - \omega\times R^\top R_d\,\omega_{\rm ref}\big) + \omega\times J\omega \tag{4.6}
```

```math
T = F_{\rm des}\cdot R e_3,\qquad f = G^{-1}(T,\tau)^\top,\qquad \Omega_c = \sqrt{f/k_f} \tag{4.7}
```

The loop runs at 500 Hz. Gains are in acceleration units; they are chosen in section 8.

### 4.2 What limits this controller

With a 33 ms motor lag and pure PD loops, the attitude loop cannot cross over much above
18 rad/s with 40° of phase margin, and the lateral position loop, which is closed around it,
not above about 3 rad/s. That is a property of the structure, not of tuning effort; section 8
quantifies it. The NMPC carries the rotor speeds as states and does not pay this price.

### 4.3 Allocation under saturation

If $f = G^{-1}(T,\tau)^\top$ violates $[f_{\min}, f_{\max}]$ the wrench is degraded in priority
order (in the spirit of Faessler, Falanga and Scaramuzza 2017). Split
$f = f_T + f_{rp} + f_y$ (collective, roll/pitch, yaw contributions).

1. Scale the yaw part: largest $s\in[0,1]$ with $f_T+f_{rp}+s f_y$ feasible.
2. If $f_T + f_{rp}$ is itself infeasible, shift the collective by the smallest amount that
   fits the roll/pitch moments inside the limits.
3. Only if the spread of $f_{rp}$ exceeds $f_{\max}-f_{\min}$ scale roll/pitch.

### 4.4 Disturbance observer

Both controllers share one. The accelerometer gives the true specific force; the model
predicts $\hat a^B = \big(\sum_i\eta_i k_f\hat\Omega_i^2\,e_3 - \tfrac14\sum_i\eta_i D R^\top\hat v\big)/m$
from the motor-model rotor speeds $\hat\Omega$. The difference, rotated to the world frame and
low-passed at 3 Hz, estimates everything the model misses (unmodelled drag, wind, mass error):

```math
\dot{\hat d} = 2\pi f_c\,\big(R\,(a_m - \hat b_a - \hat a^B) - \hat d\big) \tag{4.8}
```

It enters the geometric controller in (4.2) and the NMPC model as a constant acceleration
over the horizon (5.1). It is driven only by model error, so in the nominal linearisation of
section 8 it does not appear in the loop transfer.

## 5. Nonlinear MPC

### 5.1 Design decisions

**The NMPC commands rotor speeds directly; there is no inner loop.** Reasons:

- After a rotor failure an inner body-rate loop with a fixed mixer is exactly the part that
  stops working. Single-rotor inputs with individual bounds let the same controller fly with
  three rotors by changing bounds, a model parameter and cost weights (Nan et al. 2022).
- The motor lag (33 ms) is of the same order as the node spacing (50 ms) and the control
  period (10 ms). Carrying rotor speeds as states makes the prediction exact for the
  actuator dynamics; the input is the speed *command*, so the box constraint on the input
  also bounds the state.
- The price: no high-rate feedback between NMPC updates, so disturbance rejection is limited
  to 100 Hz and to what the model knows. The disturbance observer (4.8) covers the slow part.

State $x = (p, v, q, \omega, s)$ with $s = \Omega/\Omega_{\max}$, input $u = s_c$, parameters
$\eta\in\mathbb{R}^4$ and $\hat d\in\mathbb{R}^3$. The model is section 1 without wind,
quadratic drag and the $\Omega_i/\Omega_h$ factor:

```math
\dot x = f(x,u;\eta,\hat d):\quad
\dot v = -g e_3 + \tfrac1m R\Big(\sum_i f_i e_3 - \tfrac14\sum_i \eta_i D\,(R^\top v+\omega\times r_i)\Big) + \hat d,
\quad \dot s = \frac{u - s}{\tau_m} \tag{5.1}
```

with (1.1), (1.3), (1.4), (1.6), (1.7) unchanged. A test checks this CasADi model against the
truth model with the extra effects switched off.

### 5.2 Optimal control problem

Multiple shooting, $N = 20$ intervals of $h = 50$ ms, RK4 with two substeps as the discrete
map $x_{k+1} = \Phi(x_k,u_k)$:

```math
\min_{x_{0..N},\,u_{0..N-1}}\ \sum_{k=0}^{N-1}\tfrac12\lVert r(x_k)\rVert^2_{W}
+ \tfrac12\lVert u_k-u_{{\rm ref},k}\rVert^2_{W_u} + \tfrac12\lVert r(x_N)\rVert^2_{W_N} \tag{5.2}
```

```math
\text{s.t.}\quad x_0 = \hat x,\qquad x_{k+1} = \Phi(x_k,u_k),\qquad u_{\min}\le u_k\le u_{\max} \tag{5.3}
```

The state lives on $\mathbb{R}^6\times S^3\times\mathbb{R}^7$. Steps are taken in the
16-dimensional tangent space with the retraction

```math
x\boxplus\delta = \big(p+\delta_p,\ v+\delta_v,\ q\otimes\mathrm{Exp}(\delta_\theta),\ \omega+\delta_\omega,\ s+\delta_s\big),
\qquad y\boxminus x = \big(\dots,\ 2\,\mathrm{vec}(q_x^{-1}\otimes q_y),\ \dots\big) \tag{5.4}
```

Linearising the shooting constraint about the current guess $(\bar x_k,\bar u_k)$ in these
coordinates:

```math
\delta_{k+1} = A_k\delta_k + B_k v_k + d_k,\quad
A_k = \frac{\partial\,[\Phi(\bar x_k\boxplus\delta,\bar u_k)\boxminus\bar x_{k+1}]}{\partial\delta}\Big|_0,\quad
d_k = \Phi(\bar x_k,\bar u_k)\boxminus\bar x_{k+1} \tag{5.5}
```

$B_k$ likewise with respect to $u$. All derivatives come from CasADi algorithmic
differentiation and are exported as C.

The residual splits the attitude error $q_e = q_{\rm ref}^{-1}\otimes q$ into a
reduced-attitude part and a twist. With a body-fixed unit axis $n$ (the thrust axis $e_3$
in normal flight) and $m = R(q_e)\,n$:

```math
r(x) = \Big(p-p_{\rm ref},\ v-v_{\rm ref},\ \underbrace{\frac{2\,(m_x, m_y)}{\sqrt{2(1+m_z)}}}_{\text{tilt, 2 comp.}},\
\underbrace{\frac{2\,q_{e,z}\,\mathrm{sgn}(q_{e,w})}{\sqrt{q_{e,w}^2+q_{e,z}^2}}}_{\text{twist}},\
\omega-\omega_{\rm ref},\ s-s_{\rm ref}\Big) \tag{5.6}
```

Both attitude terms equal the corresponding rotation angle to first order and stay well
defined up to 180°. Splitting them is what allows the yaw weight to be removed after a
failure without touching the thrust-direction cost. Gauss-Newton Hessian blocks:

```math
Q_k = J_r^\top W J_r,\quad q_k = J_r^\top W r,\quad R_k = W_u + \lambda_{LM} I,\quad
r_k = W_u(\bar u_k-u_{{\rm ref},k}),\qquad J_r = \frac{\partial r(\bar x_k\boxplus\delta)}{\partial\delta}\Big|_0 \tag{5.7}
```

$\lambda_{LM}$ is a Levenberg-Marquardt term on the input step. It does not move the fixed
point; without it the full-step iteration can enter a slowly decaying two-cycle when inputs
saturate (a test iterates to convergence and compares with IPOPT).

### 5.3 Real-time iteration

One control step = one SQP iteration (Diehl et al. 2005): shift the previous solution by
one control period (linear interpolation between nodes since $T_s < h$), linearise, solve
one QP, take the full step, apply $u_0$. The QP is

```math
\min_{\delta,v}\ \sum_{k=0}^{N-1}\Big(\tfrac12\delta_k^\top Q_k\delta_k+q_k^\top\delta_k+\tfrac12 v_k^\top R_k v_k + r_k^\top v_k\Big)
+\tfrac12\delta_N^\top Q_N\delta_N+q_N^\top\delta_N \tag{5.8}
```

subject to (5.5), $\delta_0 = \hat x\boxminus\bar x_0$ and
$u_{\min}-\bar u_k\le v_k\le u_{\max}-\bar u_k$. The initial-value embedding
$\delta_0 = \hat x\boxminus\bar x_0$ is what turns one iteration per sample into feedback.

### 5.4 QP solver: Riccati-based interior point

The only inequalities are input boxes. Introduce slacks and multipliers for both sides,
$v - l = s_l$, $h - v = s_u$, $s,\lambda>0$:

```math
R v + r + B^\top\pi^+ - \lambda_l + \lambda_u = 0,\qquad s_l\circ\lambda_l = \mu\mathbf 1,\quad s_u\circ\lambda_u = \mu\mathbf 1 \tag{5.9}
```

A Newton step on (5.9) with slack and multiplier steps eliminated,
$\Delta s_l = \Delta v$, $\Delta s_u = -\Delta v$,
$\Delta\lambda = -(r_c + \lambda\,\Delta s)/s$, leaves an *unconstrained* LQ problem in the
new iterate $v^+$ with modified input weight and gradient:

```math
\tilde R = R + \mathrm{diag}\Big(\frac{\lambda_l}{s_l}+\frac{\lambda_u}{s_u}\Big),\qquad
\tilde r = r - \Gamma v + \frac{c_l-\sigma\mu}{s_l} - \frac{c_u-\sigma\mu}{s_u} \tag{5.10}
```

where $\Gamma = \tilde R - R$ and $c = \Delta s^{\rm aff}\circ\Delta\lambda^{\rm aff}$ is
Mehrotra's second-order correction. Predictor ($\sigma=0$, $c=0$) and corrector
($\sigma = (\mu_{\rm aff}/\mu)^3$) share one factorisation:

```math
\mu_{\rm aff} = \frac{(s+\alpha_p\Delta s^{\rm aff})^\top(\lambda+\alpha_d\Delta\lambda^{\rm aff})}{2 n},\qquad
\alpha = 0.995\,\max\{\alpha\le1:\ s+\alpha\Delta s>0\} \tag{5.11}
```

Each LQ problem is solved by a Riccati recursion, $O(N(n_x^3+n_u^3))$:

```math
\begin{aligned}
H_k &= \tilde R_k + B_k^\top P_{k+1}B_k,\qquad G_k = B_k^\top P_{k+1}A_k,\qquad K_k = -H_k^{-1}G_k\\
P_k &= Q_k + A_k^\top P_{k+1}A_k + G_k^\top K_k,\qquad P_N = Q_N
\end{aligned} \tag{5.12}
```

```math
\begin{aligned}
t_k &= p_{k+1} + P_{k+1}d_k,\qquad k^{ff}_k = -H_k^{-1}(\tilde r_k + B_k^\top t_k),\qquad
p_k = q_k + A_k^\top t_k + G_k^\top k^{ff}_k\\
v_k &= K_k\delta_k + k^{ff}_k,\qquad \delta_{k+1} = A_k\delta_k+B_kv_k+d_k
\end{aligned} \tag{5.13}
```

Details that matter in practice:

- The first solve uses $\tilde R = R$. If its solution satisfies the bounds it is the exact
  QP solution and no interior-point iteration is run (the common case in tracking).
- Otherwise the iteration starts from the clipped unconstrained solution pulled 5% inside
  the box, so it is primal feasible throughout and only complementarity has to converge.
- A rotor with $u_{\min}=u_{\max}$ (failed) has no interior. It is pinned with a quadratic
  penalty $10^7$ instead of barrier terms.
- Work is bounded: at most 25 interior-point iterations, each one factorisation and two
  solves. Dropping the cap to 12 made one high-speed failure diverge, see the study notes.

The step is always taken in full:

```math
\bar x_k \leftarrow \bar x_k\boxplus\delta_k,\qquad \bar u_k\leftarrow \mathrm{clip}(\bar u_k+v_k) \tag{5.14}
```

A step-length safeguard was tried and removed: scaling the step by $\alpha<1$ also scales
$\delta_0$, so the first node no longer equals the measured state and $u_0$ answers a state
the vehicle is not in. If a factorisation fails or the step is not finite, the guess is
left untouched, the previous command is held for one sample and the guess is re-initialised
from the reference.

### 5.5 Computation delay

The command computed from the state at $t$ takes effect at $t+\tau_c$. The simulation
enforces this for every controller ($\tau_c = 3$ ms for the NMPC, 1 ms for the geometric
loop). The NMPC poses its problem at the state predicted for that instant, using the command
that is active in between:

```math
\hat x(t+\tau_c) = \Phi_{\tau_c}\big(\hat x(t),\,u_{\rm prev}\big) \tag{5.15}
```

and reads the reference at $t+\tau_c$. Rotor speeds are not measured; the flight software
integrates (1.9) on the commands it has issued.

## 6. Flight after losing a rotor

### 6.1 Why yaw has to be given up

With rotor $k$ lost, $f_k = 0$ and three inputs remain for the four-dimensional wrench (1.6).
Collective thrust and the two tilting moments are worth keeping, so yaw torque is left to be
whatever the remaining rotors produce:

```math
\tau_z = s_k\,\kappa\,(f_{k+1} + f_{k-1} - f_{k+2}) \ne 0 \tag{6.1}
```

(the two neighbours of rotor $k$ spin opposite to it, the opposite rotor $k+2$ with it). The
vehicle spins up in the lost rotor's direction until aerodynamic yaw damping balances (6.1).
Full attitude is not controllable; the direction of one body-fixed axis still is
(Mueller and D'Andrea 2014).

### 6.2 Relaxed hover solution

Look for a periodic solution with constant body rates $\bar\omega$ in the body frame. Then
the vehicle rotates about the body-fixed **primary axis**

```math
n = \bar\omega/\lVert\bar\omega\rVert \tag{6.2}
```

and, since $\dot n^W = \frac{d}{dt}(Rn) = R(\bar\omega\times n) = 0$, this axis is fixed in the
world. Choose it vertical. The thrust axis $e_3$ then precesses on a cone of half-angle

```math
\cos\vartheta = n\cdot e_3 \tag{6.3}
```

around the vertical. The horizontal thrust component rotates with the body and averages to
zero; the centre of mass describes a circle of radius
$T\sin\vartheta/(m\lVert\bar\omega\rVert^2)$, a few millimetres here.

Conditions. Constant body rates:

```math
0 = \tau(\bar f,\bar\omega) - \bar\omega\times\big(J\bar\omega + h\,e_3\big) \tag{6.4}
```

where $\tau$ contains thrust moments, rotor drag torques (6.1) and the aerodynamic damping
of (1.5), (1.8). Vertical force balance along the primary axis:

```math
\Big(\sum_i \bar f_i\,e_3 + F_{\rm aero}(\bar\omega)\Big)\cdot n = m g \tag{6.5}
```

That is four equations in six unknowns $(\bar\omega, \bar f_{k\pm1}, \bar f_{k+2})$. Following
Mueller and D'Andrea the two neighbours are given equal thrust and the opposite rotor a
fixed share:

```math
\bar f_{k+1} = \bar f_{k-1} = \bar f,\qquad \bar f_{k+2} = \rho\,\bar f \tag{6.6}
```

leaving $(\bar\omega,\bar f)$, solved numerically on the truth model
(`failure.py`, residual below $10^{-9}$). The roll/pitch components of (6.4) show why the
axis tilts: with $\rho>0$ the opposite rotor produces a moment that no other rotor
cancels, and it is balanced by the gyroscopic term $\bar\omega\times J\bar\omega$, which
requires $\bar\omega$ to have components off the $z$ axis. To first order, with
$\bar\omega\approx(p,q,r)$ and $r$ dominant:

```math
\tau_x \approx (J_z - J_y)\,q\,r + q\,h,\qquad \tau_y \approx (J_x-J_z)\,r\,p - p\,h \tag{6.7}
```

For this vehicle (results.md, section 5): $\rho\to0$ gives a 40 rad/s spin with no wobble,
which exceeds the ±34.9 rad/s gyro range; $\rho = 0.5$ gives 26.2 rad/s with the thrust axis
12.5° off vertical; $\rho = 1$ gives 24.4 rad/s and 30.6°. The design uses $\rho = 0.5$.

### 6.3 NMPC reconfiguration

When a failure of rotor $k$ is declared:

1. Model: $\eta_k = 0$ in (5.1). Constraint: $u_{k,\max} = u_{k,\min}$ (Nan et al. 2022).
2. Cost: twist weight zero. The reduced-attitude residual (5.6) is switched from the thrust
   axis to the primary axis, $n = \bar\omega/\lVert\bar\omega\rVert$, and the rate and rotor
   speed references to the relaxed-hover trim:

```math
n \leftarrow \bar n(\rho),\qquad \omega_{\rm ref}\leftarrow\bar\omega(\rho),\qquad s_{\rm ref}\leftarrow\sqrt{\bar f(\rho)/k_f}\,/\,\Omega_{\max} \tag{6.8}
```

   so the cost is zero exactly on the relaxed-hover solution. Without (6.8) the thrust-axis
   cost pulls the solution towards $\rho\to0$ and the spin saturates the gyro; with it the
   closed loop settles on the predicted equilibrium (measured: results.md).
3. Position weights are lowered in the horizontal plane and kept high in altitude: the first
   second after a failure at high bank decides whether the ground is hit.
4. Mission: brake to a stop along a minimum-snap segment that starts from the reference's
   current position, velocity and acceleration, hold, return to the pad, descend.

The reference attitude still comes from the flat map, so "primary axis along the reference
thrust direction" is what the tilt cost asks for.

## 7. Fault detection and isolation

No RPM telemetry is used. The detector compares the wrench implied by the IMU with the
wrench the commanded rotor speeds should produce.

Measured wrench (collective thrust and the two tilting moments) from the rigid-body
equations, with $\dot\omega$ from differenced gyro samples:

```math
y = \begin{pmatrix} m\,a_z \\ J_x\dot\omega_x + (J_z-J_y)\omega_y\omega_z \\ J_y\dot\omega_y + (J_x-J_z)\omega_z\omega_x\end{pmatrix} \tag{7.1}
```

Model prediction from the motor-model rotor speeds $\hat\Omega$, $\hat f_i = k_f\hat\Omega_i^2$:

```math
\hat y = \begin{pmatrix} \sum_i\hat f_i - d_z v_z^B \\ \sum_i y_i\hat f_i - d_z l_y^2\omega_x - \omega_y h \\ -\sum_i x_i\hat f_i - d_z l_x^2\omega_y + \omega_x h\end{pmatrix} \tag{7.2}
```

The yaw equation is left out on purpose: it is the channel with the largest model
uncertainty (spin-up torque, yaw drag) and it is not needed. If rotor $i$ delivers
$\delta_i$ less thrust than modelled, the residual is

```math
\rho = S\,(y-\hat y) = -\delta_i\,g_i,\qquad g_i = S\begin{pmatrix}1\\ y_i\\ -x_i\end{pmatrix} \tag{7.3}
```

with $S$ a diagonal scaling that makes force and moment residuals comparable (moments
divided by the arm length). The four signatures $g_i$ are distinct directions in
$\mathbb{R}^3$, so a single fault is isolable. $\rho$ and $\hat f$ are passed through the same
second-order Butterworth low-pass (40 Hz). For each hypothesis the least-squares deficit is

```math
\hat\delta_i = -\frac{g_i^\top\rho}{g_i^\top g_i} \tag{7.4}
```

and the share of the residual energy that hypothesis explains is

```math
\varepsilon_i = \frac{(g_i^\top\rho)^2}{(g_i^\top g_i)\,(\rho^\top\rho)} \tag{7.5}
```

(the squared cosine between $\rho$ and $g_i$; a generalised likelihood ratio for white
residual noise). Rotor $i$ is declared failed when, for 10 consecutive 1 kHz samples,

```math
\hat\delta_i > 0.5\,\hat f_i^{\rm lp},\qquad \hat\delta_i > 0.6\ \mathrm{N},\qquad \varepsilon_i > 0.8 \tag{7.6}
```

The third condition is what rejects common-mode model error. A 20% mass error or a vertical
gust changes only the thrust component of $\rho$, which every hypothesis explains equally
badly ($\varepsilon = 0.2$ with the scaling used). Per-rotor effectiveness is estimated as
$\hat\eta_i = 1 - \hat\delta_i/\hat f_i^{\rm lp}$.

Limits: a rotor that is commanded close to idle produces no residual, so the failure is
detected when thrust is next demanded; and during a hard manoeuvre the transient residual
from motor-model timing errors delays the persistence count (the long tail of the delay
distribution).

## 8. Stability margins

### 8.1 Linear model

The truth model is linearised numerically about hover in the coordinates
$z = (\delta p, \delta v, \delta\theta, \delta\omega, \delta\Omega)\in\mathbb{R}^{16}$,
input $\delta\Omega_c$:

```math
\dot z = A z + B\,\delta\Omega_c \tag{8.1}
```

so motor lag, rotor drag and rotor spin-up torque are in the plant. The linearised
controller (4.1) to (4.7) has six feedback channels
$c = (a_x, a_y, a_z, \alpha_x, \alpha_y, \alpha_z)$:

```math
c = -K y,\qquad K = \begin{pmatrix} K_p & K_v & 0 & 0\\ 0 & 0 & K_R & K_\omega\end{pmatrix},\qquad y = (\delta p,\delta v,\delta\theta,\delta\omega) \tag{8.2}
```

An acceleration command tilts the desired attitude, $\theta_d = (-a_y, a_x, 0)/g$, which
enters the attitude loop through $K_R$, and sets the collective thrust:

```math
\delta\Omega_c = M c,\qquad M = \frac{1}{2k_f\Omega_h}\,G^{-1}\begin{pmatrix} 0\ 0\ m & 0\\ J K_R\,\Theta & J\end{pmatrix},\qquad
\Theta = \frac1g\begin{pmatrix}0&-1&0\\1&0&0\\0&0&0\end{pmatrix} \tag{8.3}
```

### 8.2 Sampled-data loop with delay

The controller samples at $T_s$ and its output takes effect after a delay
$\tau = (d-1)T_s + \tau'$, $0<\tau'\le T_s$. With an exact zero-order hold:

```math
z_{k+1} = \Phi z_k + \Gamma_0 u_{k-d+1} + \Gamma_1 u_{k-d},\quad
\Phi = e^{AT_s},\quad \Gamma_0 = \int_0^{T_s-\tau'} e^{As}\mathrm{d}s\,B,\quad
\Gamma_1 = e^{A(T_s-\tau')}\int_0^{\tau'} e^{As}\mathrm{d}s\,B \tag{8.4}
```

The open-loop transfer matrix over the six channels is

```math
L(z) = K\,C\,(zI-\Phi)^{-1}\big(\Gamma_0 z^{1-d} + \Gamma_1 z^{-d}\big)M \tag{8.5}
```

evaluated on $z = e^{j\omega T_s}$. Loop-at-a-time margins break channel $i$ and keep the
others $o$ closed:

```math
L_i = L_{ii} - L_{io}\,(I + L_{oo})^{-1}L_{oi} \tag{8.6}
```

Gain and phase margin are read from $L_i(e^{j\omega T_s})$; the classical delay margin is
$\mathrm{PM}/\omega_c$. In addition, two quantities are computed directly from the eigenvalues
of the closed sampled loop (state augmented with the delay line):

```math
\rho_{\rm cl}(\tau_{\rm extra}, \gamma) = \max\lvert\mathrm{eig}\,A_{\rm cl}\rvert \tag{8.7}
```

the delay added to the whole controller output at which $\rho_{\rm cl}=1$ (loop delay
margin), and the factor $\gamma_i$ on channel $i$ at which $\rho_{\rm cl}=1$ (gain margin).
Hover dynamics decouple into longitudinal (x, pitch), lateral (y, roll), heave and yaw
subsystems; eigenvalues are attributed to a subsystem by where their eigenvector lives.

### 8.3 Cross-check against the nonlinear simulation

The same two quantities are measured in the full nonlinear simulation (true-state feedback,
all loops closed, 0.1 ms step): a $10^{-4}$ rad perturbation is applied, and the delay or the
channel gain is bisected on the sign of the growth rate of the response. The perturbation
is tiny so that linear growth is separated from the saturation-limited limit cycle an
unstable loop ends in. A whole-controller delay destabilises pitch and roll long before
heave and yaw, so the delay margin can be cross-checked for the longitudinal and lateral
subsystems only; the gain margin is cross-checked for all six channels. A further plot
compares the predicted growth rate $\ln\rho_{\rm cl}/T_s$ with the envelope fitted in
simulation over a range of delays.

### 8.4 Gain selection

The gains in `GeometricGains` were chosen with this analysis for at least 40° phase margin
and 12 dB gain margin on every loop. The first set of position gains
($K_p = 14$, $K_v = 6$) looked reasonable and flew, but had 14° of phase margin on the
lateral loops, which is why early versions of the baseline were fragile at high speed.

## References

- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to Tracking and
  Navigation*, Wiley, 2001. (NEES / NIS tests)
- M. Burri et al., "The EuRoC micro aerial vehicle datasets", IJRR, 2016. (IMU noise values)
- M. Diehl, H. G. Bock, J. P. Schlöder, "A real-time iteration scheme for nonlinear
  optimization in optimal feedback control", SIAM J. Control Optim., 2005.
- M. Faessler, D. Falanga, D. Scaramuzza, "Thrust mixing, saturation, and body-rate control
  for accurate aggressive quadrotor flight", IEEE RA-L, 2017.
- M. Faessler, A. Franchi, D. Scaramuzza, "Differential flatness of quadrotor dynamics
  subject to rotor drag for accurate tracking of high-speed trajectories", IEEE RA-L, 2018.
- P. Foehn et al., "Agilicious: Open-source and open-hardware agile quadrotor for
  vision-based flight", Science Robotics, 2022. (vehicle parameters)
- T. Lee, M. Leok, N. H. McClamroch, "Geometric tracking control of a quadrotor UAV on
  SE(3)", IEEE CDC, 2010.
- P. Martin, E. Salaün, "The true role of accelerometer feedback in quadrotor control",
  IEEE ICRA, 2010.
- S. Mehrotra, "On the implementation of a primal-dual interior point method", SIAM J.
  Optim., 1992.
- D. Mellinger, V. Kumar, "Minimum snap trajectory generation and control for quadrotors",
  IEEE ICRA, 2011.
- MIL-F-8785C, *Flying Qualities of Piloted Airplanes*, 1980. (Dryden turbulence)
- M. W. Mueller, R. D'Andrea, "Stability and control of a quadrocopter despite the complete
  loss of one, two, or three propellers", IEEE ICRA, 2014.
- F. Nan, S. Sun, P. Foehn, D. Scaramuzza, "Nonlinear MPC for quadrotor fault-tolerant
  control", IEEE RA-L, 2022.
- C. V. Rao, S. J. Wright, J. B. Rawlings, "Application of interior-point methods to model
  predictive control", JOTA, 1998. (Riccati-based interior point)
- C. Richter, A. Bry, N. Roy, "Polynomial trajectory planning for aggressive quadrotor
  flight in dense indoor environments", ISRR, 2016.
- J. Solà, "Quaternion kinematics for the error-state Kalman filter", arXiv:1711.02508, 2017.
- S. Sun, L. Sijbers, X. Wang, C. de Visser, "High-speed flight of quadrotor despite loss of
  single rotor", IEEE RA-L, 2018.
- S. Sun, X. Wang, Q. Chu, C. de Visser, "Incremental nonlinear fault-tolerant control of a
  quadrotor with complete loss of two opposing rotors", IEEE T-RO, 2021.
- S. Sun, A. Romero, P. Foehn, E. Kaufmann, D. Scaramuzza, "A comparative study of nonlinear
  MPC and differential-flatness-based control for quadrotor agile flight", IEEE T-RO, 2022.
- J. A. E. Andersson et al., "CasADi: a software framework for nonlinear optimization and
  optimal control", Math. Prog. Comp., 2019.
