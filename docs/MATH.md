# Abraxas DR — Mathematical Reference

This document is the single source of truth for frames, symbols and equations. Code cites it as
`MATH.md §N`, and `tests/test_conventions.py` checks that every citation resolves.

References: J. Solà, *Quaternion kinematics for the error-state Kalman filter* (2017);
P. D. Groves, *Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems* (2nd ed., 2013);
C. F. Van Loan, *Computing integrals involving the matrix exponential* (IEEE TAC, 1978);
B. R. Bowring, *Transformation from spatial to geographical coordinates* (Survey Review, 1976);
Y. Romano, E. Patterson, E. Candès, *Conformalized quantile regression* (NeurIPS 2019).

## §1 Frames

| Frame | Axes | Use |
|---|---|---|
| `n` navigation | local ENU tangent plane: +x East, +y North, +z Up | state, GNSS, map |
| `b` vehicle body | ISO / FRD: +x forward, +y right, +z down | constraints (NHC), ML body features |
| `d` phone device | Android: +x right, +y up, +z out of the screen | raw IMU |

```
      n (ENU)              b (FRD, top view)          d (phone, screen facing you)
        U                        x (forward)                 y (up)
        |  N                     ^                           ^
        | /                      |                           |
        |/____ E          y <----+ (z into page = down)      +----> x (right)
                                                             (z out of the screen)
```

Gravity in `n`: $g_n = [0, 0, -9.80665]\,\mathrm{m/s^2}$.

**Assumptions (P-05):** flat, non-rotating local tangent plane. No Earth rate (≈7.29e-5 rad/s ≈ 15 °/h,
at or below consumer-MEMS gyro bias levels), no transport rate, constant gravity. Valid within about
100 km of the anchor. The simulator uses the same model, so the oracle is self-consistent.

## §2 Rotations and quaternions

Quaternions are Hamilton, scalar first: $q = [q_w, q_x, q_y, q_z]$. The product is
$p \otimes q = [p_w q_w - \mathbf p\cdot\mathbf q,\; p_w \mathbf q + q_w \mathbf p + \mathbf p \times \mathbf q]$.

$q = q_b^n$ maps body to nav, $v_n = C(q)\,v_b$, with

$$C(q)=\begin{bmatrix}1-2(y^2+z^2) & 2(xy-wz) & 2(xz+wy)\\ 2(xy+wz) & 1-2(x^2+z^2) & 2(yz-wx)\\ 2(xz-wy) & 2(yz+wx) & 1-2(x^2+y^2)\end{bmatrix}.$$

Rotations compose right to left: $C_d^n = C_b^n C_d^b$, $q_d^n = q_b^n \otimes q_d^b$.
Body-rate propagation multiplies on the **right**: $q_{k+1} = q_k \otimes \mathrm{Exp}(\omega_b \Delta t)$.

Exponential map: $\mathrm{Exp}(\phi) = [\cos(\|\phi\|/2),\ \sin(\|\phi\|/2)\,\phi/\|\phi\|]$. For
$\|\phi\| < 10^{-8}$ it uses $[1-\|\phi\|^2/8,\ (1/2-\|\phi\|^2/48)\phi]$.
Rodrigues: $C = I + \frac{\sin\theta}{\theta}[\phi]_\times + \frac{1-\cos\theta}{\theta^2}[\phi]_\times^2$.

**Heading, pitch, roll** (readability only): heading $\psi$ is measured from North, clockwise. With zero roll,
the body axes in `n` are $t=[\sin\psi\cos\theta,\cos\psi\cos\theta,\sin\theta]$ (forward),
$r=[\cos\psi,-\sin\psi,0]$ (right) and $d=t\times r$ (down), so $C_b^n=[t\,|\,r\,|\,d]$. Roll rotates
$r,d$ about $t$ (right side down positive).

**Nominal phone mount** (dash cradle, screen facing the driver): $x_d=+y_b$, $y_d=-z_b$, $z_d=-x_b$, i.e.
$C_d^b=\begin{bmatrix}0&0&-1\\1&0&0\\0&-1&0\end{bmatrix}$ (columns = device axes in `b`).
Worked example: a level vehicle at rest reads $f_b=[0,0,-9.80665]$ and $f_d=[0,+9.80665,0]$.

## §3 Geodesy (WGS-84)

$a=6378137$, $f=1/298.257223563$, $b=a(1-f)$, $e^2=f(2-f)$, $e'^2=e^2/(1-e^2)$, $N(\varphi)=a/\sqrt{1-e^2\sin^2\varphi}$.

Forward: $X=(N+h)\cos\varphi\cos\lambda$, $Y=(N+h)\cos\varphi\sin\lambda$, $Z=(N(1-e^2)+h)\sin\varphi$.

Inverse (Bowring, iterated): $p=\sqrt{X^2+Y^2}$, $\beta_0=\mathrm{atan2}(aZ,bp)$,
$\varphi=\mathrm{atan2}(Z+e'^2 b\sin^3\beta,\ p-e^2a\cos^3\beta)$, $\beta=\mathrm{atan2}((1-f)\sin\varphi,\cos\varphi)$,
repeated until $|\Delta\varphi|<10^{-14}$. Height uses the pole-stable form
$h=p\cos\varphi+Z\sin\varphi-a^2/N(\varphi)$.

ENU: $e = R(\varphi_0,\lambda_0)(x_{ecef}-x_{ecef,0})$ with
$R=\begin{bmatrix}-\sin\lambda&\cos\lambda&0\\-\sin\varphi\cos\lambda&-\sin\varphi\sin\lambda&\cos\varphi\\\cos\varphi\cos\lambda&\cos\varphi\sin\lambda&\sin\varphi\end{bmatrix}$.

**Covariance ellipse:** $P_{EN}=V\Lambda V^T$. The semi-axes are $k\sqrt{\lambda_i}$, and the orientation is the angle of the
major eigenvector from East. 2-D probability content is $1-e^{-k^2/2}$: **k = 1 → 39.35 %, k = 2 → 86.47 %**,
and $k=\sqrt{\chi^2_2(0.95)}=2.4477$ → 95 %. The HUD labels its 1σ/2σ ellipses with these true values.

## §4 Analytic ground-truth trajectory

The path is parameterised by horizontal arc length $s$. Segments are lines, clothoids (curvature linear in $s$) and
arcs, with $\kappa>0$ meaning a right turn. Heading $\psi(s)=\psi_0+\kappa_0 s+\tfrac12 c s^2$, $c=(\kappa_1-\kappa_0)/L$.
Horizontal position $E'=\sin\psi$, $N'=\cos\psi$. Clothoids are evaluated with Fresnel integrals after completing the
square, and cross-checked against 64-point Gauss–Legendre quadrature.

Vertical profile: grade $\gamma(s)=dU/ds$ built from constant grades joined by raised-cosine transitions.

Speed: phases of cruise, change and stop. A change $\Delta v$ over $T$ uses
$\ddot s(\tau)=\frac{\Delta v}{T}(1-\cos\frac{2\pi\tau}{T})$, so acceleration is continuous (C² position, exceeding the C¹ requirement).

Kinematics:
$v_n=\dot s\,[\sin\psi,\cos\psi,\gamma]$, $\quad a_n=\ddot s\,[\sin\psi,\cos\psi,\gamma]+\dot s^2[\kappa\cos\psi,-\kappa\sin\psi,\gamma']$.

Attitude: heading of the body = track heading − sideslip $\beta = k_\beta\,a_{lat}$, pitch $\theta=\arctan\gamma$, roll 0.
Body rate: $[\omega_b]_\times = C_b^{n\,T}\dot C_b^n$, with $\dot C$ from the analytic chain rule.

**Scenario templates** (seeded draws): tunnel (0.4–2 km, 50–80 km/h), underpass (40–150 m covered, 30–60 km/h),
parking (≤ 15 km/h, ±12 % ramps, R 6–12 m, 2–4 stops), urban canyon (grid, 90° turns, signal stops, 20–50 km/h),
forest (R 60–300 m winding, 40–70 km/h). Maps are the true centerline plus a seeded offset (0–1.5 m) and lateral wander
(σ 0.3 m, 50 m correlation), with 1–3 distractor roads.

## §5 Sensor models

Ideal: $f_b=C_b^{n\,T}(a_n-g_n)$, $\omega_b$ from §4. Device frame through the rigid mount: $f_d=C_d^{b\,T}f_b$, $\omega_d=C_d^{b\,T}\omega_b$.

Measured: $\tilde f_d=(I+S_a)f_d+b_{a,on}+b_{a,GM}(t)+\nu_d(t)+n_a$ (same form for the gyro).

* White noise: $\sigma_d = N/\sqrt{\Delta t}$ from the density $N$.
* **Exact discrete Gauss–Markov:** $b_{k+1}=\phi b_k+w_k$, $\phi=e^{-\Delta t/\tau}$, $w_k\sim\mathcal N(0,\sigma^2(1-\phi^2))$, $b_0\sim\mathcal N(0,\sigma^2)$.
  The continuous driving PSD equivalent used by the filter is $q_c=2\sigma^2/\tau$.
* Vibration $\nu$: wheel harmonics at $f_w=v/(2\pi r_w)$ (3 harmonics below Nyquist, amplitude ∝ v), road roughness
  (AR(2) band-pass 8–20 Hz, amplitude ∝ v), and engine idle (≈28 Hz) whenever the engine runs.
* GNSS: horizontal and vertical errors = first-order GM ($\tau$ 40 s) + white; velocity white; multipath bursts in canyon;
  reported accuracy = the 68 % horizontal radius, $\mathrm{acc}=1.5096\,\sigma_{axis}\cdot\mathrm{LogNormal}(0,0.3)$.

Default parameter values are representative consumer-grade orders of magnitude, **not a specific datasheet**.

## §6 Strapdown mechanization

$\bar\omega=\tfrac12(\omega_k+\omega_{k+1})-b_g$, $\ q_{k+1}=\mathrm{normalize}(q_k\otimes\mathrm{Exp}(\bar\omega\Delta t))$

$a_j=C(q_j)(f_j-b_a)+g_n$, $\ v_{k+1}=v_k+\tfrac12(a_k+a_{k+1})\Delta t$, $\ p_{k+1}=p_k+\tfrac12(v_k+v_{k+1})\Delta t$.

The attitude is propagated first. This is a second-order scheme; coning and sculling corrections are omitted.

## §7 Error-state Kalman filter

Error state $\delta x=[\delta p,\delta v,\delta\theta,\delta b_a,\delta b_g]\in\mathbb R^{15}$, with **local** attitude error
$q=\hat q\otimes\mathrm{Exp}(\delta\theta)$, $C=\hat C(I+[\delta\theta]_\times)$. The mechanization and the filter run in the IMU (device)
frame `d`: $q=q_d^n$, and $f$, $\omega$ and the biases are device-frame quantities, so propagation needs no mount
knowledge. The estimated mount $\hat C_d^b$ enters only the vehicle-frame constraints (§8).

$$\dot{\delta p}=\delta v,\quad \dot{\delta v}=-\hat C[\hat f]_\times\delta\theta-\hat C\delta b_a-\hat C n_a,\quad
\dot{\delta\theta}=-[\hat\omega]_\times\delta\theta-\delta b_g-n_g,$$
$$\dot{\delta b_a}=w_a,\quad \dot{\delta b_g}=w_g.$$

The simulated bias is a constant turn-on offset plus a slow Gauss–Markov term ($\tau=300$ s), so the nominal bias
estimate is held constant between updates. A decaying nominal would forget the learned turn-on offset during a long
outage. For consistency the error bias is a random walk driven by the GM-equivalent PSD $q_c=2\sigma^2/\tau$; over a
120 s outage this adds $0.8\sigma^2$ of variance, which is the right order.

$Q_c=\mathrm{diag}(k_a N_a^2 I, k_g N_g^2 I, 2\sigma_{ba}^2/\tau_a I, 2\sigma_{bg}^2/\tau_g I)$, where $k_a,k_g$ are inflation factors tuned on training seeds.
$G$ has $-\hat C$ in the $\delta v$ rows, $-I$ in the $\delta\theta$ rows, and $I$ in the bias rows.

Discretization: **Van Loan** $A=\begin{bmatrix}-F & GQ_cG^T\\0&F^T\end{bmatrix}\Delta t$, $B=e^A$, $\Phi=B_{22}^T$, $Q_d=\Phi B_{12}$;
**Taylor** $\Phi=I+F\Delta t+\tfrac12(F\Delta t)^2$, $Q_d=\tfrac12(\Phi GQ_cG^T\Phi^T+GQ_cG^T)\Delta t$. $F$ uses the mean of the
start and end IMU samples. The Taylor form is the default and the C++ parity reference.

Update: $\nu=z-h(\hat x)$, $S=HPH^T+R$ (Cholesky), $\mathrm{NIS}=\nu^TS^{-1}\nu$, accept if $\mathrm{NIS}\le\chi^2_m(p)$.
$K=PH^TS^{-1}$. *Consider* mode zeroes the bias rows of $K$. **Joseph form** $P=(I-KH)P(I-KH)^T+KRK^T$ (valid for any $K$).
Inject $p{+}{=}\delta p$, $v{+}{=}\delta v$, $q\leftarrow q\otimes\mathrm{Exp}(\delta\theta)$, biases $+{=}$. Reset
$P\leftarrow\Gamma P\Gamma^T$, $\Gamma=\mathrm{blkdiag}(I,I,I-\tfrac12[\delta\theta]_\times,I,I)$.

GNSS position: $H=[I\ 0\ 0\ 0\ 0]$, $\sigma_{E}=\sigma_N=\max(\mathrm{acc}/1.5096\cdot k_{acc},\sigma_{floor})$, $\sigma_U=r_v\sigma_E$.
GNSS velocity: $H=[0\ I\ 0\ 0\ 0]$, used only when the phone reports speed and course.

Coarse alignment: roll and pitch from the mean specific force while stationary (levelling); heading from the GNSS course once
speed > 3 m/s; position and velocity from GNSS.

## §8 Kinematic constraints and mount alignment

**Stationary detector (hysteresis):** over a causal 0.5 s window, $\sigma_{\|f\|}$ and $\mu_{\|\omega\|}$. Enter after
$T_{on}$ below $(s_{on},w_{on})$; exit after $T_{off}$ above $(s_{off},w_{off})$ with $s_{off}>s_{on}$, $w_{off}>w_{on}$.

**ZUPT:** $z=0$, $h=v$, $H=[0\ I\ 0\ 0\ 0]$. **ZARU:** $z=\bar\omega_m$, $h=b_g$, $\nu=\bar\omega_m-\hat b_g$, $H=[0\ 0\ 0\ 0\ I]$.

**NHC:** $v_b=\hat C^Tv$ and, from $C^T=(I-[\delta\theta]_\times)\hat C^T$,
$v_b\approx\hat v_b+\hat C^T\delta v+[\hat v_b]_\times\delta\theta$. Measure rows y, z with $z=0$:
$H=\mathrm{rows}_{y,z}[0,\ \hat C^T,\ [\hat v_b]_\times,\ 0,\ 0]$.
Adaptive: $\sigma_{lat}=\sigma_{lat,0}+k_\omega|\hat\omega_z|$. Bias protection: consider-mode update when $|\hat\omega_z|>\omega_{protect}$.

**Mount alignment:** down axis in `d`: $z_b^d=-\bar f_d/\|\bar f_d\|$ averaged over stationary windows. Forward axis:
$x_b^d\propto\sum a_{h,d}\,a_{long}$, where $a_{h,d}$ is the specific force projected perpendicular to $z_b^d$ and $a_{long}$ is the
GNSS speed derivative, in straight-driving windows only. Then $y_b^d=z_b^d\times x_b^d$, re-orthonormalised (SVD), and
$C_d^b=[x_b^d\ y_b^d\ z_b^d]^T$.

## §9 Soft map matching

For a candidate segment $(a,b)$ with unit tangent $\hat t$ and right normal $\hat n=[\hat t_N,-\hat t_E]$, the measurement is
$d=\hat n^T(\hat p_{EN}-a_{EN})$, $z=0$, $H=[\hat n_E,\hat n_N,0,\dots]$, $R=w^2/3+\sigma_{map}^2$, where $w$ is the road half-width.
Gates: along-track parameter ∈ [−0.05, 1.05]; heading $|\Delta\psi|<\psi_0+3\sigma_\psi$ (modulo π for two-way roads);
level $|\Delta U|<3\,\mathrm{m}+3\sigma_U$; $\chi^2_1(0.99)$. Ambiguous parallel candidates are skipped. Positions are
**never snapped**: the posterior offset is $d\,R/(HPH^T+R)$.

## §10 ML speed pseudo-measurement

Features (10 Hz, causal windows of 0.5/1/2 s that end at the current sample): statistics of $\|f\|,\|\omega\|$, jerk, Hann-windowed
spectral band energies {0–2, 2–5, 5–10, 10–20, 20–35, 35–50} Hz, dominant frequency, centroid; body-frame means when the mount
has converged; context (time since GNSS loss, last GNSS speed, ZUPT flag). Model: one quantile gradient-boosted tree
ensemble per quantile (0.1, 0.5, 0.9), with sorted outputs (no crossing) and a CQR correction $\hat Q$ fitted on validation.

Measurement: $h=v_{b,x}=e_1^T\hat C^T\hat v$, $H=e_1^T[0,\hat C^T,[\hat v_b]_\times,0,0]$, $z=q_{50}$,
$\sigma=(q_{90}'-q_{10}')/(2\cdot1.2816)$. Gate: reject when the spread is too wide or $\mathrm{NIS}>\chi^2_1(0.99)$;
down-weight ($R\times k_{dw}$) when the spread is moderate or $\chi^2_1(0.95)<\mathrm{NIS}\le\chi^2_1(0.99)$; applied at 1 Hz in GNSS-DENIED.

## §11 Metrics

Errors are computed in the common ENU frame (no alignment). $e_h=\|\hat p_{EN}-p_{EN}\|$, $e_{3D}=\|\hat p-p\|$.
ATE = RMS($e_{3D}$); RMSE-2D = RMS($e_h$); CEP50/95 = empirical percentiles of $e_h$ (linear interpolation);
drift % = $e_h(t_{end})/\text{distance travelled in the outage}\times100$; heading RMSE with wrapping;
TTR = time from the first post-outage fix until $e_h\le5$ m and mode = AIDED, both held for 5 s;
NIS mean and the fraction inside the two-sided 95 % $\chi^2$ interval; cone coverage = fraction of epochs with
$e^TP^{-1}e\le k^2$ (k = 1, 2) and $\le\chi^2_2(0.95)$; NEES $=e^TP^{-1}e$ with the attitude error from $\mathrm{Log}$.
CIs are seeded percentile bootstraps, paired across rungs.

## §12 Portability and numerical parity

The C++17 core mirrors §6–§8 statement by statement with the Taylor discretization, built with `-ffp-contract=off`.
Golden files carry IEEE-754 values as hex floats. Parity tolerances and measured differences are recorded in
`tests/golden/manifest.json`.
