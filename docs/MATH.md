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
  (AR(2) band-pass 8–20 Hz, amplitude ∝ v), and engine-order vibration.
  - *Engine model:* a 4-cylinder 4-stroke engine fires at $f_e=\mathrm{rpm}/30$, giving 26.7 Hz at an 800 rpm idle.
  - *Engine speed:* rpm comes from a 5-speed gearbox (ratios 3.6/2.1/1.4/1.0/0.8, final drive 4.1). It shifts up
    above 2600 rpm and down below 1300 rpm, and the clutch slips (idle) below 1.5 m/s.
  - *Amplitude:* $\propto\sqrt{\mathrm{rpm}/\mathrm{idle}}$, times a per-vehicle coupling U(0.5, 1.5), times the
    IMU anti-alias gain $1/\sqrt{1+(f_e/40)^4}$. Lines above Nyquist fold back when sampled.
  - *Consequence:* the engine line is *not* a one-to-one speed sensor. The same frequency occurs in several gears,
    and above about 50 Hz it aliases. An earlier linear model, $28+0.6v$ Hz capped below Nyquist, let the line read
    speed to 0.1 m/s, which is a simulator artifact.
* GNSS: horizontal and vertical errors = first-order GM ($\tau$ 40 s) + white; velocity white; multipath bursts in canyon;
  reported accuracy = the 68 % horizontal radius, $\mathrm{acc}=1.5096\,\sigma_{axis}\cdot\mathrm{LogNormal}(0,0.3)$.

Default parameter values are representative consumer-grade orders of magnitude, **not a specific datasheet**.

* Road vibration (body frame, axis weights 0.3/0.3/1.0, AR(2) resonator at 12 Hz) has amplitude
  $A(v)=A_0(1-e^{-v/v_0})+k_v v$. The low-speed floor $A_0$ makes a slowly moving car distinguishable
  from an idling one, as on real roads. Below about 0.3 m/s creep the two overlap, a documented detector
  limitation.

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

**Unmodelled scale factors.** The simulator applies per-axis scale errors $S_a,S_g$ (about 0.1–0.3 %), which have
no states of their own. Each one is split into a persistent part and a motion-driven part:

- *Accel, persistent:* $S_a\cdot$(gravity reaction) is nearly constant while the vehicle stays level, so the
  accelerometer-bias state absorbs it. The filter's bias sigma is therefore $2\times$ the simulator's.
- *Accel, motion-driven:* the term $S_a\cdot a_{veh}$ enters as extra white velocity noise, with per-block
  variance $(s_a\,\bar a_n)^2\tau_c T$.
- *Gyro:* the term $S_g\omega$ enters as extra attitude noise, $(s_g\hat\omega)^2\tau_c T$.

Here $s_a=0.003$, $s_g=0.002$, $\tau_c=10$ s is the correlation time of a manoeuvre, $\bar a_n$ is the block-mean
vehicle acceleration and $T$ is the block length. For the NEES truth, $\delta b_a$ is the bias plus the
scale-times-gravity term, and $\delta b_g$ is the pure gyro bias.

**Mount-misalignment states (indices 18–19).** The constraints use a mount estimate $\hat C_d^b$. The true mount is
$C_d^b=(I+[\varepsilon]_\times)\hat C_d^b$ with $\varepsilon=[0,\varepsilon_y,\varepsilon_z]$ (pitch and yaw of the
phone relative to the car; roll is unobservable by NHC and harmless to it).

- The states are a random constant with prior $\sigma=1°$. They are seeded each time the external estimator (§8)
  hands over or replaces $\hat C_d^b$.
- On injection, $\varepsilon$ is folded in: $\hat C_d^b\leftarrow\mathrm{Exp}(\varepsilon)\hat C_d^b$, and $\varepsilon$ is zeroed.

Without these states, a residual 0.3–0.5° mount pitch error turned into an NHC vertical-velocity bias. That error
was invisible to $P$: the DR vertical velocity had a normalised squared error of 30 in forest. With the states, the
filter estimates and inflates it.

**Adaptive GNSS R.** Phones under-report multipath, so the reported accuracy is scaled by
$r=\mathrm{clip}(\overline{\mathrm{NIS}}/3,\,1,\,10)$. Here $\overline{\mathrm{NIS}}$ is an exponential mean
($\alpha=0.1$) of the de-scaled position NIS. $R$ is only ever inflated, never shrunk below the reported value.

**State vector (default).** There are $n=20$ states: 15 navigation, then 3 GNSS-error (15–17), then 2 mount (18–19).
Either augmentation can be turned off, and `Eskf.layout(cfg)` gives the indices. Propagation is block-diagonal:
$\Phi_{nav}$, $\phi I_3$ for the GNSS block, and $I_2$ for the mount block.

Discretization: **Van Loan** $A=\begin{bmatrix}-F & GQ_cG^T\\0&F^T\end{bmatrix}\Delta t$, $B=e^A$, $\Phi=B_{22}^T$, $Q_d=\Phi B_{12}$;
**Taylor** $\Phi=I+F\Delta t+\tfrac12(F\Delta t)^2$, $Q_d=\tfrac12(\Phi GQ_cG^T\Phi^T+GQ_cG^T)\Delta t$. $F$ uses the mean of the
start and end IMU samples. The Taylor form is the default and the C++ parity reference.

Update: $\nu=z-h(\hat x)$, $S=HPH^T+R$ (Cholesky), $\mathrm{NIS}=\nu^TS^{-1}\nu$, accept if $\mathrm{NIS}\le\chi^2_m(p)$.
$K=PH^TS^{-1}$. *Consider* mode zeroes the bias rows of $K$. **Joseph form** $P=(I-KH)P(I-KH)^T+KRK^T$ (valid for any $K$).
Inject $p{+}{=}\delta p$, $v{+}{=}\delta v$, $q\leftarrow q\otimes\mathrm{Exp}(\delta\theta)$, biases $+{=}$. Reset
$P\leftarrow\Gamma P\Gamma^T$, $\Gamma=\mathrm{blkdiag}(I,I,I-\tfrac12[\delta\theta]_\times,I,I)$.

**GNSS-error states (indices 15–17).** Phone GNSS position errors are strongly time-correlated: multipath and
atmospheric wander, modelled in the simulator as GM with $\tau=40$ s. A filter that treats each fix as independent
averages that wander into velocity and attitude. It then disagrees with GNSS velocity and ZUPT, and becomes
overconfident at the start of an outage. The state is therefore augmented with $b\in\mathbb R^3$,
$\dot b=-b/\tau_b+w_b$. The exact discretisation is $\phi=e^{-T/\tau_b}$, $Q_b=\sigma_b^2(1-\phi^2)$. The nominal
estimate decays as $\hat b\leftarrow\phi\hat b$, so the block propagates independently of the 15 navigation states.
From the reported 68 % accuracy, the total per-axis sigma is $\sigma=\max(k_{acc}\,\mathrm{acc}/1.5096,\sigma_{floor})$. It is
split into a correlated part $\sigma_b=\rho\sigma$ and a white part $\sigma_w=\max(\sigma\sqrt{1-\rho^2},\sigma_{w,min})$.
GNSS position: $z=p+b+n$, $H=[I\ 0\ 0\ 0\ 0\ I]$, $R=\sigma_w^2$. On a hard reset (three consecutive gate
rejections) the fix is taken as truth up to its own error: $e_p=-(b+n)$, so $P_{pp}=\sigma_w^2+\sigma_b^2$,
$P_{bb}=\sigma_b^2$, $P_{pb}=-\sigma_b^2$. Without the augmentation, GNSS velocity NIS averaged 5–55 on train seed 0;
with it, 0.6–1.7.
GNSS velocity: $H=[0\ I_{2\times3}\ 0\ldots]$ (east/north), used only when the phone reports a course (speed > 0.5 m/s).

**Alignment (mount-independent).** (1) *Levelling:* after 2 s of detected standstill, $q_d^{n'}$ maps the mean
specific force to Up (yaw arbitrary), and $\hat b_g$ is set to the mean gyro reading. (2) *In-motion heading:* the
attitude in the levelled frame $n'$ is propagated with the gyros. For each GNSS interval, the mean horizontal
specific force $f'_h$ is paired with the GNSS acceleration $a_h=\Delta v_{GNSS}/\Delta t$; both equal the horizontal
acceleration, rotated by the unknown heading offset $\alpha$. The least-squares rotation is
$\alpha=\mathrm{atan2}\big(\sum (f'_h\times a_h)_z,\ \sum f'_h\cdot a_h\big)$, with
$\sigma_\alpha\approx\sigma_{res}/\sqrt{\sum\|f'_h\|^2}$. The filter starts once $\ge 6$ pairs and $\sum\|a_h\|^2\ge 8$
are available. This needs no mount knowledge and no GNSS course at the start, and works for any phone orientation.

## §8 Kinematic constraints and mount alignment

**Stationary detector (hysteresis):** over a causal 0.5 s window, $\sigma_{\|f\|}$ and $\mu_{\|\omega\|}$. Enter after
$T_{on}$ below $(s_{on},w_{on})$; exit after $T_{off}$ above $(s_{off},w_{off})$ with $s_{off}>s_{on}$, $w_{off}>w_{on}$.
*Launch exit:* when a car pulls away, $\|f\|$ changes only by $a^2/2g$, but the vector rotates by $a/g$. A standstill
reference $f_{ref}$ is averaged from 1 s after entry, because the end of braking still decelerates by about
0.1 m/s². The detector exits when the 0.1 s mean deviates by more than $a_{exit}=0.1$ m/s². Re-entry is then blocked
until $f$ returns to $f_{ref}$, clear road vibration is seen, or 5 s pass. With the gentle raised-cosine launches
of the simulator, this exits at about 0.03 m/s instead of about 0.3 m/s. Without it, forced ZUPTs on a moving car
tilted the filter by about 1.5°.
*Thresholds (train seeds only):* idle $\sigma_{\|f\|}$ p95 = 0.045 m/s², 2–5 m/s p5 = 0.10 m/s², so
$s_{on}=0.065$, $s_{off}=0.09$, $T_{on}=0.6$ s. Creep below about 0.5 m/s overlaps idle vibration; this is a documented limitation.
ZUPT starts only after the standstill has lasted `zupt_delay_s` = 1 s, and is force-accepted from then on. A
confirmed standstill must correct a drifted DR velocity, not be rejected by it.

*Why the hold-off.* The detector enters during the last metres of braking. On train seeds 0–29 (611 stops), the true
speed at entry has median 0.046 m/s and p95 0.19 m/s, and decays with a time constant of about 0.45 s; at 1.0 s the
p95 is 0.018 m/s, the size of $\sigma_{ZUPT}$. Applying $z=0$ with $\sigma=0.02$ m/s to a car still creeping at
0.2 m/s is a 9σ-wrong measurement, repeated at 10 Hz. After a long outage position and velocity errors are strongly
correlated, so each such update moved the position by about 1 m and shrank its σ: on an urban-canyon run σ_h fell
from 15 m to 4 m in one second while the error rose to 15 m. The ablation found this as overconfident 120 s cones
(urban canyon 95 % coverage 0.68 on test). The fix was chosen on train seeds 0–29 (all scenarios, R2):

| | 60 s cov95 | 60 s median end error | 120 s cov95 | 120 s median end error |
|---|---|---|---|---|
| ZUPT from entry | 0.971 | 5.39 m | 0.950 | 7.88 m |
| hold-off 1.0 s | 0.981 | 4.26 m | 0.980 | 5.99 m |
| σ ramp 0.20·e^{−t/0.45} m/s | 0.981 | 4.30 m | 0.977 | 6.12 m |

The hold-off was kept (simplest, same result); the σ-ramp option remains in the config at 0.

**ZUPT:** $z=0$, $h=v$, $H=[0\ I\ 0\ 0\ 0]$. **ZARU:** $z=\bar\omega_m$, $h=b_g$, $\nu=\bar\omega_m-\hat b_g$, $H=[0\ 0\ 0\ 0\ I]$.

**NHC:** the filter attitude is $C=C_d^n$, so $v_d=\hat C^Tv$, and from $C^T=(I-[\delta\theta]_\times)\hat C^T$,
$v_d\approx\hat v_d+\hat C^T\delta v+[\hat v_d]_\times\delta\theta$. With the mount, $v_b=\hat C_d^b v_d$. Measure rows
y, z with $z=0$: $H=\mathrm{rows}_{y,z}\big[0,\ \hat C_d^b\hat C^T,\ \hat C_d^b[\hat v_d]_\times,\ 0,\ 0,\ 0,\ H_\varepsilon\big]$.
The mount block follows from $v_b=(I+[\varepsilon]_\times)\hat v_b=\hat v_b-[\hat v_b]_\times\varepsilon$:
$H_\varepsilon=\mathrm{rows}_{y,z}\,\mathrm{cols}_{y,z}(-[\hat v_b]_\times)$.
Adaptive: $\sigma_{lat}=\sigma_{lat,0}+k_\omega|\hat\omega_z|$, where $k_\omega=0.5$ matches the simulator's sideslip
$v_{lat}\approx k_\beta v^2\omega_z$ on train routes. Bias protection: consider-mode update when $|\hat\omega_z|>\omega_{protect}$.
NHC runs in every mode (`nhc_when="always"`). An earlier build without mount states limited NHC to DR. That was
necessary because an always-on NHC would read back the mount it imposed: a 0.8° mount error became a 0.8° pitch
error at 8σ. With $\varepsilon$ in the state, the mount error is estimated instead of being forced into attitude. NHC
sigmas: $\sigma_{lat,0}=\sigma_{vert}=0.05$ m/s.

**Mount alignment:** down axis in `d`: $z_b^d=-\bar f_d/\|\bar f_d\|$ averaged over stationary windows. Forward axis:
$x_b^d\propto\sum a_{h,d}\,a_{long}$, where $a_{h,d}$ is the specific force projected perpendicular to $z_b^d$ and $a_{long}$ is the
GNSS speed derivative, in straight-driving windows only. Then $y_b^d=z_b^d\times x_b^d$, re-orthonormalised (SVD), and
$C_d^b=[x_b^d\ y_b^d\ z_b^d]^T$.

**Aided refinement (the mount used by NHC once available).** While GNSS-aided, faster than 5 m/s and driving straight,
the true velocity lies along body x. So $x_b^d\propto\sum\hat C^T\hat v/\|\hat v\|$, and since the vehicle's mean roll
is zero, $z_b^d\propto\sum\hat C^T[0,0,-1]^T$ orthogonalised against $x_b^d$. After 150 epochs this estimate replaces the
gravity/acceleration one. Train seeds 0–9: mean 0.36°, max 0.58° (nominal ±15°); mean 0.37°, max 0.71° (random full).

## §9 Soft map matching

For a candidate segment $(a,b)$ with unit tangent $\hat t$ and right normal $\hat n=[\hat t_N,-\hat t_E]$, the measurement is
$d=\hat n^T(\hat p_{EN}-a_{EN})$, $z=0$, $H=[\hat n_E,\hat n_N,0,\dots]$, $R=w^2/3+\sigma_{map}^2$, where $w$ is the road half-width.
Gates: along-track parameter ∈ [−0.05, 1.05]; heading $|\Delta\psi|<\psi_0+3\sigma_\psi$ (modulo π for two-way roads);
level $|\Delta U|<1.5\,\mathrm{m}+3\sigma_U$ (half a parking-level height; a 3 m gate cannot separate 3 m levels); $\chi^2_1(0.99)$. Ambiguous parallel candidates are skipped. Positions are
**never snapped**: the posterior offset is $d\,R/(HPH^T+R)$.

The map's error is mostly a persistent lateral offset (simulated as up to ±1.5 m plus a slow 50 m wander), so
successive 1 Hz updates are far from independent. $R$ is multiplied by `mapmatch.r_inflation` = 4, chosen on
validation seeds 30–39 (5 scenarios, 60 s outages, rung R4): ×1 gave DR coverage 0.27 / 0.73 / 0.87 at
k = 1 / 2 / 95 % (overconfident), ×4 gave 0.40 / 0.90 / 0.97 with median end-of-outage error 3.07 m (R2: 5.03 m),
×9 gave 0.46 / 0.92 / 0.97 and 3.58 m.

## §10 ML speed pseudo-measurement

Features (`abraxas/ml/features.py`, `FEATURE_VERSION` "2", 67 columns, 10 Hz).

- *Windows:* every row is computed at a navigator tick $k$ from the 201 samples ending at $k$ inclusive. No row is
  emitted before 2 s of history exist.
- *Invariant group:* for $\|f\|$ and $\|\omega\|$, the mean, std, min, max and range over the 0.5, 1 and 2 s
  windows. The jerk $\Delta\|f\|\cdot f_s$ adds its std and RMS. Norms are unchanged by any rotation, so this group
  works before the mount has converged.
- *Spectral group (1 s and 2 s windows):* the line-detrended $\|f\|$ is Hann-windowed and transformed with `rfft`,
  giving $P_k=|X_k|^2/N$ with DC dropped. From it: the band energies in {0–2, 2–5, 5–10, 10–20, 20–35, 35–50} Hz
  (the top band includes Nyquist), the dominant frequency and the centroid. All of these are 0 when
  $\sum P<10^{-20}$.
- *Peak group (2 s window):* in the sub-bands 2–10, 10–25 and 25–50 Hz, the peak frequency refined by a parabola
  through the log-power of the three bins around the maximum, and the peak-to-median power ratio. Engine firing
  lines (rpm/30 per gear, §5) move with speed only within a gear, so these features carry gear and rpm information
  but no direct speed readout; version 1 relied on an artificial linear speed-to-frequency line that was removed.
- *Body group:* with a usable mount, the 1 s means of $f_{b,x}$, $f_{b,y}$ and $\omega_{b,z}$, plus the std of
  $f_{b,z}$. Without one, NaN and `mount_ok` = 0.
- *Context:* the time since the last accepted GNSS fix (capped at 600 s), that fix's speed, and the standstill flag.
- *Jitter:* `dt_jitter_ms` is the std of the sample intervals. Jittered windows are first linearly interpolated onto
  the nominal 100 Hz grid ending at $t_k$; windows within 1 µs of that grid are used as they are.

There is no centered filter and no route-level normalisation. The batch path pushes recorded samples through the
same streaming extractor, so the batch and live features are bit-identical (ML-04). Model: one quantile gradient-boosted tree
ensemble per quantile (0.1, 0.5, 0.9), with sorted outputs (no crossing) and a CQR correction $\hat Q$ fitted on validation.

Measurement: $h=v_{b,x}=e_1^T\hat C^T\hat v$, $H=e_1^T[0,\hat C^T,[\hat v_b]_\times,0,0]$, $z=q_{50}$,
$\sigma=(q_{90}'-q_{10}')/(2\cdot1.2816)$. Gate: reject when the spread is too wide or $\mathrm{NIS}>\chi^2_1(0.99)$;
down-weight ($R\times k_{dw}$) when the spread is moderate or $\chi^2_1(0.95)<\mathrm{NIS}\le\chi^2_1(0.99)$; applied at 1 Hz in GNSS-DENIED.
$R$ is further multiplied by `ml.r_inflation` = 4 because successive predictions share most of their 2 s window and
their errors are correlated for about 10 s. Validation seeds 30–39, 5 scenarios, 60 s outages: ×1 gave DR position
ANEES/dof 1.49 (filter overconfident), ×4 gave 1.03 with the mean end-of-outage error 6.70 → 6.35 m against no ML.

**Measured (SIMULATION, test seeds 40–49, 115,386 DR rows, model selected on seeds 30–34, CQR on 35–39).**
q50 MAE 0.86 m/s, median 0.61 m/s; 80 % interval coverage after CQR 0.812 (0.737 raw), mean width 2.86 m/s.
Baselines: B1 last GNSS speed 5.65 m/s, B2 the ESKF's own forward speed 0.21 m/s. The model beats B1 by
4.79 m/s [95 % route-blocked CI 3.92, 5.69] and is **worse than B2** by 0.65 m/s [0.60, 0.71]. (The datasets are
built by running the filter, so they were rebuilt and the model retrained after the ZUPT hold-off of §8; the first
model gave 0.84 m/s and the same conclusions.) So the ML speed is a
weak, independent, honestly calibrated pseudo-measurement, not a better speedometer than the filter; its value is
measured end to end in the ablation (R3 vs R2), not assumed.

## §11 Metrics

Errors are computed in the common ENU frame (no alignment). $e_h=\|\hat p_{EN}-p_{EN}\|$, $e_{3D}=\|\hat p-p\|$.
ATE = RMS($e_{3D}$); RMSE-2D = RMS($e_h$); CEP50/95 = empirical percentiles of $e_h$ (linear interpolation);
drift % = $e_h(t_{end})/\text{distance travelled in the outage}\times100$; heading RMSE with wrapping;
TTR = time from the first post-outage fix until $e_h\le5$ m and mode = AIDED, both held for 5 s;
NIS mean and the fraction inside the two-sided 95 % $\chi^2$ interval; cone coverage = fraction of epochs with
$e^TP^{-1}e\le k^2$ (k = 1, 2) and $\le\chi^2_2(0.95)$; NEES $=e^TP^{-1}e$ with the attitude error from $\mathrm{Log}$.
CIs are seeded percentile bootstraps, paired across rungs.

**Consistency protocol (Milestone 2.7).**

- *Runs:* N independent runs per scenario. The run seed $s$ and the scenario index seed one root `SeedSequence([s, 1+i])`.
  Without the scenario index, the same seed would reuse its IMU, mount and GNSS realisations in all five scenarios,
  and the N×5 runs would not be independent.
- *Epochs:* a common 1 Hz grid relative to the start of the outage. The aided window is the 60 s before it; the DR
  window is the outage itself.
- *Average NEES:* per epoch, $\bar\epsilon=\frac1N\sum_i e_i^TP_i^{-1}e_i$, tested against the two-sided 95 % bounds
  $[\chi^2_{dN}(0.025)/N,\ \chi^2_{dN}(0.975)/N]$.
- *NIS:* the mean over all accepted and rejected GNSS position updates; expected value 3.
- *Coverage:* the 2-D horizontal Mahalanobis distance against $k=1$ (39.35 %), $k=2$ (86.47 %) and $\chi^2_2(0.95)$.
  Wilson intervals understate the true width here, because the epochs are serially correlated.

*Tuning.* Filter parameters were chosen on train seeds 0–29 only (`config.TUNING_SEEDS`):
$k_a=6$, $k_g=3$, $k_{acc}=1$, $\rho=0.95$, $\sigma_{v,GNSS}=0.2$ m/s, $\sigma_{ba}=0.01$ m/s², NHC 0.05 m/s.

*Measured, SIMULATION.* N = 50 seeds × 5 scenarios, 60 s blackout, matched noise model:

| Quantity | Aided | DR | Expected |
|---|---|---|---|
| Position ANEES / dof | 0.972 | 0.959 | 1 (bounds 0.901–1.104) |
| 15-state navigation ANEES / dof | 0.830 | 0.960 | 1 |
| Coverage, k = 1 | 0.408 | 0.455 | 0.3935 |
| Coverage, k = 2 | 0.905 | 0.913 | 0.8647 |
| Coverage, 95 % | 0.969 | 0.977 | 0.95 |

GNSS position NIS averaged 3.17 (expected 3), and GNSS velocity NIS 2.22 (expected 2). Re-measured after the ZUPT
hold-off (§8). Before it, DR position ANEES / dof was 1.032 and DR 95 % coverage 0.965: the averages looked right,
but they hid urban-canyon runs whose cones collapsed at stops while others were slightly conservative. With the
hold-off the filter is mildly conservative everywhere (per scenario DR ANEES / dof 0.86–1.05).

In the mismatch world (simulator noise ±50 %, 20 seeds × 5 scenarios), position ANEES / dof was 0.959 aided and
0.996 DR, and DR 95 % coverage was 0.970. Results are produced by `pytest -m slow -s tests/test_consistency.py`.

*R3/R4 inflation factors after the hold-off (validation seeds 30–39, all scenarios).* `ml.r_inflation` and
`mapmatch.r_inflation` (both 4) were chosen before the hold-off and kept: on validation, 95 % coverage is
R2 0.983, R3 0.982, R4 0.978 at 60 s and 0.979 / 0.973 / 0.977 at 120 s, so none of the rungs is overconfident.

*GT-08, cone with ML speed updates (test seeds 40–49 × 5).* Re-run once after the ZUPT hold-off and the retrain
it required (nothing tuned on these seeds). DR position ANEES / dof 0.936 with ML, 0.929 without. DR coverage with a
**route-blocked** bootstrap 95 % CI (whole routes resampled):

| | with ML | without ML (same runs) | nominal |
|---|---|---|---|
| k = 1 | 0.469 [0.363, 0.573] | 0.470 [0.365, 0.574] | 0.3935 |
| k = 2 | 0.859 [0.775, 0.931] | 0.866 [0.784, 0.935] | 0.8647 |
| 95 % | 0.956 [0.917, 0.986] | 0.958 [0.920, 0.988] | 0.95 |

The first recorded run (before the hold-off) gave 0.434 / 0.821 / 0.927 with ML; the deviation note below refers to it.

*Recorded deviation.* GT-08 was first written with a per-epoch Wilson interval and a 4-point margin; on its single
test-seed run it failed at k = 2 (0.821 against a floor of 0.825). The same 50 routes without ML give 0.831, and all
250 routes give 0.887 (CNS-04), so the shortfall is route-to-route variation of the base filter, plus about one
coverage point attributable to ML. Epochs within a route are strongly correlated, so the criterion was changed to the
route-blocked CI above (nominal inside it, and ML within 2 points of no-ML). Nothing was re-tuned on test seeds.

## §12 Portability and numerical parity

**Port scope.** The C++17 header-only core (`cpp/include/abraxas/`) mirrors §6–§8 statement by statement: strapdown
INS (§6), the 20-state ESKF (15 navigation + 3 GNSS-error Gauss-Markov + 2 mount-misalignment states) with the
Taylor discretization, Joseph update, χ² gate, consider-bias gain and error reset (§7), ZUPT/ZARU/adaptive NHC, the
stationary detector and the online mount estimator (§8), the GNSS aiding policy (adaptive R, RECOVERING schedule,
reject-reset, late fixes), levelling + in-motion heading alignment, and the incremental 10 Hz stream driver. Together
they reproduce `FusionEngine` for `FusionFlags.rung(0..3)`: the ML speed pseudo-measurement of §10 (feature
extractor, quantile-tree inference, gate) is ported too (`ml_features.hpp`, `ml_model.hpp`, `ml_gate.hpp`, see "ML
stage" below). Map matching (§9) stays Python-only. `nearest_rotation` uses Newton's polar iteration instead of an SVD; every caller passes a matrix with
orthonormal rows, where both give the same rotation to rounding. Builds use `-ffp-contract=off -fno-fast-math`, and
NumPy's pairwise summation is reproduced where a window sum feeds a threshold (stationary detector).

**Golden files.** `python -m abraxas export-golden` writes `tests/golden/` (SIMULATION, urban_canyon seed 7, first
80 s, 30 s blackout cut into the fix stream at 40–70 s, rung 2). Values are hex floats (`float.hex` with trailing
zeros removed, exact in Python, C `strtod` and Java `Double.parseDouble`). IMU samples are rounded to float32, as a
phone delivers them, which keeps the fixture at 0.89 MB (< 1 MB budget); both sides consume exactly these values.
States are kept every 10th 10 Hz record (1 Hz) plus every record's mode/flags, the full 20×20 P every 20 s, and every
update's NIS and gate decision. The manifest records the seed, the config hash and a hash of the reference sources,
not the git commit, so that regeneration is byte-identical (PAR-01).

**Tolerances** (from `manifest.json`): a value passes if |c − py| ≤ r·max(|c|, |py|) + 10⁻¹² with r = 10⁻¹² (one
INS step), 10⁻⁹ (INS free run, filter state, P). Modes, stationary/NHC/mount flags, update order and every gate
decision must be identical.

**Measured** (host: MSYS2 UCRT64 g++ 16.1, x86_64, `-O3 -ffp-contract=off`; `ctest -R parity`):

| Quantity | max abs diff | max rel diff |
|---|---|---|
| INS single step (p, v, q), 300 values | 0 | 0 |
| INS free run, 3000 steps (p, v, q) | 7.1e-15 | 1.6e-16 |
| filter state p, v, q, b_a, b_g, b_gnss (1 Hz) | 2.0e-12 | 2.5e-11 |
| output lat / lon / h | 0 | 0 |
| heading [deg] | 1.7e-13 | 4.7e-15 |
| P diagonal (20 states, 1 Hz) | 9.7e-12 | 1.2e-13 |
| full P 20×20 (every 20 s) | 6.1e-13 | 1.4e-10 |
| NIS of 537 updates | 2.2e-13 | 1.3e-11 |
| modes / flags of 800 records, 537 gate decisions | identical | identical |

The largest relative differences come from entries that pass through zero (a cross-covariance or a velocity
component); absolute differences stay at the 10⁻¹² level. Perturbing one Jacobian entry by 10⁻⁶ (PAR-04 build)
fails with relative differences up to 3·10⁻⁴. Bit identity is not claimed across platforms (libm `sin`/`exp`, BLAS
summation order on the Python side). Per-ABI device numbers are recorded in `android/README.md` (x86_64 emulator, API 35: PASS on all 80 checkpoints, largest relative difference 2.5e-11, in p,v; arm64-v8a not yet measured on hardware).

**ML stage (rung 3).** The model reaches C++ as an ABXM asset (`python -m abraxas export-model-asset`: flat
little-endian trees, feature version, FNV-1a hash of the 67 feature names, FNV-1a checksum); the reader refuses any
mismatch and rung 3 then runs exactly as rung 2 ("ML: off"). The production model is never committed, so
`tests/golden/ml` holds a *golden model* fitted on the golden stream only (25 trees of depth 3 per quantile, a test
fixture without accuracy claims), the feature rows it is evaluated on (1 Hz, plus 13 rows of the same IMU with
timestamps jittered by up to ±2 ms, which takes the resampling path) and a full rung-3 run with every ML decision.
The time and |f|, |ω| statistics replicate NumPy's pairwise summation and `numpy.interp` and are bit-identical. The
spectrum cannot be: NumPy removes the line with a BLAS projector and transforms with pocketfft, C++ uses the
closed-form line fit and a direct real DFT on an exact twiddle table (N = 100, 200). Tolerance: rel 10⁻⁹ + abs
10⁻¹² per feature. Predictions given the same feature row must be identical (float32 input rounding, stage-order
accumulation); a C++ feature row could only change a prediction if a rounding difference crossed a float32
rounding boundary.

| Quantity (host as above, `test_ml`) | max abs diff | max rel diff |
|---|---|---|
| features: \|f\|, \|ω\|, jerk statistics, context (78 rows) | 0 | 0 |
| features: band powers, f_dom, f_cent | 2.5e-13 | 5.5e-13 |
| features: peak frequency / peak-to-median ratio | 8.1e-11 | 5.0e-13 |
| features: body-frame means / std (mount) | 4.4e-16 | 7.4e-14 |
| features: jittered-timestamp rows (all 67) | 8.4e-11 | 1.1e-12 |
| model raw quantiles and calibrated interval (Python rows and C++ rows) | 0 | 0 |
| rung 3: 29 ML predictions q10/q50/q90 | 0 | 0 |
| rung 3: ML sigma, NIS | 8.6e-14 | 2.0e-12 |
| rung 3: filter state (1 Hz) / P diagonal | 3.9e-12 / 4.5e-12 | 2.9e-12 / 3.6e-12 |
| rung 3: 800 records, 566 updates (29 `ml_speed`), 29 ML decisions (28 accept, 1 down-weight) | identical | identical |

On the x86_64 emulator (API 35) the rung-3 replay passes 80/80 checkpoints and 29/29 ML decisions with the same
maxima (ML q, sigma, NIS rel 2.0e-12). The golden ML files may differ in the last bits when regenerated on another
platform (libm, BLAS and the scikit-learn fit), like the rung-2 set.
