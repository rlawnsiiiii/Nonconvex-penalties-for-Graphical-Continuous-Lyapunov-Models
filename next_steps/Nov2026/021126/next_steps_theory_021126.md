# Theory next steps: the pilot theorem, "weights satisfy (W2) and miss no edge with high probability" (2 November 2026)

*Read against `next_steps/211026/adaptive_lasso_theorem_shortened.tex` (W.1, W.2, Corollary W.3), the 29 October results
(`next_steps/291026/`, classes A/B/R/F) and the 20 October plan. Status words as before: **proved / provable / cite / numerical / open.**
Scripts: `bp_margin_check.py`, `ext_support_check.py`, `chain3_numeric_structure.py` (this memo's numbers; numpy/scipy only).*

---

## 0. Where the proofs stand, and the one thing that is missing

| statement | status | where |
|---|---|---|
| W.1: weighted PDW, deterministic, reduces to DDK D.1 for unit weights | proved | shortened.tex §2–3 |
| W.2: probabilistic, **conditional on an event $\mathcal E_w$** on which $\bar w_S<\infty$, $\rho_w\le1-\alpha$, $r\le\bar r$ | proved | shortened.tex §4 |
| Cor. W.3: $\|\hat M^0-M^\ast\|_\infty\le\delta<\beta_{\min}/(1+\rho)$ $\Rightarrow$ $\mathcal E_w$ with $\bar r=\delta/(\beta_{\min}-\delta)$, $\alpha=1-\rho\bar r$ | proved | shortened.tex, Cor. W.3 |
| $P(\mathcal E_w)$, i.e. **a theorem about the pilot** | **open** | this memo |

So everything reduces to one quantity: the sup-norm error $\delta$ of the pilot. By W.3 that single number gives $\bar w_S<\infty$ (no missed edge,
no sign flip on $S$), $r$, $\rho_w\le\rho r$ and $\alpha$, all at once. The theorem to write is therefore not "(W2) holds w.h.p." but

$$
\text{(Pilot theorem)}\qquad P\big(\|\hat M^0-M^\ast\|_\infty\le C_P\,\|\hat\Sigma-\Sigma^\ast\|_2\big)\ \ge\ 1-c_2e^{-\tau_1p}\quad\text{for }n\ge n_0,
$$

with $C_P$ a constant of the graph. Combined with DDK Cor. E.5 and W.2 this is the full result.

The 29 October experiments say exactly what $C_P$ must depend on: the pilot is good precisely where $m(0^+)=M^\ast$, i.e. where the
**BP condition holds with a margin**. That margin is the object of §1; the proof plan in §2 shows that $C_P\propto1/t^\ast$.

---

## 1. The quantity that decides everything: the BP certificate margin $t^\ast(M^\ast)$

**Definition (penalised diagonal).** With $\bar S=S$ (support including the diagonal), $z=\mathrm{sign}(m^\ast_{\bar S})$ (diagonal signs $-1$),
$A=A(\Sigma^\ast)$,

$$
t^\ast(M^\ast):=\max\Big\{t:\ \exists h\in\mathbb R^{p^2}\ \text{with}\ A_{\bar S}^\top h=z,\ \ \|A_{S^c}^\top h\|_\infty\le1-t\Big\}.
$$

This is the LP of `bp_certificate` (20 Oct §4), now with the diagonal in the equalities. By Fuchs (2004) / Zhang–Yin–Cheng (2015, Thm 2):
$M^\ast$ is the unique minimum-$\ell_1$ exact fit $\iff$ $A_{\bar S}$ has full column rank ($\Gamma^\ast_{\bar S\bar S}\succ0$) and $t^\ast>0$.

**Relation to DDK's constants.** The least-norm solution $h_0=A_{\bar S}(A_{\bar S}^\top A_{\bar S})^{-1}z$ of the equalities satisfies
$\|A_{S^c}^\top h_0\|_\infty=\|P\,z\|_\infty=\rho_{\mathrm{weak}}$ (checked numerically to $10^{-12}$). Hence

$$
t^\ast\ \ge\ 1-\rho_{\mathrm{weak}}\ \ge\ 1-\rho ,
$$

and the four classes of 29 October are, in these terms:

| class | lasso | pilot | in terms of the certificates |
|---|---|---|---|
| A | recovers | exact | $\rho<1$: *every* sign pattern has the least-norm certificate (Tropp's ERC) |
| B | recovers | exact | $\rho_{\mathrm{weak}}<1$: the least-norm vector $h_0$ **is** a certificate |
| R | fails | exact | $\rho_{\mathrm{weak}}>1$ but $t^\ast>0$: $h_0$ is not a certificate, **some other** $h$ is |
| F | fails | fails | $t^\ast<0$: no certificate; $m(0^+)\ne M^\ast$ |

The lasso needs the *least-norm* certificate (its dual at fixed $\lambda$ is pinned to $h_0$ on $S$: DDK (D.5), Prop. G.2); the BP pilot needs
*any* certificate. This is the whole gain, in one sentence, and it is the analogue of DDK's pair (3.1)/(G.1).

**Why the lasso-at-$\lambda_0$ pilot keeps $O(\lambda_0)$ non-edges (the aqua curve).** The lasso's dual is $u(\lambda)=\mathrm{proj}_{\lambda K}(-c)$,
$K=\{h:\|A^\top h\|_\infty\le1\}$, so $u(\lambda)/\lambda=\arg\min_{h\in K}\{-\langle -c,h\rangle+\tfrac\lambda2\|h\|^2\}$. By Mangasarian–Meyer (1979)
this converges, as $\lambda\to0$, to the **least-$\ell_2$-norm optimal solution of the dual LP** $\max_{h\in K}\langle -c,h\rangle$, whose optimal set
is exactly the set of BP certificates. So the pilot's dual tends to the minimal-norm certificate $h_{\min}$, and the non-edges the pilot keeps are
those where $h_{\min}$ **saturates**, $|A_j^\top h_{\min}|=1$: the "extended support" of Duval & Peyré (2017) / Degraux et al. (2016).
Checked on the chain 1→2→3 (`ext_support_check.py`, population, $\lambda_0=10^{-4}\lambda_{\max}$):

| $\varepsilon$ | $t^\ast$ | $\rho_{\mathrm{weak}}$ | $\lvert A_j^\top h_{\min}\rvert$ on (M31, M12, M13, M23) | non-edge kept by the FISTA pilot |
|---|---|---|---|---|
| 0.62 | 0.407 | 1.016 | **1.000**, 0.606, 0.311, 0.538 | M31 ($0.01\lambda_0$) |
| 1.52 | 0.281 | 1.340 | 0.939, **1.000**, 0.564, 0.459 | M12 ($1.66\lambda_0$) |
| 2.30 | 0.058 | 2.077 | 0.071, **1.000**, 0.211, 0.909 | M12 ($3.50\lambda_0$) |

The step in the aqua curve (the pilot switching from M31 to M12) is the active constraint of $h_{\min}$ changing. In classes A/B,
$h_{\min}=h_0$ has no saturated constraint, the pilot has support $\bar S$ and $\rho_w=0$. This explains §"Reading the aqua curve" of the 29 Oct README
completely, and it says that $\rho_w\propto\lambda_0$ is not an accident: a non-edge kept at size $c\lambda_0$ has weight $\hat\mu/(c\lambda_0)$.

**Consequence for the choice of pilot in the theorem.** Use the minimum-$\ell_1$ exact fit (the LP) as the pilot of the *theorem*; the implemented
lasso at $\lambda_0$ is the same object up to $O(\lambda_0)$ (Prop. 4(b) of 8 Oct, made explicit in L2 below) and the thesis can say so in a remark.
In the population the LP pilot equals $M^\ast$ in classes A/B/R ($\rho_w=0$, $r=0$, $\alpha=1$); at finite $n$ it is a vertex of the sample fibre and
therefore has $p(p+1)/2$ nonzeros (chain of 3: 6, against $|\bar S|=5$: one extra entry of size $O(n^{-1/2})$; see §2.4). So even for the LP pilot
the route is W.3 (a sup-norm bound), not "support equals $\bar S$".

---

## 2. Theorem plan (what to prove, with proof skeletons)

Throughout: $A^\ast=A(\Sigma^\ast)$, $\hat A=A(\hat\Sigma)$, $\Delta_\Sigma=\hat\Sigma-\Sigma^\ast$. Two facts used everywhere:

- $A(\cdot)$ is **linear**, so $\hat A-A^\ast=A(\Delta_\Sigma)$ and $\|A(\Delta_\Sigma)\|_2\le2\|\Delta_\Sigma\|_2$ ($\|\Sigma\otimes I\|_2=\|\Sigma\|_2$, $K$ orthogonal).
- $\mathrm{range}(A(\Sigma))=\mathrm{vec}(\mathrm{Sym}_p)$ for every $\Sigma\succ0$ (8 Oct note §2a item 4), so $e:=\hat A m^\ast+c=A(\Delta_\Sigma)m^\ast$ lies in the range of $\hat A$.

### 2.1 Lemma L1 (the certificate survives the perturbation) — provable, elementary

Let $h^\ast$ be a population certificate with margin $t$: $A^\ast_{\bar S}{}^\top h^\ast=z$, $\|A^\ast_{S^c}{}^\top h^\ast\|_\infty\le1-t$. Define

$$
\hat h:=h^\ast+\hat A_{\bar S}(\hat A_{\bar S}^\top\hat A_{\bar S})^{-1}\big(z-\hat A_{\bar S}^\top h^\ast\big).
$$

Then $\hat A_{\bar S}^\top\hat h=z$, and since $z-\hat A_{\bar S}^\top h^\ast=-A(\Delta_\Sigma)_{\bar S}^\top h^\ast$,

$$
\|\hat A_{S^c}^\top\hat h\|_\infty\ \le\ 1-t+\|A(\Delta_\Sigma)^\top h^\ast\|_\infty+\|\hat P\,A(\Delta_\Sigma)_{\bar S}^\top h^\ast\|_\infty
\ \le\ 1-t+2\|\Delta_\Sigma\|_2\,\|h^\ast\|_2\,(1+\hat\rho),
$$

where $\hat P=\hat\Gamma_{S^c\bar S}(\hat\Gamma_{\bar S\bar S})^{-1}$ is DDK's $P$ with hats and $\hat\rho=|||\hat P|||_\infty\le(\rho+c_{\Gamma^\ast}\varepsilon_1)/(1-c_{\Gamma^\ast}\varepsilon_1)$
by the Neumann argument already in the proof of W.1. So the sample problem has a certificate for $(\bar S,z)$ with margin

$$
\hat t\ \ge\ t-2\|\Delta_\Sigma\|_2\|h^\ast\|_2(1+\hat\rho)\ >0\qquad\text{as soon as}\qquad \|\Delta_\Sigma\|_2<\frac{t}{4\|h^\ast\|_2(1+\hat\rho)} .
$$

Note: only $\|\Delta_\Sigma\|_2$ enters (no $\sqrt d$), so this needs DDK Cor. E.5 directly, not Lemma E.6. The free choice of $h^\ast$ is a
trade-off between margin and norm; the LP "min $\|h\|_1$ s.t. margin $\ge t^\ast/2$" (in `bp_margin_check.py`) is one reasonable pick.

### 2.2 Lemma L2 (sup-norm stability of the pilot) — provable, standard "cone" argument

Let $\hat h$ be a sample certificate with margin $\hat t>0$ (L1). **LP pilot** $\hat m\in\arg\min\{\|m\|_1:\hat Am=-c\}$.
Comparison point $m_f:=m^\ast-\hat A^{+}e$ (feasible, since $e\in\mathrm{range}\,\hat A$), $\|m_f-m^\ast\|_2\le\|e\|_2/\sigma_{\min}^{+}(\hat A)$.
For any feasible $m$,

$$
\|m\|_1-\|m^\ast\|_1\ \ge\ z^\top(m-m^\ast)_{\bar S}+\|m_{S^c}\|_1
=\hat h^\top\hat A(m-m^\ast)-(\hat A_{S^c}^\top\hat h)^\top m_{S^c}+\|m_{S^c}\|_1
\ \ge\ -\|\hat h\|_2\|e\|_2+\hat t\,\|m_{S^c}\|_1 .
$$

With $\|\hat m\|_1\le\|m_f\|_1\le\|m^\ast\|_1+\|\hat A^+e\|_1$ this gives the off-support mass
$\hat t\,\|\hat m_{S^c}\|_1\le\|\hat A^+e\|_1+\|\hat h\|_2\|e\|_2$, and then from $\hat A_{\bar S}(\hat m-m^\ast)_{\bar S}=-e-\hat A_{S^c}\hat m_{S^c}$
the on-support error $\|(\hat m-m^\ast)_{\bar S}\|_\infty\le|||\hat A_{\bar S}^+|||_{2\to\infty}\big(\|e\|_2+\|\hat A_{S^c}\|_2\|\hat m_{S^c}\|_1\big)$.
Everything is explicit: $\|e\|_2\le2\|\Delta_\Sigma\|_2\|m^\ast\|_2$, so

$$
\|\hat M^0-M^\ast\|_\infty\ \le\ C_P\,\|\Delta_\Sigma\|_2,\qquad C_P=C_P\big(\hat t,\ \|\hat h\|_2,\ \sigma^+_{\min}(\hat A),\ |||\hat A_{\bar S}^+|||,\ \|m^\ast\|_2\big),
$$

and the hatted quantities are population ones plus $O(\|\Delta_\Sigma\|_2)$ by L1 and Neumann. **Lasso pilot at $\lambda_0$:** the same argument with the
residual $r=\hat A\hat m+c$: the KKT condition gives $\|\hat A^\top r\|_\infty\le\lambda_0$, hence $\|r\|_2\le p\lambda_0/\sigma^+_{\min}(\hat A)$
(as $r\in\mathrm{range}\,\hat A$), the objective comparison gives $\|\hat m\|_1\le\|m_f\|_1$, and the cone inequality picks up $\hat h^\top(r-e)$:
$\delta\le C_P(\|\Delta_\Sigma\|_2+p\lambda_0)$. No uniqueness of the pilot is needed; the bound holds for every minimiser (this also disposes of the
flat-optimum caveat of the 29 Oct README).

References for exactly this argument, with noise in the right-hand side: Grasmair–Haltmeier–Scherzer (2011, "source condition $\Leftrightarrow$ linear
rate"), Zhang–Yan–Yin (2016, Thm 2: $\|\hat x-x^\ast\|_1\le C\|w\|$ with $C\propto1/(1-\|y_J\|_\infty)$). Our twist is only that the perturbation
sits in the design and is moved into the data by $e=A(\Delta_\Sigma)m^\ast$.

### 2.3 Theorem P (the pilot, probabilistic) and Theorem A (the adaptive lasso)

**Theorem P.** Let $M^\ast$ satisfy $\Gamma^\ast_{\bar S\bar S}\succ0$ and $t^\ast(M^\ast)>0$. There are $n_0$ and $C_P$ (explicit from L1–L2)
such that for $n\ge n_0$, with probability $\ge1-c_2e^{-\tau_1p}$, every pilot (LP, or lasso at $\lambda_0\le\|\Delta_\Sigma\|_2$) satisfies
$\|\hat M^0-M^\ast\|_\infty\le\delta:=C_P\sqrt{\tau_1\tilde c_2\,p/n}$ (Cor. E.5's rate). If $\delta<\beta_{\min}/(1+\rho)$, then on the same event
$\bar w_S<\infty$ (no missed true edge, signs of $M^\ast$ on $S$), $r\le\bar r=\delta/(\beta_{\min}-\delta)$ and $\rho_w\le\rho\bar r=1-\alpha<1$ — Cor. W.3.

**Theorem A** = Theorem P + Theorem W.2 on the intersection of the two concentration events (both are events on $\|\Delta_\Sigma\|_2$, so no union
bound): with probability $\ge1-c_2e^{-\tau_1p}$ the adaptive lasso is unique, $\hat S=S$ with the signs of $M^\ast$, once

$$
n\ \gtrsim\ \tau_1\,\tilde c\,d\,p\cdot\max\Big\{\Big(\tfrac{4\|h^\ast\|_2(1+\rho)}{t^\ast}\Big)^2,\ \Big(\tfrac{C_P(1+\rho)}{\beta_{\min}}\Big)^2,\ 9c_{\Gamma^\ast}^2\Big\}
$$

and $\lambda$ is chosen as in W.2. **Reading:** the lasso's gap $\alpha_{\rm lasso}=1-\rho$ (which is $\le0$ in all of R and in every campaign graph)
is replaced by the BP margin $t^\ast$; as $n\to\infty$, $\bar r\to0$, $\alpha\to1$ and the adaptive step's own requirement is $n\gtrsim9c_{\Gamma^\ast}^2\tilde c\,dp$,
free of any irrepresentability constant.

**Proposition N (necessity, the analogue of Prop. G.2 / W.5).** If $t^\ast<0$ and the population BP solution $m(0^+)$ is unique, then $m(0^+)$ is
zero on an entry of $\bar S$ (Lemma 2 of 8 Oct: the dense end is $M^\ast$ or misses an edge), the pilot converges to it (L2 applied to $m(0^+)$ in
place of $m^\ast$), the weight on that entry diverges, and $P(\hat S=S)\to0$ for every $\lambda$. Together with Theorem A: **$t^\ast(M^\ast)>0$
is necessary and sufficient** (away from the boundary) for the adaptive lasso with the dense-end pilot, exactly as DDK's (G.1) is for the lasso.
The 29 October finite-$n$ tables are the empirical version (R: 100 % from $n=10^4$; F: 0 % at every $n$).

### 2.4 Numerical sanity check of the plan (chain 1→2→3, $\varepsilon=1.52$, class R; `bp_margin_check.py`)

$\rho=2.18$, $\rho_{\mathrm{weak}}=1.34$, $t^\ast=0.281$, $c_{\Gamma^\ast}=3.57$, $\beta_{\min}=1$ (the diagonal entry $-1$!). LP pilot, 3 replicates per $n$:

| $n$ | $\|\Delta_\Sigma\|_2$ | pilot nnz | $\|\hat M^0-M^\ast\|_\infty$ | $\hat t$ (best sample certificate) | $\rho_w$ | $r$ | (W2) | pilot nonzero on $\bar S$ |
|---|---|---|---|---|---|---|---|---|
| $10^2$ | 0.18–0.30 | 6 | 0.61–0.92 | 0.19–0.32 | 0.10–0.34 | 0.06–0.57 | yes | yes |
| $10^3$ | 0.06–0.09 | 6 | 0.16–0.49 | 0.24–0.32 | 0.02–0.75 | 0.03–0.39 | yes | yes |
| $10^4$ | 0.023–0.027 | 6 | 0.07–0.21 | 0.28–0.29 | 0.04–0.13 | 0.04–0.22 | yes | yes |
| $10^5$ | 0.009–0.011 | 6 | 0.02–0.08 | 0.28–0.29 | 0.02–0.05 | 0.01–0.08 | yes | yes |

- The sample pilot always has $p(p+1)/2=6$ nonzeros (one extra non-edge), as predicted; its size and $r$ fall like $n^{-1/2}$.
- $\delta/\|\Delta_\Sigma\|_2\approx3$–$8$: linear, as L2 says (and comparable to $c_{\Gamma^\ast}$).
- The best sample margin $\hat t$ hardly moves even at $n=100$, but the **bound of L1 is very loose**: with $\|h^\ast\|_2=4.3$ and $2(1+\hat\rho)\approx6.4$
  it is positive only for $\|\Delta_\Sigma\|_2<0.005$, i.e. $n\gtrsim4\cdot10^5$. This is the same conservativeness as DDK's $\varepsilon_1$
  (Dettling's thesis, App. A, on the failure of entry-wise concentration) and should be said in the thesis, not hidden. Two ways to tighten:
  use $\|A(\Delta)^\top h\|_\infty\le2\|\Delta\|_{\max}\|h\|_1$ column by column (each column of $A(\Delta)$ has $2p-1$ nonzeros), and let the
  certificate re-optimise (bound $\hat t$ by the sample LP's own value, which is what the numbers show).

---

## 3. Specific graphs: turning $t^\ast>0$ into theorems

### 3.1 Near the diagonal (the analogue of DDK Theorem 3) — provable, and it says: no gain there

At $\Sigma^0=\mathrm{diag}(1/d_i)$ the columns $(k,l)$ and $(l,k)$ of $A(\Sigma^0)$ are **parallel**: both are supported on the two rows
$(k,l),(l,k)$, with values $1/d_l$ and $1/d_k$ (DDK's display in G.1). So any $h$ with $A_{(k,l)}^\top h=\pm1$ has $A_{(l,k)}^\top h=\pm d_l/d_k$,
and the certificate has no freedom on a pair: for a simple graph,

$$
t^\ast(M)\ \to\ 1-\max_{t\to h\in E}\frac{d_t}{d_h}\qquad(M\to M^0),
$$

(this is the "step 1 of 26 October" observation). Hence near the diagonal the BP condition holds uniformly iff $d_t<d_h$ on every edge — **the same
statement as DDK Theorem 3**, and the adaptive lasso gains nothing there (class A). Worth one proposition in the thesis because it (i) locates the gain
away from the diagonal, where the columns $(k,l),(l,k)$ separate and the certificate can trade reversals against shortcuts, and (ii) is proved by
continuity of $t^\ast$ in $M$ (the LP value is continuous where $\Gamma_{\bar S\bar S}\succ0$).

### 3.2 The chain 1→2→3: a closed form — provable (symbolically), boundary $\sqrt6$ (numerical)

Symmetric $h$ has 6 effective unknowns, the 5 equalities (3 diagonal, 2 edges) leave **one free parameter $s$**, and each non-edge $j$ gives
an affine function $a_j(\varepsilon)+b_j(\varepsilon)s$ (rational in $\varepsilon$, since $\Sigma^\ast(\varepsilon)$ is rational). So

$$
t^\ast(\varepsilon)>0\iff\bigcap_{j\in S^c}\{s:\ |a_j(\varepsilon)+b_j(\varepsilon)s|<1\}\ne\emptyset ,
$$

an explicit inequality between rational functions. `chain3_numeric_structure.py`: the binding constraints are M31 alone for $\varepsilon\le1$ and the
two reversed edges M12 (lower end) and M23 (upper end) from $\varepsilon\approx1.5$ on; the intervals separate at

$$
\varepsilon_R(1,2,3)=2.449490\ \approx\ \sqrt6\quad(\text{6 digits; the 29 Oct grid says }2.44),
$$

and $\varepsilon_R$ is homogeneous of degree 1 in $d$ ($\varepsilon_R(\tfrac12,1,\tfrac32)=\sqrt{1.5}$). Other diagonals: $(1,2,4)\to3.2188$,
$(1,3,5)\to4.1169$, $(2,3,4)\to3.1079$, $(1,1.2,1.44)\to0.9640$. Together with $\rho_{\mathrm{weak}}(\varepsilon)=1$ at $\varepsilon=0.60$ this gives a complete
statement for one graph: *lasso consistent iff $\varepsilon\le0.60$ (DDK Prop. G.2 for the other direction), adaptive lasso with the dense-end pilot
consistent iff $\varepsilon<\varepsilon_R$.* To do: run the same construction in sympy (not available in this sandbox) to get $\varepsilon_R$ as an algebraic number
and to confirm $\sqrt6$; the expected form is "the unique positive root of a polynomial in $\varepsilon^2$ with coefficients in $d$".

### 3.3 The other ten graphs: computer-assisted certificates — provable

Free parameters: $p(p-1)/2-|E|$ (chain of 4: 3; chain of 5: 6; diamond: 2; 3 paths: 4). The honest route is an **interval proof**: at grid
points $\varepsilon_k$ compute a certificate $h_k$ with margin $t_k$ (exact rational arithmetic is possible: the LP has rational data at rational $\varepsilon$,
`fractions`/`sympy`); since $A(\Sigma^\ast(\varepsilon))$ is smooth in $\varepsilon$, the **same** $h_k$ remains a certificate for $|\varepsilon-\varepsilon_k|\le\eta_k$ with
margin $t_k-\eta_k\,\|\partial_\varepsilon A\|_2\|h_k\|_2$, and the equalities are restored by the correction of L1 (which costs $\eta_k\|\partial_\varepsilon A\|\|h_k\|(1+\rho)$).
Choose the grid so that the neighbourhoods cover $[0,\varepsilon_R-\text{margin}]$: a finite computation that proves "BP holds with margin $\ge t_{\min}$ on
$[0,b]$" for every graph in the 29 Oct table. $\partial_\varepsilon\Sigma^\ast$ is the solution of the Lyapunov equation $M\dot\Sigma+\dot\Sigma M^\top=-(B\Sigma+\Sigma B^\top)$.

### 3.4 Structure: which graph features give $t^\ast>0$ while $\rho_{\mathrm{weak}}>1$? — open, with two tools

- The dual of "a certificate exists" is the sign-specific null-space property: $\sum_{\bar S}\mathrm{sign}(M^\ast_{ij})H_{ij}+\sum_{S^c}|H_{ij}|>0$ for every
  $H=W\Sigma^{\ast-1}\ne0$, $W$ skew. Prop. 9 of 8 Oct (the leakage formula) is this inequality along single reversals and gives a **necessary**
  condition edge by edge; the 3-chain shows that the binding directions at the boundary are pairs of reversals (M12 with M23), so the next
  term to analyse is the two-reversal direction $W=\alpha E_{12}+\beta E_{23}-\ldots$.
- Which reversals/shortcuts are cheap is an identifiability question: Améndola, Boege, Hollering & Misra (2025) characterise model equivalence of
  acyclic GCLMs by "structured edge reversals" and 4-node subgraphs. Their equivalence moves are exactly the directions along which the fibre of
  exact fits can trade one sparse graph for another at equal fit; a graph whose equivalence class is a singleton is where a certificate should be
  easiest. Worth reading before attempting any general class result.

### 3.5 Both scales

The theorems are for one fixed $(\Sigma^\ast,C)$. Unstandardised ($C=2I$ known) is the clean case. Standardised, the fitted $C=2\hat D^{-2}$ is random:
$c$ picks up an $O(\|\Delta_\Sigma\|)$ perturbation, which L2 absorbs into $e$ (one more term, same rate). The 29 Oct numbers show the standardised
margins $t^\ast$ are much smaller ($0.002$ for the chains up to $\varepsilon=2$), so $n_0$ is much larger there — matches "needs more data" in `finite_n_291026.md`.

---

## 4. Order of work

1. Write L1 and L2 (one page each) in the style of W.1; add Theorem P, Theorem A, Proposition N to the tex. Pilot of the theorem: the LP; the
   lasso at $\lambda_0$ as the remark "$+p\lambda_0$".
2. Replace the pilot in `adaptive_lasso_path` by the LP (`min_l1_exact_fit`, HiGHS), or keep both and report $\rho_w$ for both: removes the
   FISTA non-uniqueness caveat and matches the theorem. Cheap at $p\le20$.
3. 3-chain closed form with sympy; confirm $\sqrt6$; state Proposition 3.2.
4. Interval certificates (§3.3) for the ten other graphs on the unstandardised scale: a laptop job; record $(t_{\min},\|h\|,n_0)$ per graph —
   this is the "for which graphs" table of the theory chapter, with $n_0$ next to the finite-$n$ shares of 29 Oct.
5. Only then: the structural question (§3.4), if time allows; otherwise it is the "open" paragraph of the thesis.

---

## 5. References (what to take from each)

**Certificates, uniqueness, stability of basis pursuit**
- Fuchs (2004), *On sparse representations in arbitrary redundant bases*, IEEE Trans. IT 50(6):1341–1344 — the certificate condition; least-norm certificate = our $\rho_{\mathrm{weak}}$.
- Fuchs (2005), *Recovery of exact sparse representations in the presence of bounded noise*, IEEE Trans. IT 51(10):3601–3608 — BPDN with small noise under the least-norm certificate (the lasso's case, class B).
- Tropp (2006), *Just relax*, IEEE Trans. IT 52(3):1030–1051 — ERC = DDK's $\rho<1$; Thm 8 noisy case (uniform condition).
- Dossal (2012), *A necessary and sufficient condition for exact sparse recovery by ℓ1 minimization*, C. R. Math. 350:117–120 — sign-specific certificate, short.
- Zhang, Yin & Cheng (2015), *Necessary and sufficient conditions of solution uniqueness in 1-norm minimization*, JOTA 164(1), 2015 (arXiv:1209.0652) — Thm 2: BP unique $\iff$ full column rank + certificate.
- Zhang, Yan & Yin (2016), *One condition for solution uniqueness and robustness of both ℓ1-synthesis and ℓ1-analysis minimizations*, Adv. Comput. Math. 42 (arXiv:1304.5038) — Thm 2: the same condition gives $\|\hat x-x^\ast\|_1\le C\|w\|$; constants in the margin (L2's reference).
- Grasmair, Haltmeier & Scherzer (2011), *Necessary and sufficient conditions for linear convergence of ℓ1-regularization*, Comm. Pure Appl. Math. 64:161–182 — certificate + injectivity $\iff$ linear rate.
- Tibshirani (2013), *The lasso problem and uniqueness*, EJS 7:1456–1490 — $\lambda\to0$ limit is the min-$\ell_1$ interpolant; uniqueness with a singular design.

**The extended support (why the pilot keeps $O(\lambda_0)$ non-edges)**
- Mangasarian & Meyer (1979), *Nonlinear perturbation of linear programs*, SIAM J. Control Optim. 17(6):745–752 — quadratic perturbation selects the least-norm LP solution (apply to the dual LP).
- Duval & Peyré (2017), *Sparse regularization on thin grids I: the Lasso*, Inverse Problems 33(5), 055008 (arXiv:1503.08577) — "extended support" = saturated constraints of the minimal-norm certificate.
- Degraux, Peyré, Fadili & Jacques (2016), *Sparse support recovery with non-smooth loss functions*, NeurIPS — the same, stated cleanly in §1 (Eq. (3)).
- Vaiter, Golbabaee, Peyré & Fadili (2015), *Model selection with low complexity priors*, Inf. Inference 4(3):230–287 — Thm 5–6: linearized pre-certificate ($=h_0$), IC $<1$ $\Rightarrow$ model selection for small $\lambda$, noise; and Vaiter, Peyré & Fadili (2018), *Model consistency of partly smooth regularizers*, IEEE Trans. IT 64(3):1725–1737.

**Adaptive lasso**
- Huang, Ma & Zhang (2008), Statist. Sinica 18:1603–1618 — "zero-consistent" pilot + adaptive irrepresentable condition; L2 is zero-consistency with a rate.
- Zhou, van de Geer & Bühlmann (2009), arXiv:0903.2515 — Thm 2.1, Def. 8.1 (already used; W.3 is their (8.5)).
- van de Geer, Bühlmann & Zhou (2011), *The adaptive and the thresholded Lasso for potentially misspecified models*, EJS 5:688–749 — thresholded vs adaptive (experiment E2).
- Zou (2006), JASA 101:1418–1429; Fan, Xue & Zou (2014), Ann. Statist. 42(3):819–849 — LLA, MCP/SCAD as saturated weights.
- Loh & Wainwright (2017), *Support recovery without incoherence: a case for nonconvex regularization*, Ann. Statist. 45(6):2455–2482 — the nonconvex route needs restricted strong convexity, which the Lyapunov design lacks (null space): the reason the pilot, not the penalty, carries the gain.

**GCLMs**
- Dettling, Drton & Kolar (2024), PMLR 236:514–550 — Thm 2, D.1, Thm 3 (near-diagonal), Prop. G.2, App. E.
- Dettling (2024), PhD thesis *Graphical Continuous Lyapunov Models*, TUM — Ch. 3 (lasso, §3.5 weak IC), App. A (failure of entry-wise concentration: why $\varepsilon_1$ is conservative).
- Dettling, Homs, Améndola, Drton & Hansen (2023), *Identifiability in continuous Lyapunov models*, SIAM J. Matrix Anal. Appl. 44(4) (arXiv:2209.03835) — $\Gamma_{\bar S\bar S}\succ0$ for simple graphs; exact fits $(W-C/2)\Sigma^{-1}$.
- Améndola, Boege, Hollering & Misra (2025), *Structural identifiability of graphical continuous Lyapunov models*, arXiv:2510.04985 — model equivalence of acyclic GCLMs via structured edge reversals (§3.4).
- Recke & Hansen (2026), *Identifiability and estimation in continuous Lyapunov models*, arXiv:2603.17142 — higher-order cumulants, non-Gaussian identifiability; not sparse, cite in the outlook only.

**Perturbed designs (for the thesis's "related work" line, not needed for the proofs)**
- Rosenbaum & Tsybakov (2010), *Sparse recovery under matrix uncertainty*, Ann. Statist. 38(5):2620–2651; Herman & Strohmer (2010), *General deviants*, IEEE JSTSP 4(2):342–349.

---

## 6. Two small things in `adaptive_lasso_theorem_shortened.tex`

- Step 1: "strictly convex (as $\hat\Gamma$ positive semidefinite and invertible according to DDK)": $\hat\Gamma$ is never invertible (null space of
  dimension $p(p-1)/2$); it is $\hat\Gamma_{SS}$ that is invertible, and that is what the Neumann argument three lines later proves. Reorder.
- Step 4: "Strict dual feasibility implies hat $\hat S\subseteq S$" — typo, and the one-paragraph argument of the .md version (Wainwright's Lemma 1
  written out) is worth keeping in the tex since the thesis must not lean on DDK's text.
