# The BP margin near a diagonal drift matrix: the adaptive lasso on the graphs of DDK Theorem 3 (2 November 2026)

*Answers: "does the adaptive lasso with the dense-end pilot work on the graphs of Dettling, Drton & Kolar (2024), Theorem 3?"
Short answer: yes, and under exactly the same condition as the lasso, $d_t\lt d_h$ on every edge — near the diagonal the
three constants $\rho$, $\rho_{\mathrm{weak}}$ and $1-t^\ast$ coincide, so there is no gain there; the gain of class R lives away from
the diagonal. Notation of `adaptive_lasso_theorem_shortened.tex` and of `next_steps_theory_021126.md` (L1, Theorem P/A, Prop. N).
Status words: **proved / provable / cite / numerical**.*

---

## 0. Setting and notation

- $C=2I_p$ (DDK §4). Edge $t\to h$ means $M_{ht}\ne0$: row = head (child), column = tail (parent). $G=(V,E)$ simple
  (no 2-cycles) unless said otherwise; $S_G=\{(h,t):t\to h\in E\}$ and $\bar S=S_G\cup\{(i,i)\}$.
- $M^0=-\mathrm{diag}(d_1,\dots,d_p)$, $d_i>0$. A drift matrix $M^\ast$ "near $M^0$ with support $S_G$" has nonzero entries exactly on $\bar S$,
  signs $s_{ht}=\mathrm{sign}(M^\ast_{ht})$ on the edges, and $\|M^\ast-M^0\|$ small. The diagonal is penalised, so $z=\mathrm{sign}(m^\ast_{\bar S})$ carries $-1$ on the diagonal.
- **Uniform BP condition.** The BP condition holds *uniformly* over $U\subset\mathrm{Stab}_p$ for the support $S_G$ if there is $t_0>0$ with
  $t^\ast(M^\ast)\ge t_0$ for every $M^\ast\in U$ with support $S_G$ (the analogue of DDK's "irrepresentability holds uniformly over $U$");
  $t^\ast$ is defined in §0.2.

### 0.1 The objects $A$, $G_{ij}$, $h$ and $H$

**Equations and unknowns.** The Lyapunov equation $M\Sigma+\Sigma M^\top+C=0$ is a system of $p^2$ scalar equations, one per entry $(k,l)$
of the matrix, in the $p^2$ unknowns $M_{ij}$. The matrix $A=A(\Sigma)\in\mathbb R^{p^2\times p^2}$ is this system written out:
$A\,\mathrm{vec}(M)=\mathrm{vec}(M\Sigma+\Sigma M^\top)$, with

- **row $(k,l)$ of $A$ = equation $(k,l)$**, i.e. the entry $(k,l)$ of $M\Sigma+\Sigma M^\top=-C$;
- **column $(i,j)$ of $A$ = the coefficients of the unknown $M_{ij}$** in all $p^2$ equations.

Both rows and columns are indexed by pairs, stacked column-major ($\mathrm{vec}$). "$A_{(i,j)}$" denotes column $(i,j)$; $A_{\bar S}$ is the
submatrix of the support columns, $A_{S^c}$ that of the non-edge columns.

**The matrix $G_{ij}$ (one column of $A$, folded back into a $p\times p$ grid).** Put $M=E_{ij}$ (a single $1$ at position $(i,j)$) into the
left-hand side:

$$
G_{ij}:=E_{ij}\Sigma+\Sigma E_{ij}^\top,\qquad\text{so that}\qquad A_{(i,j)}=\mathrm{vec}(G_{ij}).
$$

Concretely: $E_{ij}\Sigma$ copies row $j$ of $\Sigma$ into row $i$ of an otherwise zero matrix, $\Sigma E_{ij}^\top=\Sigma E_{ji}$ copies column $j$ of
$\Sigma$ into column $i$; the two overlap at $(i,i)$ with $2\Sigma_{ij}$. So $G_{ij}$ is nonzero only in row $i$ and column $i$, and its values are
column $j$ of $\Sigma$: $(G_{ij})_{il}=\Sigma_{jl}$, $(G_{ij})_{ki}=\Sigma_{kj}$, $(G_{ij})_{ii}=2\Sigma_{ij}$. Reading: the entry of $G_{ij}$ at
position $(k,l)$ is the coefficient with which $M_{ij}$ enters equation $(k,l)$. (This is DDK's Example C.1 and §2a of the 8 Oct note.)

**Linearity.** $A(\cdot)$ is linear in $\Sigma$, so $A(\hat\Sigma)-A(\Sigma^\ast)=A(\Delta_\Sigma)$ and $\|A(\Delta)\|_2\le2\|\Delta\|_2$
($A(\Sigma)=(\Sigma\otimes I)+(I\otimes\Sigma)K$, $K$ the commutation matrix, orthogonal).

**The certificate $h$ (one number per equation).** A certificate is a vector $h\in\mathbb R^{p^2}$ indexed like the *rows* of $A$: $h_{(k,l)}$ is a
real number attached to equation $(k,l)$. Fold it into the $p\times p$ matrix $\tilde H$ with $\tilde H_{kl}=h_{(k,l)}$, i.e. $h=\mathrm{vec}(\tilde H)$.
The quantity that enters every condition is the *correlation* of a column with $h$,

$$
A_{(i,j)}^\top h=\langle\mathrm{vec}(G_{ij}),h\rangle=\langle G_{ij},\tilde H\rangle_F
=\sum_{k,l}(\text{coefficient of }M_{ij}\text{ in equation }(k,l))\cdot h_{(k,l)} .
$$

**The symmetric matrix $H$.** Expanding the Frobenius product,
$\langle E_{ij}\Sigma,\tilde H\rangle_F=(\tilde H\Sigma)_{ij}$ and $\langle\Sigma E_{ij}^\top,\tilde H\rangle_F=(\tilde H^\top\Sigma)_{ij}$, hence

$$
A_{(i,j)}^\top h=\big(H\Sigma\big)_{ij}\qquad\text{with}\qquad H:=\tilde H+\tilde H^\top,\quad H_{kl}=h_{(k,l)}+h_{(l,k)},\quad H_{ii}=2h_{(i,i)} .\qquad(0.1)
$$

(Checked numerically: $A^\top h=\mathrm{vec}(H\Sigma)$ to $10^{-15}$; it is $H\Sigma$, not $\Sigma H$.) $H$ is symmetric and it is all that matters:
equations $(k,l)$ and $(l,k)$ are the same equation (the left-hand side is symmetric), so rows $(k,l)$ and $(l,k)$ of $A$ are identical and
$h_{(k,l)},h_{(l,k)}$ only ever appear through their sum. One may think of the certificate as **one number per distinct equation**, a
symmetric $p\times p$ matrix $H$, and of its $p(p+1)/2$ free entries as the unknowns of the certificate problem. Any symmetric $H$ is
realised, e.g. by $\tilde H=H/2$.

### 0.2 The certificate problem and the margin

**Definition.** $h$ (equivalently $H$) is a *certificate for $(\bar S,z)$ with margin $t$* if

$$
A_{\bar S}^\top h=z\quad\text{and}\quad\|A_{S^c}^\top h\|_\infty\le1-t,
\qquad\text{i.e., by (0.1):}\qquad
(H\Sigma)_{ii}=-1,\quad (H\Sigma)_{ht}=s_{ht}\ \ (t\to h\in E),\quad |(H\Sigma)_{kl}|\le1-t\ \ (\text{non-edges}).
$$

**BP certificate margin.** $t^\ast(M^\ast):=\max\{t:\ \text{a certificate with margin }t\text{ exists}\}$, for $\Sigma=\Sigma^\ast$.
With $\Gamma^\ast_{\bar S\bar S}\succ0$: $t^\ast>0$ $\iff$ $M^\ast$ is the unique minimum-$\ell_1$ exact fit (Fuchs 2004; Zhang–Yin–Cheng 2015, Thm 2).
It is the LP of `bp_certificate`, with the diagonal in the equalities.

**Why a certificate certifies** (the only property used, one line). Let $M^\ast+\Delta$ be another exact fit, so $A\,\mathrm{vec}(\Delta)=0$ and hence
$\sum_j(A_j^\top h)\Delta_j=h^\top A\,\mathrm{vec}(\Delta)=0$ for every $h$. With $|a+b|\ge|a|+\mathrm{sign}(a)\,b$ on $\bar S$,

$$
\|M^\ast+\Delta\|_1-\|M^\ast\|_1\ \ge\ \sum_{\bar S}\mathrm{sign}(M^\ast_j)\Delta_j+\sum_{S^c}|\Delta_j|
=-\sum_{S^c}(A_j^\top h)\,\Delta_j+\sum_{S^c}|\Delta_j|\ \ge\ t\sum_{S^c}|\Delta_j|\ \ge\ 0 ,
$$

where the middle equality uses $\sum_{\bar S}(A_j^\top h)\Delta_j=-\sum_{S^c}(A_j^\top h)\Delta_j$ and $A_j^\top h=\mathrm{sign}(M^\ast_j)$ on $\bar S$.
So no exact fit has a smaller $\ell_1$ norm, any exact fit with the same norm has $\Delta_{S^c}=0$ (and then $\Delta=0$ if $\Gamma_{\bar S\bar S}\succ0$),
and $t$ is the $\ell_1$ price of one unit of off-support mass. Nothing else about $h$ is used anywhere in this note.

---

## 1. The design at the diagonal matrix — proved (DDK G.1, Step 0)

For $M^0$ the Lyapunov equation is $D\Sigma+\Sigma D=2I$, i.e. $(d_i+d_j)\Sigma_{ij}=2\delta_{ij}$, so

$$
\Sigma^0=\mathrm{diag}(1/d_1,\dots,1/d_p).
$$

Column $j$ of $\Sigma^0$ is $(1/d_j)e_j$, so by §0.1 the grid $G^0_{ij}$ has only two nonzero entries, $(G^0_{ij})_{ij}=\Sigma^0_{jj}=1/d_j$
and $(G^0_{ij})_{ji}=\Sigma^0_{jj}=1/d_j$ (and for $i=j$ the single entry $(G^0_{ii})_{ii}=2/d_i$):

$$
G^0_{ij}=\frac1{d_j}\,(E_{ij}+E_{ji})\ \ (i\ne j),\qquad G^0_{ii}=\frac2{d_i}E_{ii}.
$$

In words: at the diagonal matrix, the unknown $M_{ij}$ appears in exactly two equations, $(i,j)$ and $(j,i)$, both with coefficient $1/d_j$.

**Lemma 1 (parallel columns).** For every pair $i\ne j$, $G^0_{ji}=\dfrac{d_j}{d_i}\,G^0_{ij}$, i.e. $A^0_{(j,i)}=\dfrac{d_j}{d_i}\,A^0_{(i,j)}$:
the two unknowns of a pair, $M_{ij}$ and $M_{ji}$, enter the same two equations, with coefficients $1/d_j$ and $1/d_i$.

By (0.1) with $\Sigma^0=\mathrm{diag}(1/d)$, $(H\Sigma^0)_{ij}=H_{ij}/d_j$, so the correlations at the diagonal are

$$
A^{0\top}_{(i,j)}h=\frac{H_{ij}}{d_j}=\frac{h_{(i,j)}+h_{(j,i)}}{d_j}\quad(i\ne j),\qquad A^{0\top}_{(i,i)}h=\frac{H_{ii}}{d_i}=\frac{2h_{(i,i)}}{d_i}.\qquad(1.1)
$$

*Two-node check.* Nodes $1,2$, edge $1\to2$ ($M_{21}\ne0$). Unknowns $M_{11},M_{21},M_{12},M_{22}$ and equations $(1,1),(2,1),(1,2),(2,2)$:

| equation | $M_{11}$ | $M_{21}$ (edge) | $M_{12}$ (reverse) | $M_{22}$ |
|---|---|---|---|---|
| $(1,1)$ | $2/d_1$ | 0 | 0 | 0 |
| $(2,1)$ | 0 | $1/d_1$ | $1/d_2$ | 0 |
| $(1,2)$ | 0 | $1/d_1$ | $1/d_2$ | 0 |
| $(2,2)$ | 0 | 0 | 0 | $2/d_2$ |

The columns of $M_{21}$ and $M_{12}$ are parallel, and with $H_{12}=h_{(1,2)}+h_{(2,1)}$ the four correlations are
$2h_{(1,1)}/d_1$, $H_{12}/d_1$, $H_{12}/d_2$, $2h_{(2,2)}/d_2$.

**Lemma 2 (DDK Case I/II).** If $G$ has a 2-cycle $k\leftrightarrow l$, the columns $(k,l),(l,k)$ of $A^0$ are dependent and $\Gamma^0_{\bar S\bar S}$ is singular.
If $G$ is simple, the columns of $\bar S$ are pairwise orthogonal (each edge column has its own pair of rows, each diagonal column its own row),
so $\Gamma^0_{\bar S\bar S}$ is diagonal and positive definite.

---

## 2. The margin at the diagonal — proved

**Proposition 3.** Let $G$ be simple and $s\in\{\pm1\}^{E}$ any sign pattern on the edges. For the design $A^0=A(\Sigma^0)$ and the sign vector
$z$ ($s$ on the edges, $-1$ on the diagonal),

$$
t^\ast_0:=\max\{t:\ A^{0\top}_{\bar S}h=z,\ \|A^{0\top}_{S^c}h\|_\infty\le1-t\}=1-\max_{t\to h\in E}\frac{d_t}{d_h},
$$

and the maximum is attained by the symmetric matrix

$$
H^0:\qquad H^0_{ii}=-d_i,\qquad H^0_{ht}=H^0_{th}=s_{ht}\,d_t\ \ (t\to h\in E),\qquad H^0_{kl}=0\ \ \text{if neither }(k,l)\text{ nor }(l,k)\text{ is an edge},
$$

i.e. by the vector $h^0=\mathrm{vec}(H^0/2)$: $h^0_{(i,i)}=-d_i/2$, $h^0_{(h,t)}=h^0_{(t,h)}=s_{ht}d_t/2$ on the edge pairs, $0$ elsewhere.

*Proof.* **Upper bound.** Let $h$ satisfy the equalities. For an edge $t\to h$, (1.1) gives $A^{0\top}_{(h,t)}h=H_{ht}/d_t=s_{ht}$, i.e. $H_{ht}=s_{ht}d_t$.
The reversed non-edge $(t,h)$ reads the *same* entry of the symmetric $H$, divided by the other rate:

$$
A^{0\top}_{(t,h)}h=\frac{H_{th}}{d_h}=\frac{H_{ht}}{d_h}=s_{ht}\frac{d_t}{d_h},\qquad\text{so}\qquad\big|A^{0\top}_{(t,h)}h\big|=\frac{d_t}{d_h}
$$

for **every** $h$ satisfying the equalities (this is Lemma 1 in the language of $H$): a certificate has no freedom on a reversed edge. Hence
$t\le1-d_t/d_h$ for each edge.

**Attainment.** With (1.1): diagonal $H^0_{ii}/d_i=-1$; edge $(h,t)$: $H^0_{ht}/d_t=s_{ht}$; reversed edge $(t,h)$: $|H^0_{ht}|/d_h=d_t/d_h$;
every other non-edge $(k,l)$: $H^0_{kl}/d_l=0$. No pair is assigned twice because $G$ is simple. So $H^0$ is a certificate with margin
$1-\max d_t/d_h$. $\square$

*Two-node check (continued).* The equalities fix $h_{(1,1)}=-d_1/2$, $h_{(2,2)}=-d_2/2$ and $H_{12}=s\,d_1$; the reverse correlation is then
$H_{12}/d_2=s\,d_1/d_2$ whatever $h$ is, so $t^\ast_0=1-d_1/d_2$, positive iff $d_1\lt d_2$. The primal side of the same number: the null direction
$W\Sigma^{0\,-1}$ with $W=E_{12}-E_{21}$ lowers $|M_{21}|$ at rate $d_1$ and raises $|M_{12}|$ at rate $d_2$, so creating one unit of the reversed
entry costs $(d_2-d_1)/d_2=1-d_1/d_2$ in $\ell_1$: the margin.

**Remark 4 (the three constants coincide at the diagonal).** By Lemma 2, $P^0=\Gamma^0_{S^c\bar S}(\Gamma^0_{\bar S\bar S})^{-1}$ has a single nonzero per
non-edge row, $P^0_{(t,h),(h,t)}=\dfrac{2/(d_td_h)}{2/d_t^2}=\dfrac{d_t}{d_h}$ (this is DDK's computation of $\tilde\rho_G(M^0)$ in G.1). Therefore

$$
\rho(\Sigma^0)=\rho_{\mathrm{weak}}(\Sigma^0)=\max_{t\to h}\frac{d_t}{d_h}=1-t^\ast_0 .
$$

The lasso's condition and the BP condition are the same number at the diagonal; the inequality $t^\ast\ge1-\rho_{\mathrm{weak}}\ge1-\rho$ is an
equality there.

---

## 3. In a neighbourhood: the "if" — proved (modulo Lemma L1 of the 2 Nov memo, which is elementary)

**Theorem 5.** Let $G$ be simple with $d_t\lt d_h$ for every edge $t\to h$, and put $t^\ast_0=1-\max_{t\to h}d_t/d_h>0$. There is a neighbourhood $U$
of $M^0$ such that the BP condition holds uniformly over $U$ for the support $S_G$, with margin

$$
t^\ast(M^\ast)\ \ge\ t^\ast_0-2\|\Sigma^\ast-\Sigma^0\|_2\,\|h^0\|_2\,\big(1+\rho(\Sigma^\ast)\big)\ \ge\ \tfrac12t^\ast_0\qquad(M^\ast\in U,\ \mathrm{supp}=S_G),
$$

where $h^0=\mathrm{vec}(H^0/2)$ is the vector of Proposition 3, $\|h^0\|_2^2=\sum_i d_i^2/4+\sum_{t\to h}d_t^2/2$.

*Proof.* $\Sigma^\ast$ depends continuously on $M^\ast\in\mathrm{Stab}_p$ (the Lyapunov operator $M\mapsto M\Sigma+\Sigma M^\top$ is invertible for stable $M$),
so $\Delta:=\Sigma^\ast-\Sigma^0\to0$ as $M^\ast\to M^0$, and $A(\Sigma^\ast)=A^0+A(\Delta)$ with $\|A(\Delta)\|_2\le2\|\Delta\|_2$. By Lemma 2 and continuity,
$\Gamma^\ast_{\bar S\bar S}\succ0$ near $M^0$, and $\rho(\Sigma^\ast)\to\rho(\Sigma^0)\lt 1$. Correct $h^0$ as in L1:

$$
\hat h=h^0+A^\ast_{\bar S}(A^{\ast\top}_{\bar S}A^\ast_{\bar S})^{-1}\big(z-A^{\ast\top}_{\bar S}h^0\big),\qquad z-A^{\ast\top}_{\bar S}h^0=-A(\Delta)_{\bar S}^\top h^0 .
$$

Then $A^{\ast\top}_{\bar S}\hat h=z$ and, with $P^\ast=\Gamma^\ast_{S^c\bar S}(\Gamma^\ast_{\bar S\bar S})^{-1}$,

$$
\|A^{\ast\top}_{S^c}\hat h\|_\infty\le\|A^{0\top}_{S^c}h^0\|_\infty+\|A(\Delta)_{S^c}^\top h^0\|_\infty+\|P^\ast A(\Delta)_{\bar S}^\top h^0\|_\infty
\le(1-t^\ast_0)+2\|\Delta\|_2\|h^0\|_2\,(1+\rho(\Sigma^\ast)).
$$

Choose $U$ so that $2\|\Delta\|_2\|h^0\|_2(1+\rho(\Sigma^\ast))\le t^\ast_0/2$ on $U$. $\square$

The sign pattern does not matter (as in DDK's proof: $h^0$ absorbs $s$), and $U$ can be written explicitly as a bound on $\|\Sigma^\ast-\Sigma^0\|_2$.

---

## 4. In a neighbourhood: the "only if" — proved (uses Proposition 9 of the 8 Oct note)

**Theorem 6.** Let $G$ be simple and suppose $d_t>d_h$ for some edge $t\to h$. Then there is a neighbourhood $U$ of $M^0$ such that for every
$M^\ast\in U$ with support $S_G$, $M^\ast$ is **not** the minimum-$\ell_1$ exact fit: the BP condition fails, $t^\ast(M^\ast)\lt 0$.

*Proof.* Let $K=\Sigma^{\ast-1}$ and move along the reversal direction $v=-s_{ht}(E_{ht}-E_{th})K$, which stays inside the exact fits
($(E_{ht}-E_{th})$ is skew, so $v$ is in the null space $\{W\Sigma^{\ast-1}\}$ of $A(\Sigma^\ast)$). Row $h$ of $(E_{ht}-E_{th})K$ is $K_{t\cdot}$ and row $t$
is $-K_{h\cdot}$. To first order along $v$: $|M_{ht}|$ decreases at rate $K_{tt}$, $|M_{th}|$ increases from $0$ at rate $K_{hh}$, and every other entry of
rows $h,t$ moves at rate $|K_{tb}|$ or $|K_{hb}|$. The directional derivative of $\|M\|_1$ at $M^\ast$ along $v$ is therefore (Proposition 9, with the
diagonal terms $\pm K_{th}$ included)

$$
D_{ht}=K_{hh}-K_{tt}+\sum_{b\ne h,t}\big(\pm|K_{tb}|\pm|K_{hb}|\big)+O(|K_{th}|).
$$

As $M^\ast\to M^0$, $K\to\mathrm{diag}(d)$, so all off-diagonal entries of $K$ tend to $0$ and $D_{ht}\to d_h-d_t\lt 0$. Hence on a neighbourhood $U$ the
$\ell_1$ norm strictly decreases along an exact-fit direction at $M^\ast$, so $M^\ast$ is not a minimiser, and no certificate can exist
(a certificate $h$ would give $\|M^\ast+\varepsilon v\|_1-\|M^\ast\|_1\ge\varepsilon\,t\,\|v_{S^c}\|_1\ge0$). $\square$

**Reading.** In Theorem 6's units, $1-d_t/d_h$ is the $\ell_1$ price of creating one unit of the reversed entry $M_{th}$ (shrink $|M_{ht}|$ by $d_t$,
create $|M_{th}|$ by $d_h$, per unit of $v$). The margin $t^\ast$ is the smallest such price over all null directions; near the diagonal the cheapest
direction is a single reversal, which is why $t^\ast_0=1-\max d_t/d_h$. Away from the diagonal several reversals and shortcuts combine (3-chain:
M12 with M23 at the boundary $\sqrt6$), and that is where $t^\ast$ and $1-\rho_{\mathrm{weak}}$ separate.

---

## 5. Consequence for the adaptive lasso — provable (Theorems P/A and Prop. N of the 2 Nov memo)

**Corollary 7 (the analogue of DDK Theorem 3).** Let $G$ be simple, $M^0=-\mathrm{diag}(d)$. The adaptive lasso with the dense-end pilot (minimum-$\ell_1$ exact fit,
or the lasso at $\lambda_0\lesssim n^{-1/2}$) is sign-consistent uniformly over a neighbourhood of $M^0$ for the support $S_G$ — i.e. Theorem A applies with a
margin $t^\ast\ge t^\ast_0/2$ and an $n_0$ that is uniform on $U$ — **if and only if** $d_t\lt d_h$ for every edge $t\to h$.

*Proof.* "If": Theorem 5 gives the uniform margin; $\Gamma^\ast_{\bar S\bar S}\succ0$ by Lemma 2; Theorem A (= L1, L2, DDK Cor. E.5, Cor. W.3, W.2).
"Only if": Theorem 6 says $M^\ast$ is not the population dense end; by Prop. N the pilot converges to a point of the exact fits that is zero on
an entry of $\bar S$ (8 Oct Lemma 2), its weight diverges, and $P(\hat S=S)\to0$ for every $\lambda$. $\square$

So on the graphs of DDK Theorem 3 the adaptive lasso works exactly where the lasso works. This is not a weakness of the method but a statement
about the diagonal limit: by Remark 4 every reasonable condition degenerates to $\max d_t/d_h\lt 1$ there. The thesis should state Corollary 7
together with the per-graph results away from the diagonal (3-chain: lasso up to $\varepsilon=0.60$, adaptive lasso up to $\varepsilon=\sqrt6$), which
is where the comparison becomes informative.

**Remark 8 (2-cycles).** If $G$ has a 2-cycle, Lemma 2 says $\Gamma^0_{\bar S\bar S}$ is singular, so neither condition can hold uniformly near $M^0$
(DDK Case I). Away from the diagonal a non-isolated 2-cycle can be generically identifiable (DHADH 2023), and then $t^\ast$ is again the quantity
to compute — but the parallel-column argument of §2 gives no information there.

---

## 6. Numbers (chain 1→2→3, $d=(1,2,3)$, $C=2I$; `bp_margin_check.py`) — numerical

Limit $t^\ast_0=1-\max(\tfrac12,\tfrac23)=\tfrac13$.

| $\varepsilon$ | $t^\ast$ | $1-\rho$ | $1-\rho_{\mathrm{weak}}$ |
|---|---|---|---|
| 0.001 | 0.3335 | 0.3329 | 0.3333 |
| 0.01 | 0.3348 | 0.3294 | 0.3334 |
| 0.05 | 0.3406 | 0.3144 | 0.3344 |
| 0.2 | 0.3612 | 0.2698 | 0.3506 |
| 0.6 | 0.4054 | $-0.022$ | 0.003 |
| 1.5 | 0.2856 | $-1.15$ | $-0.34$ |
| 2.4 | 0.0199 | $-2.99$ | $-1.24$ |

All three start at $1/3$ (Proposition 3, Remark 4); $1-\rho$ and $1-\rho_{\mathrm{weak}}$ cross $0$ at $\varepsilon\approx0.58$ and $0.60$ (DDK's lasso stops working),
while $t^\ast$ first *increases* and stays positive until $\varepsilon_R=2.449490\approx\sqrt6$.

---

## 7. References

- Dettling, Drton & Kolar (2024), *On the Lasso for graphical continuous Lyapunov models*, PMLR 236 — Theorem 3 and its proof in App. G.1 (the display of $A(\Sigma^0)$, Cases I/II, $\tilde\rho_G(M^0)$); Prop. G.2.
- Dettling, Homs, Améndola, Drton & Hansen (2023), *Identifiability in continuous Lyapunov models*, SIAM J. Matrix Anal. Appl. 44(4) — $\Gamma_{\bar S\bar S}\succ0$ for every simple graph and every parameter value (global identifiability iff simple).
- Fuchs (2004), IEEE Trans. IT 50(6); Zhang, Yin & Cheng (2015), JOTA 164(1) — unique BP solution iff full column rank + certificate.
- `claude_docs/dense_start_theory_081026.md` — §2a (the columns $G_{ij}$), Lemma 2 (the dense end is $M^\ast$ or misses an edge), Proposition 9 (the reversal derivative).
- `next_steps_theory_021126.md` — L1 (certificate perturbation), L2, Theorem P/A, Proposition N.
