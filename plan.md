Thesis - Joon Kim
=====
## References:
### GCLM
- [On the Lasso for Graphical Continuous Lyapunov Models - Dettling](https://proceedings.mlr.press/v236/dettling24a/dettling24a.pdf)
- [Graphical Continuous Lyapunov Models - Varando](https://proceedings.mlr.press/v124/varando20a/varando20a.pdf)
- [Diss-Detttling](https://mediatum.ub.tum.de/doc/1745288/ayjlug6xhjco12g8qdle9flpo.DoktorarbeitPhilippDettlingLyapunovModels_adaptiertes_Titelblatt.pdf)
### Non-convex Penalties
- [Non-convex Penalties - Du](https://arxiv.org/abs/2502.07655)
- [Variable Selection via Nonconcave Penalized Likelihood and its Oracle Properties](https://www.tandfonline.com/doi/abs/10.1198/016214501753382273)
- [Regularized M-estimators with nonconvexity](https://arxiv.org/pdf/1305.2436)
- [Support recovery without incoherence: A case for nonconvex regularization](https://arxiv.org/abs/1412.5632)
- [Asymptotics for estimating a diverging number of parameters -- with and without sparsity](https://arxiv.org/abs/2411.17395)
- [Sparsistency and rates of convergence in large covariance matrix estimation](https://arxiv.org/abs/0711.3933)
- [Concave Penalized Estimation of Sparse Gaussian Bayesian Networks](https://arxiv.org/abs/1401.0852)

### Greedy Search
- [Structure Learning for Cyclic Linear Causal Models](https://arxiv.org/abs/2006.05978)
- [Distributional Equivalence and Structure Learning for Bow-free Acyclic Path Diagrams](https://arxiv.org/abs/1508.01717)

### LLA from Lasso
- [STRONG ORACLE OPTIMALITY OF FOLDED CONCAVE
PENALIZED ESTIMATION](https://arxiv.org/pdf/1210.5992)


## Meeting 1 (2026 Sept 22)
### Questions
- Why do we want to apply non-convex penalties like SCAD and MCP (instead of L1-Penalty) to the problem in Dettling-paper? Non-convex penalties should help reduce bias (smaller MSE) - especially for strong edges, while remaining smiliar to Lasso for weaker edges, i.e. similarly shrinking them towards zero. I.e. for high $\lambda$ - penalty coefficients, moderate/strong edges would still be recovered. But can we expect big improvements regarding support recovery (and not MSE) in general? Is the motivation for nonconvex penalties the failing irrepresentability condition?
   - failing ir. cond -> correlation among edges (and non-edges) -> shrinkage bias affecting other edges -> estimation error (error in recovered support)
   - for nonconvex penalties: no such shrinkage for strong edges, gradients for zero coefficients low enough. But we would need RSC(restricted strong convexity) instead. 
   - Maybe check for which drift matrices RSC holds and ir.cond. fails?
   - -> Motivation correct, first focus on simulations.
- Which experiments should we do? Same ones as Section 5 and 6 of Dettling-paper for better comparisons?
    - -> see below
- In case the optimization takes long (for non-convex penalties), do we have some cluster-compute?
    - --> look for student clusters, else contact Stephan Haug <haug@tum.de>
- Registration
    - -> contact Prof. MD around Oct 10-11

- Score-based search with e.g. BIC 
    - initialize random graphs, define neighborhood of graphs (define perturbations - how many edge changes e.g.?), compute BIC for newer graphs, greedily pick the best graph according to BIC, paper- not many local optima, thomas nagler - asymptotics for diverging number of parameters sparsity


### Simulations

- for compute :  student clusters?  maybe at LRZ?  If needed contact our group member Stephan Haug <haug@tum.de>
    - <span style="color: green">Got access to cluster</span>
- same setup as Varando/Dettling
- First, reproduce Dettling results - baseline with quadratic loss
    - implementation with python package, validation with ncvreg/gclm packages of R
        - <span style="color: green">Ran reproductions, small deviations for Figure 3 of dettling's paper</span>
- quadratic loss + ell1 versus + nonconvex MCP/SCAD type penalty 
    - (here you can use any package that does linear regression with such penalties, you have to create a suitable response vector y and a design matrix X out of your input)
- likelihood + ell1 versus + nonconvex (likelihood was considered in Varando Hansen) 
    -  here you would need to code up something, if you do a gradient based method, then Varando Hansen explain how to compute the gradient of the Gaussian log-likelihood a bit more efficient than "naive"
- when this is done, you can consider a score-based search method as an alternative (with quadratic loss + BIC-type penalty or likelihood + BIC-type penalty) 
    - [again you would need to code up something]
    - <span style="color: green">Similar simulations done in [Structure Learning for Cyclic Linear Causal Models](https://arxiv.org/abs/2006.05978), does the "expected dimension" still hold in our case of GCLM?</span>

## Meeting 2 (151026)
### Slides
- https://github.com/rlawnsiiiii/Nonconvex-penalties-for-Graphical-Continuous-Lyapunov-Models/tree/main/slides/091026
### Questions
- does this rescaling of C make sense?
- current status: pruning (MCP/SCAD or adaptive lasso) from a dense start (minimum l1 fit) makes sense
    - Intuition: in general A($\Sigma$) has null space of p(p-1)/2 dimension (due to symmetry of lyapunov equation ...) -> irrepresentability condition often fails ...
    - Define $M_{Lasso, 0}$ as lasso solution with $\lambda$ -> $0$ (similar to "ridgeless estimation" of ridge regression)
    - Hope: $M_{Lasso, 0}$ "bypasses" the problem with null space so that A($\hat\Sigma$) gets independent columns?
    - nonconvex penalties more "forced" to choose a direction than lasso
    - adaptive lasso achieves similar effects as nonconvex penalties

### Next Steps
- Investigate this more with more simulations? 
    - How is the effect for other "dense starts" (e.g. minimum l2 fit, exact fit...)
    - How is the effect for other "prunings" (e.g. threshold lasso...)
    - How is the effect for differently strong edges (e.g. playing with beta-min condition)
    - How is the effect in different graph classes - DAG, 2-cycles ...
    - Try out other existing greedy search methods - FLOP, adaptive climb (Phillip Dodel)
    - Estimate how nonconvex our objective is - how large the deviations between the landing points for nonconvex penalties?
    - Try to draw some conclusions
- Theory part:
    - Dettling: Lasso with irr. condition -> find the equivalent condition for nonconvex penalties, find M that fulfills this condition (start with diagonal M)
        - Look for the theoretical results for linear regression kind of models (consistency...)
        - Final goal: to arrive at some theoretical results, hope: comparison to lasso, better support recovery (regarding growth of n or p ...) for nonconvex penalties in certain settings (graph classes .....)
        - PDW kind of proof - what is the equivalent kind for nonconvex penalties?

## Meeting 3 (4. Nov 2026)
### Before: 
#### files:
- github.com/rlawnsiiiii/Nonconvex-penalties-for-Graphical-Continuous-Lyapunov-Models/blob/main/next_steps/211026/adaptive_lasso_theorem_shortened.pdf
- https://github.com/rlawnsiiiii/Nonconvex-penalties-for-Graphical-Continuous-Lyapunov-Models/blob/main/slides/281026/briefing_301026.pdf
- https://github.com/rlawnsiiiii/Nonconvex-penalties-for-Graphical-Continuous-Lyapunov-Models/tree/main/slides/281026/figures

#### Difficulties:
- weights of adaptive lasso are random themselves (as they are dependent on random data), how to approach this randomness? as lasso is convex, the only randomness comes from data? Finding out the regions of weights where these should land so that WIC is fullfilled on specific graphs and the probability would then be this "landing probability" following equilibrilium distribution?
- Approaches by stronger corollaries / basis pursuit?

#### Suggestions?:
- $\hat{M^0} = M^*$ in population ($n = \infty$) if $M^*$ satisfies Basis-Pursuit condition (in finite samples, errors occur due to $\Delta_\Sigma = \hat{\Sigma} - \Sigma^*$)
- Basis pursuit condition $t^*(M^*) > 0$ "better" as only depending on deterministic $M^*$ and not random weights  - [Zhang 2015](https://www.google.com/url?sa=t&source=web&rct=j&opi=89978449&url=https://link.springer.com/article/10.1007/s10957-014-0581-z&ved=2ahUKEwiG8J-dsumXAxWzT6QEHThhDyIQFnoECB4QAQ&usg=AOvVaw3jvHKy9vqMl6fNXKpXpi4A)
- check if we can do at least as good as Th.3 in dettling with BP-condition, adaptivev lasso ...
- other graph classes e.g. 3 chains with free parameters, parallels....
#### Undone Todos:
- New greedy search methods from last meeting
### During:
#### Presentation order:
- Simulation results from last time - higher DAG vs original and w_min..
- Proofs - W1, W2, simulation of $\rho_w$
- Corollary
- BP- Idea
- Further ideas?
### After:
- start writing thesis parts e.g. background of GCLMs
- for the probabilstic theorem W2 - better comparison with Theorem 2 of Dettling - how is the bound for same probability e.g.?
- Continue with basis pursuit idea of bounding $||\hat{M}^0 - M^* ||$ with $\Delta_\Sigma$

## Meeting 4 (26. Nov 2026)
### Feedback
#### Nonconvex penalties (MCP)
- What is the condition needed for nonconvex penalties e.g. MCP? does it work for reverse ordered 3-2-1? Maybe you only need some looser condition there..? why? Graphwise when does this condition succeed and when fail? how compared to IC?
- simulations of simple graphs (M*) and compare how lasso, adaptive lasso, MCP perform (and whether their conditions are fulfilled..)
#### Lasso
- look at DDK proof again... do we really need $\rho < 1$ or $\rho_{weak}<1$ suffices?
- Read e.g. Zhao06a

#### Adaptive Lasso
- explain more about basis pursuit pilot... is $M^0$ really dense? 
- Why should this adaptive lasso work? Is it because the pilot is already good..?
- Continue with t* condition - for certain easy graph classes - chains...

#### General understanding...
- Try to understand exactly graphwise where lasso condition fails and where other conditions survive...
- Try to beat this ordering-condition of DDK..


#### Alternatives
- Thresholding after pilot (minimum L1 fit) as good pilots should already separate support and off-support well..
- Varsortability
- other combinatorial methods...

#### Questions
- In theorem.. I used this $r$ as a quality measure of the weights... other ways? How does adaptive lasso paper go about this? -> They also use min and max of weights like me...
- We could also generally look into non-high dimensional things



