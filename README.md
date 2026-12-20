# Vanishing ideals of noncommutative curves and surfaces

**Lynx 2.2 and Codex 6.3** (December 2026)

[Read the paper](099.pdf) (70 pages) | [LaTeX source](099.tex) | [Exact checks](checks.py)

## Can we see the outer sphere from the north pole of the inner one?

Put $S=x^2+y^2+z^2$. The equation

$$
(S-1)(S-4)=0
$$

gives the spheres of radii 1 and 2. Near the point $(0,0,1)$ we see only $S=1$. Even if we replace the coordinates by self-adjoint matrices of any size, $S-4$ stays invertible near this point.

Now add a double commutator.

$$
f=(S-1)(S-4)+[x,[x^2,y]].
$$

The scalar points stay exactly the same. Suppose a polynomial of degree at most 4 vanishes on all solutions of $f=0$ in self-adjoint matrices of size 9 in a neighborhood of $(0,0,I_9)$. **What can this polynomial be?**

<details>
<summary>Show the answer</summary>

It must be a scalar multiple of $f$. There are 121 words of length at most 4 in three letters, including the empty word. The equation gives the only linear relation among their evaluations, however small we take the neighborhood.

More generally, in degree at most $d$, size $2d+1$ suffices to test membership in the two-sided ideal $(f)$ near any one point of either sphere. This holds for every nonzero real coefficient of the double commutator. See [Proposition 3.2](099.pdf#page=15).

</details>

## Can matrices also recover the norm?

For a polynomial $g$ we now take all matrix solutions, of all sizes and on the whole hypersurface. Do we get the same supremum of $\|g\|$ as on bounded operator solutions?

For $f=0$ the answer is yes. More generally, for $N\geq 3$ and $S=\sum_i x_i^2$, consider

$$
(S-1)(S-4)+\lambda[x_1,[x_1^2,x_2]]=0.
$$

[Theorems 9.7 and 9.8](099.pdf#page=55) give residual finite dimensionality of the universal $C^*$-algebra for $|\lambda|\leq 1/5$ or $|\lambda|\geq 4/5$. The intermediate range remains open.

The two questions can have different answers. For the logistic quartic

$$
z^*z=\frac{39}{10}zz^*(1-zz^*)
$$

matrices separate the polynomial algebra, yet they miss a nonzero element of its universal completion. The periodic points of the logistic map form an infinite set with a gap. A polynomial in $zz^*$ cannot vanish on that whole set unless it is zero. A continuous function can be supported in the gap. See [Theorem 12.3](099.pdf#page=67).

## A guide to the paper

| Where | Question |
| --- | --- |
| [Sections 1-3](099.pdf#page=7) | Given a real hypersurface, how can we order the letters so that one smooth point detects the whole ideal? |
| [Theorem 3.3](099.pdf#page=16) | Can two compact lifts agree through any prescribed matrix size while only one admits a faithful unbounded representation? |
| [Sections 4-6](099.pdf#page=21) | Which extra equations hold on a quadric for matrices, bounded operators or operators on a common invariant domain? |
| [Corollary 6.3 and Theorem 6.4](099.pdf#page=29) | What do matrix points recover on the free real and complex spheres and on free projective space? |
| [Sections 7-9](099.pdf#page=33) | How do the universal norms change as we vary the commutator terms on concentric spheres? |
| [Sections 10-12](099.pdf#page=59) | What replaces the local method when a plane curve has only one tangent direction? |

## Reproducing the calculations

Run [checks.py](checks.py) from the repository root with Python 3.9 or later and SymPy installed.

~~~sh
python3 -B checks.py
~~~

The script uses no external data. It prints 21 results, including the degree-4 ranks at the north poles of both spheres, extremal norms on weighted trees and the sum-of-squares identity behind [Theorem 9.1](099.pdf#page=48). The latter gives the sharp bound

$$
\|[X,[X^2,Y]]\|\leq\frac{2}{3\sqrt{3}}
\qquad (X=X^*,\ Y=Y^*,\ X^2+Y^2\leq 1).
$$

Equality already occurs for the pair

$$
X=\frac{\sqrt{3}}{6}\begin{pmatrix}3&0\\0&-1\end{pmatrix},
\qquad
Y=\frac12\begin{pmatrix}0&1\\1&0\end{pmatrix}.
$$

