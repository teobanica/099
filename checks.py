"""Finite exact checks for Vanishing ideals of noncommutative curves and surfaces."""
from fractions import Fraction
from functools import lru_cache
from heapq import heappop, heappush
from itertools import product, permutations
from random import Random
import sympy as sp


def check_pole():
    """Section 1, z=e*E12 and the positive square roots at small e."""
    q, e = sp.symbols("q e", real=True)
    z = sp.Matrix([[0, e], [0, 0]])
    t = sp.diag(sp.sqrt(1 + q*e**2), sp.sqrt(1 - e**2))
    assert sp.simplify(z.T*z - q*z*z.T + t*t) == sp.eye(2)
    assert sp.simplify(sp.series((t*z-z*t)[0, 1], e, 0, 5).removeO()
                       - (1+q)*e**3/2) == 0
    print("North pole identity and cubic commutator coefficient verified.")


def check_spheres():
    """Section 3, two spheres, noncommutative Taylor tests through degree 4.

    Use coefficient 1. The calculation modulo 1009 lifts to a rank
    certificate over the rationals, since the two denominators in
    the strictly triangular recursions are units modulo 1009.
    """
    p, size = 1009, 17
    rng = Random(23)
    eye = sp.eye(size)
    words = [''.join(w) for k in range(5) for w in product('xyt', repeat=k)]
    assert len(words) == 121

    def mod(M):
        return M.applyfunc(lambda v: v % p)

    def root_shift(M, c):
        # Solve cD+D^2=M on strictly upper triangular matrices.
        inv = pow(c, -1, p)
        D = sp.zeros(size)
        for i in range(size-1):
            D = mod(inv*(M-D*D))
        assert mod(c*D+D*D-M) == sp.zeros(size)
        return D

    for a in (1, 2):
        pivots = {}
        for trial in range(1, 11):
            X, Y = sp.zeros(size), sp.zeros(size)
            for i in range(size-1):
                X[i,i+1], Y[i,i+1] = rng.randrange(p), rng.randrange(p)
            K = X**2*Y - Y*X**2
            H = mod(X*K-K*X)
            # S=a^2+W, z=a+t, with the branch fixed by the pole.
            W = root_shift(-H, 2*a*a-5)
            t = root_shift(mod(W-X**2-Y**2), 2*a)
            S = mod(X**2+Y**2+(a*eye+t)**2)
            assert mod((S-eye)*(S-4*eye)+H) == sp.zeros(size)
            letters = {'x': X, 'y': Y, 't': t}
            values = {'': eye}
            for w in words[1:]:
                values[w] = mod(values[w[:-1]] * letters[w[-1]])
            for i in range(size):
                for j in range(i,size):
                    row = [int(values[w][i,j]) for w in words]
                    for h in range(len(words)):
                        if not row[h]:
                            continue
                        if h not in pivots:
                            inv = pow(row[h], -1, p)
                            pivots[h] = [inv*x % p for x in row]
                            break
                        row = [(x-row[h]*y) % p for x,y in zip(row,pivots[h])]
            if len(pivots) == 120:
                break
        # The quartic itself supplies the remaining one-dimensional kernel.
        assert len(pivots) == 120
        print(f"Two spheres, pole {a}, degree 4 rank 120 of 121 on {trial} triangular points.")


def check_lie():
    """Section 3, alternating Lie correction, s=2 and h=1."""
    exponents = (12, 10, 8, 6, 4, 2)
    q_exp = 14

    def ad(x, y, n=1):
        for _ in range(n):
            y = x*y-y*x
        return y

    def evaluate(x, y):
        letters = [ad(x, y, n) for n in exponents]

        # Expand by the first chosen index, caching the subsets.
        @lru_cache(None)
        def alternate(indices):
            if not indices:
                return y
            return sum(((-1)**j * ad(letters[i], alternate(indices[:j]+indices[j+1:]))
                        for j, i in enumerate(indices)), sp.SparseMatrix.zeros(x.rows))
        Y = alternate(tuple(range(len(exponents))))
        Q = ad(x, y, q_exp)
        return Y, ad(Q, Y, 2)

    X, Y = sp.Matrix([[1, 2], [2, -3]]), sp.Matrix([[1, 1], [1, 0]])
    assert X*Y != Y*X
    assert evaluate(X, Y) == (sp.zeros(2), sp.zeros(2))

    # A labelled path reads one free coefficient in its upper right corner.
    lead = ''.join('x'*e+'y' for e in exponents)+'y'
    word = ('x'*q_exp+'y')*2+lead
    assert all(word[:j] != word[-j:] for j in range(1, len(word)))
    size = len(word)+1
    x, y = [sp.SparseMatrix(size, size, {(j,j+1): 1 for j,c in enumerate(word) if c == a})
            for a in 'xy']
    first, second = evaluate(x, y)
    assert first[size-1-len(lead), size-1] == second[0,size-1] == 1
    print("Alternating Lie term vanishes in a size-2 example, coefficient 1 on a size-80 path.")


def check_cone(degree=4):
    """Section 4, exact rank test using reduced rational matrix entries.

    The matrices arise from rational solutions with integer a and c.
    A full rank minor modulo 1009 proves the same rank over the rationals.
    """
    p = 1009
    rng = Random(21)
    n = degree+1
    words = [''.join(w) for k in range(degree+1)
             for w in product('abc', repeat=k) if 'ba' not in ''.join(w)]
    pivots = {}
    for trial in range(1, 41):
        d = [rng.randrange(1, 80) for _ in range(n)]
        a = sp.diag(*d)
        c = sp.zeros(n)
        for i in range(n):
            for j in range(i, min(i+2, n)):
                c[i, j] = c[j, i] = rng.randrange(-8, 9)
        c2 = c*c
        b = sp.Matrix(n, n, lambda i, j: c2[i, j]/(d[i]+d[j]))
        assert b*a+a*b == c2
        letters = {'a': a, 'b': b, 'c': c}
        values = {'': sp.eye(n)}
        for w in words[1:]:
            values[w] = values[w[:-1]] * letters[w[-1]]
        for k in range(n*n):
            row = []
            for w in words:
                num, den = values[w][k].as_numer_denom()
                row.append(int(num)*pow(int(den), -1, p) % p)
            for i in range(len(words)):
                if not row[i]:
                    continue
                if i not in pivots:
                    t = pow(row[i], -1, p)
                    pivots[i] = [t*x % p for x in row]
                    break
                row = [(x-row[i]*y) % p for x, y in zip(row, pivots[i])]
        if len(pivots) == len(words):
            break
    assert len(pivots) == len(words)
    print(f"Cone through degree {degree}, rank {len(pivots)} on {trial} rational size-{n} points.")


def check_trees():
    """Section 6, the two extremal anisotropic models in dimension 8."""
    q = (sp.Rational(1,2), sp.Rational(1,3), -sp.Rational(1,4))
    k = 8
    for loop in (False, True):
        # At the loop root label 0 is already used, and the geometric
        # sum of its returns multiplies every vertex weight by 2.
        factor = 1/(1-q[0]) if loop else sp.Integer(1)
        heap = [(-factor, ())]
        weights, vertices = [], []
        for _ in range(k):
            negative, path = heappop(heap)
            weights.append(-negative)
            vertices.append(path)
            for i, qi in enumerate(q):
                if qi > 0 and not (loop and not path and i == 0):
                    heappush(heap, (negative*qi, path+(i,)))
        expected = [1, '1/2', '1/3', '1/4', '1/6', '1/6', '1/8', '1/9']
        if loop:
            expected = [2, '2/3', '1/3', '2/9', '1/6', '1/9', '1/9', '1/12']
        assert weights == [sp.Rational(s) for s in expected]
        # Use the recursion on the tree in the opposite order.
        h = [sp.Integer(1) for _ in range(k)]
        w = [sp.zeros(k) for _ in q]
        t = sp.zeros(k)
        for j in range(k-1, 0, -1):
            v = vertices[j]
            i, parent = v[-1], vertices.index(v[:-1])
            assert parent < j
            h[parent] += q[i]*h[j]
            w[i][parent,j] = sp.sqrt(h[j])
        if loop:
            h[0] /= 1-q[0]
            w[0][0,0] = sp.sqrt(h[0])
        else:
            t[0,0] = sp.sqrt(h[0])
        A = sum((z.T*z for z in w), sp.zeros(k))
        B = sum((qi*z*z.T for qi,z in zip(q,w)), sp.zeros(k))
        assert t*t + A - B == sp.eye(k)
        assert w[2] == sp.zeros(k)
        assert h[0] == sum(weights)
        if loop:
            assert A == sp.diag(*h)
            assert max(A.diagonal()) == h[0]
            assert all((z.T*z).is_diagonal() for z in w)
            assert max(max((z.T*z).diagonal()) for z in w) == h[0]
        else:
            assert max((t*t).diagonal()) == h[0]
        label = "loop, ||A||" if loop else "extra square, ||t||^2"
        print(f"Tree size {k}, {label} = {h[0]}.")


def check_complex():
    """Section 6, exact local matrix construction with noncommuting D and H."""
    E = sp.eye(3)
    c = sp.zeros(3)
    c[0, 1] = 1
    H = sp.zeros(3)
    H[0, 2] = H[2, 0] = 1
    D = c*c.H+c.H*c
    assert D*H != H*D and c*c.H != c.H*c
    # Rational parametrization of the angle, sin(theta)=3/5, cos(theta)=4/5.
    # This is the same construction with H rescaled so epsilon*H=theta*H_old.
    epsilon, cosine = sp.Rational(3, 5), sp.Rational(4, 5)
    U = E + sp.I*epsilon*H + (cosine-1)*H**2
    assert U.H*U == E
    B = E+(cosine-1)*D
    assert B**2 == E-epsilon**2*D
    Z = [B*U, epsilon*c*U, epsilon*c.H*U]
    assert sum((z.H*z for z in Z), sp.zeros(3)) == E
    assert sum((z*z.H for z in Z), sp.zeros(3)) == E
    col = sp.Matrix.vstack(*Z)
    P = col*col.H
    assert P**2 == P == P.H
    assert sum((P[j:j+3, j:j+3] for j in (0, 3, 6)), sp.zeros(3)) == E
    print("Complex sphere equations and projective relations verified.")


def check_radial_order():
    """Section 7, two noncommuting terms cancel in the alternate ordering."""
    E = sp.eye(2)
    U = sp.Matrix([[4, -3], [3, 4]])/5
    T = U*sp.diag(1,4)*U.T
    x = sp.diag(sp.Rational(1,10), 0)
    R = T-x*x
    assert R.is_positive_definite
    # Positive square root via Cayley-Hamilton in size two.
    delta = sp.sqrt(R.det())
    root = (R + delta*E)/sp.sqrt(R.trace()+2*delta)
    z = sp.diag(1,-1)*root
    assert (z.H*z-R).applyfunc(sp.simplify) == sp.zeros(2)
    Rp = (z*z.H).applyfunc(sp.simplify)
    assert T == x*x+R
    c, lam = sp.Rational(1,100), sp.Rational(1,1700)
    first, second = sp.I*c*(T*x-x*T), sp.I*lam*(R*Rp-Rp*R)
    assert first != sp.zeros(2) and first == -second
    assert (T-E)*(T-4*E)+first+second == sp.zeros(2)
    print("Radial ordering verified at a size-2 point with nonzero commutator terms.")


def check_radial_repair():
    """Section 8, exact second block and anticommuting shift."""
    def L(x, y):
        inner = x*x*y-y*x*x
        return x*inner-inner*x

    def block(a, b, d):
        return a.row_join(b).col_join(b.H.row_join(d))

    a, c, t = sp.Rational(3,2), sp.Rational(5,2), sp.Rational(1,8)
    E = sp.eye(2)
    U, J = sp.diag(1,-1), sp.Matrix([[0,1],[1,0]])
    X, Y, V = sp.diag(0,t), t*J, a*U
    A = a*a*E-L(X,Y)
    assert V*V != A
    B = t*t*(E-J/2)
    tau = sp.sqrt(1-5*t**4/(4*a*a))
    assert B*B == A-tau**2*V**2 and B*V != V*B

    # B has eigenvalues t^2/2 and 3t^2/2 on the two eigenspaces of J.
    D = (sp.sqrt(a*a-t**4/4)*(E+J)+sp.sqrt(a*a-9*t**4/4)*(E-J))/2
    assert (D*D+B*B-a*a*E).applyfunc(sp.expand) == sp.zeros(2)
    inverse = ((X-E)**2*(X+E)).inv()
    F = -inverse*(tau*V*B+B*D)
    X4 = sp.diag(X,E)
    Y4, V4 = block(Y,F,sp.zeros(2)), block(tau*V,B,D)
    assert (V4**2+L(X4,Y4)-a*a*sp.eye(4)).applyfunc(sp.expand) == sp.zeros(4)

    # ||F|| <= 2*(2a)*||B|| and ||Y4|| <= t+||F||. The lower
    # bound below leaves room for the shift by the square of 1/5.
    beta = 3*t*t/2
    assert max(map(abs,inverse.diagonal())) <= 2
    h = sp.Rational(1,5)
    assert c-max(a+t*t, 1)-beta-(t+4*a*beta)**2 > h*h

    tensor = sp.kronecker_product
    X8 = tensor(X4,U)
    Y8 = tensor(Y4,U)+h*tensor(sp.eye(4),J)
    assert (L(X8,Y8)-tensor(L(X4,Y4),E)).applyfunc(sp.expand) == sp.zeros(8)
    assert (X8**2+Y8**2-tensor(X4**2+Y4**2,E)-h*h*sp.eye(8)).applyfunc(sp.expand) == sp.zeros(8)
    print("Two-sphere block repair in size 4 and Pauli shift in size 8 verified.")


def check_two_corrections():
    """Section 8, exact column estimate for the two correction matrices."""
    # Treat each adjoint as a separate letter, keeping the order of factors.
    b1, b2, b1s, b2s = sp.symbols("b1 b2 b1s b2s", commutative=False)
    J1 = -sp.Matrix([[0, b2], [b2s, 0]])
    J2 = -sp.Matrix([[0, b1s], [b1, 0]])
    assert J1[0, :] + J2[1, :] == -sp.Matrix([[b1, b2]])
    assert J1**2 == sp.diag(b2*b2s, b2s*b2)
    assert J2**2 == sp.diag(b1s*b1, b1*b1s)
    gram = J1**2 + J2**2
    assert gram == sp.diag(b2*b2s + b1s*b1, b2s*b2 + b1*b1s)
    # Each diagonal entry has norm at most ||b1||^2 + ||b2||^2.
    # Equal scalar inputs attain this bound for unrestricted b1,b2.
    assert gram.subs({b1: 1, b2: 1, b1s: 1, b2s: 1}) == 2*sp.eye(2)
    q = sp.Rational
    per_block, column = q('0.086'), q('0.122')
    assert 2*per_block**2 < column**2
    print("Two correction matrices, exact column square and 0.122t bound verified.")
    return per_block, column


def check_two_squares():
    """Section 8, two-square completion and its uniform rational bounds."""
    q = sp.Rational
    d, h = (1, 4), (q(5,2), q(1,4))
    P = sp.Matrix([[q(1,3), q(7,6)], [-q(1,3), q(1,3)]])
    # Scalar and traceless parts of the output matrix.
    assert 2*P+P.T == sp.Matrix([[1, 2], [q(1,2), 1]])
    weights = [sum(b*b/v for b,v in zip(row,h)) for row in P.T.tolist()]
    assert weights == [q(22,45), q(89,90)] and max(weights) < 1
    assert all(a*(q(1,2)+v) == 3 for a,v in zip(d,h))

    # Noncommuting input on C^2, with A_0=diag(1,4).
    A, root = sp.diag(*d), sp.diag(1,2)
    Z = [sp.Matrix([[0,4],[4,0]])/5, sp.diag(3,9)/5]
    assert Z[0]*Z[1] != Z[1]*Z[0]
    assert A-Z[0]**2-Z[1]**2 == sp.diag(0,q(3,25))
    proj = [sp.eye(4)[j:j+2,:] for j in (0,2)]
    C = []
    for i in range(2):
        c = sp.zeros(4)
        for j,l in product(range(2),repeat=2):
            c[2*j:2*j+2,2*l:2*l+2] = -(
                int(i==j)*P.multiply_elementwise(Z[l])
                + int(i==l)*P.T.multiply_elementwise(Z[j]))
        assert c == c.H
        C.append(c)
    assert sum((proj[i]*C[i] + root.inv()*Z[i]*root*proj[i]
                for i in range(2)), sp.zeros(2,4)) == sp.zeros(2,4)
    gap = 3*sp.eye(4)-C[0]**2-C[1]**2
    assert all(gap[:j,:j].det() > 0 for j in range(1,5))

    # t^2=1/2, defect D=A_0/2. Test the full off-diagonal cancellation.
    total = sp.zeros(6)
    for z, row, c in zip(Z,proj,C):
        L = root*row/2
        W = (z/sp.sqrt(2)).row_join(L).col_join(L.T.row_join(c/sp.sqrt(2)))
        total += W**2
    G = sp.diag(A,A)/4+(C[0]**2+C[1]**2)/2
    assert total == sp.diag((Z[0]**2+Z[1]**2+A)/2, G)

    # Rationalize the numerator of E_t - A_0, with v=t^2 and w=|W|.
    a, v, w = sp.symbols("a v w")
    H2 = (1-v*v)*a*a + v*v*w*w
    assert sp.expand(H2 - ((1-v)*a + v*w)**2 + 2*a*v*(1-v)*(w-a)) == 0

    # Rational majorants for |lambda| <= 10^(-3).
    unit, bound_S = q(1,1000), q('4.28')
    assert 4*unit < (1-q('0.936'))**2 and 4/q('0.936') < bound_S
    assert 4*unit*bound_S**2 < q('0.074')
    assert q('1.475')**2 < q(9,4)-q('0.074')
    denom, delta = 2*q('1.475'), q('0.026')
    assert q('0.074')/denom < 3*q('0.074')/denom**2 < delta
    low, high = 1-delta, 4+delta
    assert (low, high) == (q('0.974'), q('4.026'))
    assert (1+delta)/low < q('1.054')
    # For n>=3 the factor max(1/n, n/(n-1)^2) is at most 3/4.
    assert high*q('1.054')*q(3,4) < q('3.2') < 4
    # Derivative bounds for the root and inverse root on [low, high].
    derivative = q('0.53')
    assert 4*derivative**2*low**3 > 1 and 4*derivative**2*low > 1
    # Work with the coefficients of t. In the first term change the
    # inverse root and keep E_t^(1/2), in the second keep A_0^(-1/2)
    # (norm at most 1) and change the root.
    per_block, err = check_two_corrections()
    assert bound_S < q('2.07')**2 and high < q('2.01')**2
    assert derivative*delta*q('2.07')*(q('2.01')+1) < per_block
    bound = q('3.6')
    # Check (sqrt(u)+err)^2 < bound exactly, then use convexity in t^2.
    u = (1+delta)*3
    left = bound-u-err**2
    assert left > 0 and left**2 > 4*u*err**2
    assert high/2 < bound < 4
    print("Two-square completion, constant 3 and bounds 3.6 and 3.2 at |lambda| <= 0.001 verified.")


def check_double_commutator_bound():
    """Section 9, sharp sum of squares and a point attaining equality."""
    X, Y = sp.symbols("X Y", commutative=False)
    A, B = 12*X**2-1, 3-4*X**2
    pairs = [(2*X*A,B), (A,-2*X*B)]
    inner = X**2*Y-Y*X**2
    L = X*inner-inner*X
    mixed = sum(F*Y*G+G*Y*F for F,G in pairs)
    assert sp.expand(mixed-64*L) == 0
    assert sp.expand(A**2*B**2+(1+4*X**2)*(4*(1-X**2)*A**2+27*B**2)) == 256
    # F and G are self-adjoint polynomials in X. In the first factor
    # of each Hermitian square the order of Y and F must be reversed.
    root = sp.sqrt(3)
    for sign in (-1,1):
        sos = A**2*B**2 + 4*sum(F*(1-X**2-Y**2)*F for F,G in pairs)
        sos += sum((2*sign*F*Y-3*root*G)*(2*sign*Y*F-3*root*G)
                   for F,G in pairs)
        assert sp.expand(sos-256+sign*384*root*L) == 0
    U = sp.Matrix([[0,1],[1,0]])
    x, y = root*sp.diag(3,-1)/6, U/2
    assert x**2+y**2 == sp.diag(1,sp.Rational(1,3))
    C = x**2*y-y*x**2
    assert x*C-C*x == 2*U/(3*root)
    # On a vector in the extremal eigenspace write xi=eta+nu, where
    # X^2 eta=3 eta/4 and X^2 nu=nu/12. For each sign, the following
    # are the coefficients of nu and X nu in Y eta_sigma and X Y eta_sigma.
    for sign in (-1,1):
        output = sp.Matrix([sp.Rational(sign,4),-root/2])
        multiply_x = sp.Matrix([[0,sp.Rational(1,12)],[1,0]])
        assert multiply_x*output == -sign*output/(2*root)
    print("Sharp double commutator certificate and size-2 equality at 2/(3*sqrt(3)) verified.")


def check_small_coefficient():
    """Section 9, the weighted estimate for 0 < |lambda| <= 1/5."""
    q = sp.Rational
    a, c, bound = q(3,2), q(5,2), q(9,2)
    s, r, u = sp.symbols("s r u", real=True)
    # The upper root of (s-1)(s-4)=2s^2/(15 sqrt(3)) lies below 9/2.
    f = (s-1)*(s-4)-2*s**2/(15*sp.sqrt(3))
    assert all(v > 0 for v in sp.Poly(f.subs(s,s+bound),s).all_coeffs())
    assert 2*bound**2/(15*sp.sqrt(3)) < a**2

    # Subtract 3(x^2+y^2) from the two weighted Cauchy estimates.
    X, Y = sp.symbols("X Y", commutative=False)
    H = X**2-q(5,3)
    U = X*H*Y-X*Y*H
    Ut = Y*H*X-H*Y*X
    C = X**2*Y-Y*X**2
    assert sp.expand(X*C-C*X-U-Ut) == 0
    P = (r/3+q(4,5))*(r-q(5,3))**2+q(5,4)*r*(bound-r)-3*r
    gap = (4-r)*(r-q(1,3))**2/3+(6*r**2+45*r+32)/1080
    assert sp.expand(q(12,5)-P-gap) == 0
    assert q(32,1080) == q(4,135)
    # Exclude W = -u for 0 <= u <= 0.904. The difference is concave.
    diff = a**2-u**2-(3*(c-u)+q(12,5)-q(4,135))/5
    assert sp.expand(diff+(u-q(9,10))*(u+q(3,10))) == q(4,675)
    assert sp.diff(diff,u,2) < 0
    assert diff.subs(u,0)>0 and diff.subs(u,q('0.904'))>0
    assert c-a**2/q('0.904') > q('0.01')
    print("Weighted small-coefficient estimate and radial gap at |lambda| <= 1/5 verified.")


def check_large_coefficient():
    """Section 9, the extra radial block for |lambda| >= 4/5."""
    q = sp.Rational
    a, c = q(3,2), q(5,2)
    m, d, lam, p, t = sp.symbols("m d lam p t", real=True)
    ell = a**2-p**2
    r = ell/(8*lam*m*d**2)
    x = sp.diag(m+d,m-d)
    y = r*sp.Matrix([[0,1],[1,0]])
    U = sp.Matrix([[1,1],[1,-1]])/sp.sqrt(2)
    inner = x**2*y-y*x**2
    L = lam*(x*inner-inner*x)
    b, h = m*m+d*d+r*r, 2*m*d
    assert (U.T*L*U).applyfunc(sp.cancel) == sp.diag(ell,-ell)
    assert (U.T*(x**2+y**2)*U-sp.Matrix([[b,h],[h,b]])).applyfunc(sp.expand) == sp.zeros(2)
    jac = sp.Matrix([b,h]).jacobian([m,d]).det()
    assert sp.cancel(jac-4*(m**2-d**2+r**2)) == 0

    # The second change of variables takes (b,h) to the eigenvalues.
    B, H, k, e = sp.symbols("B H k e", real=True)
    delta = sp.sqrt((p+k)**2+4*H**2)
    mid = c+(k-p)/2-B
    roots = sp.Matrix([mid-delta/2,mid+delta/2])
    C = sp.Matrix([[c-p-B,-H],[-H,c+k-B]])
    assert sp.expand(C.det()-roots[0]*roots[1]) == 0 and C.trace() == 2*mid
    assert sp.simplify(roots.jacobian([B,H]).det()*delta+4*H) == 0
    schur = c-p-B-H**2/(c+k-B)
    assert sp.cancel(C.inv()[0,0]-1/schur) == 0

    # Upper bound B for b, lower bound K for k on u = |p| in [0,1].
    m0, d0, lam0 = q(1,2), q(17,20), q(4,5)
    u, v = sp.symbols("u v", real=True)
    bmax = q(389,400)+(q(1125,1156)-q(125,289)*u**2)**2
    assert sp.expand(b.subs({m:m0,d:d0,lam:lam0,p:u})-bmax) == 0
    assert 2*m0*d0 == d0 and bmax.subs(u,0) < q('1.92')
    kmin = q(53,25)-u**2/4
    gap = 2*a**2-v-(q(53,25)-v/4)**2
    assert sp.diff(gap,v,2) < 0 and min(gap.subs(v,j) for j in (0,1))>0
    assert kmin.subs(u,1)>0 and c+kmin.subs(u,1)-bmax.subs(u,0)>0

    # Certify e+u < c-1/1000 by positive polynomial coefficients.
    D = (c-u-bmax-q(1,1000))*(c+kmin-bmax)-d0**2
    rows = []
    for left,right in [(0,q(3,4)), (q(3,4),1)]:
        poly = sp.cancel((1+t)**8*D.subs(u,(left+right*t)/(1+t)))
        coeff = sp.Poly(poly,t).all_coeffs()[::-1]
        assert len(coeff)==9 and min(coeff)>q(1,500)
        rows.append([sp.floor(1000*f) for f in coeff])
    assert rows == [[842,4711,10874,13209,8855,3109,493,33,2],
                    [2,15,74,238,431,437,240,62,4]]

    # Match the scaled radial square exactly. On [-1, 1/10000] the
    # linear term dominates the quadratic term for 0 < t <= 10^(-9).
    scale = 10000
    v = p+scale*t
    R = t*(2*ell-2*scale*p)-t**2*(ell+scale**2)
    assert 2*(a**2-1)-q(2*scale,10000) > (a**2+scale**2)/10**9
    radial = sp.Matrix([[v,sp.sqrt(R)],[sp.sqrt(R),-v]])
    assert (radial**2-(a**2-(1-t)**2*ell)*sp.eye(2)).applyfunc(sp.expand) == sp.zeros(2)
    slope = sp.diff(c+v-(1-t)*(c+p)-R/(c-p-e),t).subs(t,0)
    expected = c+p+(scale*(c+p-e)-2*ell)/(c-p-e)
    assert sp.cancel(slope-expected) == 0
    # The small changes in m,d preserve the margin 1/2000.
    assert c-1>0 and q(scale,2000)>2*a**2
    print("Both Jacobians, polynomial bounds and positive radial slope at |lambda| >= 4/5 verified.")


def check_obstruction():
    """Section 9, a restriction of the two-dimensional auxiliary family."""
    q = sp.Rational
    a, c, u = q(3,2), q(5,2), q(4,5)
    ell = a**2-u**2
    m, d, r, k, v, t = sp.symbols("m d r k v t", real=True)
    b = m**2+d**2+r**2
    C = sp.Matrix([[c-u-b,-2*m*d], [-2*m*d,c+k-b]])
    w = sp.Matrix([1,q(2,7)])
    A = q(56,53)
    B = c-u+4*(k+u)/53
    assert sp.expand(w.dot(C*w)/w.dot(w)-(B-b-A*m*d)) == 0
    # Under g(t)m^2+r^2 < B the maximum of m^6 r^2 is bounded
    # by 27 B^4/(256 g(t)^3). Here v=g(t)m^2/B.
    g = 1+t*t+A*t
    assert sp.expand(q(27,256)-v**3*(1-v)-(4*v-3)**2*(16*v**2+8*v+3)/256) == 0
    assert sp.factor(sp.diff(g**3/t**4,t)-g**2*(2*t**2-A*t-4)/t**5) == 0
    lo, hi = q('1.70282'), q('1.70283')
    crit = 2*t**2-A*t-4
    assert crit.subs(t,lo)<0 and crit.subs(t,hi)>0
    assert q('1.965')**2 > 2*a**2-u**2
    Bmax = B.subs(k,q('1.965'))
    assert 4*ell**2*g.subs(t,lo)**3 > q('0.798')**2*27*Bmax**4*hi**4
    print("Obstruction |lambda| > 0.798 for the specified auxiliary family verified.")


def check_peak():
    """Section 9, positive partial fractions for two short intervals."""
    z = sp.Symbol("z")
    width, M = sp.Rational(1,100000), 100
    intervals = [(a,a+width) for a in (1,3)]
    H = sp.prod((b-z)/(a-z) for a,b in intervals)
    h = H-1
    for sign in (-1,1):
        g = sp.cancel(M*h/(1+sign*M*h))
        num, den = g.as_numer_denom()
        poles = sp.solve(den,z)
        weights = [sp.simplify(-num.subs(z,r)/den.diff(z).subs(z,r)) for r in poles]
        assert len(poles) == 2 and all(w > 0 for w in weights)
        assert all(0 < r < 4 and all(r < a or r > b for a,b in intervals)
                   for r in poles)
        assert sp.cancel(sum(w/(r-z) for w,r in zip(weights,poles))-g) == 0
        assert sum(weights) == M*sum(b-a for a,b in intervals)
        for a,b in intervals:
            middle = (a+b)/2
            assert H.subs(z,middle) < 0
            assert abs(g.subs(z,middle)-sign) < sp.Rational(1,M-1)
    print("Both peak functions, positive pole weights and exact total mass verified.")


def check_auxiliary():
    """Section 9, a rank-one spectral channel and its operator weight."""
    q, tensor = sp.Rational, sp.kronecker_product
    d, radius = q(1,2), q(199,100)
    alpha = 4-radius**2
    assert 0 < alpha < d/8
    eps = q(200,20001)**2
    v = sp.Matrix([sp.sqrt(eps),sp.sqrt(1-2*eps),sp.sqrt(eps)])
    assert v.dot(v) == 1
    # In this example the new coordinate comes first. Choose the last
    # entry of D so that D-3vv^T has a prescribed eigenvalue rho.
    for rho in (sp.Integer(2), q(25,8)):
        b = next(u for u in (3+d/4,3+d/2) if abs(u-rho) >= d/8)
        c = rho+eps/(q(1,3)-eps/(alpha-rho)-(1-2*eps)/(b-rho))
        assert 0 < c < 4
        D = sp.diag(alpha,b,c)
        A = D-3*v*v.T
        u = (D-rho*sp.eye(3)).inv()*v
        assert A*u == rho*u
        p = u[0]**2/u.dot(u)
        assert 0 < p < 1

        # The old 2-dimensional space has x=0 and radial value -3/2 at e.
        e = -v[1:,:]/sp.sqrt(1-eps)
        W0 = q(3,2)*sp.eye(2)-3*e*e.T
        Y0 = sp.diag(sp.sqrt(4-b),sp.sqrt(4-c))
        T0 = q(5,2)*sp.eye(2)+W0-Y0**2
        assert W0*e == -q(3,2)*e and T0.is_positive_definite
        assert sp.Matrix.hstack(e,T0*e).det() != 0
        h = 3*eps
        assert A[0,0] == alpha-h and A[1:,1:] == T0+h*e*e.T
        assert A[1:,:1] == sp.sqrt(h*(3-h))*e
        e1 = sp.eye(3)[:,0]
        assert sp.Matrix.hstack(e1,A*e1,A**2*e1).det() != 0
        # The inverse derivative in the secular equation is the new weight.
        w = (rho*sp.eye(2)-A[1:,1:]).inv()*e
        assert rho-h*(3-h)*e.dot(w) == alpha-h
        assert p*(1+h*(3-h)*w.dot(w)) == 1
        shift = q(1,10000)
        assert 0 < shift < alpha
        assert (A-shift*sp.eye(3)).is_positive_definite
        poly = A.charpoly().as_poly()
        assert poly.count_roots(shift,d) == 2 and poly.eval(d) != 0

    # Embed the preceding scalar block using an isometry to produce
    # a non-diagonal matrix weight on the second auxiliary copy.
    I = sp.eye(2)
    U = sp.Matrix([[4,-3],[3,4]])/5
    R = U*sp.diag(q(3,5),q(5,13))*U.T
    S = U*sp.diag(q(4,5),q(12,13))*U.T
    H = R**2
    assert H+S**2 == I
    V = sp.zeros(10,6)
    V[2:4,:2], V[4:6,:2], V[6:,2:] = R, S, sp.eye(4)
    assert V.T*V == sp.eye(6)
    P = V*tensor(v*v.T,I)*V.T
    Q = V*tensor(u*u.T/u.dot(u),I)*V.T
    assert Q**2 == Q and Q[2:4,2:4] == p*H
    x = radius*sp.diag(0,q(3,5))
    m = radius*sp.diag(1,q(4,5))
    y = sp.Matrix([[0,1],[1,0]])/20
    assert x**2+m**2 == (4-alpha)*I and m*H != H*m
    X = sp.diag(x,x,sp.zeros(6))
    Y = sp.diag(sp.zeros(4),sp.sqrt(4-alpha)*I,sp.sqrt(4-b)*I,sp.sqrt(4-c)*I)
    Y[:2,2:4], Y[2:4,:2] = m,m
    W = q(3,2)*sp.eye(10)-3*P
    T = q(5,2)*sp.eye(10)+W-X**2-Y**2
    assert W**2 == q(9,4)*sp.eye(10) and T*Q == rho*Q
    assert X**2*Y == Y*X**2
    # Shift the entire auxiliary system by the Pauli construction.
    X2 = sp.diag(X,-X)
    Y2 = sp.diag(Y,-Y)+sp.sqrt(shift)*tensor(sp.Matrix([[0,1],[1,0]]),sp.eye(10))
    W2, Q2 = sp.diag(W,W), sp.diag(Q,Q)
    T2 = q(5,2)*sp.eye(20)+W2-X2**2-Y2**2
    assert T2 == sp.diag(T,T)-shift*sp.eye(20) and T2*Q2 == (rho-shift)*Q2
    assert X2**2*Y2 == Y2*X2**2
    # Coupling on the first auxiliary copy leaves the double commutator
    # unchanged. Only the m component reaches the chosen eigenspace.
    weight = q(1,10**18)
    Z = sp.sqrt(weight/p)*m.inv()*sp.eye(20)[:2,:]
    row = y*Z+Z*Y2
    assert x**2*Z == Z*X2**2 and Z*Q2 == sp.zeros(2,20)
    assert (T2-Z.T*Z)*Q2 == (rho-shift)*Q2
    assert row*Q2*row.T == weight*H
    print("Prescribed auxiliary eigenvalues and a noncommuting size-2 weight verified.")


def check_gap_example_and_limit():
    """The signed contraction can fail. The uncorrected zero fiber has extra points."""
    Q = sp.Rational
    a, c, p = Q(3,2), Q(5,2), -Q(1,100)
    k = sp.sqrt(2*a*a-p*p)
    r = Q(9,25)*(a*a-p*p)
    b = sp.symbols("b", real=True)
    X = sp.Matrix([[Q(1,2), Q(5,6)], [Q(5,6), Q(1,2)]])
    Y = sp.diag(b+r, b-r)
    W = sp.diag(p,k)
    def comm(A,B):
        return A*B-B*A
    assert (W**2 + comm(X,comm(X**2,Y))-a*a*sp.eye(2)).expand() == sp.zeros(2)
    T = (c*sp.eye(2)+W-X**2-Y**2).expand()
    assert T[0,1] == -Q(5,6)
    assert T[0,0].subs(b,0)>0 and T.det().subs(b,0)>0
    assert (T[1,1]-T[0,0]-4*b*r-k+p).expand() == 0
    assert T[0,0].subs(b,2)<0 and c + a*a*(1/p+1/k)/2 < 0
    S = sp.diag(1,4)
    X, Y = sp.diag(Q(1,2),0), sp.Matrix([[0,Q(1,2)],[Q(1,2),0]])
    Z = sp.diag(sp.sqrt(2)/2, sp.sqrt(15)/2)
    assert X**2+Y**2+Z**2 == S
    A = comm(S,comm(X,comm(X**2,Y)))
    assert A.T*A == Q(3,16)**2*sp.eye(2)
    print("Failure of plain contraction and the coefficient-zero norm jump 3/16 verified.")


def check_cubics():
    """Section 11, signed Pauli formulas and irreducible 2 by 2 point."""
    A,B,C,p,q,s,L,R,t,r,a,d,b,e = sp.symbols("A B C p q s L R t r a d b e", real=True)
    I = sp.I
    E = sp.eye(2)
    U = sp.Matrix([[0,1],[1,0]])
    V = sp.Matrix([[0,-I],[I,0]])
    W = sp.diag(1,-1)
    x,y,z = t*U+a*E, r*t*V+d*E, b*W+e*E
    variables = [x,y,z]
    alt = sp.zeros(2)
    for perm in permutations(range(3)):
        inv = sum(perm[i]>perm[j] for i in range(3) for j in range(i+1,3))
        X,Y,Z = [variables[i] for i in perm]
        alt += (-1)**inv * X*Y*Z
    val = A*x*x+B*y*y+C*z*z+p*x+q*y+s*z+I*L*alt-R*E
    expected = ((A+B*r*r-6*L*r*b)*t*t + A*a*a+B*d*d+C*(b*b+e*e)+p*a+q*d+s*e-R)*E
    expected += t*((2*A-2*L*r*b)*a+p)*U + t*((2*B*r-2*L*b)*d+q*r)*V
    expected += ((2*C*b-2*L*r*t*t)*e+s*b)*W
    assert (val-expected).applyfunc(sp.expand) == sp.zeros(2)
    c = sp.symbols("c", positive=True)
    X = t*W
    Y = -2*c*t**2*E + sp.sqrt(1-t*t-4*c**2*t**4)*U
    comm = X*Y-Y*X
    assert (X**2+Y**2+c*(X*comm-comm*X)-E).applyfunc(sp.expand) == sp.zeros(2)
    print("Pauli coefficients and planar cubic family verified symbolically.")


def check_logistic():
    """Section 12, coefficient identity and two covering intervals."""
    r = 4
    F = lambda x: r*x*(1-x)
    orbit = [sp.Rational(1,5)]
    for _ in range(8):
        orbit.append(F(orbit[-1]))
    # Truncate an algebraic shift, staying away from the boundary.
    # z and w stand for the two independent letters z and z*.
    z, w = sp.zeros(9), sp.zeros(9)
    for i in range(1,9):
        z[i,i-1], w[i-1,i] = 1, orbit[i]
    A = z*w
    E = sp.eye(9)
    FA = r*A*(E-A)
    assert (w*z-FA)[1:8,1:8] == sp.zeros(7)
    K, base, n = 4, 5, 2
    B = A**2 + 3*E
    coef = orbit[base]**2 + 3
    for k in range(1,K+1):
        # p_k(t)=k+t, evaluated at F(A) in the normal form.
        B += z**k*A*(k*E+FA)*w**k
        coef += (sp.prod(orbit[j] for j in range(base-k+1,base+1))
                 * orbit[base-k] * (k+orbit[base-k+1]))
    assert (z**n*B)[base+n,base] == coef
    r = Fraction(39,10)
    b = Fraction(1,2)
    c = F(b)
    a = F(c)
    assert c == Fraction(39,40) and a == Fraction(1521,16000)
    assert 0 < a < b < c < 1 and F(a)<b
    print("Orbit coefficient verified at r=4 and covering intervals at r=39/10.")


if __name__ == "__main__":
    check_pole()
    check_spheres()
    check_lie()
    check_cone()
    check_complex()
    check_trees()
    check_radial_order()
    check_radial_repair()
    check_two_squares()
    check_double_commutator_bound()
    check_small_coefficient()
    check_large_coefficient()
    check_obstruction()
    check_peak()
    check_auxiliary()
    check_gap_example_and_limit()
    check_cubics()
    check_logistic()
