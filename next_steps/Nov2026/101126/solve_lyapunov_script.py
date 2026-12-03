import sympy as sp

d1, d2, w = sp.symbols('d1 d2 w', positive=True)
s11, s12, s22 = sp.symbols('s11 s12 s22')

M = sp.Matrix([[-d1, 0], [w, -d2]])
C = sp.eye(2) * 2
S = sp.Matrix([[s11, s12], [s12, s22]])

eqs = M * S + S * M.T + C
sol = sp.solve([eqs[0, 0], eqs[0, 1], eqs[1, 1]], [s11, s12, s22])

Sigma = S.subs(sol).applyfunc(sp.factor)
for name, e in zip(['s11', 's12', 's22'], [Sigma[0, 0], Sigma[0, 1], Sigma[1, 1]]):
    print(name, '=', e)