"""Reproduce pointwise cubic Hermite errors; Python standard library only.

Run: python3 verify.py
Writes data.csv and verification.json alongside this script.
Decimal arithmetic: 60 significant digits. Quadrature: split at x, 32/48
point Gauss-Legendre; agreement is numerical evidence, not a certified bound.
"""
from decimal import Decimal as D, getcontext
from pathlib import Path
import csv
import json
import math

getcontext().prec = 60
ZERO, ONE, TWO = D(0), D(1), D(2)
PI = D('3.141592653589793238462643383279502884197169399375105820974944592307816406286')
SQRT2 = TWO.sqrt()
NORM = (TWO * PI).sqrt()


def erf(z):
    term = z
    total = z
    for n in range(1, 500):
        term *= -z*z / D(n)
        updated = total + term / D(2*n+1)
        if updated == total:
            return TWO * total / PI.sqrt()
        total = updated
    raise ArithmeticError('erf series did not converge')


def phi(x):
    return (-x*x/TWO).exp() / NORM


def Phi(x):
    return (ONE + erf(x/SQRT2))/TWO


def hermite(f, df, a, b, x):
    h = b-a
    t = (x-a)/h
    return ((2*t**3-3*t**2+1)*f(a)
            + (t**3-2*t**2+t)*h*df(a)
            + (-2*t**3+3*t**2)*f(b)
            + (t**3-t**2)*h*df(b))


def kernel(t, s):
    if s <= t:
        return s*s*(1-t)**2*(3*t-(1+2*t)*s)/6
    return t*t*(1-s)**2*((3-2*t)*s-t)/6


def legendre(n, x):
    prev, current = ONE, x
    for k in range(2, n+1):
        prev, current = current, ((2*k-1)*x*current-(k-1)*prev)/k
    return current, D(n)*(x*current-prev)/(x*x-1)


def gauss_rule(n):
    result = []
    for k in range(1, n+1):
        z = D(str(math.cos(math.pi*(k-.25)/(n+.5))))
        for _ in range(30):
            p, dp = legendre(n, z)
            updated = z-p/dp
            if abs(updated-z) < D('1e-57'):
                z = updated
                break
            z = updated
        else:
            raise ArithmeticError('Legendre root did not converge')
        _, dp = legendre(n, z)
        result.append((z, TWO/((1-z*z)*dp*dp)))
    return result


RULES = {n: gauss_rule(n) for n in (32, 48)}


def quad(g, a, b, n=48):
    if a == b:
        return ZERO
    mid, half = (a+b)/TWO, (b-a)/TWO
    return half*sum((w*g(mid+half*z) for z, w in RULES[n]), ZERO)


def integral(f4, a, b, x, n=48):
    h, t = b-a, (x-a)/(b-a)
    g = lambda s: kernel(t, s)*f4(a+h*s)
    return h**4*(quad(g, ZERO, t, n)+quad(g, t, ONE, n))


CASES = [
    ('x^4', lambda x: x**4, lambda x: 4*x**3, lambda x: D(24), ZERO, ONE, D(24)),
    ('x^5', lambda x: x**5, lambda x: 5*x**4, lambda x: 120*x, ZERO, ONE, D(120)),
    ('exp', lambda x: x.exp(), lambda x: x.exp(), lambda x: x.exp(), ZERO, ONE, ONE.exp()),
    ('GELU_erf', lambda x: x*Phi(x), lambda x: Phi(x)+x*phi(x),
     lambda x: (-x**4+7*x*x-4)*phi(x), -ONE, ONE, D(4)/NORM),
]


def main():
    rows = []
    max_integral_difference = ZERO
    max_rule_difference = ZERO
    max_mass_difference = ZERO
    max_moment_difference = ZERO
    violations = 0
    for name, f, df, f4, a, b, m4 in CASES:
        for t in map(D, ['0', '.1', '.125', '.25', '.375', '.5', '.625', '.75', '.875', '.9', '1']):
            x = a+(b-a)*t
            actual = f(x)-hermite(f, df, a, b, x)
            c = (x-a)**2*(x-b)**2/24
            i32, i48 = (integral(f4, a, b, x, n) for n in (32, 48))
            bound = m4*c
            local = f4(x)*c
            mu = (2*a+2*b+x)/5
            mean_estimate = f4(mu)*c
            max_integral_difference = max(max_integral_difference, abs(actual-i48))
            max_rule_difference = max(max_rule_difference, abs(i32-i48))
            violations += abs(actual) > bound+D('1e-55')
            rows.append(dict(function=name, a=str(a), b=str(b), x=str(x),
                             signed_error=str(actual), absolute_error=str(abs(actual)),
                             kernel_integral=str(i48), pointwise_bound=str(bound),
                             naive_abs_estimate=str(abs(local)), mean_abs_estimate=str(abs(mean_estimate))))
    for t in map(D, ['.01', '.1', '.25', '.5', '.75', '.9', '.99']):
        def moment(power):
            g = lambda s: kernel(t, s)*s**power
            return quad(g, ZERO, t)+quad(g, t, ONE)
        mass = t*t*(1-t)**2/24
        mean = (2+t)/5
        variance = (3-2*t+2*t*t)/75
        max_mass_difference = max(max_mass_difference, abs(moment(0)-mass))
        max_moment_difference = max(max_moment_difference,
            abs(moment(1)/mass-mean), abs(moment(2)/mass-mean*mean-variance))
    # Dense point checks are evidence; analytic M4 establishes the continuum bound.
    grid_violations = 0
    for name, f, df, f4, a, b, m4 in CASES:
        for k in range(1001):
            x = a+(b-a)*D(k)/1000
            error = abs(f(x)-hermite(f, df, a, b, x))
            bound = m4*(x-a)**2*(x-b)**2/24
            grid_violations += error > bound+D('1e-55')
    # Check a non-unit interval explicitly to expose missing powers of h.
    a, b, x = D('-0.3'), D('1.4'), D('0.12')
    exp = lambda u: u.exp()
    scale_difference = abs(exp(x)-hermite(exp, exp, a, b, x)-integral(exp, a, b, x))
    # Sixth-degree example: mean evaluation has exactly the stated variance correction.
    x = D('.25')
    c, mu = x*x*(1-x)**2/24, (2+x)/5
    variance = (3-2*x+2*x*x)/75
    f6, df6 = lambda u: u**6, lambda u: 6*u**5
    e6 = f6(x)-hermite(f6, df6, ZERO, ONE, x)
    sixth_identity_difference = abs(e6-c*360*mu*mu-c*360*variance)
    summary = dict(precision_digits=60, tabulated_points=len(rows),
        dense_grid_points=4004, bound_violations=violations+grid_violations,
        max_direct_vs_integral_difference=str(max_integral_difference),
        max_32_vs_48_node_difference=str(max_rule_difference),
        max_kernel_mass_difference=str(max_mass_difference),
        max_normalized_moment_difference=str(max_moment_difference),
        nonunit_interval_difference=str(scale_difference),
        sixth_degree_identity_difference=str(sixth_identity_difference),
        note='Decimal quadrature agreement is numerical evidence, not a rigorous quadrature error bound.')
    assert violations+grid_violations == 0
    assert max(max_integral_difference, max_rule_difference, max_mass_difference,
               max_moment_difference, scale_difference, sixth_identity_difference) < D('1e-45')
    folder = Path(__file__).resolve().parent
    with (folder/'data.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder/'verification.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))
    for row in rows:
        if row['function'] in ('x^5', 'GELU_erf'):
            print(row['function'], row['x'], *(f'{D(row[key]):.12g}' for key in
                  ('absolute_error','pointwise_bound','naive_abs_estimate','mean_abs_estimate')))


if __name__ == '__main__':
    main()
