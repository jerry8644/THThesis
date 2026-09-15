"""Pointwise cubic Hermite error and admissible xi, using 60-digit arithmetic.

Example: python3 calculate_error.py --function gelu --a -1 --b 1 --x 0.75
The integral is a numerical evaluation of an exact mathematical identity.
Agreement of two quadrature orders is evidence, not certified error control.
"""
import argparse
import json
from decimal import Decimal as D

from verify import ONE, ZERO, Phi, phi, hermite, quad


def weighted_fourth(f4, a, b, x, order=48):
    """Compute A(x) without f(x), H(x), or division by a tiny error."""
    h = b-a
    t = (x-a)/h
    # Stable form of rho=24*k/[t^2*(1-t)^2]. Endpoints handled by caller.
    left = lambda s: 4*(s/t)**2*(3*t-(1+2*t)*s)*f4(a+h*s)
    right = lambda s: 4*((1-s)/(1-t))**2*((3-2*t)*s-t)*f4(a+h*s)
    def composite(g, lo, hi):
        # Subdivide long physical intervals for the [-2,5] GELU experiment.
        count = max(1, int(abs((hi-lo)*h))+1)
        cuts = [lo+(hi-lo)*D(i)/count for i in range(count+1)]
        return sum((quad(g, u, v, order) for u, v in zip(cuts, cuts[1:])), ZERO)
    return composite(left, ZERO, t)+composite(right, t, ONE)


def roots_on_monotone_pieces(g, target, cuts):
    """All roots when cuts include every turning point and no constant pieces.

    This is not a general root isolation routine for arbitrary functions.
    The built-in examples have analytically known monotone partitions.
    """
    roots = []
    for lo, hi in zip(cuts, cuts[1:]):
        flo, fhi = g(lo)-target, g(hi)-target
        if flo == 0:
            roots.append(lo)
        if fhi == 0:
            roots.append(hi)
        if flo*fhi >= 0:
            continue
        for _ in range(220):
            mid = (lo+hi)/2
            fm = g(mid)-target
            if fm == 0 or mid == lo or mid == hi:
                lo = hi = mid
                break
            if flo*fm < 0:
                hi = mid
            else:
                lo, flo = mid, fm
        roots.append((lo+hi)/2)
    return sorted(set(roots))


def example(name):
    if name == 'x5':
        return (lambda z: z**5, lambda z: 5*z**4, lambda z: 120*z, [])
    if name == 'x6':
        return (lambda z: z**6, lambda z: 6*z**5, lambda z: 360*z*z, [ZERO])
    if name == 'exp':
        return (lambda z: z.exp(), lambda z: z.exp(), lambda z: z.exp(), [])
    if name == 'gelu':
        return (lambda z: z*Phi(z), lambda z: Phi(z)+z*phi(z),
                lambda z: (-z**4+7*z*z-4)*phi(z),
                [-D(3), -D(2).sqrt(), ZERO, D(2).sqrt(), D(3)])
    raise ValueError('Unknown example')


def calculate(name, a, b, x):
    if not all(z.is_finite() for z in (a, b, x)) or not a < b or not a <= x <= b:
        raise ValueError('Require finite a < b and a <= x <= b')
    # The erf power series used by the reference module is tuned for this range.
    if name == 'gelu' and (a < -5 or b > 5):
        raise ValueError('This GELU numerical implementation supports [-5, 5]')
    f, df, f4, critical = example(name)
    cuts = [a]+[z for z in critical if a < z < b]+[b]
    c = (x-a)**2*(x-b)**2/24
    mu = (2*a+2*b+x)/5
    m4 = max(abs(f4(z)) for z in cuts)
    result = dict(function=name, a=a, b=b, x=x,
                  signed_error_direct=f(x)-hermite(f, df, a, b, x),
                  pointwise_upper_bound=c*m4, approximate_location_mu=mu,
                  approximate_absolute_error=c*abs(f4(mu)))
    if x in (a, b):
        result.update(signed_error_integral=ZERO, absolute_error=ZERO,
                      xi=[], xi_note='Endpoint error is zero; no xi is needed.')
        return result
    avg32 = weighted_fourth(f4, a, b, x, 32)
    avg48 = weighted_fourth(f4, a, b, x, 48)
    roots = [z for z in roots_on_monotone_pieces(f4, avg48, cuts) if a < z < b]
    if not roots:
        raise ArithmeticError('No xi isolated; numerical evaluation needs review')
    signed = c*avg48
    result.update(weighted_fourth_derivative=avg48, signed_error_integral=signed,
                  absolute_error=abs(signed), xi=roots,
                  chosen_xi=next((z for z in roots if z >= 0), roots[0]),
                  quadrature_32_vs_48_difference=abs(c*(avg32-avg48)),
                  direct_vs_integral_difference=abs(result['signed_error_direct']-signed),
                  max_xi_equation_residual=max(abs(f4(z)-avg48) for z in roots),
                  numerical_note='Numerical evaluations, not certified enclosures.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--function', choices=['x5', 'x6', 'exp', 'gelu'], required=True)
    parser.add_argument('--a', type=D, required=True)
    parser.add_argument('--b', type=D, required=True)
    parser.add_argument('--x', type=D, required=True)
    args = parser.parse_args()
    try:
        result = calculate(args.function, args.a, args.b, args.x)
    except (ValueError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, default=str, indent=2))


if __name__ == '__main__':
    main()
