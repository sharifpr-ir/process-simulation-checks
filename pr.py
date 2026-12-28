"""Peng-Robinson equation of state, enough for the checks. SI units, moles."""
import numpy as np

R = 8.314462618

# critical temperature (K), critical pressure (Pa), acentric factor
FLUIDS = {
    "methane": (190.56, 45.99e5, 0.0115),
    "propane": (369.83, 42.48e5, 0.1523),
    "benzene": (562.05, 48.95e5, 0.2103),
    "toluene": (591.75, 41.08e5, 0.2640),
}
S2 = 2 ** 0.5


def pure(name, T):
    """a(T), da/dT and b of a pure fluid."""
    Tc, Pc, w = FLUIDS[name]
    m = 0.37464 + 1.54226 * w - 0.26992 * w**2
    ac = 0.45724 * (R * Tc) ** 2 / Pc
    root = 1 + m * (1 - (T / Tc) ** 0.5)
    return ac * root**2, -ac * m * root / (T * Tc) ** 0.5, 0.07780 * R * Tc / Pc


def z_roots(A, B):
    r = np.roots([1, B - 1, A - 3 * B**2 - 2 * B, -(A * B - B**2 - B**3)])
    r = sorted(x.real for x in r if abs(x.imag) < 1e-9 and x.real > B)
    return r[0], r[-1]


def ln_phi(names, x, T, P, phase):
    """ln of the fugacity coefficients, kij = 0. phase is 'liquid' or 'vapour'."""
    a, _, b = np.array([pure(n, T) for n in names]).T
    x = np.asarray(x, float)
    sq = np.sqrt(a)
    am, bm = (x @ sq) ** 2, x @ b
    A, B = am * P / (R * T) ** 2, bm * P / (R * T)
    Z = z_roots(A, B)[0 if phase == "liquid" else 1]
    log = np.log((Z + (1 + S2) * B) / (Z + (1 - S2) * B))
    return (b / bm * (Z - 1) - np.log(Z - B)
            - A / (2 * S2 * B) * (2 * sq * (x @ sq) / am - b / bm) * log)


def vapour_pressure(name, T):
    Tc, Pc, w = FLUIDS[name]
    P = Pc * 10 ** (7 / 3 * (1 + w) * (1 - Tc / T))
    for _ in range(200):
        d = (ln_phi([name], [1], T, P, "liquid") - ln_phi([name], [1], T, P, "vapour"))[0]
        P *= np.exp(d)
        if abs(d) < 1e-12:
            return P
    raise RuntimeError("no convergence")


def gas(name, T, P):
    """Z, enthalpy departure (J/mol) and entropy departure (J/(mol K)) of the gas."""
    a, da, b = pure(name, T)
    A, B = a * P / (R * T) ** 2, b * P / (R * T)
    Z = z_roots(A, B)[1]
    log = np.log((Z + (1 + S2) * B) / (Z + (1 - S2) * B)) / (2 * S2 * b)
    return Z, R * T * (Z - 1) + (T * da - a) * log, R * np.log(Z - B) + da * log
