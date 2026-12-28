"""Ten small unit operations with answers, to check a process simulator."""
import csv
import math

import numpy as np

import pr

R = pr.R


def bisect(f, lo, hi):
    flo = f(lo)
    for _ in range(200):
        mid = (lo + hi) / 2
        if (f(mid) > 0) == (flo > 0):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def antoine(name, t):
    """Vapour pressure in Pa, t in degC."""
    a, b, c = {"benzene": (6.90565, 1211.033, 220.790),
               "toluene": (6.95464, 1344.800, 219.482)}[name]
    return 10 ** (a - b / (t + c)) * 101325 / 760


def rachford_rice(z, K):
    z, K = np.asarray(z), np.asarray(K)
    if z @ K <= 1 or z @ (1 / K) <= 1:
        raise ValueError("only one phase at these conditions")
    v = bisect(lambda v: float(np.sum(z * (K - 1) / (1 + v * (K - 1)))), 0, 1)
    x = z / (1 + v * (K - 1))
    return v, x, K * x


def flash_raoult(z, t, P):
    return rachford_rice(z, [antoine(n, t) / P for n in ("benzene", "toluene")])


def flash_pr(z, t, P):
    names, T = ("benzene", "toluene"), t + 273.15
    K = np.array([antoine(n, t) / P for n in names])
    for _ in range(500):
        v, x, y = rachford_rice(z, K)
        new = np.exp(pr.ln_phi(names, x / x.sum(), T, P, "liquid")
                     - pr.ln_phi(names, y / y.sum(), T, P, "vapour"))
        if np.max(np.abs(new / K - 1)) < 1e-12:
            break
        K = new
    return v, x, y


def cp_methane(T):
    return R * (1.702 + 9.081e-3 * T - 2.164e-6 * T**2)


def h_ideal(T):
    return R * (1.702 * T + 9.081e-3 * T**2 / 2 - 2.164e-6 * T**3 / 3)


def s_ideal(T, P):
    return R * (1.702 * math.log(T) + 9.081e-3 * T - 2.164e-6 * T**2 / 2 - math.log(P))


def compressor(T1, P1, P2, eff, real):
    """Outlet temperature (K) and work (J/mol) for methane."""
    def h(T, P):
        return h_ideal(T) + (pr.gas("methane", T, P)[1] if real else 0)

    def s(T, P):
        return s_ideal(T, P) + (pr.gas("methane", T, P)[2] if real else 0)

    T2s = bisect(lambda T: s(T, P2) - s(T1, P1), T1, 3 * T1)
    work = (h(T2s, P2) - h(T1, P1)) / eff
    return bisect(lambda T: h(T, P2) - h(T1, P1) - work, T1, 3 * T1), work


def colebrook(re, rel):
    f = 0.02
    for _ in range(100):
        f = (-2 * math.log10(rel / 3.7 + 2.51 / (re * math.sqrt(f)))) ** -2
    return f


def mccabe_thiele(alpha, xd, xb, zf, reflux):
    """Equilibrium steps from the top, saturated liquid feed on its best stage.

    Returns the number of steps, the last one as a fraction, reboiler included.
    """
    yq = reflux / (reflux + 1) * zf + xd / (reflux + 1)
    slope = (yq - xb) / (zf - xb)
    x_old, y, steps = xd, xd, 0
    while True:
        x = y / (alpha - (alpha - 1) * y)
        if x <= xb:
            return steps + (x_old - xb) / (x_old - x)
        steps += 1
        y = reflux / (reflux + 1) * x + xd / (reflux + 1) if x > zf else xb + slope * (x - xb)
        x_old = x


def checks():
    rows = []

    def add(number, unit_op, quantity, unit, value):
        rows.append((number, unit_op, quantity, unit, float(value)))

    # 1 vapour pressure
    add(1, "propane, saturated at 25 degC", "vapour pressure, Peng-Robinson", "bar",
        pr.vapour_pressure("propane", 298.15) / 1e5)

    # 2 gas density
    M, T, P = 0.0160425, 298.15, 100e5
    add(2, "methane at 25 degC and 100 bar", "density, ideal gas", "kg/m3", P * M / (R * T))
    add(2, "methane at 25 degC and 100 bar", "density, Peng-Robinson", "kg/m3",
        P * M / (R * T * pr.gas("methane", T, P)[0]))

    # 3 flash
    for label, flash in (("Raoult", flash_raoult), ("Peng-Robinson", flash_pr)):
        v, x, y = flash([0.5, 0.5], 95.0, 101325)
        add(3, "flash of benzene and toluene, 50/50, 95 degC, 1 atm", f"vapour fraction, {label}", "-", v)
        add(3, "flash of benzene and toluene, 50/50, 95 degC, 1 atm", f"benzene in the vapour, {label}", "-", y[0])

    # 4 pump
    add(4, "pump, 10 kg/s of water from 1 to 50 bar, efficiency 75 %", "power", "kW",
        10 / 1000 * 49e5 / 0.75 / 1000)

    # 5 compressor
    for label, real in (("ideal gas", False), ("Peng-Robinson", True)):
        T2, w = compressor(298.15, 10e5, 30e5, 0.75, real)
        add(5, "compressor, 1 kg/s of methane from 25 degC, 10 to 30 bar, 75 % isentropic",
            f"outlet temperature, {label}", "degC", T2 - 273.15)
        add(5, "compressor, 1 kg/s of methane from 25 degC, 10 to 30 bar, 75 % isentropic",
            f"power, {label}", "kW", w / M / 1000)

    # 6 heat exchanger
    q = 2 * 2200 * (150 - 90)
    tc = 20 + q / (3 * 4180)
    for label, d1, d2 in (("counter-current", 150 - tc, 90 - 20), ("co-current", 150 - 20, 90 - tc)):
        add(6, "exchanger, oil 2 kg/s from 150 to 90 degC, water 3 kg/s from 20 degC",
            f"UA, {label}", "kW/K", q / ((d1 - d2) / math.log(d1 / d2)) / 1000)
    add(6, "exchanger, oil 2 kg/s from 150 to 90 degC, water 3 kg/s from 20 degC",
        "water outlet temperature", "degC", tc)

    # 7 distillation, constant relative volatility
    alpha, xd, xb, zf = 2.5, 0.95, 0.05, 0.5
    col = "column, relative volatility 2.5, feed 50 % saturated liquid, products 95 % and 5 %"
    y_eq = alpha * zf / (1 + (alpha - 1) * zf)
    rmin = (xd - y_eq) / (y_eq - zf)
    add(7, col, "fewest equilibrium stages (total reflux)", "-",
        math.log(xd / (1 - xd) * (1 - xb) / xb) / math.log(alpha))
    add(7, col, "smallest reflux ratio", "-", rmin)
    add(7, col, "equilibrium stages at 1.5 times that reflux, reboiler included", "-",
        mccabe_thiele(alpha, xd, xb, zf, 1.5 * rmin))

    # 8 reactors
    k, flow, X = 0.005, 0.002, 0.9
    add(8, "first-order reaction, k = 0.005 1/s, 2 L/s, 90 % conversion", "stirred tank volume", "m3",
        flow * X / (k * (1 - X)))
    add(8, "first-order reaction, k = 0.005 1/s, 2 L/s, 90 % conversion", "tubular reactor volume", "m3",
        flow / k * math.log(1 / (1 - X)))

    # 9 recycle with purge: N2 + 3 H2 -> 2 NH3, all ammonia condensed
    feed, inert, per_pass, limit = 100.0, 0.01, 0.20, 0.10
    # purge has the loop gas composition; inert balance fixes the purge
    purge = feed * inert / limit
    reactants_gone = feed * (1 - inert) - purge * (1 - limit)
    reactor_reactants = reactants_gone / per_pass
    recycle = reactor_reactants - feed * (1 - inert)
    recycle_total = recycle / (1 - limit)
    loop = "ammonia loop, 100 kmol/h feed with 1 % inert, 20 % per pass, 10 % inert in the purge"
    add(9, loop, "purge", "kmol/h", purge)
    add(9, loop, "ammonia made", "kmol/h", reactants_gone / 2)
    add(9, loop, "recycle", "kmol/h", recycle_total)

    # 10 pipe
    d, L, rho, mu, rough, flow = 0.1, 100.0, 998.2, 1.002e-3, 4.5e-5, 0.015
    v = flow / (math.pi * d**2 / 4)
    f = colebrook(rho * v * d / mu, rough / d)
    add(10, "pipe, 15 L/s of water at 20 degC, 100 m, inner diameter 100 mm, roughness 0.045 mm",
        "friction factor (Darcy)", "-", f)
    add(10, "pipe, 15 L/s of water at 20 degC, 100 m, inner diameter 100 mm, roughness 0.045 mm",
        "pressure drop", "bar", f * L / d * rho * v**2 / 2 / 1e5)
    return rows


if __name__ == "__main__":
    rows = checks()
    with open("checks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["check", "case", "quantity", "unit", "value"])
        w.writerows([*r[:4], f"{r[4]:.4g}"] for r in rows)
    for r in rows:
        print(f"{r[0]:<3}{r[2]:66}{r[4]:>10.4g} {r[3]}")
