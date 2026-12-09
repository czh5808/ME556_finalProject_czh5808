"""Turning constraint in the body-frame plane [v; a_n], built with ZonoOpt.

Python/ZonoOpt port of get_turningConstraint_HZ_2D.m. Dimension indices are
0-based.

    v   = ||[xiDot; etaDot]||                         (speed)
    a_n = (xiDot*etaDDot - etaDot*xiDDot)/v           (signed lateral accel.)

Section 1 builds the set directly in [v; a_n].
Section 2 builds the 4-D component set, then maps it through a 2-norm GoF
(v = sqrt(xiDot^2 + etaDot^2)) and a_n = num/v to get the same plane.

Since atan is monotone and v^2, v^3 >= 0, the steering limit is applied as a
linear constraint with k = tan(delta_max)/L:
    |a_n| <= k*v^2   (2-D)        |num| <= k*v^3   (4-D, num = v*a_n)
"""
import numpy as np
import zonoopt as zono
from main.sim.zonoopt_gof import (interval, zono1d, rmat, append_rows, linear_leq,
                         make_bilinear_gof, square_gof, make_power_gof, make_ratio_gof)

tol = 0.2
L = 0.324                                   # wheelbase
delta_max = np.deg2rad(35)                  # steering limit

v_component_bounds = [-2, 2]
a_component_bounds = [-2, 2]
v_max = np.linalg.norm(max(map(abs, v_component_bounds)) * np.ones(2))   # 2*sqrt(2)
a_max = np.linalg.norm(max(map(abs, a_component_bounds)) * np.ones(2))   # 2*sqrt(2)

k = np.tan(delta_max) / L                   # curvature limit

# %% Section 1: direct 2-D body-frame set [v; a_n]
D0_2D = zono.cartesian_product(interval(0, v_max), interval(-a_max, a_max))   # 0: v, 1: a_n

v2 = make_power_gof([0, v_max], 2, tol)
Psi1 = zono.intersection(zono.cartesian_product(D0_2D, zono1d(v_max ** 2 / 2, v_max ** 2 / 2)), v2,
                         rmat(3, [{0: 1}, {2: 1}]))               # 2: v^2

# |a_n| <= k*v^2, project to [v; a_n]
valid_ops_2D = linear_leq(Psi1, dims=[1, 2], H=[[1, -k],          #  a_n - k v^2 <= 0
                                                [-1, -k]])        # -a_n - k v^2 <= 0
valid_ops_2D = zono.project_onto_dims(valid_ops_2D, [0, 1])

# %% Section 2: 4-D component set, mapped to [v; a_n]
D0 = zono.cartesian_product(interval(*v_component_bounds), interval(*v_component_bounds))
D0 = zono.cartesian_product(D0, interval(*a_component_bounds))
D0 = zono.cartesian_product(D0, interval(*a_component_bounds))   # 0-3: xiD etaD xiDD etaDD

etaDDot_xiDot = make_bilinear_gof(v_component_bounds, a_component_bounds, tol)
xiDDot_etaDot = make_bilinear_gof(a_component_bounds, v_component_bounds, tol)
sq = square_gof(v_component_bounds, tol)                          # [x; x^2]

Phi1 = zono.intersection(zono.cartesian_product(D0, zono1d(4, 0)), etaDDot_xiDot,
                         rmat(5, [{0: 1}, {3: 1}, {4: 1}]))       # 4: etaDD*xiD
Phi2 = zono.intersection(zono.cartesian_product(Phi1, zono1d(4, 0)), xiDDot_etaDot,
                         rmat(6, [{2: 1}, {1: 1}, {5: 1}]))       # 5: xiDD*etaD
Phi3 = zono.intersection(zono.cartesian_product(Phi2, zono1d(2, 2)), sq,
                         rmat(7, [{0: 1}, {6: 1}]))               # 6: xiD^2
Phi4 = zono.intersection(zono.cartesian_product(Phi3, zono1d(2, 2)), sq,
                         rmat(8, [{1: 1}, {7: 1}]))               # 7: etaD^2
Phi5 = append_rows(Phi4, [{6: 1, 7: 1}])                          # 8: v^2

den = make_power_gof([0, 8], 3 / 2, tol)
Phi6 = zono.intersection(zono.cartesian_product(Phi5, zono1d(8 ** 1.5 / 2, 8 ** 1.5 / 2)), den,
                         rmat(10, [{8: 1}, {9: 1}]))              # 9: v^3
Phi7 = append_rows(Phi6, [{4: 1, 5: -1}])                         # 10: num = v*a_n

# Steering limit |num| <= k*v^3, kept in the lifted space so v^2 and num are still available
i_v2, i_v3, i_num = 8, 9, 10
Phi10 = linear_leq(Phi7, dims=[i_v3, i_num], H=[[-k, 1], [-k, -1]])

# 2-norm GoF: v = sqrt(xiD^2 + etaD^2) = sqrt(dim 8)
normGoF = make_power_gof([0, v_max ** 2], 1 / 2, tol)             # [v^2; v]
n10 = Phi10.get_n()
Phi11 = zono.intersection(zono.cartesian_product(Phi10, zono1d(v_max / 2, v_max / 2)), normGoF,
                          rmat(n10 + 1, [{i_v2: 1}, {n10: 1}]))   # 11: v
i_v = Phi11.get_n() - 1

# a_n = num / v   (|a_n| <= ||a|| <= a_max, so the slack is clipped there)
eps_v = 0.1                                                       # v >= 0.1
anGoF = make_ratio_gof([-8, 8], [0, v_max], tol, eps_v)           # [num; v; num/v]
n11 = Phi11.get_n()
Phi12 = zono.intersection(zono.cartesian_product(Phi11, zono1d(a_max + tol, 0)), anGoF,
                          rmat(n11 + 1, [{i_num: 1}, {i_v: 1}, {n11: 1}]))   # 12: a_n
i_an = Phi12.get_n() - 1

valid_ops_4D_mapped = zono.project_onto_dims(Phi12, [i_v, i_an])


def plot_results():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    zono.plot(valid_ops_2D, ax=ax, color='b', alpha=0.3)
    zono.plot(valid_ops_4D_mapped, ax=ax, color='r', alpha=0.3)
    vv = np.linspace(0, v_max, 200)
    an_lim = np.minimum(np.tan(delta_max) * vv ** 2 / L, a_max)
    ax.plot(vv, an_lim, 'k--', linewidth=1.5, label='Exact boundary')
    ax.plot(vv, -an_lim, 'k--', linewidth=1.5)
    ax.fill([], [], color='b', alpha=0.3, label='Direct 2-D')
    ax.fill([], [], color='r', alpha=0.3, label='4-D mapped')
    ax.set_xlabel(r'$v$ [m/s]')
    ax.set_ylabel(r'$a_n$ [m/s$^2$]')
    ax.set_title(r'Valid operating set: $|\tan^{-1}(L a_n / v^2)| \leq \delta_{max}$')
    ax.legend(loc='upper left')
    plt.show()


if __name__ == "__main__":
    print(f"valid_ops_2D:        nGb={valid_ops_2D.get_nGb()}, nC={valid_ops_2D.get_nC()}")
    print(f"valid_ops_4D_mapped: nGb={valid_ops_4D_mapped.get_nGb()}, nC={valid_ops_4D_mapped.get_nC()}")
    plot_results()
