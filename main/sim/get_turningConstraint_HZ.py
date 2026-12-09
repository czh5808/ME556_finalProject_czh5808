"""Turning constraint on [xiDot; etaDot; xiDDot; etaDDot] as a hybrid zonotope.

Python/ZonoOpt port of get_turningConstraint_HZ.m. Dimension indices are
0-based. The steering limit |atan(L*num/v^3)| <= delta_max is applied as
|num| <= k*v^3 with k = tan(delta_max)/L, num = xiD*etaDD - etaD*xiDD.
"""
import numpy as np
import zonoopt as zono
from main.sim.zonoopt_gof import (interval, zono1d, rmat, append_rows, linear_leq,
                         make_bilinear_gof, square_gof, make_power_gof)

L = 0.324
tol = 0.2
delta_max = np.deg2rad(35)
v_component_bounds = [-2, 2]
a_component_bounds = [-2, 2]

# Build domain                                                    # 0-3: xiD etaD xiDD etaDD
D0 = zono.cartesian_product(interval(*v_component_bounds), interval(*v_component_bounds))
D0 = zono.cartesian_product(D0, interval(*a_component_bounds))
D0 = zono.cartesian_product(D0, interval(*a_component_bounds))

# Build bilinear terms (cross products) and squares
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
Phi7 = append_rows(Phi6, [{4: 1, 5: -1}])                         # 10: num

# |atan(L*num/v^3)| <= delta_max  <=>  |num| <= k*v^3  (atan monotone, v^3 >= 0)
k = np.tan(delta_max) / L
valid_ops = linear_leq(Phi7, dims=[9, 10], H=[[-k, 1],             #  num - k v^3 <= 0
                                              [-k, -1]])           # -num - k v^3 <= 0
valid_ops = zono.project_onto_dims(valid_ops, [0, 1, 2, 3])

if __name__ == "__main__":
    print(f"valid_ops: n={valid_ops.get_n()}, nGc={valid_ops.get_nGc()}, "
          f"nGb={valid_ops.get_nGb()}, nC={valid_ops.get_nC()}")
