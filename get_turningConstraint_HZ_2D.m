clc;
% Turning constraint in the body-frame plane [v; a_n]
%   v   = ||[xiDot; etaDot]||                         (speed)
%   a_n = (xiDot*etaDDot - etaDot*xiDDot)/v           (signed lateral accel.)
%
% For v > 0, (xiDot, etaDot, xiDDot, etaDDot) <-> (v, psi, a_t, a_n) is a
% bijection and kappa = a_n/v^2 depends only on (v, a_n). The steering limit
%   |atan(L*a_n/v^2)| <= delta_max
% is therefore exactly a 2-D set in [v; a_n] (psi and a_t unconstrained).
%
% Section 1 builds that set directly in [v; a_n].
% Section 2 builds the 4-D component set, then maps it through a 2-norm GoF
% (v = sqrt(xiDot^2 + etaDot^2)) and a_n = num/v to get the same plane.
% The two should be close but not identical: the component box [-2,2]^4
% limits which (v, a_n) pairs are reachable, and the two chains accumulate
% PWL error differently.
%
% Since atan is monotone and v^2, v^3 >= 0, the steering limit is applied as
% a linear constraint with k = tan(delta_max)/L:
%   |a_n| <= k*v^2   (2-D)        |num| <= k*v^3   (4-D, num = v*a_n)
% so no ratio or atan GoFs (and no low-speed exclusion) are needed.

tol = 0.2;
L = 0.324;                              % wheelbase (set to vehicle value)
delta_max = 35*pi/180;              % steering limit

v_component_bounds = [-2 2];
a_component_bounds = [-2 2];
v_max = norm(max(abs(v_component_bounds))*[1 1]);   % 2*sqrt(2)
a_max = norm(max(abs(a_component_bounds))*[1 1]);   % |a_n| <= ||a|| <= 2*sqrt(2)

k = tan(delta_max)/L;               % curvature limit

%% Section 1: direct 2-D body-frame set [v; a_n]
% Domain [v; a_n]
D0_2D = cartProd(interval2hybZono([0 v_max]), interval2hybZono([-a_max a_max]));

% v^2  -> [v; a_n; v^2]
v2 = make_power_GoF([0 v_max], 2, tol);
Psi1 = and(cartProd(D0_2D, zono(v_max^2/2, v_max^2/2)), v2, [1 0 0; 0 0 1]);

% |a_n| <= k*v^2, project to [v; a_n]
M2 = a_max + k*v_max^2;             % bound on |a_n| + k*v^2
valid_ops_2D = [eye(2) zeros(2, Psi1.n-2)]*and(Psi1, zono(M2/2*eye(2), -M2/2*ones(2,1)), ...
    [0 1 -k; 0 -1 -k])

%% Section 2: 4-D component set, mapped to [v; a_n]
% (same chain as get_turningConstraint_HZ, with the v^3 slack widened to
%  [0, 8^1.5]; the original zono(4,4) = [0, 8] clips v^3 and drops v > 2)
D0 = cartProd(interval2hybZono(v_component_bounds), ...
    interval2hybZono(v_component_bounds), ...
    interval2hybZono(a_component_bounds), ...
    interval2hybZono(a_component_bounds));                 % 1-4: xiD etaD xiDD etaDD

etaDDot_xiDot = make_bilinear_GoF(v_component_bounds, a_component_bounds, tol);
xiDDot_etaDot = make_bilinear_GoF(a_component_bounds, v_component_bounds, tol);
sq = sym2HZ(sym('x')^2, v_component_bounds, tol);                                                         % [x; x^2]

Phi1 = and(cartProd(D0,   zono(4,0)), etaDDot_xiDot, [1 0 0 0 0;0 0 0 1 0;0 0 0 0 1]);                       % 5: etaDD*xiD
Phi2 = and(cartProd(Phi1, zono(4,0)), xiDDot_etaDot, [0 0 1 0 0 0;0 1 0 0 0 0;0 0 0 0 0 1]);                 % 6: xiDD*etaD
Phi3 = and(cartProd(Phi2, zono(2,2)), sq, [1 zeros(1,6); zeros(1,6) 1]);                                    % 7: xiD^2
Phi4 = and(cartProd(Phi3, zono(2,2)), sq, [0 1 zeros(1,6); zeros(1,7) 1]);                                  % 8: etaD^2
Phi5 = [eye(Phi4.n); zeros(1,Phi4.n-2) 1 1]*Phi4;                                                          % 9: v^2

den = make_power_GoF([0 8], 3/2, tol);
Phi6 = and(cartProd(Phi5, zono(8^1.5/2, 8^1.5/2)), den, [zeros(1,8) 1 0; zeros(1,9) 1]);                    % 10: v^3
Phi7 = [eye(Phi6.n); zeros(1,4) 1 -1 zeros(1,4)]*Phi6;                                                     % 11: num = v*a_n

% Steering limit |num| <= k*v^3, kept in the lifted space so v^2 and num are still available
M4 = 8 + k*8^1.5;                                                                                          % bound on |num| + k*v^3
Phi10 = and(Phi7, zono(M4/2*eye(2), -M4/2*ones(2,1)), [zeros(2,9) [-k 1; -k -1]]);

% 2-norm GoF: v = sqrt(xiD^2 + etaD^2) = sqrt(dim 9)
i_v2 = 9;  i_num = 11;
normGoF = make_power_GoF([0 v_max^2], 1/2, tol);                                % [v^2; v]
Phi11 = and(cartProd(Phi10, zono(v_max/2, v_max/2)), normGoF, ...
    [zeros(1,i_v2-1) 1 zeros(1,Phi10.n-i_v2) 0; zeros(1,Phi10.n) 1]);          % 14: v
i_v = Phi11.n;

% a_n = num / v   (|a_n| <= ||a|| <= a_max, so the slack is clipped there)
eps_v = 0.1;                                                                    % v >= 0.1 (4-D chain already needs v >= 0.215)
anGoF = make_ratio_GoF([-8 8], [0 v_max], tol, eps_v);                          % [num; v; num/v]
Phi12 = and(cartProd(Phi11, zono(a_max + tol, 0)), anGoF, ...
    [zeros(1,i_num-1) 1 zeros(1,Phi11.n-i_num) 0;
     zeros(1,i_v-1)   1 0;
     zeros(1,Phi11.n) 1]);                                                      % 15: a_n
i_an = Phi12.n;

valid_ops_4D_mapped = [zeros(1,i_v-1) 1 0; zeros(1,i_an-1) 1]*Phi12

%% Plot
figure; hold on;
[~,~,h2D] = plot(valid_ops_2D, 'b', 0.3);
[~,~,h4D] = plot(valid_ops_4D_mapped, 'r', 0.3);
vv = linspace(0, v_max, 200);
an_lim = min(tan(delta_max)*vv.^2/L, a_max);
hEx = plot(vv, an_lim, 'k--', 'LineWidth', 1.5);
plot(vv, -an_lim, 'k--', 'LineWidth', 1.5);
xlabel('$v$ [m/s]', 'Interpreter', 'latex');
ylabel('$a_n$ [m/s$^2$]', 'Interpreter', 'latex');
title('Valid operating set: $|\tan^{-1}(L a_n / v^2)| \leq \delta_{max}$', 'Interpreter', 'latex');
legend([h2D h4D hEx], 'Direct 2-D', '4-D mapped', 'Exact boundary', 'Location', 'northwest');
