function valid_ops = get_turningConstraint_HZ(L,deg_max,tol)
clc;
% L = 0.324;
% tol = 0.2;
delta_max = deg_max*pi/180;
v_component_bounds = [-2 2];
a_component_bounds = [-2 2];
% Build domain
D0 = cartProd(interval2hybZono(v_component_bounds), ...
    interval2hybZono(v_component_bounds), ...
    interval2hybZono(a_component_bounds), ...
    interval2hybZono(a_component_bounds));

% Build bilinear terms (cross products) and squares
etaDDot_xiDot = make_bilinear_GoF(v_component_bounds,a_component_bounds, tol);
xiDDot_etaDot = make_bilinear_GoF(a_component_bounds,v_component_bounds, tol);
sq = sym2HZ(sym('x')^2, v_component_bounds, tol);    % [x; x^2]

Phi0 = D0;
Phi1 = and(cartProd(Phi0, zono(4,0)), etaDDot_xiDot, [1 0 0 0 0;0 0 0 1 0;0 0 0 0 1]);       % 5: etaDD*xiD
Phi2 = and(cartProd(Phi1, zono(4,0)), xiDDot_etaDot, [0 0 1 0 0 0;0 1 0 0 0 0;0 0 0 0 0 1]); % 6: xiDD*etaD
Phi3 = and(cartProd(Phi2, zono(2,2)), sq, [1 zeros(1,6); zeros(1,6) 1]);                    % 7: xiD^2
Phi4 = and(cartProd(Phi3, zono(2,2)), sq, [0 1 zeros(1,6); zeros(1,7) 1]);                  % 8: etaD^2
Phi5 = [eye(Phi4.n);zeros(1,Phi4.n-2) 1 1]*Phi4;                                            % 9: v^2

den = make_power_GoF([0 8],3/2,tol);
Phi6 = and(cartProd(Phi5, zono(8^1.5/2, 8^1.5/2)), den,[zeros(1,8) 1 0;zeros(1,9) 1]);       % 10: v^3
Phi7 = [eye(Phi6.n);zeros(1,4) 1 -1 zeros(1,4)]*Phi6;                                       % 11: num

% |atan(L*num/v^3)| <= delta_max  <=>  |num| <= k*v^3  (atan monotone, v^3 >= 0)
k = tan(delta_max)/L;
M = 8 + k*8^1.5;                                    % bound on |num| + k*v^3
R = [zeros(2,9) [-k 1; -k -1]];                     % num - k v^3 <= 0, -num - k v^3 <= 0
valid_ops = [eye(4) zeros(4,Phi7.n-4)]*and(Phi7, zono(M/2*eye(2), -M/2*ones(2,1)), R);
end