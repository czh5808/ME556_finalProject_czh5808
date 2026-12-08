function [xkp1] = next_xkp1(f, fpp_, xk, T, d3)
%NEXT_XKP1 Next breakpoint so the linear chord from xk stays within T of f.
%   Solves d3/4*h^3 + |f''(xk)|/4*h^2 = T for the step h > 0.
%   fpp_ is the precomputed function handle for f'' (f kept for API compat).
    fppa = abs(fpp_(xk));
    h = roots([d3/4 fppa/4 0 -T]);
    % roots returns every root (e.g. +/-sqrt(4T/f'') when d3 = 0);
    % the step is the smallest positive real one.
    h = real(h(abs(imag(h)) < 1e-12 & real(h) > 0));
    if isempty(h)
        xkp1 = Inf;   % f is linear here: one segment reaches the end
    else
        xkp1 = xk + min(h);
    end
end
