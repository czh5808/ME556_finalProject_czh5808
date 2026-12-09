function GoF = make_ratio_GoF(x_bds, y_bds, global_tol, eps_y)
%MAKE_RATIO_GOF Hybrid zonotope graph of function for z = x/y.
%   GoF = make_ratio_GoF(x_bds, y_bds, global_tol) returns a hybZono in
%   [x; y; x/y] that contains the true graph over x in x_bds, y in y_bds,
%   with every point within global_tol (in z) of the true graph.
%
%   GoF = make_ratio_GoF(x_bds, y_bds, global_tol, eps_y) sets the half-width
%   of the band around y = 0 that is excluded when y_bds contains 0
%   (default 1e-2). x/y is unbounded at y = 0, so only
%   y in [y_lo, -eps_y] U [eps_y, y_hi] is represented. |x/y| can reach
%   max|x|/eps_y, so a smaller eps_y costs a few more binaries.
%
%   Method: x/y = x*r with r = 1/y, and x*r = ((x+r)^2 - (x-r)^2)/4.
%   The three 1-D graphs (1/y and the two squares) are piecewise-linear
%   with a logarithmic binary encoding: N segments cost ceil(log2(N))
%   binaries instead of N, so the large r range near y = 0 stays cheap.
%
%   Error budget: |z - x/y| <= max|x|*tol_r + tol_sq/2, split evenly.
%
%   Example:
%       GoF = make_ratio_GoF([-8 8], [0 8^1.5], 0.2);   % y_bds contains 0
%       GoF = make_ratio_GoF([0 2], [1 4], 0.1);

    if nargin < 4 || isempty(eps_y)
        eps_y = 1e-2;
    end
    if x_bds(2) < x_bds(1) || y_bds(2) < y_bds(1)
        error('Bounds must be in increasing order.')
    end
    if global_tol <= 0 || eps_y <= 0
        error('global_tol and eps_y must be positive.')
    end

    % One-signed pieces of the y domain, with (-eps_y, eps_y) removed
    y_pieces = {};
    if y_bds(1) < 0
        y_pieces{end+1} = [y_bds(1), min(y_bds(2), -eps_y)];
    end
    if y_bds(2) > 0
        y_pieces{end+1} = [max(y_bds(1), eps_y), y_bds(2)];
    end
    y_pieces = y_pieces(cellfun(@(p) p(1) <= p(2), y_pieces));
    if isempty(y_pieces)
        error(['y_bds = [%g %g] lies entirely inside (-eps_y, eps_y) = ' ...
               '(%g, %g); decrease eps_y.'], y_bds(1), y_bds(2), -eps_y, eps_y)
    end

    x_max  = max(abs(x_bds));
    tol_r  = global_tol/(2*max(x_max, 1));   % error on r = 1/y
    tol_sq = global_tol;                     % error on each square -> tol/2 on x*r

    % [y; r] for r ~ 1/y (both sides of 0 in one graph, no union needed)
    [P, Q] = recip_segments(y_pieces, tol_r);
    recip  = log_pwl_graph(P, Q, tol_r);
    r_bds  = [min([P(2,:) Q(2,:)]) - tol_r, max([P(2,:) Q(2,:)]) + tol_r];

    % Squares of w3 = x + r and w4 = x - r
    w3_bds = [x_bds(1) + r_bds(1), x_bds(2) + r_bds(2)];
    w4_bds = [x_bds(1) - r_bds(2), x_bds(2) - r_bds(1)];
    [P3, Q3] = square_segments(w3_bds, tol_sq);
    [P4, Q4] = square_segments(w4_bds, tol_sq);
    sq3 = log_pwl_graph(P3, Q3, tol_sq);
    sq4 = log_pwl_graph(P4, Q4, tol_sq);
    s3_bds = [min([P3(2,:) Q3(2,:)]) - tol_sq, max([P3(2,:) Q3(2,:)]) + tol_sq];
    s4_bds = [min([P4(2,:) Q4(2,:)]) - tol_sq, max([P4(2,:) Q4(2,:)]) + tol_sq];

    GoF = cartProd(interval2hybZono(x_bds), recip);          % [x; y; r]
    GoF = cartProd(GoF, interval2hybZono(s3_bds));           % [x; y; r; s3]
    GoF = and(GoF, sq3, [1 0 1 0;                            % x + r
                         0 0 0 1]);                          % s3 = (x+r)^2
    GoF = cartProd(GoF, interval2hybZono(s4_bds));           % [x; y; r; s3; s4]
    GoF = and(GoF, sq4, [1 0 -1 0 0;                         % x - r
                         0 0  0 0 1]);                       % s4 = (x-r)^2
    GoF = [1 0 0 0    0;
           0 1 0 0    0;
           0 0 0 .25 -.25]*GoF;                              % [x; y; x/y]
end

function [P, Q] = recip_segments(y_pieces, c)
%RECIP_SEGMENTS PWL segments of 1/y on one-signed intervals, chord error <= c.
%   On [p, q] the chord of 1/y is off by at most (1/sqrt|p| - 1/sqrt|q|)^2,
%   so breakpoints are uniform in u = 1/sqrt|y| with spacing sqrt(c).
%   Vertices are shifted by c/2 toward the curve so the error is +-c/2.
    P = zeros(2, 0);  Q = zeros(2, 0);
    for k = 1:numel(y_pieces)
        p  = y_pieces{k};
        sg = sign(p(1) + p(2));                 % side of 0
        u  = 1./sqrt(abs(p));
        n  = max(1, ceil(abs(u(2) - u(1))/sqrt(c)));
        y  = sg./linspace(u(1), u(2), n + 1).^2;
        y([1 end]) = p;                         % exact endpoints
        f  = 1./y - sg*c/2;                     % convex for y>0, concave for y<0
        P  = [P, [y(1:end-1); f(1:end-1)]]; %#ok<AGROW>
        Q  = [Q, [y(2:end);   f(2:end)]];   %#ok<AGROW>
    end
end

function [P, Q] = square_segments(bds, c)
%SQUARE_SEGMENTS PWL segments of w^2 on bds, chord error <= c (h^2/4 <= c).
    n = max(1, ceil((bds(2) - bds(1))/(2*sqrt(c))));
    w = linspace(bds(1), bds(2), n + 1);
    f = w.^2 - c/2;
    P = [w(1:end-1); f(1:end-1)];
    Q = [w(2:end);   f(2:end)];
end
