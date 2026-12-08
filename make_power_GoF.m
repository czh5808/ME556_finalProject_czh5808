function GoF = make_power_GoF(x_bds, n, global_tol)
%MAKE_POWER_GOF Hybrid zonotope graph of function for y = x^n.
%   GoF = make_power_GoF(x_bds, n, global_tol) returns a hybZono in
%   [x; x^n] that contains the true graph over x in x_bds = [lb ub].
%   n may be any real exponent (integer, fractional, or negative).
%   Every point of GoF is within global_tol (vertically) of the true graph.
%
%   Domain rules:
%     - non-integer n : x_bds must be >= 0  (x^n is complex for x < 0)
%     - negative n    : 0 must lie outside x_bds (x^n blows up at 0)
%
%   Example:
%       GoF = make_power_GoF([0 4], 0.5, 0.05);   % sqrt on [0, 4]
%       figure; plot(GoF);

    if x_bds(2) < x_bds(1)
        error('Bounds must be in increasing order.')
    end
    if global_tol <= 0
        error('global_tol must be positive.')
    end
    if n ~= round(n) && x_bds(1) < 0
        error('Non-integer n requires x_bds(1) >= 0 (x^n is complex for x < 0).')
    end
    if n < 0 && x_bds(1) <= 0 && x_bds(2) >= 0
        error('Negative n requires 0 to lie outside x_bds (x^n is unbounded at 0).')
    end

    f = @(x) x.^n;

    % Half the budget goes to the chord error, half to a symmetric bloat,
    % so the true graph is always inside and no point is > global_tol away.
    % x^n only changes convexity at x = 0, so force a breakpoint there.
    V = pwl_breakpoints(f, x_bds, global_tol/2, 0);
    bloat = hybZono([0; global_tol/2], [], [0; 0], [], [], []);

    N = numel(V);
    if N == 1   % degenerate interval: a single point
        GoF = hybZono(zeros(2,1), [], [V; f(V)], [], [], []) + bloat;
        return
    end
    M = [eye(N-1); zeros(1,N-1)] + [zeros(1,N-1); eye(N-1)];  % adjacent vertex pairs
    GoF = hybZono({[V; f(V)], M}) + bloat;
end

function V = pwl_breakpoints(f, bds, tol, splits)
%PWL_BREAKPOINTS Greedy breakpoints so every chord is within tol of f.
%   Assumes f is convex or concave between consecutive split points, so a
%   chord's max error grows with its length and bisection finds the longest
%   admissible segment from each breakpoint.
    a = bds(1);  b = bds(2);
    ends = [splits(splits > a & splits < b), b];
    V = a;  x = a;
    for e = ends
        while x < e
            if chord_err(f, x, e) <= tol
                x_next = e;
            else
                lo = x;  hi = e;
                while hi - lo > 1e-12*max(1, abs(hi))
                    mid = (lo + hi)/2;
                    if chord_err(f, x, mid) <= tol
                        lo = mid;
                    else
                        hi = mid;
                    end
                end
                x_next = lo;
                if x_next <= x
                    error('Breakpoint search stalled at x = %g; increase global_tol.', x);
                end
            end
            x = x_next;
            V(end+1) = x; %#ok<AGROW>
        end
    end
end

function err = chord_err(f, p, q)
%CHORD_ERR Max vertical gap between f and its chord on [p, q].
    fp = f(p);
    s  = (f(q) - fp)/(q - p);
    opts = optimset('TolX', 1e-8*(q - p));
    [~, neg_err] = fminbnd(@(t) -abs(fp + s*(t - p) - f(t)), p, q, opts);
    err = -neg_err;
end
