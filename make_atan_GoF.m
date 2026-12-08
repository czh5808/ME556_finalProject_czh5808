function GoF = make_atan_GoF(x_bds, global_tol)
%MAKE_ATAN_GOF Hybrid zonotope graph of function for y = atan(x).
%   GoF = make_atan_GoF(x_bds, global_tol) returns a hybZono in
%   [x; atan(x)] that contains the true graph over x in x_bds = [lb ub].
%   Every point of GoF is within global_tol (vertically) of the true graph.
%
%   Method: piecewise-linear approximation with a forced breakpoint at the
%   inflection point x = 0 (atan is convex for x < 0, concave for x > 0).
%   Segments are encoded logarithmically: N segments cost ceil(log2(N))
%   binaries.
%
%   Example:
%       GoF = make_atan_GoF([-10 10], 0.05);
%       figure; plot(GoF);

    if x_bds(2) < x_bds(1)
        error('Bounds must be in increasing order.')
    end
    if global_tol <= 0
        error('global_tol must be positive.')
    end

    f = @(x) atan(x);

    % Chord error <= tol; vertices shifted tol/2 toward the curve and a
    % +-tol/2 bloat added, so the true graph is inside and error <= tol.
    c = global_tol;
    V = pwl_breakpoints(f, x_bds, c, 0);

    if numel(V) == 1   % degenerate interval: a single point
        GoF = hybZono(zeros(2,0), [], [V; f(V)], [], [], []);
        return
    end

    xa = V(1:end-1);  xb = V(2:end);
    shift = sign(xa + xb)*c/2;          % concave (x>0): up, convex (x<0): down
    P = [xa; f(xa) + shift];
    Q = [xb; f(xb) + shift];
    GoF = log_pwl_graph(P, Q, c);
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
