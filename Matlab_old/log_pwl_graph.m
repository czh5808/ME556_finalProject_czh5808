function G = log_pwl_graph(P, Q, c)
%LOG_PWL_GRAPH hybZono union of segments [P(:,j), Q(:,j)], bloated by +-c/2
%   vertically, using ceil(log2(nseg)) binaries.
%   Each segment j gets weights la_j, lb_j >= 0 on its endpoints with
%   sum(la + lb) = 1, and for each bit l of the code (j-1):
%       sum over segments with bit l = 1 of (la_j + lb_j) = y_l,  y_l in {0,1}
%   so all weight lands on the single segment whose code equals y.
%   Factors: lambda = (1 + xi)/2, y = (1 + beta)/2.
    nseg = size(P, 2);
    k    = ceil(log2(max(nseg, 1)));
    nl   = 2*nseg;

    c0 = 0.5*(sum(P, 2) + sum(Q, 2));
    Gc = [0.5*[P Q], [0; c/2]];
    Gb = zeros(2, k);

    Ac = zeros(1 + k, nl + 1);
    Ab = zeros(1 + k, k);
    b  = zeros(1 + k, 1);
    Ac(1, 1:nl) = 0.5;
    b(1) = 1 - nseg;
    codes = 0:nseg-1;
    for l = 1:k
        on = bitget(codes, l) == 1;
        Ac(1 + l, [on on]) = 0.5;
        Ab(1 + l, l) = -0.5;
        b(1 + l) = 0.5 - nnz(on);
    end

    G = hybZono(Gc, Gb, c0, Ac, Ab, b);
end
