function GoF = make_bilinear_GoF(w1_bds, w2_bds, global_tol)
    if w1_bds(2)<w1_bds(1) || w2_bds(2)<w2_bds(1)
        error('Bounds must be in increasing order.')
    end

    quad_tol = 2*global_tol;
    GoF = interval2hybZono(w1_bds);
    GoF = cartProd(GoF, interval2hybZono(w2_bds));
    GoF = [eye(2); 1 1; 1 -1]*GoF;

    w3_bds = w1_bds+w2_bds;
    w4_bds(1) = w1_bds(1)-w2_bds(2);
    w4_bds(2) = w1_bds(2)-w2_bds(1);

    quad1 = sym2HZ(sym('x')^2, w3_bds, quad_tol);
    quad2 = sym2HZ(sym('x')^2, w4_bds, quad_tol);
    
    w5_bds = get_quad_bds(w3_bds);
    w6_bds = get_quad_bds(w4_bds);

    GoF = cartProd(GoF, interval2hybZono(w5_bds));
    GoF = cartProd(GoF, interval2hybZono(w6_bds));

    GoF = and(GoF, quad1, [0 0 1 0 0 0; 0 0 0 0 1 0]);
    GoF = and(GoF, quad2, [0 0 0 1 0 0; 0 0 0 0 0 1]);

    GoF = [1 0 0 0 0 0;
           0 1 0 0 0 0;
           0 0 0 0 .25 -.25]*GoF;
end

function out = get_quad_bds(bds)
    if bds(2)<bds(1)
        error('Bounds must be in increasing order.')
    end
    if 0 <= bds(1)
        out = bds.^2;
    elseif bds(2)<=0
        out = [bds(2)^2 bds(1)^2];
    else
        out = [0 max(bds.^2)];
    end
end