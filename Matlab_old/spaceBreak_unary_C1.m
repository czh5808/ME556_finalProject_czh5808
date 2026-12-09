function [V,time] = spaceBreak_unary_C1(f,bds,tol)
% spaceBreak_unary_C1 - this function is Algorithm 1 of the ADHS paper 
% https://arxiv.org/abs/2402.15601. It runs a bisection method and calls
% fmincon to determine the optimal placement of PWA breakpoints to meet a
% specified tolerance. 
%
% This function requires that the input f be continuously differentiable.
%
% Syntax:
%   [V, time] = spaceBreak_unary_C1(f,bds,tol)
%
% Inputs:
%   f   - symbolic function of interest to approximate
%   bds - a vector of 2 elements representing the domain of the
%   approximation
%   tol - the desired tolerance of the approximation
%
% Outputs:
%   V    - a 2xN vector of breakpoints of form [x; f(x)] for the optimally determined approximation
%   time - time (tic/toc) that was taken to generate the
%   approximation
%
% Example:
%   syms x
%   bds = [2 8];
%   f = 1/x;
%   [V,t] = spaceBreak_unary_C1(f, bds, 1e-2);
%   figure, fplot(f, bds, 'k--')
%   hold on, grid on, grid minor
%   plot(V(1,:), V(2,:), 'r.', 'markersize',15,'linestyle','-')
%   legend('f(x)=1/x', 'PWA approx')

    options = optimoptions('fmincon','Display','off');

    tic
    varIn = symvar(f);

    f_ = matlabFunction(f);

    syms x lb ub

    % affine approximation
    pnt = subs(f,varIn,'lb');
    slp = (subs(f,varIn,'ub')-subs(f,varIn,'lb'))/(ub-lb);
    fbar = pnt + slp*(varIn-lb);

    % error
    e = abs(fbar - f);

    % Find points of interest
%     POI = solve(diff(e)==0);
%     POI_ = matlabFunction(POI);

    % Start at lb = bds(1), and find largest ub s.t. the worst case error is less than tol.
    % Then set lb = ub and repeat until ub >= bds(2).
    % Optimization of ub uses bisection method for now, with a tolerance of
    % 1e-3*(diff(bds));

        % Initialization
        lb = bds(1);
        xbreak = lb;
        tolub = 1e-3;%*(diff(bds));
        stopBDS = 0;
%         kX = 0;

        while ~stopBDS % loop for full range of bounds
            ub_bds = [lb bds(2)];
            ub_cut = bds(2); % might as well try the whole range to start, i.e. one more affine approx may be good enough.

%             kX = kX+1;
%             kXX = 1;
%             X{kX}(kXX,:) = ub_bds;

            while diff(ub_bds)> tolub % loop until current ub converges.
                e_tmp = subs(e,'lb',lb);
                e_tmp = subs(e_tmp,'ub',ub_cut);
                e_ = matlabFunction(-e_tmp);

                [~,err] = fmincon(e_,mean(ub_bds),[],[],[],[],lb,ub_cut,[],options);
                err = -err;

                if err > tol
                    % Adjust ub (smaller)
                    ub_bds(2) = ub_cut;
                    ub_cut = mean(ub_bds);
                else
                    
                    if ub_cut == bds(2)
                        % We are done!
                        stopBDS = 1;
                        ub_bds(1) = bds(2);
                    else
                        % Adjust ub (bigger)
                        ub_bds(1) = ub_cut;
                        ub_cut = mean(ub_bds);
                    end

                end
%                 kXX = kXX+1;
%                 X{kX}(kXX,:) = ub_bds;
            end

            xbreak = [xbreak ub_bds(1)];
            lb = ub_bds(1);
%             pause
        end

        V = [xbreak; f_(xbreak)];

        time = toc;

end