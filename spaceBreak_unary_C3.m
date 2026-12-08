function [V,Time2GenSOS] = spaceBreak_unary_C3(f,bds,tol)

    
    f_ = matlabFunction(f);
    % 'Vars' keeps the input even when f'' is constant (e.g. f = x^2 -> @(x) 2)
    fpp_ = matlabFunction(diff(f,2), 'Vars', symvar(f));

    fd1 = diff(f,symvar(f));
    fd2 = diff(fd1,symvar(f));
    fd3_abs_min = -abs(diff(fd2,symvar(f)));
    fd3_abs_min_ = matlabFunction(fd3_abs_min);
    
    try 
        options = optimoptions('fmincon','Display','off');
        %disp('Now running fmincon')
        [~,d3] = fmincon(fd3_abs_min_,0,[],[],[],[],bds(1),bds(2),[],options);
        %disp('fmincon complete')
    catch
        if isempty(symvar(fd3_abs_min))
            d3 = double(fd3_abs_min);
        else 
            disp('IDK.')
        end
    end
    d3 = -d3;%
    %% Loop 
    tic
    V(:,1) = [bds(1);f_(bds(1))];

    go = 1;
    k = 1;
    %disp('Now running algorithm')
    while go
        x = next_xkp1(f,fpp_,V(1,k),tol,d3);
        if x>bds(2)
            V(:,k+1) = [bds(2);f_(bds(2))];
            go = 0;
        else
            V(:,k+1) = [x;f_(x)];
        end
        k = k+1;
    end
    Time2GenSOS = toc;

end