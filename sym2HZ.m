function [Z2_over, V2, M2] = sym2HZ(f,bds,tol)
% Graph of f over bds as a hybZono: PWL chords through the vertices from
% spaceBreak_unary_C3, bloated by +-tol vertically. Segments are encoded
% logarithmically (ceil(log2(N)) binaries for N segments).
[V2, time2] = spaceBreak_unary_C3(f,bds,tol);
M2 = zeros(size(V2,2),size(V2,2)-1);
for i = 1:size(M2,2)
    M2(i:i+1,i) = 1;
end
Z2_over = log_pwl_graph(V2(:,1:end-1), V2(:,2:end), 2*tol);
end

