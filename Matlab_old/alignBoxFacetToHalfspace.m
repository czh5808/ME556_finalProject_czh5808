function R = alignBoxFacetToHalfspace(A, facet)
%ALIGNBOXFACETTOHALFSPACE  Rotations that orient a facet of an axis-aligned
%box onto each halfspace normal.
%
%   R = alignBoxFacetToHalfspace(A)
%   R = alignBoxFacetToHalfspace(A, facet)
%
% Inputs
%   A     : M-by-n halfspace normals (rows of A in A*y <= b); normalized here.
%   facet : signed axis index of the box facet to align:
%             +k -> outward normal +e_k,  -k -> outward normal -e_k
%           Scalar, M-vector, or [] / 'auto' (default) = facet needing the
%           smallest rotation for each halfspace.
%
% Output
%   R     : n-by-n-by-M rotation matrices (det = +1), R(:,:,i)*u = a_i, where
%           u is the chosen facet's outward normal. Minimal rotation (acts only
%           in span{u, a_i}).

    [M, n] = size(A);
    A = A ./ vecnorm(A, 2, 2);

    if nargin < 2 || isempty(facet) || (ischar(facet) && strcmpi(facet, 'auto'))
        [~, k] = max(abs(A), [], 2);
        sgn = sign(A(sub2ind([M n], (1:M).', k)));
        sgn(sgn == 0) = 1;
        facet = sgn .* k;
    elseif isscalar(facet)
        facet = repmat(facet, M, 1);
    end
    facet = facet(:);

    R = zeros(n, n, M);
    for i = 1:M
        u = zeros(n, 1);  u(abs(facet(i))) = sign(facet(i));
        R(:, :, i) = rotFromTo(u, A(i, :).');
    end
end

function R = rotFromTo(u, a)
% Minimal rotation in R^n taking unit vector u to unit vector a.
    n = numel(u);
    c = u.' * a;
    w = a - c * u;
    s = norm(w);
    if s < 1e-12
        if c > 0
            R = eye(n);  return
        end
        [~, k] = min(abs(u));
        e = zeros(n, 1);  e(k) = 1;
        w = e - (u.' * e) * u;
        w = w / norm(w);
        s = 0;  c = -1;
    else
        w = w / s;
    end
    R = eye(n) + s * (w * u.' - u * w.') + (c - 1) * (u * u.' + w * w.');
end