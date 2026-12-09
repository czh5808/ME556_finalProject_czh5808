function [A, b, Vnear, obsID] = nearbyVertexHalfspaces(x, V, r, s, K)
%NEARBYVERTEXHALFSPACES  Vertices within radius r of x (optionally only the
%K closest), and the halfspaces separating x from each of them.
%
%   [A, b, Vnear, obsID] = nearbyVertexHalfspaces(x, V, r)
%   [A, b, Vnear, obsID] = nearbyVertexHalfspaces(x, V, r, s)
%   [A, b, Vnear, obsID] = nearbyVertexHalfspaces(x, V, r, s, K)
%
%   Examples:
%     nearbyVertexHalfspaces(x, V, 3)          % all vertices within r = 3
%     nearbyVertexHalfspaces(x, V, 3, [], 5)   % 5 closest within r = 3
%     nearbyVertexHalfspaces(x, V, [], [], 5)  % 5 closest, no radius limit
%
% Inputs
%   x  : n-dim point (row or column vector)
%   V  : obstacle vertices, either
%          - an N-by-n matrix (one vertex per row), or
%          - a cell array {V1, V2, ...}, each Vk an Nk-by-n matrix of the
%            vertices of obstacle k
%   r  : search radius (Euclidean); [] or inf for no radius limit
%   s  : (optional) where the hyperplane sits along the segment x -> v_i,
%        p_i = x + s*(v_i - x).  s = 1 (default) puts it through the vertex;
%        s = 0.5 gives the perpendicular bisector (Voronoi-style); s < 1
%        adds a safety margin.
%   K  : (optional) keep only the K closest vertices (after the radius
%        filter and duplicate removal). Default: inf (keep all).
%
%   Outputs are sorted by distance to x, closest first.
%
% Outputs
%   A, b  : halfspaces  A*y <= b, one row per nearby vertex.  Row i has unit
%           normal a_i = (v_i - x)/||v_i - x|| and passes through p_i, so x
%           is strictly inside and v_i (for s <= 1) is on/outside the boundary.
%   Vnear : the nearby vertices (M-by-n)
%   obsID : obstacle index for each nearby vertex (all ones if V is a matrix)

    if nargin < 3 || isempty(r), r = inf; end
    if nargin < 4 || isempty(s), s = 1; end
    if nargin < 5 || isempty(K), K = inf; end
    x = x(:).';                                   % 1-by-n

    % Stack vertices and remember which obstacle each came from
    if iscell(V)
        nPer  = cellfun(@(c) size(c,1), V(:));
        obsID = repelem((1:numel(V)).', nPer);
        V     = vertcat(V{:});
    else
        obsID = ones(size(V,1), 1);
    end
    assert(size(V,2) == numel(x), 'Vertex dimension must match x.');

    % 1) Vertices within radius r
    D = V - x;                                    % offsets (implicit expansion)
    d = vecnorm(D, 2, 2);                         % distances
    keep = (d <= r) & (d > eps);                  % drop a vertex sitting on x
    Vnear = V(keep, :);
    obsID = obsID(keep);
    D = D(keep, :);
    d = d(keep);

    % Merge duplicate vertices shared by adjacent obstacles
    [Vnear, iu] = uniquetol(Vnear, 1e-10, 'ByRows', true);
    obsID = obsID(iu);  D = D(iu, :);  d = d(iu);

    % Sort by distance and keep only the K closest
    [d, is] = sort(d);
    K = min(K, numel(d));
    is = is(1:K);  d = d(1:K);
    Vnear = Vnear(is, :);  obsID = obsID(is);  D = D(is, :);

    % 2) Halfspace for each vertex:  a_i' * y <= a_i' * p_i
    A = D ./ d;                                   % unit normals, M-by-n
    b = A * x.' + s * d;                          % since a_i'(x + s*D_i) = a_i'x + s*d_i
end