function GoF = Bilinear_GoF(x_dom, y_dom, N)
%BILINEAR_GOF Hybrid zonotope graph of function for z = x*y.
%   GoF = Bilinear_GoF(x_dom, y_dom) returns a hybZono over-approximating
%   the set {[x; y; x*y] : x in x_dom, y in y_dom}, where x_dom and y_dom
%   are 1x2 intervals [lower upper].
%
%   GoF = Bilinear_GoF(x_dom, y_dom, N) uses N breakpoints for each
%   piecewise-linear square approximation (default 11). Larger N gives a
%   tighter fit at the cost of more binary factors.
%
%   Method (squares identity):
%       w5 = x + y,  w6 = x - y
%       x*y = (w5^2 - w6^2)/4
%   Each square is a piecewise-linear graph hybZono, linked to (w5, w6)
%   through generalized intersections.
%
%   Example:
%       GoF = Bilinear_GoF([0 2], [1 4]);
%       figure; plot(GoF);

if nargin < 3 || isempty(N)
    N = 11;
end
validateattributes(x_dom, {'numeric'}, {'vector', 'numel', 2, 'nondecreasing'});
validateattributes(y_dom, {'numeric'}, {'vector', 'numel', 2, 'nondecreasing'});
validateattributes(N, {'numeric'}, {'scalar', 'integer', '>=', 2});

% Base domains
x_hz = hybZono({[x_dom(1) x_dom(2)], [1;1]});
y_hz = hybZono({[y_dom(1) y_dom(2)], [1;1]});

% Domains of w5 = x + y and w6 = x - y
w5_dom = [x_dom(1) + y_dom(1), x_dom(2) + y_dom(2)];
w6_dom = [x_dom(1) - y_dom(2), x_dom(2) - y_dom(1)];

% Piecewise-linear graphs of the squares: [w; w^2]
[H5, s5_range] = square_graph(w5_dom, N);
[H6, s6_range] = square_graph(w6_dom, N);

% [w5; w6] built from the SAME (x,y) set so they stay coupled
H = [1 1; 1 -1] * cartProd(x_hz, y_hz);                 % [w5; w6]

% Append free s5, then require [w5; s5] in graph H5
H = cartProd(H, hybZono({s5_range, [1;1]}));             % [w5; w6; s5]
H = and(H, H5, [1 0 0; 0 0 1]);                          % [w5; w6; w5^2]

% Append free s6, then require [w6; s6] in graph H6
H = cartProd(H, hybZono({s6_range, [1;1]}));             % [w5; w6; w5^2; s6]
H = and(H, H6, [0 1 0 0; 0 0 0 1]);                      % [w5; w6; w5^2; w6^2]

% Map back to [x; y; x*y]
T = [0.5,  0.5,    0,     0;
     0.5, -0.5,    0,     0;
       0,    0, 0.25, -0.25];
GoF = T * H;
end

function [G, s_range] = square_graph(dom, N)
%SQUARE_GRAPH Piecewise-linear hybZono graph {[w; w^2]} on interval dom,
%   plus the range of its second coordinate.
w = linspace(dom(1), dom(2), N);
s = w.^2;
M = [eye(N-1); zeros(1, N-1)] + [zeros(1, N-1); eye(N-1)];  % adjacent vertex pairs
G = hybZono({[w; s], M});
s_range = [min(s) max(s)];
end
