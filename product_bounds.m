function [p_min, p_max] = product_bounds(v_dom, a_dom)
%PRODUCT_BOUNDS Exact range of v*a for v in v_dom and a in a_dom.
%   [p_min, p_max] = product_bounds(v_dom, a_dom) returns the min and max of
%   the product v*a over the box v_dom x a_dom, where each domain is a 1x2
%   interval [lower upper].
%
%   Because v*a is bilinear, its extremes over a box are at the corners, so
%   the range is the min/max of the four endpoint products (interval
%   arithmetic).
%
%   Example:
%       v_component_bounds = [-2 2];
%       a_component_bounds = [-2 2];
%       [p_min, p_max] = product_bounds(v_component_bounds, a_component_bounds)
%       % p_min = -4, p_max = 4

validateattributes(v_dom, {'numeric'}, {'vector', 'numel', 2, 'nondecreasing'});
validateattributes(a_dom, {'numeric'}, {'vector', 'numel', 2, 'nondecreasing'});

corners = [v_dom(1)*a_dom(1), v_dom(1)*a_dom(2), ...
           v_dom(2)*a_dom(1), v_dom(2)*a_dom(2)];

p_min = min(corners);
p_max = max(corners);
end
