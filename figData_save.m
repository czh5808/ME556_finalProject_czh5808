fig = gcf;
filename = '35deg_turnConstraint_result.pdf';

% R2020a+ (recommended): tight bounding box, vector graphics
exportgraphics(fig, filename, 'ContentType', 'vector');

%%
filename = 'velAcc_array_35deg.txt';

% R2019a+ (recommended)
writematrix(summary, filename, 'Delimiter', 'tab');