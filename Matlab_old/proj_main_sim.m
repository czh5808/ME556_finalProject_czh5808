% New model that uses absolute velocity and heading angle
% set number of states and inputs
clear all; 
close all; clc;
turnConstraintFlag = false;
antiCornerCuttingFlag = true;
N = 10;
nx = 4;
nu = 2;
ng = 2;
dt = 0.5;
Ad = [1 0 dt 0;0 1 0 dt;0 0 1 0;0 0 0 1];
Bd = [0.5*dt^2       0; 
      0        0.5*dt^2; 
      dt 0; 
      0   dt ];
n = 1/dt;

goal_point = [30;10];
goal_tolerance = 0.5;
goal_zono = zono(goal_tolerance*eye(2),goal_point);
map_width = 35; % x-dir
map_height = 20; % y-dir
start_point = [0;map_height/2];
map_zono = zono([map_width/2 0;0 map_height/2],[map_width/2;map_height/2]);
map_PH = Polyhedron([0 0; map_width 0; map_width map_height; 0 map_height]);
%figure
%[~,~,map_plot] = plot(map_zono, 'white', 0.2);
%[~,~,goal_plot] = plot(goal_zono, 'g', 0.7);
%hold on
%sp = scatter(start_point(1),start_point(2),30,"red","filled");

obs1_verts = [10 11 17 15;map_height,map_height-5,map_height,map_height-3];
obs2_verts = [5 8 5 9;7 3 13 18];
obs3_verts = [15 23 19 19;10 10 6 14];
obs4_verts = [8 17 12.5;0 0 8];

obs1_hz = hybZono({[obs1_verts],[ones(size(obs1_verts,2),1)]});
obs2_hz = hybZono({[obs2_verts],[ones(size(obs2_verts,2),1)]});
obs3_hz = hybZono({[obs3_verts],[ones(size(obs3_verts,2),1)]});
obs4_hz = hybZono({[obs4_verts],[ones(size(obs4_verts,2),1)]});
obs_full_verts = [obs1_verts, obs2_verts, obs3_verts, obs4_verts];
all_obs_hz = union(obs1_hz,obs2_hz);
all_obs_hz = union(all_obs_hz,obs3_hz);
all_obs_hz = union(all_obs_hz,obs4_hz);

% OPTION 1: Use built in HM alg. to partition the free space
obs_full_PH = Polyhedron.empty(0, 4);
obs_full_PH(1) = Polyhedron('V',obs1_verts');
obs_full_PH(2) =  Polyhedron('V',obs2_verts');
obs_full_PH(3) = Polyhedron('V',obs3_verts');
obs_full_PH(4) =  Polyhedron('V',obs4_verts');

V = [];
M = [];
fs = map_PH\obs_full_PH;
for i = 1:numel(fs)
    V = [V;fs(i).V];
    M = blkdiag(M,ones(size(fs(i).V,1),1));
end
fs_HZ = hybZono({V',M});

% [~,~,obs1_plot] = plot(obs1_hz, 'r', 0.2);
% [~,~,obs2_plot] = plot(obs2_hz, 'r', 0.2);
% [~,~,obs3_plot] = plot(obs3_hz, 'r', 0.2);
% [~,~,obs4_plot] = plot(obs4_hz, 'r', 0.2);
% [~,~,fs_HZ_plot] = plot(fs_HZ, 'white', 0.2);

% ylim([0 map_height]);
% xlim([0 map_width]);
% set(gca, "FontSize",12)
% xlabel("x-pos. ($\xi$)",Interpreter="latex",FontSize=16)
% ylabel("y-pos. ($\eta$)",Interpreter="latex",FontSize=16)
% L = legend([goal_plot,sp,obs4_plot],"Goal","Start \hspace{0.2cm}","Obstacle");
% L.NumColumns = 3;
% L.FontSize = 14;
% L.BackgroundAlpha = 0;
% L.EdgeColor = "none";
% L.Interpreter = "latex";

%% Controller Formulation
Q = 3*[1 0;0 1];
R = 6;
Phi_max = 35; %deg
Gc = fs_HZ.Gc;
Gb = fs_HZ.Gb;
c = fs_HZ.c;
Ac = fs_HZ.Ac;
Ab = fs_HZ.Ab;
b = fs_HZ.b;
nGc = fs_HZ.nGc;
nGb = fs_HZ.nGb;
E = 2;

u_ = sdpvar(repmat(nu,1,N),repmat(1,1,N));
x_ = sdpvar(repmat(nx,1,N+1),repmat(1,1,N+1));
r_ = sdpvar(repmat(2,1,N), ones(1,N));
xic = sdpvar(repmat(nGc,1,N+1),repmat(1,1,N+1));
xib = binvar(repmat(nGb,1,N+1),repmat(1,1,N+1));
if turnConstraintFlag
    valid_ops = get_turningConstraint_HZ(0.324,25,0.2);
    xic_phi = sdpvar(repmat(valid_ops.nGc,1,N+1),repmat(1,1,N+1));
    xib_phi = binvar(repmat(valid_ops.nGb,1,N+1),repmat(1,1,N+1));
end
if antiCornerCuttingFlag
    xic_CC = sdpvar(repmat(2,1,N+1),repmat(1,1,N+1)); % box
    xib_CC = binvar(repmat(2,1,N+1),repmat(1,1,N+1));
end

constraints = [];
objective = 0;
for k = 1:N
objective = objective+(x_{k}([1,2])-r_{k}([1,2]))'*Q*(x_{k}([1,2])-r_{k}([1,2]))+u_{k}'*R*u_{k};
constraints = [constraints, x_{k+1}==Ad*x_{k}+Bd*u_{k}];
constraints = [constraints, -3<=u_{k}<=3];
constraints = [constraints, -2<=x_{k}([3 4])<=2];
constraints = [constraints, x_{k+1}([1,2]) == Gc*xic{k} + Gb*(2*xib{k}-1)+c];
constraints = [constraints, -1 <= xic{k} <= 1];
constraints = [constraints, Ac*xic{k}+Ab*(2*xib{k}-1)== b];
if turnConstraintFlag
    if k > 1
        constraints = [constraints, [x_{k}([3 4]);u_{k}] == valid_ops.Gc*xic_phi{k} + valid_ops.Gb*(2*xib_phi{k}-1)+valid_ops.c];
        constraints = [constraints, -1 <= xic_phi{k} <= 1];
        constraints = [constraints, valid_ops.Ac*xic_phi{k}+valid_ops.Ab*(2*xib_phi{k}-1)== valid_ops.b];
    end
end
if antiCornerCuttingFlag && k==1
    [H, f, Vnear, obsID] = nearbyVertexHalfspaces(x_{k}([1 2])', obs_full_verts', 2*dt,1,E);
    for i = 1:numel(f)
        R{i} = alignBoxFacetToHalfspace(H(i,:), []);
        if i==1
            H_safe = zono(R{i}*[2*dt 0 ;0 2*dt], R{i}*[0;0]);
        else
            H_safe = union(H_safe,zono(R{i}*[2*dt 0 ;0 2*dt], R{i}*[0;0]));
        end
    end
    constraints = [constraints, [x_{k+1}([1 2])] == H_safe.Gc*xic_CC{k} + H_safe.Gb*(2*xib_CC{k}-1)+H_safe.c];
    constraints = [constraints, -1 <= xic_CC{k} <= 1];
    constraints = [constraints, H_safe.Ac*xic_CC{k}+H_safe.Ab*(2*xib_CC{k}-1)== H_safe.b];
end
end

opts = sdpsettings('solver','gurobi','verbose',0);

% Specify controller inputs and outputs
inputs  = {x_{1},[r_{:}]};
outputs = [u_,x_,xic, xib];

% Create controller object
controller = optimizer(constraints,objective,opts,inputs,outputs);

%% Simulate
clc; close all;
N_sim = 20/dt;      % Number of simulation steps
u_sim = [];
xi_sim = [];
% Reference preview
r = [goal_point, repmat([goal_point(:,end)],1,N_sim+N-1)];

% March in time
x_sim = [start_point; 0; 0]; % Initial state
for i = 1:N_sim
    x0  = x_sim(:,i);
    ref = r(1:2,i:i+N-1);
        tic
    [outputs, error] = controller({x0,ref});
    sim_loop_iter_hz(i) = toc;
    if error ~= 0
        fprintf('  WARNING: Solver failed. x0=[%.3f, %.3f]\n', x0(1), x0(2));
        u = zeros(nu,1);
    else
        u = outputs{1};
    end
    x_manual = Ad*x0 + Bd*u;
    u_sim = [u_sim u];
    x_sim = [x_sim x_manual];
    solTimes(i) = toc;
    i
end
%%
close all; clc
figure
hold on
[~,~,all_obs_plot] = plot(all_obs_hz, 'r', 0.2);
[~,~,fs_HZ_plot] = plot(fs_HZ, 'white', 0.2);
[~,~,goal_plot] = plot(goal_zono, 'g', 0.8);
acceptable_goal = [goal_point-goal_tolerance,goal_point+goal_tolerance];
final_step = find(acceptable_goal(1,1)<=x_sim(1,:) & x_sim(1,:)<=acceptable_goal(1,2),1,"first");
if isempty(final_step)
    final_step = N_sim+1;
end
sim_plot = plot(x_sim(1,2:final_step), x_sim(2,2:final_step), '-bo', 'MarkerSize', 4, 'LineWidth', 2,'MarkerFaceColor','b');
sp = scatter(x_sim(1,1), x_sim(2,1),30,"red","filled","o");
[~,~,map_plot] = plot(map_zono, 'white', 0); 
if N>50
title_text = "Full-Mission Horizon: $N$ = "+N;
else
title_text = "Sub-Mission Horizon: $N$ = "+N;
end
t = title(title_text,Interpreter='latex');
t.Position = [17.2581   21.9041    0.0000];

ylim([0 map_height]);
xlim([0 map_width]);
set(gca, "FontSize",12)
xlabel("x-pos. ($\xi$) [m]",Interpreter="latex",FontSize=16)
ylabel("y-pos. ($\eta$) [m]",Interpreter="latex",FontSize=16)
L = legend([goal_plot,all_obs_plot,sp,sim_plot],"Goal","Obstacle","Start \hspace{0.2cm}","Sim.");
L.NumColumns = 4;
L.FontSize = 14;
L.BackgroundAlpha = 0;
L.EdgeColor = "none";
L.Interpreter = "latex";
L.Position = [0.1545    0.8598    0.7282    0.0704];
ax = gca;

% Current position is [left bottom width height] (values from 0 to 1)
pos = ax.Position; 

% Reduce the height by 10% (from the top)
ax.Position = [pos(1) 1.1*pos(2) pos(3) pos(4)*0.9];

pos_gcf = get(gcf, 'Position');

% Set the height (the 4th element) to 400 pixels
pos_gcf(4) = 375; 

% Apply the new position
set(gcf, 'Position', pos_gcf);