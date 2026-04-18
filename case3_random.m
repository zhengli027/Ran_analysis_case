clc; clear; close all;

%% ============================================================
% Case 3: SDOF structural dynamics under stochastic excitation
% Goal:
%   1) Simulate random displacement responses x(t)
%   2) Estimate time-dependent probability density p(x,t)
%   3) Export data for PINN / RE-PINN training
%
% Equation:
%   m*xdd + c*xd + k*x = f(t)
%
% Random excitation:
%   discrete Gaussian white noise approximation
%
% Time integration:
%   Newmark-beta method
%% ============================================================

%% 1. Structural parameters
m = 1.0;                  % mass
fn = 1.0;                 % natural frequency (Hz)
wn = 2*pi*fn;             % circular frequency
zeta = 0.02;              % damping ratio
k = m*wn^2;               % stiffness
c = 2*zeta*m*wn;          % damping

%% 2. Time discretization
T  = 10.0;                % total time
dt = 0.01;                % time step
Nt = round(T/dt) + 1;     
t  = linspace(0,T,Nt);

%% 3. Monte Carlo settings
Nmc = 3000;               % number of Monte Carlo samples
sigma_f = 5.0;            % excitation intensity

% Initial conditions
x0 = 0.0;
v0 = 0.0;

%% 4. Newmark-beta parameters (average acceleration method)
beta  = 1/4;
gamma = 1/2;

%% 5. Response storage
X = zeros(Nmc, Nt);       % displacement responses
V = zeros(Nmc, Nt);       % velocity responses
A = zeros(Nmc, Nt);       % acceleration responses

fprintf('Running Monte Carlo simulation...\n');

%% 6. Monte Carlo loop
for isamp = 1:Nmc
    
    % Generate random excitation: discrete white noise approximation
    % f_n = sigma_f * randn / sqrt(dt)
    f = sigma_f * randn(1, Nt) / sqrt(dt);
    
    % Initialize
    x = zeros(1, Nt);
    v = zeros(1, Nt);
    a = zeros(1, Nt);
    
    x(1) = x0;
    v(1) = v0;
    a(1) = (f(1) - c*v(1) - k*x(1)) / m;
    
    % Effective constants
    a0 = 1/(beta*dt^2);
    a1 = gamma/(beta*dt);
    a2 = 1/(beta*dt);
    a3 = 1/(2*beta) - 1;
    a4 = gamma/beta - 1;
    a5 = dt*(gamma/(2*beta) - 1);
    
    keff = k + a0*m + a1*c;
    
    % Time stepping
    for n = 1:Nt-1
        
        peff = f(n+1) ...
             + m*(a0*x(n) + a2*v(n) + a3*a(n)) ...
             + c*(a1*x(n) + a4*v(n) + a5*a(n));
        
        x(n+1) = peff / keff;
        a(n+1) = a0*(x(n+1)-x(n)) - a2*v(n) - a3*a(n);
        v(n+1) = v(n) + dt*((1-gamma)*a(n) + gamma*a(n+1));
    end
    
    X(isamp,:) = x;
    V(isamp,:) = v;
    A(isamp,:) = a;
    
    if mod(isamp,500)==0
        fprintf('  Completed sample %d / %d\n', isamp, Nmc);
    end
end

fprintf('Monte Carlo simulation completed.\n');

%% 7. Define response grid for PDF estimation
% You may adjust this range according to response amplitude
xmin = min(X(:));
xmax = max(X(:));

% Expand the range slightly for smooth visualization
margin = 0.1*(xmax - xmin + eps);
xmin = xmin - margin;
xmax = xmax + margin;

Nx = 300;                         % number of response-grid points
xgrid = linspace(xmin, xmax, Nx);

%% 8. Estimate PDF at each time instant using KDE
P = zeros(Nt, Nx);                % P(t_i, x_j)

fprintf('Estimating PDFs using kernel density estimation...\n');

for it = 1:Nt
    xt = X(:,it);
    
    % KDE estimate
    [f_pdf, xi] = ksdensity(xt, xgrid, 'Function', 'pdf');
    
    % Normalize to avoid numerical drift
    f_pdf = f_pdf / trapz(xi, f_pdf);
    
    P(it,:) = f_pdf;
    
    if mod(it,100)==0
        fprintf('  Completed time step %d / %d\n', it, Nt);
    end
end

fprintf('PDF estimation completed.\n');

%% 9. Probability consistency check
norm_val = trapz(xgrid, P, 2);

fprintf('\nNormalization statistics:\n');
fprintf('Min integral = %.8f\n', min(norm_val));
fprintf('Max integral = %.8f\n', max(norm_val));
fprintf('Mean integral = %.8f\n', mean(norm_val));

%% 10. Peak location and peak value
peak_loc = zeros(Nt,1);
peak_val = zeros(Nt,1);

for i = 1:Nt
    [peak_val(i), idx] = max(P(i,:));
    peak_loc(i) = xgrid(idx);
end

%% 11. Plot sample responses
figure('Color','w');
plot(t, X(1:20,:)', 'LineWidth', 0.8);
xlabel('Time t (s)');
ylabel('Displacement x(t)');
title('Sample displacement responses under stochastic excitation');
grid on;

%% 12. Plot mean and std of responses
mean_x = mean(X,1);
std_x  = std(X,0,1);

figure('Color','w');
plot(t, mean_x, 'k-', 'LineWidth', 2); hold on;
plot(t, mean_x + std_x, 'r--', 'LineWidth', 1.5);
plot(t, mean_x - std_x, 'r--', 'LineWidth', 1.5);
xlabel('Time t (s)');
ylabel('Displacement statistics');
title('Mean and mean \pm std of displacement response');
legend('Mean', 'Mean + Std', 'Mean - Std');
grid on;

%% 13. Plot probability density evolution surface
figure('Color','w');
surf(xgrid, t, P, 'EdgeColor', 'none');
xlabel('Response x');
ylabel('Time t (s)');
zlabel('p(x,t)');
title('Probability density evolution of displacement response');
view(135,30);
colorbar;
colormap(jet);

%% 14. Contour plot
figure('Color','w');
contourf(xgrid, t, P, 30, 'LineColor', 'none');
xlabel('Response x');
ylabel('Time t (s)');
title('Contour of displacement probability density evolution');
colorbar;
colormap(jet);

%% 15. PDF slices at selected times
time_slices = [0.1, 1.0, 2.0, 5.0, 10.0];
colors = lines(length(time_slices));

figure('Color','w'); hold on;
for kkk = 1:length(time_slices)
    [~, tidx] = min(abs(t - time_slices(kkk)));
    plot(xgrid, P(tidx,:), 'LineWidth', 2, 'Color', colors(kkk,:));
end
xlabel('Response x');
ylabel('p(x,t)');
title('PDF of displacement response at selected time instants');
legend(arrayfun(@(x) sprintf('t = %.1f s', x), time_slices, 'UniformOutput', false));
grid on;

%% 16. Peak location and peak value
figure('Color','w');
subplot(2,1,1);
plot(t, peak_loc, 'r-', 'LineWidth', 2);
xlabel('Time t (s)');
ylabel('Peak location');
title('Evolution of PDF peak location');
grid on;

subplot(2,1,2);
plot(t, peak_val, 'b-', 'LineWidth', 2);
xlabel('Time t (s)');
ylabel('Peak value');
title('Evolution of PDF peak value');
grid on;

%% 17. Export data for PINN training
[Tgrid, XgridMesh] = meshgrid(t, xgrid); %#ok<NASGU>

% Convert to (x, t, p) triplets
x_data = repmat(xgrid(:), Nt, 1);
t_data = kron(t(:), ones(Nx,1));
p_data = reshape(P', [], 1);

data_case3 = [x_data, t_data, p_data];

save('case3_sdof_random_pdf.mat', ...
    'm','c','k','t','xgrid','P','X','V','A','mean_x','std_x', ...
    'peak_loc','peak_val','data_case3');

writematrix(data_case3, 'case3_sdof_random_pdf.csv');

fprintf('\nData saved successfully:\n');
fprintf('  - case3_sdof_random_pdf.mat\n');
fprintf('  - case3_sdof_random_pdf.csv\n');

%% 18. Optional: save figures
% saveas(gcf, 'figure_name.png');
