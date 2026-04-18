clc; clear; close all;

%% Case 1: 1D translational probability density transport problem
% Governing equation:
% p_t + c p_y = 0
% Initial condition:
% p(y,0) = Gaussian(mu0, sigma0)

%% Parameters
mu0    = -1.0;      % initial mean
sigma0 = 0.2;       % initial std
c      = 1.0;       % transport speed
ymin   = -3.0;
ymax   =  3.0;
T      =  2.0;

Ny = 401;           % spatial points
Nt = 201;           % time points

y = linspace(ymin, ymax, Ny);
t = linspace(0, T, Nt);

[Y, Tgrid] = meshgrid(y, t);

%% Exact solution
P = 1./(sqrt(2*pi)*sigma0) .* exp( - (Y - (mu0 + c*Tgrid)).^2 ./ (2*sigma0^2) );

%% Check normalization at each time
norm_val = trapz(y, P, 2);

fprintf('Case 1: normalization error statistics\n');
fprintf('Min integral = %.8f\n', min(norm_val));
fprintf('Max integral = %.8f\n', max(norm_val));
fprintf('Mean integral = %.8f\n', mean(norm_val));

%% Peak location and peak value
peak_loc = zeros(Nt,1);
peak_val = zeros(Nt,1);

for i = 1:Nt
    [peak_val(i), idx] = max(P(i,:));
    peak_loc(i) = y(idx);
end

%% Plot 1: surface
figure('Color','w');
surf(y, t, P, 'EdgeColor', 'none');
xlabel('Response y');
ylabel('Time t');
zlabel('p(y,t)');
title('Case 1: Exact probability density evolution');
view(135, 30);
colorbar;
colormap(jet);

%% Plot 2: contour
figure('Color','w');
contourf(y, t, P, 30, 'LineColor', 'none');
xlabel('Response y');
ylabel('Time t');
title('Case 1: Contour of probability density evolution');
colorbar;
colormap(jet);

%% Plot 3: several time slices
time_slices = [0, 0.5, 1.0, 1.5, 2.0];
colors = lines(length(time_slices));

figure('Color','w'); hold on;
for k = 1:length(time_slices)
    [~, tidx] = min(abs(t - time_slices(k)));
    plot(y, P(tidx,:), 'LineWidth', 2, 'Color', colors(k,:));
end
xlabel('Response y');
ylabel('p(y,t)');
title('Case 1: PDF at different time instants');
legend(arrayfun(@(x) sprintf('t = %.1f', x), time_slices, 'UniformOutput', false));
grid on;

%% Plot 4: peak location
figure('Color','w');
plot(t, peak_loc, 'r-', 'LineWidth', 2); hold on;
plot(t, mu0 + c*t, 'k--', 'LineWidth', 1.5);
xlabel('Time t');
ylabel('Peak location');
title('Case 1: Peak location evolution');
legend('Numerical peak', 'Analytical peak');
grid on;

%% Plot 5: peak value
figure('Color','w');
plot(t, peak_val, 'b-', 'LineWidth', 2);
xlabel('Time t');
ylabel('Peak value');
title('Case 1: Peak value evolution');
grid on;

%% Export training data
% Flatten the grid
Y_data = Y(:);
T_data = Tgrid(:);
P_data = P(:);

data_case1 = [Y_data, T_data, P_data];
save('case1_transport_data.mat', 'y', 't', 'P', 'data_case1');

writematrix(data_case1, 'case1_transport_data.csv');

fprintf('\nCase 1 data saved:\n');
fprintf('- case1_transport_data.mat\n');
fprintf('- case1_transport_data.csv\n');
