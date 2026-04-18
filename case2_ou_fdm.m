clc; clear; close all;

%% Numerical solver for OU Fokker-Planck equation using finite difference
% p_t = lambda * d/dy(y*p) + D * d^2p/dy^2

%% Parameters
mu0    = 1.5;
sigma0 = 0.15;
lambda = 1.0;
D      = 0.05;

ymin = -3.0;
ymax =  3.0;
T    =  2.0;

Ny = 401;
Nt = 2001;

y = linspace(ymin, ymax, Ny)';
t = linspace(0, T, Nt);

dy = y(2)-y(1);
dt = t(2)-t(1);

%% Initial condition
p0 = 1/(sqrt(2*pi)*sigma0) * exp(-(y-mu0).^2/(2*sigma0^2));
p0 = p0 / trapz(y,p0);

P = zeros(Ny,Nt);
P(:,1) = p0;

%% Build operator
% p_t = lambda * (p + y p_y) + D p_yy
%
% central difference for p_y, p_yy

e = ones(Ny,1);

% first derivative matrix
D1 = spdiags([-0.5*e, 0*e, 0.5*e], [-1 0 1], Ny, Ny) / dy;

% second derivative matrix
D2 = spdiags([e, -2*e, e], [-1 0 1], Ny, Ny) / dy^2;

% Neumann-like approximate boundary treatment
D1(1,:) = 0; D1(end,:) = 0;
D2(1,:) = 0; D2(end,:) = 0;

Ymat = spdiags(y, 0, Ny, Ny);

A = lambda*(speye(Ny) + Ymat*D1) + D*D2;

% Implicit Euler
I = speye(Ny);
M = (I - dt*A);

%% Time stepping
for n = 1:Nt-1
    P(:,n+1) = M \ P(:,n);

    % positivity correction
    P(:,n+1) = max(P(:,n+1), 0);

    % normalization
    P(:,n+1) = P(:,n+1) / trapz(y, P(:,n+1));
end

%% Exact solution for comparison
mu_t = mu0 * exp(-lambda*t);
sigma2_t = sigma0^2 * exp(-2*lambda*t) + (D/lambda)*(1-exp(-2*lambda*t));

P_exact = zeros(Ny,Nt);
for i = 1:Nt
    P_exact(:,i) = 1./(sqrt(2*pi*sigma2_t(i))) .* exp(-(y-mu_t(i)).^2./(2*sigma2_t(i)));
end

%% Relative L2 error
err = norm(P(:)-P_exact(:))/norm(P_exact(:));
fprintf('Relative L2 error = %.6e\n', err);

%% Plot contour numerical
figure('Color','w');
contourf(y, t, P', 30, 'LineColor','none');
xlabel('Response y');
ylabel('Time t');
title('Numerical solution of OU Fokker-Planck equation');
colorbar; colormap(jet);

%% Plot comparison at several times
time_slices = [0, 0.2, 0.5, 1.0, 2.0];
colors = lines(length(time_slices));

figure('Color','w');
for k = 1:length(time_slices)
    [~, tidx] = min(abs(t-time_slices(k)));
    subplot(2,3,k);
    plot(y, P_exact(:,tidx), 'k--', 'LineWidth', 1.5); hold on;
    plot(y, P(:,tidx), 'r-', 'LineWidth', 1.5);
    xlabel('y'); ylabel('p');
    title(sprintf('t = %.2f', time_slices(k)));
    legend('Exact','FDM');
    grid on;
end

%% Save data
save('case2_ou_fdm_reference.mat', 'y', 't', 'P', 'P_exact');
