%% Systems Identification and Learning - Coursework 2026/27 - Part B
% Run this first section before any other one.

clear all; close all; clc;
rng(1);                              % reproducible results

a = 1/2;  c = 1/3;  lambda2 = 16;    % true parameters
P = 3;                               % maximum AR order
M = 200;                             % number of batches

% Optimal PEM parameters from A2 (theta_p°)
theta_opt = {0.6731, [0.8164; -0.2130], [0.8315; -0.2706; 0.0706]};


%% B1 - Single simulation, N = 1000 and N = 2000
for N = [1000 2000]
    y = simulate_y(N, a, c, 'white', lambda2);
    fprintf('\n--- B1, single data set, N = %d ---\n', N);
    for p = 1:P
        th = LS_AR(y, p);
        fprintf('AR(%d): theta_hat = [%s]   theta° = [%s]\n', p, ...
            strjoin(compose('%.4f', th.'), ', '), ...
            strjoin(compose('%.4f', theta_opt{p}.'), ', '));
    end
end


%% B1 - 200 batches, N = 1000 and N = 2000
for N = [1000 2000]
    TH = cell(P,1);                              % TH{p}: p x M estimates
    for p = 1:P, TH{p} = zeros(p, M); end

    for i = 1:M
        y = simulate_y(N, a, c, 'white', lambda2);
        for p = 1:P
            TH{p}(:,i) = LS_AR(y, p);
        end
    end

    fprintf('\n--- B1, %d batches, N = %d ---\n', M, N);
    for p = 1:P
        th_mean = mean(TH{p}, 2);
        th_cov  = (TH{p} - th_mean)*(TH{p} - th_mean).'/M;   % 1/200 as in the text
        fprintf('AR(%d): mean = [%s]   theta° = [%s]\n', p, ...
            strjoin(compose('%.4f', th_mean.'), ', '), ...
            strjoin(compose('%.4f', theta_opt{p}.'), ', '));
        fprintf('       covariance =\n'); disp(th_cov);
    end
    results_B1.(sprintf('N%d', N)) = TH;          % stored for plots
end


%% B1 - Histograms of the estimates (white noise, N = 1000 vs N = 2000)
plot_hist(results_B1.N1000, results_B1.N2000, theta_opt, ...
          {'N = 1000', 'N = 2000'}, 'B1 (white noise): LS estimates over 200 batches');
exportgraphics(gcf, 'hist_B1.png', 'Resolution', 300);


%% B2 - Coloured noise e(t) = xi(t) - 1/2 xi(t-1), xi ~ WN(0, 9)
sigma2_xi = 9;

% Single data sets
for N = [1000 2000]
    y = simulate_y(N, a, c, 'coloured', sigma2_xi);
    fprintf('\n--- B2, single data set, N = %d ---\n', N);
    for p = 1:P
        th = LS_AR(y, p);
        fprintf('AR(%d): theta_hat = [%s]   theta° (A2) = [%s]\n', p, ...
            strjoin(compose('%.4f', th.'), ', '), ...
            strjoin(compose('%.4f', theta_opt{p}.'), ', '));
    end
end

% 200 batches
for N = [1000 2000]
    TH = cell(P,1);
    for p = 1:P, TH{p} = zeros(p, M); end

    for i = 1:M
        y = simulate_y(N, a, c, 'coloured', sigma2_xi);
        for p = 1:P
            TH{p}(:,i) = LS_AR(y, p);
        end
    end

    fprintf('\n--- B2, %d batches, N = %d ---\n', M, N);
    for p = 1:P
        th_mean = mean(TH{p}, 2);
        th_cov  = (TH{p} - th_mean)*(TH{p} - th_mean).'/M;
        fprintf('AR(%d): mean = [%s]   theta° (A2) = [%s]\n', p, ...
            strjoin(compose('%.4f', th_mean.'), ', '), ...
            strjoin(compose('%.4f', theta_opt{p}.'), ', '));
        fprintf('       covariance =\n'); disp(th_cov);
    end
    results_B2.(sprintf('N%d', N)) = TH;
end


%% B2 - Histograms of the estimates (coloured noise, N = 1000 vs N = 2000)
plot_hist(results_B2.N1000, results_B2.N2000, theta_opt, ...
          {'N = 1000', 'N = 2000'}, 'B2 (coloured noise): LS estimates over 200 batches');
exportgraphics(gcf, 'hist_B2.png', 'Resolution', 300);


%% B1 vs B2 - Histograms of the estimates (white vs coloured noise, N = 1000)
plot_hist(results_B1.N1000, results_B2.N1000, theta_opt, ...
          {'white noise (B1)', 'coloured noise (B2)'}, ...
          'White vs coloured noise: LS estimates over 200 batches, N = 1000');
exportgraphics(gcf, 'hist_B1_vs_B2.png', 'Resolution', 300);


%% Local functions (must stay at the end of the script)
function y = simulate_y(N, a, c, noise, s2)
% Simulates y(t) = a y(t-1) + e(t) + c e(t-1), t = 1..N, with y(0) = 0.
%   noise = 'white'    : e ~ WN(0, s2)
%   noise = 'coloured' : e(t) = xi(t) - 1/2 xi(t-1), xi ~ WN(0, s2)
    switch noise
        case 'white'
            e = sqrt(s2)*randn(N+1, 1);                 % e(0), ..., e(N)
        case 'coloured'
            xi = sqrt(s2)*randn(N+2, 1);                % xi(-1), ..., xi(N)
            e  = xi(2:end) - 0.5*xi(1:end-1);           % e(0), ..., e(N)
    end
    y = zeros(N+1, 1);                                  % y(0), ..., y(N)
    for t = 2:N+1
        y(t) = a*y(t-1) + e(t) + c*e(t-1);
    end
    y = y(2:end);                                       % y(1), ..., y(N)
end

function theta = LS_AR(y, p)
% Least Squares estimate of an AR(p) model y(t) = phi(t)' theta + xi(t)
    N   = length(y);
    Phi = zeros(N-p, p);
    for i = 1:p
        Phi(:, i) = y(p+1-i : N-i);                     % y(t-i), t = p+1..N
    end
    Y     = y(p+1:N);
    theta = (Phi.'*Phi) \ (Phi.'*Y);
end

function plot_hist(TH_A, TH_B, theta_opt, names, ttl)
% 3x3 grid: row p = AR(p) model, column i = parameter a_i
    figure('Units', 'centimeters', 'Position', [2 2 24 18]);
    tl = tiledlayout(3, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
    for p = 1:3
        for i = 1:p
            nexttile((p-1)*3 + i);
            histogram(TH_A{p}(i,:), 20, 'Normalization', 'pdf'); hold on;
            histogram(TH_B{p}(i,:), 20, 'Normalization', 'pdf');
            xline(theta_opt{p}(i), 'k--', 'LineWidth', 1.5);
            grid on;
            title(sprintf('AR(%d): a_%d', p, i));
            if i == 1, ylabel('pdf'); end
        end
    end
    lg = legend(names{1}, names{2}, '\theta^\circ (A2)');
    lg.Layout.Tile = 'east';
    title(tl, ttl);
end