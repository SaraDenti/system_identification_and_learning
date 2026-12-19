%% Systems Identification and Learning - Coursework 2026/27 - Part A
% Run this first section before any other one.

clear all; close all; clc;

syms a c lambda2 real
syms a1 a2 a3 real                  % AR parameters
syms Y1 Y2 Y3 E0 E1 real            % Y1 = y(t-1), Y2 = y(t-2), Y3 = y(t-3), E0 = e(t), E1 = e(t-1)
assumeAlso(a > -1 & a < 1);
assumeAlso(c > -1 & c < 1);
assumeAlso(lambda2 > 0);

% Numerical values (A4)
P    = [a c lambda2];
vals = [1/2, 1/3, 16];
num  = @(x) double(subs(x, P, vals));

% Covariance function of y (A1)
g0 = (1 + 2*a*c + c^2)/(1 - a^2)*lambda2;   % gamma_y(0) = var[y(t)]
g1 = (a + c)*(1 + a*c)/(1 - a^2)*lambda2;   % gamma_y(1)
g2 = a*g1;                                  % gamma_y(2)

% Expected values of all the products appearing in eps(t)^2
% E[y(t-i)^2] = gamma_y(0)
% E[y(t-1)y(t-2)] = E[y(t-2)y(t-3)] = gamma_y(1),  E[y(t-1)y(t-3)] = gamma_y(2)
% E[e(t)^2] = E[e(t-1)^2] = lambda2,  E[e(t)e(t-1)] = 0
% E[y(t-1)e(t-1)] = gamma_ey(0) = lambda2
% E[y(t-i)e(t-j)] = 0 for i > j (future noise)
monomials = [Y1^2, Y2^2, Y3^2, Y1*Y2, Y2*Y3, Y1*Y3, ...
             E0^2,    E1^2,    E0*E1, ...
             Y1*E0, Y1*E1,   Y2*E0, Y2*E1, Y3*E0, Y3*E1];
expect    = [g0,   g0,   g0,   g1,    g1,    g2, ...
             lambda2, lambda2, 0, ...
             0,     lambda2, 0,     0,     0,     0    ];
vars      = [Y1 Y2 Y3 E0 E1];


%% A2 - p = 1
eps_t = a*Y1 + E0 + c*E1 - a1*Y1;
J1    = expectedValue(expand(eps_t^2), vars, monomials, expect);

dJ1     = simplify(diff(J1, a1));
th1_A2  = prod(factor(simplify(solve(dJ1 == 0, a1))));
var1_A2 = simplify(subs(J1, a1, th1_A2));

disp('--- A2, p = 1 ---');
disp('J(theta1) =');       disp(J1);
disp('dJ/dtheta1 =');      disp(dJ1);
disp('theta1° =');         disp(th1_A2);
disp('var[eps] =');        disp(var1_A2);
fprintf('Numerical: theta1° = %.4f,  var[eps] = %.4f\n\n', num(th1_A2), num(var1_A2));
% Expected: theta1° = 0.6731,  var[eps] = 16.8547


%% A2 - p = 2
eps_t = a*Y1 + E0 + c*E1 - a1*Y1 - a2*Y2;
J2    = expectedValue(expand(eps_t^2), vars, monomials, expect);

gradJ2  = simplify(gradient(J2, [a1 a2]));
sol     = solve(gradJ2 == 0, [a1 a2]);
th2_A2  = [prod(factor(simplify(sol.a1))); prod(factor(simplify(sol.a2)))];
var2_A2 = simplify(subs(J2, [a1 a2], th2_A2.'));

disp('--- A2, p = 2 ---');
disp('J(theta2) =');       disp(J2);
disp('grad J =');          disp(gradJ2);
disp('theta2° =');         disp(th2_A2);
disp('var[eps] =');        disp(var2_A2);
fprintf('Numerical: theta2° = [%.4f, %.4f],  var[eps] = %.4f\n\n', num(th2_A2), num(var2_A2));
% Expected: theta2° = [0.8164, -0.2130],  var[eps] = 16.0902


%% A2 - p = 3
eps_t = a*Y1 + E0 + c*E1 - a1*Y1 - a2*Y2 - a3*Y3;
J3    = expectedValue(expand(eps_t^2), vars, monomials, expect);

gradJ3  = simplify(gradient(J3, [a1 a2 a3]));
sol     = solve(gradJ3 == 0, [a1 a2 a3]);
th3_A2  = [prod(factor(simplify(sol.a1))); ...
           prod(factor(simplify(sol.a2))); ...
           prod(factor(simplify(sol.a3)))];
var3_A2 = simplify(subs(J3, [a1 a2 a3], th3_A2.'));

disp('--- A2, p = 3 ---');
disp('J(theta3) =');       disp(J3);
disp('grad J =');          disp(gradJ3);
disp('theta3° =');         disp(th3_A2);
disp('var[eps] =');        disp(var3_A2);
fprintf('Numerical: theta3° = [%.4f, %.4f, %.4f],  var[eps] = %.4f\n\n', num(th3_A2), num(var3_A2));
% Expected: theta3° = [0.8315, -0.2706, 0.0706],  var[eps] = 16.0100


%% A3 - A1 quantities with e~(t) = 1 + e(t)
syms ybar_s real
ybar = solve(ybar_s == a*ybar_s + 1 + c, ybar_s);   % E[y] = a E[y] + E[e~] + c E[e~]

disp('--- A3, A1 quantities ---');
disp('ybar =');                            disp(ybar);
disp('var[y] = gamma_y(0) (unchanged) ='); disp(g0);
disp('gamma_y(1) (unchanged) =');          disp(g1);
disp('gamma_y(2) (unchanged) =');          disp(g2);


%% A3 - p = 1   (J_A3 = J_A2 + ybar^2 (1 - a1)^2)
J1_A3 = J1 + ybar^2*(1 - a1)^2;

th1_A3   = simplify(solve(diff(J1_A3, a1) == 0, a1));
mean1_A3 = simplify(ybar*(1 - th1_A3));                % E[eps]
var1_A3  = simplify(subs(J1, a1, th1_A3));             % var[eps] = J_A2(theta1°)

disp('--- A3, p = 1 ---');
disp('theta1° =');   disp(th1_A3);
disp('E[eps] =');    disp(mean1_A3);
disp('var[eps] =');  disp(var1_A3);


%% A3 - p = 2   (J_A3 = J_A2 + ybar^2 (1 - a1 - a2)^2)
J2_A3 = J2 + ybar^2*(1 - a1 - a2)^2;

sol      = solve(gradient(J2_A3, [a1 a2]) == 0, [a1 a2]);
th2_A3   = [simplify(sol.a1); simplify(sol.a2)];
mean2_A3 = simplify(ybar*(1 - sum(th2_A3)));
var2_A3  = simplify(subs(J2, [a1 a2], th2_A3.'));

disp('--- A3, p = 2 ---');
disp('theta2° =');   disp(th2_A3);
disp('E[eps] =');    disp(mean2_A3);
disp('var[eps] =');  disp(var2_A3);


%% A3 - p = 3   (J_A3 = J_A2 + ybar^2 (1 - a1 - a2 - a3)^2)
J3_A3 = J3 + ybar^2*(1 - a1 - a2 - a3)^2;

sol      = solve(gradient(J3_A3, [a1 a2 a3]) == 0, [a1 a2 a3]);
th3_A3   = [simplify(sol.a1); simplify(sol.a2); simplify(sol.a3)];
mean3_A3 = simplify(ybar*(1 - sum(th3_A3)));
var3_A3  = simplify(subs(J3, [a1 a2 a3], th3_A3.'));

disp('--- A3, p = 3 ---');
disp('theta3° =');   disp(th3_A3);
disp('E[eps] =');    disp(mean3_A3);
disp('var[eps] =');  disp(var3_A3);


%% A4 - Numerical values and spectrum
disp('--- A4 ---');
fprintf('ybar = 0\n');
fprintf('gamma_y(0) = var[y] = %.4f\n', num(g0));   % 30.8148
fprintf('gamma_y(1)          = %.4f\n', num(g1));   % 20.7407
fprintf('gamma_y(2)          = %.4f\n\n', num(g2)); % 10.3704

fprintf('AR(1): theta° = %.4f,                    var[eps] = %.4f\n', num(th1_A2), num(var1_A2));
fprintf('AR(2): theta° = [%.4f, %.4f],          var[eps] = %.4f\n', num(th2_A2), num(var2_A2));
fprintf('AR(3): theta° = [%.4f, %.4f, %.4f], var[eps] = %.4f\n', num(th3_A2), num(var3_A2));
fprintf('lambda^2 (lower bound)                   = %.4f\n', vals(3));

% True AR(inf) coefficients: alpha_k = (a+c)(-c)^(k-1)
k = 1:3;
fprintf('AR(inf) first coefficients: [%.4f, %.4f, %.4f]\n', ...
        (vals(1) + vals(2))*(-vals(2)).^(k-1));

% Spectrum
a_n = vals(1);  c_n = vals(2);  l2_n = vals(3);
w     = linspace(-pi, pi, 1000);
Gamma = l2_n*(1 + c_n^2 + 2*c_n*cos(w))./(1 + a_n^2 - 2*a_n*cos(w));

figure('Units', 'centimeters', 'Position', [2 2 16 8]);
plot(w, Gamma, 'LineWidth', 1.5);
grid on;
xlim([-pi pi]);
xticks([-pi -pi/2 0 pi/2 pi]);
xticklabels({'-\pi', '-\pi/2', '0', '\pi/2', '\pi'});
xlabel('\omega [rad/sample]');
ylabel('\Gamma_y(\omega)');
title('Spectrum of y(\cdot)');
exportgraphics(gcf, 'spectrum.pdf', 'ContentType', 'vector');

fprintf('Gamma_y(0) = %.4f,  Gamma_y(pi) = %.4f\n', ...
        l2_n*(1 + c_n)^2/(1 - a_n)^2, l2_n*(1 - c_n)^2/(1 + a_n)^2);
% Expected: Gamma_y(0) = 113.7778,  Gamma_y(pi) = 3.1605


%% Local functions (must stay at the end of the script)
function J = expectedValue(eps2, vars, monomials, expect)
% Replaces each product of y(t-i), e(t-j) in eps(t)^2 with its expected value
    [C, T] = coeffs(eps2, vars);
    J = sym(0);
    for k = 1:numel(T)
        idx = find(arrayfun(@(m) isequal(T(k), m), monomials), 1);
        if isempty(idx)
            error('Monomial %s not in the table', char(T(k)));
        end
        J = J + C(k)*expect(idx);
    end
    J = simplify(J);
end