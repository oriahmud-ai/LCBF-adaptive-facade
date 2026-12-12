function out = verify_form(d)
% FORM design point by sequential quadratic programming (fmincon 'sqp') and importance sampling,
% limit state g = fy*W - theta*(m_unit*w + m_dead); fy, theta lognormal; w Gumbel (50-a maxima).
J = jsondecode(fileread(fullfile(d, 'frame.json')));
W = J.section.W; mu = J.m_unit; md = J.m_dead; wk = J.wk; FO = J.F_O;
Vw = 0.25; mth = 1.0; Vth = 0.10; Vfy = 0.06; fyr = 1.10;
sfy = sqrt(log(1 + Vfy^2)); mfy = log(FO * fyr) - 0.5 * sfy^2;
sth = sqrt(log(1 + Vth^2)); mt = log(mth) - 0.5 * sth^2;
muw = wk / (1 - 0.45 * Vw); aw = Vw * muw / 1.2825; uw = muw - 0.5772 * aw;
Tw = @(u3) uw - aw * log(-log(min(max(normcdf(u3), 1e-300), 1 - 1e-16)));
g = @(u) exp(mfy + sfy*u(1)) * W - exp(mt + sth*u(2)) * (mu * Tw(u(3)) + md);
opts = optimoptions('fmincon', 'Algorithm', 'sqp', 'Display', 'off', 'OptimalityTolerance', 1e-12, 'StepTolerance', 1e-14, 'ConstraintTolerance', 1e-10);
[us, fval] = fmincon(@(u) u * u', [0 0 1], [], [], [], [], [], [], @(u) deal([], g(u)), opts);
beta = sqrt(fval);
rng(0); n = 2e5; U = randn(n, 3) + us; fy = exp(mfy + sfy*U(:,1)); th = exp(mt + sth*U(:,2));
w = uw - aw * log(-log(min(max(normcdf(U(:,3)), 1e-300), 1 - 1e-16)));
fail = fy * W - th .* (mu * w + md) < 0; wt = exp(-0.5 * sum(U.^2, 2) + 0.5 * sum((U - us).^2, 2));
pf = mean(fail .* wt); beta_is = -norminv(pf);
out = struct('beta_matlab_sqp', beta, 'beta_python_hlrf', J.form.beta, 'abs_diff', abs(beta - J.form.beta), 'beta_matlab_IS', beta_is, 'u_star', us);
fprintf('FORM: beta SQP %.8f vs Python HL-RF %.8f (|d| %.2e); IS %.4f\n', beta, J.form.beta, out.abs_diff, beta_is);
end
