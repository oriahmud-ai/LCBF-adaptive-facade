function verify_form_v3(jsonfile)
% FORM (HL-RF) and crude Monte Carlo for g = fy*W - theta*(mw*w + mg), lognormal fy and theta, Gumbel w (Eq. 7).
P = jsondecode(fileread(jsonfile));
mu_f = P.mu_fy; cv_f = P.cov_fy; mu_t = P.mu_theta; cv_t = P.cov_theta; mu_w = P.mu_w; cv_w = P.cov_w;
sl = @(cv) sqrt(log(1+cv^2)); zf = sl(cv_f); zt = sl(cv_t); lf = log(mu_f)-zf^2/2; lt = log(mu_t)-zt^2/2;
a = pi/(sqrt(6)*cv_w*mu_w); u0 = mu_w - 0.5772/a;
Tx = @(u) [exp(lf+zf*u(1)); exp(lt+zt*u(2)); u0 - log(-log(normcdf(u(3))))/a];
g = @(u) prod([1 0 0]*Tx(u))*P.W - [0 1 0]*Tx(u)*(P.mw*([0 0 1]*Tx(u)) + P.mg);
u = zeros(3,1);
for it = 1:200
    h = 1e-6; gr = zeros(3,1); g0 = g(u);
    for i = 1:3, e = zeros(3,1); e(i) = h; gr(i) = (g(u+e)-g0)/h; end
    un = (gr'*u - g0)/(gr'*gr)*gr; if norm(un-u) < 1e-8, u = un; break; end; u = un;
end
beta = norm(u);
rng(1); N = 2e6; U = randn(N,3); fy = exp(lf+zf*U(:,1)); th = exp(lt+zt*U(:,2)); w = u0 - log(-log(normcdf(U(:,3))))/a;
pf = mean(fy*P.W - th.*(P.mw*w + P.mg) < 0);
fprintf('FORM %-22s beta MATLAB %.4f Python %.4f | MC pf %.3e beta %.3f (Python MC beta %.3f)\n', P.label, beta, P.beta_python, pf, -norminv(pf), P.beta_mc_python);
end
