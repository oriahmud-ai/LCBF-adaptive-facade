function out = verify_rc(d)
% Independent re-implementation of the ISO 13790 hourly 5R1C step for one isolated zone, same hourly inputs.
P = jsondecode(fileread(fullfile(d, 'rc_zone.json'))); T = readtable(fullfile(d, 'rc_zone_hourly.csv'));
[Qh, Qc, Ta] = rc_pass(T, P, 20.0); [Qh, Qc, Ta] = rc_pass(T, P, Ta(end));
out = struct('zone', P.zone, 'max_abs_dTa_K', max(abs(Ta - T.py_Ta)), 'max_abs_dQh_W', max(abs(Qh - T.py_Qh)), 'max_abs_dQc_W', max(abs(Qc - T.py_Qc)), ...
             'annual_Qh_kWh_matlab', sum(Qh)/1000, 'annual_Qh_kWh_python', sum(T.py_Qh)/1000, 'annual_Qc_kWh_matlab', sum(Qc)/1000, 'annual_Qc_kWh_python', sum(T.py_Qc)/1000);
fprintf('5R1C %s: max|dTa| %.2e K, max|dQh| %.2e W, max|dQc| %.2e W\n', P.zone, out.max_abs_dTa_K, out.max_abs_dQh_W, out.max_abs_dQc_W);
end

function [Qh, Qc, Ta] = rc_pass(T, P, tm)
n = height(T); Qh = zeros(n,1); Qc = zeros(n,1); Ta = zeros(n,1);
for t = 1:n
    hve = T.Hve(t); H1 = 1/(1/hve + 1/P.Htris); H2 = H1 + P.Htrw; H3 = 1/(1/H2 + 1/P.Htrms);
    te = T.te(t); pia = T.phi_ia(t); pst = T.phi_st(t); pm = T.phi_m(t) + P.Hg * (T.tg(t) - te);
    a = P.Cm/3600 - 0.5*(H3 + P.Htrem); c = P.Cm/3600 + 0.5*(H3 + P.Htrem);
    f = @(ph) step(ph, tm, a, c, pm, pst, pia, te, hve, H1, H2, H3, P);
    [ta0, ~] = f(0); [ta1, ~] = f(1000); slope = (ta1 - ta0)/1000; ph = 0;
    if ta0 < T.hsp(t), ph = (T.hsp(t) - ta0)/slope; elseif ta0 > T.csp(t), ph = (T.csp(t) - ta0)/slope; end
    [Ta(t), tm] = f(ph);
    if ph > 0, Qh(t) = ph; else, Qc(t) = -ph; end
end
end

function [ta, tmn] = step(ph, tm, a, c, pm, pst, pia, te, hve, H1, H2, H3, P)
pmt = pm + P.Htrem*te + H3*(pst + P.Htrw*te + H1*((pia + ph)/hve + te))/H2;
tmn = (tm*a + pmt)/c; tmm = 0.5*(tmn + tm);
ts = (P.Htrms*tmm + pst + P.Htrw*te + H1*(te + (pia + ph)/hve))/(P.Htrms + P.Htrw + H1);
ta = (P.Htris*ts + hve*te + pia + ph)/(P.Htris + hve);
end
