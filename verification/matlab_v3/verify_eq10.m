function out = verify_eq10(csvfile, reffile)
% Independent MATLAB implementation of Eq. (10), revised (per actuator) and original (aggregate first).
% csv columns: facade, area, ec (0/1), louvre (0/1), then 8760 tint states s_t and 8760 louvre states l_t per facade row
% (written by export_matlab_v3.py from control_records.npz). Compares with the Python values in reffile.
T = readmatrix(csvfile); ref = jsondecode(fileread(reffile));
A = T(:,1); ec = T(1,2); lv = T(1,3); S = T(:,4:4+8759); L = T(:,4+8760:4+2*8760-1);
na = ec + lv; w = A / sum(A);
m = (ec*abs(diff(S,1,2))/2 + lv*abs(diff(L,1,2))) / na;          % per facade, per step
mt = sum(m .* w, 1);
L1 = sum(mt); L2 = sqrt(sum(mt.^2));
comps = zeros(size(S));
if ec && lv, comps = (S/2 + L)/2; elseif ec, comps = S/2; else, comps = L; end
u = sum(comps .* w, 1); du = diff(u);
L1agg = sum(abs(du)); L2agg = sqrt(sum(du.^2));
ecch = sum(sum(diff(S,1,2) ~= 0)); lvm = sum(sum(diff(L,1,2) ~= 0));
out = struct('L1',L1,'L2',L2,'L1_agg',L1agg,'L2_agg',L2agg,'ec_changes',ecch,'louvre_moves',lvm);
f = fieldnames(out);
for k = 1:numel(f)
    p = ref.(f{k}); q = out.(f{k});
    fprintf('Eq10 %-12s MATLAB %14.6f  Python %14.6f  rel.err %.2e\n', f{k}, q, p, abs(q-p)/max(abs(p),1e-12));
end
end
