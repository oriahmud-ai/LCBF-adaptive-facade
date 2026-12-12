function out = verify_surrogate(d)
% Independent surrogate implementations (LSBoost ensemble, ARD Matern-5/2 GP) on the same 450/150 split.
D = readtable(fullfile(d, 'dataset_600.csv')); S = readtable(fullfile(d, 'surrogate_split.csv'));
vars = setdiff(D.Properties.VariableNames, {'WLC','upfront','B4','C','B6','B6_el','B6_gas','LCC','capex','heat_kwh_m2','cool_kwh_m2', ...
    'elec_kwh_m2','gas_kwh_m2','pv_kwh_m2','self_consumption','import_y1_kwh_m2','kwp_roof','kwp_bipv','a13','eui_kwh_m2','UDI','fglare', ...
    'overheat_h','L1','L2','ec_changes','frame_kg','t_eval','prior_WLC','prior_LCC'}, 'stable');
X = D{:, vars}; tr = S.idx(strcmp(S.set, 'train')) + 1; te = S.idx(strcmp(S.set, 'test')) + 1;
mu = mean(X(tr,:)); sd = std(X(tr,:)); sd(sd == 0) = 1; Z = (X - mu) ./ sd;
outs = {'WLC','LCC','UDI','overheat_h','L1'}; out = struct('variables', {vars});
for k = 1:numel(outs)
    y = D.(outs{k});
    m1 = fitrensemble(Z(tr,:), y(tr), 'Method', 'LSBoost', 'NumLearningCycles', 400, 'LearnRate', 0.05, 'Learners', templateTree('MaxNumSplits', 7));
    p1 = predict(m1, Z(te,:));
    m2 = fitrgp(Z(tr,:), y(tr), 'KernelFunction', 'ardmatern52', 'Standardize', true);
    p2 = predict(m2, Z(te,:));
    r2 = @(p) 1 - sum((p - y(te)).^2) / sum((y(te) - mean(y(te))).^2);
    out.(outs{k}) = struct('R2_LSBoost', r2(p1), 'R2_GP', r2(p2), 'CVRMSE_LSBoost', 100*sqrt(mean((p1 - y(te)).^2))/mean(y(te)), 'CVRMSE_GP', 100*sqrt(mean((p2 - y(te)).^2))/mean(y(te)));
    fprintf('surrogate %s: R2 LSBoost %.4f, GP %.4f\n', outs{k}, r2(p1), r2(p2));
end
end
