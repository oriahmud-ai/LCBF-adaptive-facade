function out = verify_surrogate(d)
% Independent surrogate implementations (LSBoost ensemble, ARD Matern-5/2 GP) on the same seed-0 450/150 split
% as the Python study (dataset_600.csv of the v2 pipeline; design variables listed in design_vars.json).
D = readtable(fullfile(d, 'dataset_600.csv')); S = readtable(fullfile(d, 'surrogate_split.csv'));
vars = jsondecode(fileread(fullfile(d, 'design_vars.json')));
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
