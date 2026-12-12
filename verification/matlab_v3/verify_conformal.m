function verify_conformal(csvfile, reffile)
% Finite-sample split-conformal margin, Eq. (11a): k = ceil((n+1)(1-alpha)), q = k-th smallest calibration residual;
% one-sided test coverage. csv columns: set (1 = calibration, 2 = test), y, yhat, output index; reffile has margins/coverage.
T = readmatrix(csvfile); ref = jsondecode(fileread(reffile)); names = fieldnames(ref);
for j = 1:numel(names)
    D = T(T(:,4) == j, :); rc = sort(D(D(:,1)==1,2) - D(D(:,1)==1,3)); n = numel(rc); k = ceil((n+1)*0.9);
    q = max(rc(min(k,n)), 0); te = D(D(:,1)==2,:); cov = mean(te(:,2) <= te(:,3) + q);
    fprintf('conformal %-12s q MATLAB %12.6f Python %12.6f | coverage MATLAB %.3f Python %.3f\n', names{j}, q, ref.(names{j}).margin, cov, ref.(names{j}).coverage);
end
end
