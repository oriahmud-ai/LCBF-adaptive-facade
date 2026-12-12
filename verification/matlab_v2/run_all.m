% LCBF v2 independent verification in MATLAB (R2026a): three cases, v2 data. Run from this folder:
%   >> run_all
% Inputs: ./harare, ./regensburg, ./xian exported by scripts/export_matlab_v2.py, identical to the Python inputs.
% Outputs: ./results_matlab_v2.json and ./results_matlab_v2_log.txt
clear; clc; root = fileparts(mfilename('fullpath')); cd(root);
diary(fullfile(root, 'results_matlab_v2_log.txt')); diary on;
fprintf('MATLAB %s, %s\n', version, datestr(now));
cases = {'harare', 'regensburg', 'xian'}; R = struct();
for c = 1:numel(cases)
    cs = cases{c}; d = fullfile(root, cs); fprintf('\n===== %s =====\n', cs);
    t0 = tic; fr = verify_frame(d); fr.time_s = toc(t0);
    t0 = tic; fo = verify_form(d); fo.time_s = toc(t0);
    t0 = tic; rc = verify_rc(d); rc.time_s = toc(t0);
    t0 = tic; su = verify_surrogate(d); su.time_s = toc(t0);
    R.(cs) = struct('frame', fr, 'form', fo, 'rc5r1c', rc, 'surrogate', su);
end
fid = fopen(fullfile(root, 'results_matlab_v2.json'), 'w'); fprintf(fid, '%s', jsonencode(R, 'PrettyPrint', true)); fclose(fid);
diary off;
