% LCBF v3 MATLAB verification: run from LCBF_verification_v3\matlab_v3
diary('results_matlab_v3_log.txt'); fprintf('MATLAB %s  %s\n', version, datestr(now));
cases = {'harare','regensburg','xian'};
for c = 1:3
    fprintf('\n===== %s =====\n', cases{c});
    if isfile(fullfile(cases{c},'eq10_record.csv')), verify_eq10(fullfile(cases{c},'eq10_record.csv'), fullfile(cases{c},'eq10_ref.json')); end
    if isfile(fullfile(cases{c},'conformal.csv')), verify_conformal(fullfile(cases{c},'conformal.csv'), fullfile(cases{c},'conformal_ref.json')); end
    if isfile(fullfile(cases{c},'form.json')), verify_form_v3(fullfile(cases{c},'form.json')); end
end
diary off
