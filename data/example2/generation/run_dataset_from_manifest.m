function run_dataset_from_manifest(batchFilter, caseFilter, overwriteExisting, saveSolvedMph)
% ============================================================
% Exact manifest-based reconstruction of the submitted 400 cases
%
% Repository structure:
% fracture_sequence/
% ├─ dataset_time_random100_v1/
% ├─ dataset_time_add100_part1_v1/
% ├─ dataset_time_add100_part2_v1/
% ├─ dataset_time_add100_part3_v1/
% └─ fracture_temporal_growth24_400_v1/
%    ├─ code/
%    ├─ comsol_model/
%    └─ ...
%
% This script does not call rand(). It reads the preserved R, xc,
% and yc values from case_manifest_400_solved.csv, so it can
% reproduce the exact submitted case IDs even though the original
% MATLAB RNG seeds were not recorded.
% ============================================================

SCRIPT_DIR = fileparts(mfilename('fullpath'));
PROJECT_ROOT = fileparts(SCRIPT_DIR);
SEQUENCE_ROOT = fileparts(PROJECT_ROOT);

MODEL_PATH = fullfile( ...
    PROJECT_ROOT, ...
    'comsol_model', ...
    '00firstmodel_czm_BASE_time.mph' ...
);

MANIFEST_PATH = fullfile( ...
    SCRIPT_DIR, ...
    'manifests', ...
    'case_manifest_400_solved.csv' ...
);

% Optional function arguments:
%   batchFilter    = "" for all batches, or one batch folder name
%   caseFilter     = "" for all cases, or one exact case name
%   overwriteExisting = false by default
%   saveSolvedMph  = false by default because solved MPH files are large
%
% Examples:
%   run_dataset_from_manifest()
%   run_dataset_from_manifest("dataset_time_random100_v1", "r222_x685_y330")

if nargin < 1; batchFilter = ""; end
if nargin < 2; caseFilter = ""; end
if nargin < 3; overwriteExisting = false; end
if nargin < 4; saveSolvedMph = false; end

BATCH_FILTER = string(batchFilter);
CASE_FILTER = string(caseFilter);
OVERWRITE_EXISTING = logical(overwriteExisting);
SAVE_SOLVED_MPH = logical(saveSolvedMph);
SAVE_FAILED_MPH = false;

% COMSOL tags used by the baseline model.
MAX_TAG = 'max1';
TABLE_TAG = 'tbl1';
ANIM_TAG = 'anim1';

if ~isfile(MODEL_PATH)
    error('Baseline COMSOL model not found: %s', MODEL_PATH);
end

if ~isfile(MANIFEST_PATH)
    error('Case manifest not found: %s', MANIFEST_PATH);
end

T = readtable(MANIFEST_PATH, 'TextType', 'string');

requiredVars = ["batch_name", "case_name", "R", "xc", "yc"];
for v = requiredVars
    if ~ismember(v, string(T.Properties.VariableNames))
        error('Manifest is missing required column: %s', v);
    end
end

if strlength(BATCH_FILTER) > 0
    T = T(T.batch_name == BATCH_FILTER, :);
end

if strlength(CASE_FILTER) > 0
    T = T(T.case_name == CASE_FILTER, :);
end

if height(T) == 0
    error('No cases selected from manifest.');
end

fprintf('Manifest cases selected: %d\n', height(T));
fprintf('Baseline model: %s\n', MODEL_PATH);

batchNames = unique(T.batch_name, 'stable');

for b = 1:numel(batchNames)

    batchName = batchNames(b);
    batchRows = T(T.batch_name == batchName, :);

    rootFolder = fullfile(SEQUENCE_ROOT, batchName);
    casesFolder = fullfile(rootFolder, 'cases');
    csvFolder = fullfile(rootFolder, 'csv');

    if ~exist(rootFolder, 'dir'); mkdir(rootFolder); end
    if ~exist(casesFolder, 'dir'); mkdir(casesFolder); end
    if ~exist(csvFolder, 'dir'); mkdir(csvFolder); end

    casesCsv = fullfile(csvFolder, 'cases.csv');
    resultCell = cell(height(batchRows), 16);

    fprintf('\n====================================================\n');
    fprintf('Batch: %s\n', batchName);
    fprintf('Cases: %d\n', height(batchRows));
    fprintf('====================================================\n');

    for i = 1:height(batchRows)

        caseName = batchRows.case_name(i);
        R = batchRows.R(i);
        xc = batchRows.xc(i);
        yc = batchRows.yc(i);

        caseFolder = fullfile(casesFolder, caseName);
        framesFolder = fullfile(caseFolder, 'frames');
        metricsCsv = fullfile(caseFolder, 'frame_metrics.csv');
        modelFile = fullfile(caseFolder, 'model.mph');
        failedFile = fullfile(caseFolder, 'model_failed.mph');

        % Canonical portable paths stored in cases.csv.
        frameFolderRel = strrep(fullfile(batchName, 'cases', caseName, 'frames'), '\\', '/');
        metricsCsvRel = strrep(fullfile(batchName, 'cases', caseName, 'frame_metrics.csv'), '\\', '/');
        modelFileRel = strrep(fullfile(batchName, 'cases', caseName, 'model.mph'), '\\', '/');
        failedFileRel = strrep(fullfile(batchName, 'cases', caseName, 'model_failed.mph'), '\\', '/');

        existingComplete = ...
            isfolder(framesFolder) && ...
            isfile(metricsCsv);

        if existingComplete && ~OVERWRITE_EXISTING
            fprintf('[SKIP %d/%d] %s already exists.\n', ...
                i, height(batchRows), caseName);

            resultCell(i, :) = { ...
                caseName, i, R, xc, yc, ...
                "skipped_existing", 1, 1, ...
                NaN, NaN, ...
                frameFolderRel, metricsCsvRel, modelFileRel, ...
                NaN, "", batchName ...
            };

            continue;
        end

        if ~exist(caseFolder, 'dir'); mkdir(caseFolder); end
        if ~exist(framesFolder, 'dir'); mkdir(framesFolder); end

        status = "not_run";
        keep = 0;
        converged = 0;
        solveTimeMin = NaN;
        totalCaseTimeMin = NaN;
        nFrames = NaN;
        note = "";
        model = [];
        solvedOk = false;

        fprintf('\n[%d/%d] %s | R=%.3f, xc=%.3f, yc=%.3f\n', ...
            i, height(batchRows), caseName, R, xc, yc);

        caseTic = tic;

        try
            model = mphopen(MODEL_PATH);

            model.param.set('R', sprintf('%.3f[mm]', R));
            model.param.set('xc', sprintf('%.3f[mm]', xc));
            model.param.set('yc', sprintf('%.3f[mm]', yc));

            model.component('comp1').geom('geom1').run;
            model.component('comp1').mesh('mesh1').run;

            solveTic = tic;
            model.study('std1').run;
            solveTimeMin = toc(solveTic) / 60.0;

            solvedOk = true;
            converged = 1;

            model.result.export(ANIM_TAG).set('type', 'imageseq');
            model.result.export(ANIM_TAG).set('framesel', 'all');
            model.result.export(ANIM_TAG).set( ...
                'imagefilename', ...
                fullfile(framesFolder, 'phase.png') ...
            );
            model.result.export(ANIM_TAG).run;

            model.result.table(TABLE_TAG).clearTableData;
            model.result.numerical(MAX_TAG).set('table', TABLE_TAG);
            model.result.numerical(MAX_TAG).setResult;

            tbl = mphtable(model, TABLE_TAG);
            data = tbl.data;

            timeCol = data(:, 1);
            maxdCol = data(:, 2);
            nFrames = length(timeCol);

            frameId = (1:nFrames).';
            Tframe = table( ...
                frameId, ...
                timeCol, ...
                maxdCol, ...
                'VariableNames', {'frame_id', 'time', 'max_d'} ...
            );
            writetable(Tframe, metricsCsv);

            if SAVE_SOLVED_MPH
                mphsave(model, modelFile);
            end

            status = "solved";
            keep = 1;
            totalCaseTimeMin = toc(caseTic) / 60.0;

            fprintf( ...
                'SUCCESS | solve %.2f min | total %.2f min | frames %d\n', ...
                solveTimeMin, ...
                totalCaseTimeMin, ...
                nFrames ...
            );

        catch ME
            totalCaseTimeMin = toc(caseTic) / 60.0;

            msg = string(ME.message);
            msgLower = lower(char(msg));

            if contains(msgLower, 'mesh') || contains(msg, "網格")
                status = "mesh_failed";
            elseif contains(msgLower, 'solver') || ...
                    contains(msg, "求解") || ...
                    contains(msg, "收斂")
                status = "solver_failed";
            elseif contains(msgLower, 'export') || ...
                    contains(msgLower, 'imagefilename') || ...
                    contains(msg, "動畫")
                status = "export_failed";
            else
                status = "other_failed";
            end

            note = char(ME.message);

            fprintf('FAILED | %s | %s\n', caseName, status);
            fprintf('%s\n', ME.message);

            if SAVE_FAILED_MPH && ~isempty(model)
                try
                    mphsave(model, failedFile);
                catch
                end
            end
        end

        if SAVE_SOLVED_MPH && solvedOk
            mphPathOut = modelFileRel;
        elseif SAVE_FAILED_MPH && ~solvedOk
            mphPathOut = failedFileRel;
        else
            mphPathOut = "";
        end

        resultCell(i, :) = { ...
            caseName, i, R, xc, yc, ...
            status, keep, converged, ...
            solveTimeMin, totalCaseTimeMin, ...
            frameFolderRel, metricsCsvRel, mphPathOut, ...
            nFrames, note, batchName ...
        };

        Tout = cell2table( ...
            resultCell(1:i, :), ...
            'VariableNames', { ...
                'case_name', ...
                'manifest_row', ...
                'R', ...
                'xc', ...
                'yc', ...
                'status', ...
                'keep', ...
                'converged', ...
                'solve_time_min', ...
                'total_case_time_min', ...
                'frame_folder', ...
                'frame_metrics_csv', ...
                'mph_file', ...
                'n_frames', ...
                'note', ...
                'batch_name' ...
            } ...
        );

        writetable(Tout, casesCsv);
    end
end

fprintf('\nExact manifest-based reconstruction finished.\n');
end
