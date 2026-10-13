% E18 work-3 stage B: re-detect checkerboard corners on 0526_2 image-domain groups.
% Same detection recipe as E12 (detect_corners_groups.m), which mirrors
% algorithms/field_calib_matlab/run_field_calibration.m exactly:
%   im2double -> clip [0,1] -> .^(1/2.2) -> detectCheckerboardPoints(cat(4, views),
%   'MinCornerMetric', 0.1); NaN>10 invalid; per-view point-order flip vs center view
%   when max abs diff > 50 px; still >50 -> invalid.
% Groups: raw (production checker_remap) + zero / field_pnp / field_sl test-side +
% 10 strict-train groups cb25tr_f{0-4}_{field_pnp,field_sl} (train frames warped with
% the SAME field as the eval fold). Frames/pages read from manifest.json.
% Anchor: group "raw" must reproduce the production field_calibration.mat corners
% (checked downstream in the eval script).
% Writes detect/e18_detect_<group>.mat with pts_all (nf,88,2,37) MATLAB 1-based,
% valid (nf,1), reasons (nf,1 cellstr), frames (nf,1 cellstr), pages37.

base = 'D:/BBNC/LF_calibration_v2/tmp/calibration/20261005_0526_2_image_field';
out_dir = fullfile(base, 'detect');
if ~exist(out_dir, 'dir'); mkdir(out_dir); end

manifest = jsondecode(fileread(fullfile(base, 'manifest.json')));
frames = cellstr(string(manifest.frames));
pages37 = manifest.pages37_1based;
centerLocal = manifest.center_local_0based + 1;  % 1-based
numViews = numel(pages37);
nf = numel(frames);

groups = struct();
groups.raw = 'D:/BBNC/Dataset/20260526_2/checker_remap';
groups.zero = fullfile(base, 'stacks_local/05262_cb25_zero/checkerboard');
groups.field_pnp = fullfile(base, 'stacks_local/05262_cb25_field_pnp/checkerboard');
groups.field_sl = fullfile(base, 'stacks_local/05262_cb25_field_sl/checkerboard');
for f = 0:4
    groups.(sprintf('cb25tr_f%d_field_pnp', f)) = fullfile(base, sprintf('stacks_local/05262_cb25tr_f%d_field_pnp/checkerboard', f));
    groups.(sprintf('cb25tr_f%d_field_sl', f)) = fullfile(base, sprintf('stacks_local/05262_cb25tr_f%d_field_sl/checkerboard', f));
end
gnames = fieldnames(groups);

for gi = 1:numel(gnames)
    g = gnames{gi};
    gdir = groups.(g);
    is_train_group = ~isempty(regexp(g, '^cb25tr_f', 'once'));
    pts_all = nan(nf, 88, 2, numViews);
    valid = false(nf, 1);
    reasons = repmat({'unprocessed'}, nf, 1);
    n_done = 0;
    for i = 1:nf
        tifPath = fullfile(gdir, [frames{i} '.tif']);
        if ~exist(tifPath, 'file')
            reasons{i} = 'no_stack';  % strict-train dirs hold only non-fold frames
            continue;
        end
        viewsimgs = cell(1, numViews);
        for idx = 1:numViews
            tmp = im2double(imread(tifPath, pages37(idx)));
            tmp(tmp < 0) = 0;
            tmp(tmp > 1) = 1;
            viewsimgs{idx} = tmp .^ (1 / 2.2);
        end
        [imagePoints2D, ~] = detectCheckerboardPoints(cat(4, viewsimgs{:}), 'MinCornerMetric', 0.1);
        if sum(isnan(imagePoints2D(:))) > 10
            reasons{i} = 'too_many_nans';
            fprintf('[%s] %s invalid: too_many_nans\n', g, frames{i});
            continue;
        end
        if size(imagePoints2D, 3) ~= numViews || size(imagePoints2D, 1) ~= 88
            reasons{i} = 'unexpected_size';
            fprintf('[%s] %s invalid: unexpected_size\n', g, frames{i});
            continue;
        end
        ok = true;
        for idx = 1:numViews
            if max(abs(imagePoints2D(:, :, idx) - imagePoints2D(:, :, centerLocal)), [], 'all') > 50
                imagePoints2D(:, :, idx) = imagePoints2D(end:-1:1, :, idx);
            end
            if max(abs(imagePoints2D(:, :, idx) - imagePoints2D(:, :, centerLocal)), [], 'all') > 50
                ok = false;
                reasons{i} = 'inconsistent_view_order';
                fprintf('[%s] %s invalid: inconsistent_view_order (view %d)\n', g, frames{i}, idx);
                break;
            end
        end
        if ~ok
            continue;
        end
        pts_all(i, :, :, :) = imagePoints2D;
        valid(i) = true;
        reasons{i} = 'valid';
        n_done = n_done + 1;
    end
    save(fullfile(out_dir, ['e18_detect_' g '.mat']), 'pts_all', 'valid', 'reasons', 'frames', 'pages37', '-v7.3');
    fprintf('[%s] done: %d/%d valid\n', g, n_done, nf);
end
disp('all groups done');
