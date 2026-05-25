function test_matlab_checkerboard_blur_robustness()
%TEST_MATLAB_CHECKERBOARD_BLUR_ROBUSTNESS
% Synthetic checkerboard benchmark for Matlab detectCheckerboardPoints.
%
% The benchmark isolates the detector from remap/camera-coordinate issues:
% inner-corner ground truth is analytically known, then the image is blurred
% with increasing defocus strength before detection.

repoRoot = fileparts(fileparts(mfilename('fullpath')));
outDir = fullfile(repoRoot, 'debug', 'matlab_checkerboard_blur_robustness');
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

rng(0);

patternCols = 11;              % inner corners
patternRows = 8;
squarePx = 48;                 % rendered target square size
marginPx = 80;
supersample = 4;               % anti-aliased ground truth rendering
imageSize = [
    marginPx * 2 + (patternRows + 1) * squarePx, ...
    marginPx * 2 + (patternCols + 1) * squarePx ...
];

blurSigmas = [0 0.5 1 1.5 2 2.5 3 4 5 6 8 10 12];
diskRadii = [0 1 2 3 4 5 6 8 10 12 15];

[baseImage, gtCorners] = render_checkerboard(patternCols, patternRows, squarePx, marginPx, supersample);
imwrite(baseImage, fullfile(outDir, 'synthetic_checkerboard_base.png'));

rows = {};
rows(end + 1, :) = {
    'blur_type', 'blur_value', 'detected', 'board_cols', 'board_rows', ...
    'num_points', 'mean_err_px', 'median_err_px', 'p95_err_px', ...
    'max_err_px', 'mean_dx_px', 'mean_dy_px', 'std_dx_px', 'std_dy_px'
};

allSummary = [];
caseIdx = 0;
for sigma = blurSigmas
    caseIdx = caseIdx + 1;
    if sigma == 0
        img = baseImage;
    else
        img = imgaussfilt(baseImage, sigma, 'FilterSize', 2 * ceil(3 * sigma) + 1);
    end
    [summary, overlay] = evaluate_case(img, gtCorners, patternCols, patternRows);
    rows(end + 1, :) = row_from_summary('gaussian_sigma', sigma, summary); %#ok<AGROW>
    allSummary = [allSummary; caseIdx, 1, sigma, summary.detected, summary.meanErr, summary.p95Err, summary.maxErr]; %#ok<AGROW>
    imwrite(img, fullfile(outDir, sprintf('case_gaussian_sigma_%04.1f.png', sigma)));
    if ~isempty(overlay)
        imwrite(overlay, fullfile(outDir, sprintf('overlay_gaussian_sigma_%04.1f.png', sigma)));
    end
end

for radius = diskRadii
    caseIdx = caseIdx + 1;
    if radius == 0
        img = baseImage;
    else
        h = fspecial('disk', radius);
        img = imfilter(baseImage, h, 'replicate', 'conv');
    end
    [summary, overlay] = evaluate_case(img, gtCorners, patternCols, patternRows);
    rows(end + 1, :) = row_from_summary('disk_radius', radius, summary); %#ok<AGROW>
    allSummary = [allSummary; caseIdx, 2, radius, summary.detected, summary.meanErr, summary.p95Err, summary.maxErr]; %#ok<AGROW>
    imwrite(img, fullfile(outDir, sprintf('case_disk_radius_%04.1f.png', radius)));
    if ~isempty(overlay)
        imwrite(overlay, fullfile(outDir, sprintf('overlay_disk_radius_%04.1f.png', radius)));
    end
end

writecell(rows, fullfile(outDir, 'matlab_checkerboard_blur_summary.csv'));
save(fullfile(outDir, 'matlab_checkerboard_blur_summary.mat'), ...
    'allSummary', 'blurSigmas', 'diskRadii', 'gtCorners', 'patternCols', 'patternRows', 'squarePx');
plot_summary(outDir, blurSigmas, diskRadii);

fprintf('Saved Matlab checkerboard blur robustness artifacts to:\n%s\n', outDir);
end

function [image, gtCorners] = render_checkerboard(patternCols, patternRows, squarePx, marginPx, supersample)
ssSquare = squarePx * supersample;
ssMargin = marginPx * supersample;
numCols = patternCols + 1;
numRows = patternRows + 1;
height = ssMargin * 2 + numRows * ssSquare;
width = ssMargin * 2 + numCols * ssSquare;
hi = zeros(height, width, 'single');

for row = 1:numRows
    for col = 1:numCols
        val = mod(row + col, 2);
        y0 = ssMargin + (row - 1) * ssSquare + 1;
        y1 = ssMargin + row * ssSquare;
        x0 = ssMargin + (col - 1) * ssSquare + 1;
        x1 = ssMargin + col * ssSquare;
        hi(y0:y1, x0:x1) = val;
    end
end

image = imresize(hi, 1 / supersample, 'box');

gtCorners = zeros(patternCols * patternRows, 2, 'single');
idx = 1;
for row = 1:patternRows
    for col = 1:patternCols
        gtCorners(idx, :) = [marginPx + col * squarePx + 0.5, marginPx + row * squarePx + 0.5];
        idx = idx + 1;
    end
end
end

function [summary, overlay] = evaluate_case(image, gtCorners, patternCols, patternRows)
summary = struct( ...
    'detected', false, ...
    'boardCols', NaN, ...
    'boardRows', NaN, ...
    'numPoints', 0, ...
    'meanErr', NaN, ...
    'medianErr', NaN, ...
    'p95Err', NaN, ...
    'maxErr', NaN, ...
    'meanDx', NaN, ...
    'meanDy', NaN, ...
    'stdDx', NaN, ...
    'stdDy', NaN);
overlay = [];

try
    [points, boardSize] = detectCheckerboardPoints(image);
catch err
    warning('detectCheckerboardPoints failed with exception: %s', err.message);
    return;
end

if isempty(points)
    return;
end

summary.detected = true;
summary.boardRows = boardSize(1);
summary.boardCols = boardSize(2);
summary.numPoints = size(points, 1);

if ~isequal(boardSize, [patternRows + 1, patternCols + 1]) && ~isequal(boardSize, [patternRows, patternCols])
    % Different Matlab releases report boardSize differently. We only score
    % when the detected point count matches the analytic ground truth.
end
if size(points, 1) ~= size(gtCorners, 1)
    overlay = make_overlay(image, gtCorners, points);
    return;
end

[matchedPoints, matchErr] = match_points_to_gt(points, gtCorners);
if any(~isfinite(matchErr)) || max(matchErr) > 0.5 * median(diff(unique(gtCorners(:, 1))))
    overlay = make_overlay(image, gtCorners, points);
    return;
end

delta = matchedPoints - gtCorners;
err = sqrt(sum(delta .^ 2, 2));
summary.meanErr = mean(err);
summary.medianErr = median(err);
summary.p95Err = prctile(err, 95);
summary.maxErr = max(err);
summary.meanDx = mean(delta(:, 1));
summary.meanDy = mean(delta(:, 2));
summary.stdDx = std(delta(:, 1));
summary.stdDy = std(delta(:, 2));
overlay = make_overlay(image, gtCorners, matchedPoints);
end

function [matchedPoints, matchErr] = match_points_to_gt(points, gtCorners)
% Greedy unique nearest-neighbor matching. The synthetic square pitch is much
% larger than the expected subpixel error, so this is a point-order neutral
% way to score detector accuracy.
n = size(gtCorners, 1);
matchedPoints = nan(size(gtCorners), 'like', gtCorners);
matchErr = nan(n, 1);

pairRows = zeros(n * n, 1);
pairCols = zeros(n * n, 1);
pairDist = zeros(n * n, 1);
idx = 1;
for gtIdx = 1:n
    for pointIdx = 1:n
        delta = points(pointIdx, :) - gtCorners(gtIdx, :);
        pairRows(idx) = gtIdx;
        pairCols(idx) = pointIdx;
        pairDist(idx) = sqrt(sum(delta .^ 2));
        idx = idx + 1;
    end
end

[pairDist, order] = sort(pairDist);
pairRows = pairRows(order);
pairCols = pairCols(order);
usedGt = false(n, 1);
usedPoint = false(n, 1);
for idx = 1:numel(pairDist)
    gtIdx = pairRows(idx);
    pointIdx = pairCols(idx);
    if usedGt(gtIdx) || usedPoint(pointIdx)
        continue;
    end
    matchedPoints(gtIdx, :) = points(pointIdx, :);
    matchErr(gtIdx) = pairDist(idx);
    usedGt(gtIdx) = true;
    usedPoint(pointIdx) = true;
    if all(usedGt)
        break;
    end
end
end

function row = row_from_summary(blurType, blurValue, s)
row = {
    blurType, blurValue, logical(s.detected), s.boardCols, s.boardRows, ...
    s.numPoints, s.meanErr, s.medianErr, s.p95Err, s.maxErr, ...
    s.meanDx, s.meanDy, s.stdDx, s.stdDy
};
end

function overlay = make_overlay(image, gtCorners, points)
rgb = repmat(im2uint8(mat2gray(image)), 1, 1, 3);
overlay = rgb;
if ~isempty(points)
    overlay = insertMarker(overlay, points, 'o', 'Color', 'red', 'Size', 5);
end
overlay = insertMarker(overlay, gtCorners, '+', 'Color', 'green', 'Size', 5);
end

function plot_summary(outDir, blurSigmas, diskRadii)
summary = readtable(fullfile(outDir, 'matlab_checkerboard_blur_summary.csv'));
fig = figure('Visible', 'off', 'Position', [100, 100, 1300, 520]);

subplot(1, 2, 1);
mask = strcmp(summary.blur_type, 'gaussian_sigma') & summary.detected;
plot(summary.blur_value(mask), summary.mean_err_px(mask), '-o', 'DisplayName', 'mean');
hold on;
plot(summary.blur_value(mask), summary.p95_err_px(mask), '-s', 'DisplayName', 'p95');
plot(summary.blur_value(mask), summary.max_err_px(mask), '-^', 'DisplayName', 'max');
xlabel('Gaussian sigma / px');
ylabel('corner error / px');
title('Matlab detectCheckerboardPoints vs Gaussian blur');
grid on;
legend('Location', 'northwest');
xlim([min(blurSigmas), max(blurSigmas)]);

subplot(1, 2, 2);
mask = strcmp(summary.blur_type, 'disk_radius') & summary.detected;
plot(summary.blur_value(mask), summary.mean_err_px(mask), '-o', 'DisplayName', 'mean');
hold on;
plot(summary.blur_value(mask), summary.p95_err_px(mask), '-s', 'DisplayName', 'p95');
plot(summary.blur_value(mask), summary.max_err_px(mask), '-^', 'DisplayName', 'max');
xlabel('Defocus disk radius / px');
ylabel('corner error / px');
title('Matlab detectCheckerboardPoints vs disk defocus');
grid on;
legend('Location', 'northwest');
xlim([min(diskRadii), max(diskRadii)]);

saveas(fig, fullfile(outDir, 'matlab_checkerboard_blur_error_curves.png'));
close(fig);
end
