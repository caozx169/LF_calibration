datasets = {'20251222', '20260524', '20260526', '20260526_2'};
baseDir = 'D:\BBNC\Dataset';

for di = 1:numel(datasets)
    ds = datasets{di};
    stagePath = fullfile(baseDir, ds, 'center_calib_assets', 'center_stage_config.mat');
    fprintf('\n==== %s ====\n', ds);
    cfg = load(stagePath);
    rootpath = as_char(cfg.rootpath);
    squareSize = as_scalar(cfg.squareSize);
    focal = as_scalar(cfg.focal);

    [images_centerview, imageFiles, centeridx] = load_center_images(rootpath, cfg);
    [imagePoints, boardSize] = detectCheckerboardPoints(images_centerview, 'MinCornerMetric', 0.1);
    worldPoints = generateCheckerboardPoints(boardSize, squareSize);
    imageSize = [size(images_centerview, 1), size(images_centerview, 2)];
    initialK = [focal 0 0; 0 focal 0; imageSize(2) / 2 imageSize(1) / 2 1]';

    [cam2, ~, ~] = estimateCameraParameters(imagePoints, worldPoints, ...
        'InitialK', initialK, ...
        'ImageSize', imageSize, ...
        'NumRadialDistortionCoefficients', 2, ...
        'EstimateTangentialDistortion', false);
    report_camera('radial2', cam2, imagePoints, worldPoints);

    try
        [cam0, ~, ~] = estimateCameraParameters(imagePoints, worldPoints, ...
            'InitialK', initialK, ...
            'ImageSize', imageSize, ...
            'NumRadialDistortionCoefficients', 0, ...
            'EstimateTangentialDistortion', false);
        report_camera('radial0', cam0, imagePoints, worldPoints);
    catch ME
        fprintf('radial0 unsupported_or_failed: %s\n', ME.message);
        cleanIntr = cameraIntrinsics(cam2.Intrinsics.FocalLength, cam2.Intrinsics.PrincipalPoint, cam2.Intrinsics.ImageSize);
        report_clean_intrinsics('radial2_K_zero_dist', cleanIntr, imagePoints, worldPoints);
    end

    matPath = fullfile(baseDir, ds, 'center_calib_assets', 'iniCamPose.mat');
    saved = load(matPath, 'K', 'R_w2c', 't_w2c', 'reproj_error');
    fprintf('saved K=[%.6f %.6f %.6f %.6f], pose_reproj mean/median/max=[%.6f %.6f %.6f], centeridx=%d, files=%d\n', ...
        saved.K(1,1), saved.K(2,2), saved.K(1,3), saved.K(2,3), ...
        mean(saved.reproj_error), median(saved.reproj_error), max(saved.reproj_error), centeridx, numel(imageFiles));
end

function report_camera(label, cam, imagePoints, worldPoints)
    intr = cam.Intrinsics;
    rd = intr.RadialDistortion;
    fprintf('%s K=[%.6f %.6f %.6f %.6f], radial=[%.9g %.9g]\n', ...
        label, intr.FocalLength(1), intr.FocalLength(2), intr.PrincipalPoint(1), intr.PrincipalPoint(2), rd(1), rd(2));
    [errDist, errClean] = checker_reprojection_errors(cam, imagePoints, worldPoints);
    fprintf('%s checker err with_dist mean/median/max=[%.6f %.6f %.6f], zero_dist mean/median/max=[%.6f %.6f %.6f]\n', ...
        label, mean(errDist), median(errDist), max(errDist), mean(errClean), median(errClean), max(errClean));
end

function report_clean_intrinsics(label, intr, imagePoints, worldPoints)
    err = [];
    for ii = 1:size(imagePoints, 3)
        pts = imagePoints(:, :, ii);
        valid = all(isfinite(pts), 2);
        wp = worldPoints(valid, :);
        wp3 = [wp, zeros(size(wp, 1), 1)];
        [R, t] = extrinsics(pts(valid, :), wp, intr);
        pred = worldToImage(intr, R, t, wp3);
        err = [err; sqrt(sum((pred - pts(valid, :)) .^ 2, 2))]; %#ok<AGROW>
    end
    fprintf('%s checker err mean/median/max=[%.6f %.6f %.6f]\n', label, mean(err(:)), median(err(:)), max(err(:)));
end

function [errDist, errClean] = checker_reprojection_errors(cam, imagePoints, worldPoints)
    intr = cam.Intrinsics;
    cleanIntr = cameraIntrinsics(intr.FocalLength, intr.PrincipalPoint, intr.ImageSize);
    errDist = [];
    errClean = [];
    for ii = 1:size(imagePoints, 3)
        pts = imagePoints(:, :, ii);
        valid = all(isfinite(pts), 2);
        wp = worldPoints(valid, :);
        wp3 = [wp, zeros(size(wp, 1), 1)];
        R = cam.PatternExtrinsics(ii).R;
        t = cam.PatternExtrinsics(ii).Translation;
        predDist = worldToImage(cam, R, t, wp3, 'ApplyDistortion', true);
        errDist = [errDist; sqrt(sum((predDist - pts(valid, :)) .^ 2, 2))]; %#ok<AGROW>
        [R0, t0] = extrinsics(pts(valid, :), wp, cleanIntr);
        predClean = worldToImage(cleanIntr, R0, t0, wp3);
        errClean = [errClean; sqrt(sum((predClean - pts(valid, :)) .^ 2, 2))]; %#ok<AGROW>
    end
end

function [images_centerview, imageFiles, centeridx] = load_center_images(rootpath, cfg)
    imageFiles = dir(fullfile(rootpath, '*.png'));
    imageFiles = imageFiles(~endsWith({imageFiles.name}, '_wigner.png'));
    info = imfinfo(fullfile(rootpath, replace(imageFiles(1).name, '.png', '.tif')));
    if isfield(cfg, 'centerViewStackIndex')
        centeridx = as_scalar(cfg.centerViewStackIndex);
    else
        centeridx = floor(length(info) / 2) + 1;
    end
    images = cell(1, numel(imageFiles));
    for ii = 1:numel(imageFiles)
        tifPath = fullfile(rootpath, replace(imageFiles(ii).name, '.png', '.tif'));
        tmp = im2double(imread(tifPath, centeridx));
        tmp(tmp > 1) = 1;
        tmp(tmp < 0) = 0;
        images{ii} = tmp .^ (1 / 2.2);
    end
    images_centerview = cat(4, images{:});
end

function value = as_scalar(inputValue)
    value = double(inputValue);
    value = value(1);
end

function value = as_char(inputValue)
    if isstring(inputValue)
        value = char(inputValue);
    elseif iscell(inputValue)
        value = char(inputValue{1});
    else
        value = char(inputValue);
    end
end
