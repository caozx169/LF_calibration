function run_center_calibration(stageConfigPath)
    cfg = load(stageConfigPath);
    rootpath = as_char(cfg.rootpath);
    if ~isfield(cfg, 'depthCacheRoot')
        error('center calibration requires cfg.depthCacheRoot for private .png/_x/_y/_z cache');
    end
    depthCacheRoot = as_char(cfg.depthCacheRoot);
    squareSize = as_scalar(cfg.squareSize);
    focal = as_scalar(cfg.focal);
    savename = as_char(cfg.savename);
    showFigures = isfield(cfg, 'showFigures') && logical(as_scalar(cfg.showFigures));
    saveFigures = ~isfield(cfg, 'saveFigures') || logical(as_scalar(cfg.saveFigures));
    diagnosticsDir = '';
    if isfield(cfg, 'diagnosticsDir')
        diagnosticsDir = as_char(cfg.diagnosticsDir);
        if ~isempty(diagnosticsDir) && ~exist(diagnosticsDir, 'dir')
            mkdir(diagnosticsDir);
        end
    end
    figVisible = ternary(showFigures, 'on', 'off');

    stackFiles = dir(fullfile(rootpath, '*.tif'));
    stackFiles = filter_public_tif_stacks(stackFiles);
    if isempty(stackFiles)
        error('No checkerboard tif stacks found under %s', rootpath);
    end

    filenum = length(stackFiles);
    images_centerview = cell(1, filenum);
    baseNames = cell(1, filenum);
    for i = 1:filenum
        baseNames{i} = erase(stackFiles(i).name, '.tif');
    end
    info = imfinfo(fullfile(rootpath, stackFiles(1).name));
    if isfield(cfg, 'centerViewStackIndex')
        centeridx = as_scalar(cfg.centerViewStackIndex);
    else
        centeridx = floor(length(info) / 2) + 1;
    end
    for i = 1:filenum
        tifPath = fullfile(rootpath, stackFiles(i).name);
        tmp = im2double(imread(tifPath, centeridx));
        tmp(tmp > 1) = 1;
        tmp(tmp < 0) = 0;
        images_centerview{i} = tmp .^ (1 / 2.2);
    end
    images_centerview = cat(4, images_centerview{:});

    [imagePoints, boardSize] = detectCheckerboardPoints(images_centerview, 'MinCornerMetric', 0.1);
    worldPoints = generateCheckerboardPoints(boardSize, squareSize);
    [camParams, ~, estimationErrors] = estimateCameraParameters(imagePoints, worldPoints, ...
        'InitialK', [focal 0 0; 0 focal 0; size(images_centerview, 2) / 2 size(images_centerview, 1) / 2 1]', ...
        'ImageSize', [size(images_centerview, 1), size(images_centerview, 2)], ...
        'NumRadialDistortionCoefficients', 2, ...
        'EstimateTangentialDistortion', false);

    fig = figure('Visible', figVisible);
    showReprojectionErrors(camParams);
    save_diagnostic_figure(fig, diagnosticsDir, 'center_reprojection_errors.png', saveFigures, showFigures);

    fig = figure('Visible', figVisible);
    showExtrinsics(camParams);
    save_diagnostic_figure(fig, diagnosticsDir, 'center_extrinsics.png', saveFigures, showFigures);

    images_depthview = cell(1, filenum);
    Xs = cell(1, filenum);
    Ys = cell(1, filenum);
    Zs = cell(1, filenum);
    for i = 1:filenum
        imgPath = fullfile(depthCacheRoot, [baseNames{i} '.png']);
        xPath = fullfile(depthCacheRoot, [baseNames{i} '_x.tif']);
        yPath = fullfile(depthCacheRoot, [baseNames{i} '_y.tif']);
        zPath = fullfile(depthCacheRoot, [baseNames{i} '_z.tif']);
        assert_file_exists(imgPath);
        assert_file_exists(xPath);
        assert_file_exists(yPath);
        assert_file_exists(zPath);
        img = imread(imgPath);
        images_depthview{i} = single(img);
        Xs{i} = imread(xPath);
        Ys{i} = imread(yPath);
        Zs{i} = imread(zPath);
    end
    images_depthview = single(cat(4, images_depthview{:}));
    Xs = cat(3, Xs{:});
    Ys = cat(3, Ys{:});
    Zs = cat(3, Zs{:});

    expectedPointCount = size(imagePoints, 1);
    images_points_centerview = nan(expectedPointCount, 2, filenum);
    images_points_depthview = nan(expectedPointCount, 2, filenum);
    valid_mask = false(1, filenum);
    for i = 1:filenum
        [centerPoints, ~, valid_centerview] = detectCheckerboardPoints(images_centerview(:, :, :, i), 'MinCornerMetric', 0.1);
        [depthPoints, ~, valid_depthview] = detectCheckerboardPoints(images_depthview(:, :, :, i));
        valid_center = valid_centerview && size(centerPoints, 1) == expectedPointCount && all(isfinite(centerPoints), 'all');
        valid_depth = valid_depthview && size(depthPoints, 1) == expectedPointCount && all(isfinite(depthPoints), 'all');
        if valid_center && valid_depth
            images_points_centerview(:, :, i) = centerPoints;
            images_points_depthview(:, :, i) = depthPoints;
            valid_mask(i) = true;
        end
    end

    images_centerview = images_centerview(:, :, :, valid_mask);
    images_points_centerview = images_points_centerview(:, :, valid_mask);
    images_depthview = images_depthview(:, :, :, valid_mask);
    images_points_depthview = images_points_depthview(:, :, valid_mask);
    Xs = Xs(:, :, valid_mask);
    Ys = Ys(:, :, valid_mask);
    Zs = Zs(:, :, valid_mask);
    filenum = sum(valid_mask);
    if filenum == 0
        error('No valid checkerboard pairs remained after filtering.');
    end

    pcCoord = zeros(1, 3);
    camCoord = zeros(1, 2);
    pnumt = 0;
    for i = 1:filenum
        X = Xs(:, :, i);
        Y = Ys(:, :, i);
        Z = Zs(:, :, i);
        for j = 1:size(images_points_depthview, 1)
            px = images_points_depthview(j, 1, i);
            py = images_points_depthview(j, 2, i);
            if isnan(px) || isnan(py)
                continue;
            end
            x_3d = interp2(X, px, py, 'linear', 0);
            y_3d = interp2(Y, px, py, 'linear', 0);
            z_3d = interp2(Z, px, py, 'linear', 0);
            if z_3d > 0
                pnumt = pnumt + 1;
                pcCoord(pnumt, 1) = x_3d;
                pcCoord(pnumt, 2) = -y_3d;
                pcCoord(pnumt, 3) = z_3d;
                camCoord(pnumt, 1) = images_points_centerview(j, 1, i);
                camCoord(pnumt, 2) = images_points_centerview(j, 2, i);
            end
        end
    end

    focalLength = camParams.Intrinsics.FocalLength;
    principalPt = camParams.Intrinsics.PrincipalPoint;
    imgSize = camParams.Intrinsics.ImageSize;
    cleanIntrinsics = cameraIntrinsics(focalLength, principalPt, imgSize);

    valid_mask = isfinite(camCoord(:, 1)) & isfinite(camCoord(:, 2)) & ...
        isfinite(pcCoord(:, 1)) & isfinite(pcCoord(:, 2)) & isfinite(pcCoord(:, 3));
    camCoord = camCoord(valid_mask, :);
    pcCoord = pcCoord(valid_mask, :);

    [estimated_rotation, estimated_translation, inlierIdx] = estimateWorldCameraPose(...
        camCoord, double(pcCoord), cleanIntrinsics, 'MaxReprojectionError', 10, 'MaxNumTrials', 1000);

    imagePoints = worldToImage(camParams, inv(estimated_rotation), -estimated_rotation * estimated_translation', pcCoord, 'ApplyDistortion', true);
    reproj_error = sqrt(sum((imagePoints - camCoord) .^ 2, 2));

    fig = figure('Visible', figVisible);
    histogram(reproj_error, 50);
    xlabel('Reprojection Error (pixels)');
    ylabel('Frequency');
    title('Histogram of Reprojection Errors');
    hold on;
    mean_error = mean(reproj_error);
    yl = ylim;
    plot([mean_error mean_error], yl, 'k--', 'LineWidth', 1);
    hold off;
    save_diagnostic_figure(fig, diagnosticsDir, 'center_reprojection_histogram.png', saveFigures, showFigures);

    R_w2c = estimated_rotation;
    t_w2c = -estimated_rotation * estimated_translation';
    T = eye(4);
    T(1:3, 1:3) = R_w2c;
    T(1:3, 4) = t_w2c;

    if isprop(camParams, 'Intrinsics')
        K = camParams.Intrinsics.K;
    else
        K = camParams.IntrinsicMatrix';
    end
    P = K * T(1:3, :);

    save(savename, 'T', 'K', 'P', 'camParams', 'R_w2c', 't_w2c', 'pcCoord', 'camCoord', 'inlierIdx', 'reproj_error', 'estimationErrors');
end

function save_diagnostic_figure(fig, diagnosticsDir, filename, saveFigures, showFigures)
    if saveFigures && ~isempty(diagnosticsDir)
        exportgraphics(fig, fullfile(diagnosticsDir, filename));
    end
    if ~showFigures
        close(fig);
    end
end

function value = as_char(value)
    if isstring(value)
        value = char(value);
    elseif iscell(value)
        value = char(value{1});
    end
end

function files = filter_public_tif_stacks(files)
    if isempty(files)
        return;
    end
    names = {files.name};
    sidecarMask = endsWith(names, '_interp.tif') | ...
        endsWith(names, '_z_proj.tif') | ...
        endsWith(names, '_x.tif') | ...
        endsWith(names, '_y.tif') | ...
        endsWith(names, '_z.tif');
    files = files(~sidecarMask);
end

function assert_file_exists(path)
    if ~exist(path, 'file')
        error('Required center depth cache file is missing: %s', path);
    end
end

function value = as_scalar(value)
    value = double(value(1));
end

function out = ternary(condition, trueValue, falseValue)
    if condition
        out = trueValue;
    else
        out = falseValue;
    end
end
