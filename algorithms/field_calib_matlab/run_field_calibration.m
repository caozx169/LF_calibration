function run_field_calibration(stageConfigPath)
    cfg = load(stageConfigPath);
    rootpaths = as_cellstr(cfg.rootpaths);
    if isempty(rootpaths)
        error('No rootpaths were provided for field calibration.');
    end
    savename = as_char(cfg.savename);
    squareSize = as_scalar(cfg.squareSize);
    gridSize = as_scalar(cfg.gridSize);
    centeruv = double(cfg.centeruv(:)');
    blockSize = double(cfg.blockSize(:)');
    depthMin = as_scalar(cfg.depthMin);
    depthMax = as_scalar(cfg.depthMax);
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

    files_path = {};
    for r = 1:length(rootpaths)
        rootpath = strtrim(rootpaths{r});
        if isempty(rootpath)
            continue;
        end
        if ~isfolder(rootpath)
            error('Field calibration rootpath does not exist: %s', rootpath);
        end
        files = dir(fullfile(rootpath, '*.tif'));
        files = filter_public_tif_stacks(files);
        for i = 1:length(files)
            baseName = erase(files(i).name, '.tif');
            tifPath = fullfile(rootpath, [baseName '.tif']);
            depthPath = fullfile(rootpath, [baseName '_z_proj.tif']);
            if ~exist(tifPath, 'file')
                error('Field calibration stack is missing: %s', tifPath);
            end
            if ~exist(depthPath, 'file')
                error('Field calibration stack is missing projected depth sidecar: %s', depthPath);
            end
            files_path{end + 1, 1} = tifPath; %#ok<AGROW>
        end
    end
    if isempty(files_path)
        error('No checkerboard tif stacks found for field calibration.');
    end
    fprintf('[field] collected %d public tif stacks from %d roots.\n', length(files_path), length(rootpaths));

    if isfield(cfg, 'preprocessViewidxs') && isfield(cfg, 'fieldViewidxs') && isfield(cfg, 'fieldUvs')
        preprocessViewidxs = double(cfg.preprocessViewidxs(:)');
        fieldViewidxs = double(cfg.fieldViewidxs(:)');
        uvs = double(cfg.fieldUvs);
        viewidxs = fieldViewidxs(:);
        viewsidx = zeros(size(fieldViewidxs));
        for idx = 1:length(fieldViewidxs)
            stackIdx = find(preprocessViewidxs == fieldViewidxs(idx), 1);
            if isempty(stackIdx)
                error('fieldViewidx %d is not present in preprocessViewidxs.', fieldViewidxs(idx));
            end
            viewsidx(idx) = stackIdx;
        end
    else
        viewGridSize = as_scalar(cfg.viewGridSize);
        viewRadius = floor(viewGridSize / 2);
        [gu, gv] = meshgrid(-viewRadius:viewRadius, -viewRadius:viewRadius); %#ok<ASGLU>
        uv_offsets = [gv(:), gu(:)];
        uvs = centeruv + uv_offsets;
        viewidxs = sub2ind([gridSize, gridSize], uvs(:, 2), uvs(:, 1));
        viewsidx = sub2ind([gridSize, gridSize], uvs(:, 2), uvs(:, 1));
    end
    uv_offsets = uvs - centeruv;
    numViews = length(viewsidx);
    centerViewLocalIdx = find(all(uv_offsets == 0, 2));

    impts2d = cell(length(files_path), 1);
    valid_files = zeros(length(files_path), 1);
    invalid_reasons = repmat({'unprocessed'}, length(files_path), 1);
    imageSize = [];

    fprintf('[field] starting checkerboard corner detection on %d stacks and %d views.\n', length(files_path), numViews);
    for i = 1:length(files_path)
        fprintf('[field] detect corners %d/%d: %s\n', i, length(files_path), files_path{i});
        viewsimgs = cell(1, numViews);
        for idx = 1:numViews
            tmp = im2double(imread(files_path{i}, viewsidx(idx)));
            tmp(tmp < 0) = 0;
            tmp(tmp > 1) = 1;
            viewsimgs{idx} = tmp .^ (1 / 2.2);
        end
        if isempty(imageSize)
            imageSize = size(viewsimgs{1});
        end

        [imagePoints2D, ~] = detectCheckerboardPoints(cat(4, viewsimgs{:}), 'MinCornerMetric', 0.1);
        if sum(isnan(imagePoints2D(:))) > 10
            invalid_reasons{i} = 'too_many_nans';
            continue;
        end
        if size(imagePoints2D, 3) ~= length(viewsidx)
            invalid_reasons{i} = 'unexpected_view_count';
            continue;
        end
        valid_files(i) = 1;
        invalid_reasons{i} = 'valid';
        for idx = 1:numViews
            if max(abs(imagePoints2D(:, :, idx) - imagePoints2D(:, :, centerViewLocalIdx)), [], 'all') > 50
                imagePoints2D(:, :, idx) = imagePoints2D(end:-1:1, :, idx);
            end
            if max(abs(imagePoints2D(:, :, idx) - imagePoints2D(:, :, centerViewLocalIdx)), [], 'all') > 50
                valid_files(i) = 0;
                invalid_reasons{i} = 'inconsistent_view_order';
                break;
            end
        end
        impts2d{i} = imagePoints2D;
    end
    fprintf('[field] corner detection done: valid=%d invalid=%d.\n', sum(valid_files > 0), sum(valid_files == 0));

    depths = cell(length(files_path), 1);
    fprintf('[field] sampling projected depths for valid stacks.\n');
    for i = 1:length(files_path)
        if valid_files(i) == 0
            continue;
        end
        fprintf('[field] sample depths %d/%d: %s\n', i, length(files_path), files_path{i});
        depth_img = resolve_depth_proj(files_path{i});
        subs = impts2d{i}(:, :, centerViewLocalIdx);
        subs(isnan(subs)) = 1;
        tmpind = sub2ind(size(depth_img), round(subs(:, 2)), round(subs(:, 1)));
        depths{i} = depth_img(tmpind);
    end

    impts2d_valid = impts2d(valid_files > 0);
    depths_valid = depths(valid_files > 0);
    valid_files_path = files_path(valid_files > 0);
    if isempty(impts2d_valid)
        error('No valid field calibration samples remained after filtering.');
    end
    impts2d_valid = cat(1, impts2d_valid{:});
    depths_valid = cat(1, depths_valid{:});
    fprintf('[field] concatenated valid corners: points=%d, valid_sources=%d.\n', size(impts2d_valid, 1), length(valid_files_path));

    disparitys = zeros(numViews, size(impts2d_valid, 1), 2);
    disparitys_valid = zeros(numViews, size(impts2d_valid, 1), 2);
    norm_disparitys = zeros(numViews, size(impts2d_valid, 1), 1);
    norm_disparitys_valid = zeros(numViews, size(impts2d_valid, 1), 1);
    nonCenterIdx = find(any(uv_offsets ~= 0, 2));
    numNonCenter = length(nonCenterIdx);
    for idx = 1:numViews
        disparitys(idx, :, :) = impts2d_valid(:, :, idx) - impts2d_valid(:, :, centerViewLocalIdx);
        disparitys_valid(idx, :, :) = isfinite(impts2d_valid(:, :, idx)) & isfinite(impts2d_valid(:, :, centerViewLocalIdx));
        uv = uv_offsets(idx, :);
        if any(uv ~= 0)
            uv_norm = norm(uv);
            uv_dir = uv / uv_norm;
            disp_xy = squeeze(disparitys(idx, :, :));
            norm_disparitys(idx, :, :) = (disp_xy(:, 1) * uv_dir(2) + disp_xy(:, 2) * uv_dir(1)) / uv_norm;
            norm_disparitys_valid(idx, :, :) = all(squeeze(disparitys_valid(idx, :, :)), 2);
        end
    end

    numBlocksX = ceil(imageSize(2) / blockSize(2));
    numBlocksY = ceil(imageSize(1) / blockSize(1));
    blockPoints = cell(numBlocksY, numBlocksX);
    refpoints = impts2d_valid(:, :, centerViewLocalIdx);
    for i = 1:size(refpoints, 1)
        if ~isnan(refpoints(i, 1)) && ~isnan(refpoints(i, 2))
            blockX = ceil(refpoints(i, 1) / blockSize(2));
            blockY = ceil(refpoints(i, 2) / blockSize(1));
            blockX = min(max(blockX, 1), numBlocksX);
            blockY = min(max(blockY, 1), numBlocksY);
            blockPoints{blockY, blockX} = [blockPoints{blockY, blockX}; i]; %#ok<AGROW>
        end
    end

    block_sample_count = zeros(numBlocksX, numBlocksY);
    for i = 1:numBlocksX
        for j = 1:numBlocksY
            block_sample_count(i, j) = numel(blockPoints{j, i});
        end
    end

    model_a = zeros(numBlocksX, numBlocksY);
    model_b = zeros(numBlocksX, numBlocksY);
    model_c = zeros(numBlocksX, numBlocksY);
    fieldoffset = zeros(numBlocksX, numBlocksY, numViews, 2);
    block_fit_sample_count = zeros(numBlocksX, numBlocksY);
    block_initial_fit_sample_count = zeros(numBlocksX, numBlocksY);
    block_residual_reject_count = zeros(numBlocksX, numBlocksY);
    block_residual_reject_ratio = zeros(numBlocksX, numBlocksY);
    block_residual_reject_applied = false(numBlocksX, numBlocksY);
    block_depth_bin_count_before = zeros(numBlocksX, numBlocksY, 5);
    block_depth_bin_count_after = zeros(numBlocksX, numBlocksY, 5);
    block_fallback_mask = false(numBlocksX, numBlocksY);
    block_residual_rms = nan(numBlocksX, numBlocksY);

    residualRejectMadK = 3;
    residualRejectAbsFloor = 0.05;
    residualRejectMaxRatio = 0.20;
    residualRejectMinSamples = 20;
    residualRejectMinBadViews = 2;
    depthBinCount = 5;

    centerx = round(numBlocksX / 2);
    centery = round(numBlocksY / 2);
    center_points = blockPoints{centery, centerx};
    if isempty(center_points)
        error('Center block is empty; cannot fit center field model.');
    end
    fprintf('[field] fitting center block (%d,%d) with %d raw points.\n', centerx, centery, numel(center_points));

    x_center = repmat(depths_valid(center_points), [1, numViews]);
    y_center = permute(disparitys(:, center_points, :), [2, 1, 3]);
    vmask_center = norm_disparitys_valid(:, center_points)';
    vmask_center = (sum(isnan(y_center), [2, 3]) == 0) & (sum(vmask_center, [2]) == numNonCenter) & (x_center(:, 1) > depthMin) & (x_center(:, 1) < depthMax);
    x_center = x_center(vmask_center, :);
    y_center = y_center(vmask_center, :, :);
    center_initial_fit_sample_count = size(x_center, 1);
    [center_a, center_b, center_c, center_offset] = obj_aberration(double(x_center), double(y_center), uv_offsets);
    [~, center_norm_disp_initial, center_residual_initial] = compute_field_residual( ...
        x_center, y_center, uv_offsets, nonCenterIdx, numNonCenter, center_a, center_b, center_c, center_offset);
    [center_keep_mask, center_reject_stats] = residual_outlier_keep_mask( ...
        center_residual_initial, x_center(:, 1), residualRejectMadK, residualRejectAbsFloor, ...
        residualRejectMaxRatio, residualRejectMinSamples, residualRejectMinBadViews, depthBinCount);
    if center_reject_stats.applied
        x_center = x_center(center_keep_mask, :);
        y_center = y_center(center_keep_mask, :, :);
        [center_a, center_b, center_c, center_offset] = obj_aberration(double(x_center), double(y_center), uv_offsets);
    end
    center_depth_bin_count_before = center_reject_stats.depth_bin_count_before;
    center_depth_bin_count_after = center_reject_stats.depth_bin_count_after;
    center_residual_reject_count = center_reject_stats.reject_count;
    center_residual_reject_ratio = center_reject_stats.reject_ratio;
    center_residual_reject_applied = center_reject_stats.applied;
    fprintf('[field] center fit done: initial=%d final=%d rejected=%d applied=%d.\n', ...
        center_initial_fit_sample_count, size(x_center, 1), center_reject_stats.reject_count, center_reject_stats.applied);
    center_norm_disp_before = compute_norm_disp(y_center, uv_offsets, nonCenterIdx);
    center_y_offset = y_center + reshape(center_offset, 1, [], 2);
    center_norm_disp = compute_norm_disp(center_y_offset, uv_offsets, nonCenterIdx);
    center_prediction = center_a * (x_center(:, 1) + center_b) .^ (-1) + center_c;
    center_prediction = repmat(center_prediction, [1, numNonCenter]);
    center_residual = center_norm_disp - center_prediction;

    global_depth_values = [];
    global_norm_disp_before = [];
    global_norm_disp_after = [];
    global_residuals = [];

    for i = 1:numBlocksX
        for j = 1:numBlocksY
            points = blockPoints{j, i};
            fprintf('[field] fitting block x=%d/%d y=%d/%d raw_points=%d.\n', i, numBlocksX, j, numBlocksY, numel(points));
            if isempty(points)
                model_a(i, j) = center_a;
                model_b(i, j) = center_b;
                model_c(i, j) = center_c;
                fieldoffset(i, j, :, :) = center_offset;
                block_fallback_mask(i, j) = true;
                fprintf('[field] block x=%d y=%d fallback: empty block.\n', i, j);
                continue;
            end
            x = repmat(depths_valid(points), [1, numViews]);
            y = permute(disparitys(:, points, :), [2, 1, 3]);
            vmask = norm_disparitys_valid(:, points)';
            vmask = (sum(isnan(y), [2, 3]) == 0) & (sum(vmask, [2]) == numNonCenter) & (x(:, 1) > depthMin) & (x(:, 1) < depthMax);
            x = double(x(vmask, :));
            y = double(y(vmask, :, :));
            block_initial_fit_sample_count(i, j) = size(x, 1);
            block_fit_sample_count(i, j) = size(x, 1);
            if size(x, 1) < 3
                model_a(i, j) = center_a;
                model_b(i, j) = center_b;
                model_c(i, j) = center_c;
                fieldoffset(i, j, :, :) = center_offset;
                block_fallback_mask(i, j) = true;
                fprintf('[field] block x=%d y=%d fallback: fit_samples=%d < 3.\n', i, j, size(x, 1));
                continue;
            end
            [fitresult, offset, norm_disp_before, norm_disp, residual] = fit_block_field_model( ...
                x, y, uv_offsets, nonCenterIdx, numNonCenter, center_a, center_b, center_c);
            [keep_mask, reject_stats] = residual_outlier_keep_mask( ...
                residual, x(:, 1), residualRejectMadK, residualRejectAbsFloor, ...
                residualRejectMaxRatio, residualRejectMinSamples, residualRejectMinBadViews, depthBinCount);
            block_residual_reject_count(i, j) = reject_stats.reject_count;
            block_residual_reject_ratio(i, j) = reject_stats.reject_ratio;
            block_residual_reject_applied(i, j) = reject_stats.applied;
            block_depth_bin_count_before(i, j, :) = reject_stats.depth_bin_count_before;
            block_depth_bin_count_after(i, j, :) = reject_stats.depth_bin_count_after;
            if reject_stats.applied
                x = x(keep_mask, :);
                y = y(keep_mask, :, :);
                block_fit_sample_count(i, j) = size(x, 1);
                [fitresult, offset, norm_disp_before, norm_disp, residual] = fit_block_field_model( ...
                    x, y, uv_offsets, nonCenterIdx, numNonCenter, center_a, center_b, center_c);
            end

            model_a(i, j) = fitresult.a;
            model_b(i, j) = fitresult.b;
            model_c(i, j) = fitresult.c;
            fieldoffset(i, j, :, :) = offset;
            block_residual_rms(i, j) = sqrt(mean(residual(:) .^ 2, 'omitnan'));

            global_depth_values = [global_depth_values; reshape(repmat(x(:, 1), [1, numNonCenter]), [], 1)]; %#ok<AGROW>
            global_norm_disp_before = [global_norm_disp_before; norm_disp_before(:)]; %#ok<AGROW>
            global_norm_disp_after = [global_norm_disp_after; norm_disp(:)]; %#ok<AGROW>
            global_residuals = [global_residuals; residual(:)]; %#ok<AGROW>
            fprintf('[field] block x=%d y=%d fit done: initial=%d final=%d rejected=%d fallback=%d rms=%.6f.\n', ...
                i, j, block_initial_fit_sample_count(i, j), block_fit_sample_count(i, j), ...
                block_residual_reject_count(i, j), block_fallback_mask(i, j), block_residual_rms(i, j));
        end
    end
    fprintf('[field] block fitting complete. Generating diagnostics and saving outputs.\n');

    uv_index_base = 1;
    uv_order = 'vu';
    offset_component_order = 'xy';
    block_axis_order = 'xy';
    image_size = [imageSize(1), imageSize(2)];
    block_size = blockSize;
    block_centers_xy = zeros(numBlocksX, numBlocksY, 2);
    for blockX = 1:numBlocksX
        for blockY = 1:numBlocksY
            x0 = (blockX - 1) * blockSize(2) + 1;
            y0 = (blockY - 1) * blockSize(1) + 1;
            x1 = min(blockX * blockSize(2), imageSize(2));
            y1 = min(blockY * blockSize(1), imageSize(1));
            block_centers_xy(blockX, blockY, :) = [(x0 + x1) / 2, (y0 + y1) / 2];
        end
    end

    summaryLines = build_summary_lines( ...
        files_path, invalid_reasons, valid_files, block_sample_count, block_initial_fit_sample_count, ...
        block_fit_sample_count, block_residual_reject_count, block_residual_reject_ratio, ...
        block_residual_reject_applied, block_fallback_mask, depths_valid, depthMin, depthMax, ...
        center_initial_fit_sample_count, center_residual_reject_count, center_residual_reject_ratio, ...
        center_residual_reject_applied, center_depth_bin_count_before, center_depth_bin_count_after);
    save_summary_text(diagnosticsDir, 'sample_validity_summary.txt', summaryLines, saveFigures);

    fig = figure('Visible', figVisible);
    scatter(refpoints(:, 1), refpoints(:, 2), 8, 'filled');
    hold on;
    draw_block_grid(imageSize, blockSize, numBlocksX, numBlocksY);
    set(gca, 'YDir', 'reverse');
    xlim([1 imageSize(2)]);
    ylim([1 imageSize(1)]);
    axis image;
    title('Center-view corner coverage');
    xlabel('x');
    ylabel('y');
    save_diagnostic_figure(fig, diagnosticsDir, 'center_refpoints_coverage.png', saveFigures, showFigures);

    fig = figure('Visible', figVisible);
    histogram(depths_valid, 40);
    xline(depthMin, '--r', 'depthMin');
    xline(depthMax, '--r', 'depthMax');
    xlabel('Depth');
    ylabel('Count');
    title('Depth histogram');
    save_diagnostic_figure(fig, diagnosticsDir, 'depth_histogram.png', saveFigures, showFigures);

    save_heatmap_figure(block_sample_count, 'Block sample count', diagnosticsDir, 'block_sample_count.png', saveFigures, showFigures);
    save_heatmap_figure(block_initial_fit_sample_count, 'Block initial fit sample count', diagnosticsDir, 'block_initial_fit_sample_count.png', saveFigures, showFigures);
    save_heatmap_figure(block_fit_sample_count, 'Block fit sample count', diagnosticsDir, 'block_fit_sample_count.png', saveFigures, showFigures);
    save_heatmap_figure(block_residual_reject_count, 'Block residual reject count', diagnosticsDir, 'block_residual_reject_count.png', saveFigures, showFigures);
    save_heatmap_figure(block_residual_reject_ratio, 'Block residual reject ratio', diagnosticsDir, 'block_residual_reject_ratio.png', saveFigures, showFigures);
    save_heatmap_figure(double(block_residual_reject_applied), 'Block residual reject applied', diagnosticsDir, 'block_residual_reject_applied.png', saveFigures, showFigures);
    save_heatmap_figure(double(block_fallback_mask), 'Block fallback mask', diagnosticsDir, 'block_fallback_mask.png', saveFigures, showFigures);
    save_heatmap_figure(block_residual_rms, 'Block residual RMS', diagnosticsDir, 'block_residual_rms.png', saveFigures, showFigures);

    save_heatmap_figure(model_a, 'a', diagnosticsDir, 'a_heatmap.png', saveFigures, showFigures);
    save_heatmap_figure(model_b, 'b', diagnosticsDir, 'b_heatmap.png', saveFigures, showFigures);
    save_heatmap_figure(model_c, 'c', diagnosticsDir, 'c_heatmap.png', saveFigures, showFigures);

    fig = figure('Visible', figVisible);
    tiledlayout(1, 2);
    nexttile;
    scatter(reshape(repmat(x_center(:, 1), [1, numNonCenter]), [], 1), center_norm_disp_before(:), 8, '.');
    xlabel('Depth');
    ylabel('Normalized disparity');
    title('Center block before correction');
    nexttile;
    scatter(reshape(repmat(x_center(:, 1), [1, numNonCenter]), [], 1), center_norm_disp(:), 8, '.');
    xlabel('Depth');
    ylabel('Normalized disparity');
    title('Center block after correction');
    save_diagnostic_figure(fig, diagnosticsDir, 'center_block_norm_disp_before_after.png', saveFigures, showFigures);

    fig = figure('Visible', figVisible);
    histogram(center_residual(:), 40);
    xlabel('Residual');
    ylabel('Count');
    title('Center block residual histogram');
    save_diagnostic_figure(fig, diagnosticsDir, 'center_block_residual_histogram.png', saveFigures, showFigures);

    if ~isempty(global_depth_values)
        fig = figure('Visible', figVisible);
        tiledlayout(1, 2);
        nexttile;
        scatter(global_depth_values, global_norm_disp_before, 6, '.');
        xlabel('Depth');
        ylabel('Normalized disparity');
        title('Global before correction');
        nexttile;
        scatter(global_depth_values, global_norm_disp_after, 6, '.');
        xlabel('Depth');
        ylabel('Normalized disparity');
        title('Global after correction');
        save_diagnostic_figure(fig, diagnosticsDir, 'global_norm_disp_before_after.png', saveFigures, showFigures);

        fig = figure('Visible', figVisible);
        scatter(global_depth_values, global_residuals, 6, '.');
        xlabel('Depth');
        ylabel('Residual');
        title('Global residual vs depth');
        save_diagnostic_figure(fig, diagnosticsDir, 'global_residual_vs_depth.png', saveFigures, showFigures);
    end

    a = model_a;
    b = model_b;
    c = model_c;
    fprintf('[field] saving field calibration mat: %s\n', savename);
    save(savename, 'a', 'b', 'c', 'fieldoffset', 'disparitys', 'norm_disparitys', ...
        'norm_disparitys_valid', 'depths_valid', 'impts2d_valid', 'blockPoints', 'files_path', 'valid_files', ...
        'valid_files_path', 'invalid_reasons', 'block_sample_count', 'block_initial_fit_sample_count', ...
        'block_fit_sample_count', 'block_residual_reject_count', 'block_residual_reject_ratio', ...
        'block_residual_reject_applied', 'block_depth_bin_count_before', 'block_depth_bin_count_after', ...
        'block_fallback_mask', 'block_residual_rms', 'center_initial_fit_sample_count', ...
        'center_residual_reject_count', 'center_residual_reject_ratio', 'center_residual_reject_applied', ...
        'center_depth_bin_count_before', 'center_depth_bin_count_after', ...
        'center_norm_disp_initial', 'center_residual_initial', ...
        'center_norm_disp_before', 'center_norm_disp', 'center_residual', ...
        'uvs', 'viewidxs', 'uv_offsets', 'uv_index_base', 'uv_order', 'offset_component_order', 'block_axis_order', ...
        'image_size', 'block_size', 'block_centers_xy');

    coefname = fullfile(fileparts(savename), 'coef.mat');
    coef = struct();
    coef.a = -model_a(centerx, centery);
    coef.b = model_b(centerx, centery);
    coef.c = -model_c(centerx, centery);
    fprintf('[field] saving coef mat: %s\n', coefname);
    save(coefname, '-struct', 'coef');
    fprintf('[field] field calibration complete.\n');
end

function [fitresult, offset, norm_disp_before, norm_disp, residual] = fit_block_field_model(x, y, uv_offsets, nonCenterIdx, numNonCenter, center_a, center_b, center_c)
    [~, ~, ~, offset] = obj_aberration(x, y, uv_offsets, center_a, center_b, center_c);
    [norm_disp_before, norm_disp, residual] = compute_field_residual( ...
        x, y, uv_offsets, nonCenterIdx, numNonCenter, center_a, center_b, center_c, offset);
    [xData, yData] = prepareCurveData(reshape(repmat(x(:, 1), [1, numNonCenter]), [], 1), norm_disp(:));
    ft = fittype('a*(x+b)^(-1)+c', 'independent', 'x', 'dependent', 'y');
    opts = fitoptions('Method', 'NonlinearLeastSquares');
    opts.Robust = 'Bisquare';
    opts.Display = 'Off';
    opts.Lower = [center_a 0 -Inf];
    opts.Upper = [center_a 0 Inf];
    opts.StartPoint = [center_a, center_b, center_c];
    fitresult = fit(xData, yData, ft, opts);
    prediction = fitresult.a * (x(:, 1) + fitresult.b) .^ (-1) + fitresult.c;
    prediction = repmat(prediction, [1, numNonCenter]);
    residual = norm_disp - prediction;
end

function [norm_disp_before, norm_disp, residual] = compute_field_residual(x, y, uv_offsets, nonCenterIdx, numNonCenter, a, b, c, offset)
    norm_disp_before = compute_norm_disp(y, uv_offsets, nonCenterIdx);
    y_offset = y + reshape(offset, 1, [], 2);
    norm_disp = compute_norm_disp(y_offset, uv_offsets, nonCenterIdx);
    prediction = a * (x(:, 1) + b) .^ (-1) + c;
    prediction = repmat(prediction, [1, numNonCenter]);
    residual = norm_disp - prediction;
end

function [keepMask, stats] = residual_outlier_keep_mask(residual, depths, madK, absFloor, maxRejectRatio, minSamples, minBadViews, depthBinCount)
    depths = depths(:);
    numSamples = size(residual, 1);
    stats = struct();
    stats.attempted = numSamples >= minSamples;
    stats.applied = false;
    stats.reject_count = 0;
    stats.reject_ratio = 0;
    stats.depth_bin_count_before = depth_bin_counts(depths, true(numSamples, 1), depthBinCount);
    stats.depth_bin_count_after = stats.depth_bin_count_before;
    keepMask = true(numSamples, 1);
    if ~stats.attempted
        return;
    end

    residualMedian = median(residual, 1, 'omitnan');
    residualDev = abs(residual - residualMedian);
    residualMad = median(residualDev, 1, 'omitnan');
    thresholds = madK * max(residualMad, absFloor);
    badByView = residualDev > thresholds;
    badMask = sum(badByView, 2) >= minBadViews;
    rejectCount = sum(badMask);
    rejectRatio = rejectCount / numSamples;
    candidateKeep = ~badMask;

    stats.reject_count = rejectCount;
    stats.reject_ratio = rejectRatio;
    stats.depth_bin_count_after = depth_bin_counts(depths, candidateKeep, depthBinCount);

    if rejectCount == 0
        return;
    end
    if rejectRatio > maxRejectRatio
        return;
    end
    if sum(candidateKeep) < 3
        return;
    end
    keepMask = candidateKeep;
    stats.applied = true;
end

function counts = depth_bin_counts(depths, mask, depthBinCount)
    counts = zeros(1, depthBinCount);
    depths = depths(:);
    mask = mask(:) & isfinite(depths);
    finiteDepths = depths(isfinite(depths));
    if isempty(finiteDepths)
        return;
    end
    lo = min(finiteDepths);
    hi = max(finiteDepths);
    if lo == hi
        counts(1) = sum(mask);
        return;
    end
    edges = linspace(lo, hi, depthBinCount + 1);
    for idx = 1:depthBinCount
        if idx == depthBinCount
            inBin = depths >= edges(idx) & depths <= edges(idx + 1);
        else
            inBin = depths >= edges(idx) & depths < edges(idx + 1);
        end
        counts(idx) = sum(mask & inBin);
    end
end

function summaryLines = build_summary_lines( ...
    files_path, invalid_reasons, valid_files, block_sample_count, block_initial_fit_sample_count, ...
    block_fit_sample_count, block_residual_reject_count, block_residual_reject_ratio, ...
    block_residual_reject_applied, block_fallback_mask, depths_valid, depthMin, depthMax, ...
    center_initial_fit_sample_count, center_residual_reject_count, center_residual_reject_ratio, ...
    center_residual_reject_applied, center_depth_bin_count_before, center_depth_bin_count_after)
    numFiles = length(files_path);
    numValid = sum(valid_files > 0);
    numNan = sum(strcmp(invalid_reasons, 'too_many_nans'));
    numViewCount = sum(strcmp(invalid_reasons, 'unexpected_view_count'));
    numOrder = sum(strcmp(invalid_reasons, 'inconsistent_view_order'));
    summaryLines = {
        sprintf('Total checkerboard stacks: %d', numFiles)
        sprintf('Valid stacks: %d', numValid)
        sprintf('Rejected (too_many_nans): %d', numNan)
        sprintf('Rejected (unexpected_view_count): %d', numViewCount)
        sprintf('Rejected (inconsistent_view_order): %d', numOrder)
        sprintf('Depth range used for fitting: [%.3f, %.3f]', depthMin, depthMax)
        sprintf('Observed depth range: [%.3f, %.3f]', min(depths_valid), max(depths_valid))
        sprintf('Total raw block samples: %d', sum(block_sample_count(:)))
        sprintf('Total initial fit block samples: %d', sum(block_initial_fit_sample_count(:)))
        sprintf('Total fit block samples: %d', sum(block_fit_sample_count(:)))
        sprintf('Total residual-domain rejected samples: %d', sum(block_residual_reject_count(:)))
        sprintf('Max block residual reject ratio: %.4f', max(block_residual_reject_ratio(:)))
        sprintf('Blocks with residual rejection applied: %d', sum(block_residual_reject_applied(:)))
        sprintf('Fallback block count: %d', sum(block_fallback_mask(:)))
        sprintf('Center initial fit samples: %d', center_initial_fit_sample_count)
        sprintf('Center residual reject count: %d', center_residual_reject_count)
        sprintf('Center residual reject ratio: %.4f', center_residual_reject_ratio)
        sprintf('Center residual rejection applied: %d', center_residual_reject_applied)
        sprintf('Center depth bins before residual rejection: %s', mat2str(center_depth_bin_count_before))
        sprintf('Center depth bins after residual rejection candidate: %s', mat2str(center_depth_bin_count_after))
        ''
        'Per-file status:'
    };
    for i = 1:numFiles
        summaryLines{end + 1, 1} = sprintf('%s | %s', files_path{i}, invalid_reasons{i}); %#ok<AGROW>
    end
end

function save_summary_text(diagnosticsDir, filename, lines, saveFigures)
    if ~saveFigures || isempty(diagnosticsDir)
        return;
    end
    filePath = fullfile(diagnosticsDir, filename);
    fid = fopen(filePath, 'w');
    if fid < 0
        error('Failed to create diagnostics summary: %s', filePath);
    end
    cleaner = onCleanup(@() fclose(fid)); %#ok<NASGU>
    for i = 1:length(lines)
        fprintf(fid, '%s\n', lines{i});
    end
end

function save_heatmap_figure(data, titleText, diagnosticsDir, filename, saveFigures, showFigures)
    fig = figure('Visible', ternary(showFigures, 'on', 'off'));
    imagesc(data);
    title(titleText);
    colorbar;
    save_diagnostic_figure(fig, diagnosticsDir, filename, saveFigures, showFigures);
end

function draw_block_grid(imageSize, blockSize, numBlocksX, numBlocksY)
    for blockX = 1:numBlocksX
        for blockY = 1:numBlocksY
            rectX = (blockX - 1) * blockSize(2) + 1;
            rectY = (blockY - 1) * blockSize(1) + 1;
            rectW = min(blockSize(2), imageSize(2) - rectX + 1);
            rectH = min(blockSize(1), imageSize(1) - rectY + 1);
            rectangle('Position', [rectX, rectY, rectW, rectH], 'EdgeColor', [0.85 0.2 0.2], 'LineWidth', 0.5);
        end
    end
end

function save_diagnostic_figure(fig, diagnosticsDir, filename, saveFigures, showFigures)
    if saveFigures && ~isempty(diagnosticsDir)
        exportgraphics(fig, fullfile(diagnosticsDir, filename));
    end
    if ~showFigures
        close(fig);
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

function value = resolve_depth_proj(tifPath)
    depthPath = replace(tifPath, '.tif', '_z_proj.tif');
    value = imread(depthPath);
end

function values = as_cellstr(value)
    if ischar(value)
        values = cellstr(value);
    elseif isstring(value)
        values = cellstr(value(:));
    elseif iscell(value)
        values = cellfun(@as_char, value(:), 'UniformOutput', false);
    else
        values = cellstr(string(value(:)));
    end

    values = cellfun(@strtrim, values, 'UniformOutput', false);
    values = values(~cellfun(@isempty, values));
end

function value = as_char(value)
    if isstring(value)
        value = char(value);
    elseif iscell(value)
        value = char(value{1});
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
