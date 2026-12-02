function inspect_20250802_checkerboards_matlab(datasetRoot, outputRoot)
% Detection only. No fitting, source writes, or production calibration writes.
    groups = {'checkboard_pose1','checkboard_pose2','checkboard_pose3', ...
        'checkboard_pose6','checkboard_pose7'};
    rows = struct([]);
    for gi = 1:numel(groups)
        files = dir(fullfile(datasetRoot, 'lf', groups{gi}, 'chosenviews', '*.tif'));
        for fi = 1:numel(files)
            path = fullfile(files(fi).folder, files(fi).name);
            image = double(imread(path, 5));
            image = max(0, min(1, image)).^(1/2.2);
            [points, boardSize, used] = detectCheckerboardPoints(image, 'MinCornerMetric', 0.1);
            row = struct();
            row.group = groups{gi};
            row.processed_stem = erase(files(fi).name, '.tif');
            row.source_file = path;
            row.image_shape_hw = size(image);
            row.board_size_squares = boardSize;
            row.detected = logical(used);
            row.points_matlab_xy_1based = points;
            row.finite_corners = sum(all(isfinite(points), 2));
            row.complete_expected_88 = logical(used) && ...
                isequal(sort(boardSize), [9 12]) && size(points, 1) == 88 && ...
                all(isfinite(points), 'all');
            rows = [rows; row]; %#ok<AGROW>
            fprintf('%s %s: %d finite, complete88=%d\n', groups{gi}, files(fi).name, ...
                row.finite_corners, row.complete_expected_88);
        end
    end
    result = struct();
    result.operation = 'fresh center-page detection only; gamma 1/2.2; MATLAB 1-based pixels';
    result.matlab_version = version;
    result.frames = rows;
    result.expected_inner_corners = [11 8];
    fid = fopen(fullfile(outputRoot, 'matlab_center_detection.json'), 'w', 'n', 'UTF-8');
    assert(fid ~= -1);
    cleanup = onCleanup(@() fclose(fid));
    fwrite(fid, jsonencode(result, 'PrettyPrint', true), 'char');
    fprintf('AUDIT_CENTER_DETECTION_COMPLETE: %d frames\n', numel(rows));
end
