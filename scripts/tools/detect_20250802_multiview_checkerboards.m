function detect_20250802_multiview_checkerboards(auditPath, outputRoot)
% Direct corner observations only; no fitting or source/production writes.
    audit = jsondecode(fileread(auditPath));
    groups = {'checkboard_pose1','checkboard_pose2','checkboard_pose3','checkboard_pose6'};
    if ~exist(outputRoot, 'dir'), mkdir(outputRoot); end
    rows = struct([]);
    count = 0;
    for fi = 1:numel(audit.frames)
        frame = audit.frames(fi);
        if ~frame.complete_expected_88 || ~ismember(frame.group, groups), continue; end
        source = frame.source_file;
        target = fullfile(outputRoot, [frame.group '__' frame.processed_stem '_views.json']);
        info = dir(source);
        if exist(target, 'file')
            row = jsondecode(fileread(target));
            assert(strcmp(row.source_file, source) && row.source_bytes == info.bytes);
            assert(abs(row.source_datenum - info.datenum) < 1e-8);
            assert(numel(row.views) == 9 && row.min_corner_metric == 0.1 && row.gamma == 1/2.2);
        else
            views = struct([]);
            for vi = 1:9
                image = double(imread(source, vi));
                image = max(0, min(1, image)).^(1/2.2);
                [points, boardSize, used] = detectCheckerboardPoints(image, 'MinCornerMetric', 0.1);
                view = struct('page_1based', vi, 'detected', logical(used), ...
                    'board_size_squares', boardSize, 'points_matlab_xy_1based', points, ...
                    'finite_corners', sum(all(isfinite(points), 2)), ...
                    'complete_expected_88', logical(used) && isequal(sort(boardSize), [9 12]) ...
                        && size(points,1) == 88 && all(isfinite(points), 'all'));
                views = [views; view]; %#ok<AGROW>
            end
            row = struct('group', frame.group, 'processed_stem', frame.processed_stem, ...
                'source_file', source, 'source_bytes', info.bytes, 'source_datenum', info.datenum, ...
                'min_corner_metric', 0.1, 'gamma', 1/2.2, 'views', views);
            write_json(target, row);
        end
        rows = [rows; row]; %#ok<AGROW>
        count = count + 1;
        fprintf('MULTIVIEW %d/56 %s/%s: %d/9 full\n', count, frame.group, frame.processed_stem, ...
            sum([row.views.complete_expected_88]));
    end
    result = struct('operation', 'Direct per-view MATLAB checkerboard detections only', ...
        'matlab_version', version, 'raw_pages_1based', [23 32 39 40 41 42 43 50 59], ...
        'source_image_and_angular_coordinates_preserved', true, 'frames', rows);
    assert(count == 56);
    write_json(fullfile(outputRoot, 'all_views_detection.json'), result);
    fprintf('MULTIVIEW_DETECTION_COMPLETE: %d frames, %d views\n', count, count*9);
end

function write_json(path, value)
    fid = fopen(path, 'w', 'n', 'UTF-8');
    assert(fid ~= -1);
    cleanup = onCleanup(@() fclose(fid));
    fwrite(fid, jsonencode(value, 'PrettyPrint', true), 'char');
end
