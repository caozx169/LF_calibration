function export_sl_corner_fallback(outputRoot)
% Run check_sl_native_geometry.py once, then this exporter, then Python again.
% Reads cached SL grayscale only. Never runs calibration or writes production.
    if nargin < 1
      outputRoot = fullfile(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath'))))), ...
        'runs', 'calibration', '20260930_reference_checks', 'sl_native');
    end
    report = jsondecode(fileread(fullfile(outputRoot, 'summary.json')));
    for i = 1:numel(report.samples)
        if iscell(report.samples)
            sample = report.samples{i};
        else
            sample = report.samples(i);
        end
        if sample.detected
            continue;
        end
        [points, boardSize] = detectCheckerboardPoints(imread(sample.gray_path), ...
            'MinCornerMetric', 0.1);
        key = sample.key;
        gray_path = sample.gray_path;
        detector = 'detectCheckerboardPoints MinCornerMetric=0.1';
        coordinate_domain = 'SL cache grayscale, MATLAB one-based xy';
        % Save failures too, so every attempted fallback remains traceable.
        save(fullfile(outputRoot, [strrep(key, '/', '__') '_matlab.mat']), ...
            'points', 'boardSize', 'key', 'gray_path', 'detector', 'coordinate_domain');
        fprintf('%s points=%d board=%s\n', key, size(points, 1), mat2str(boardSize));
    end
end
