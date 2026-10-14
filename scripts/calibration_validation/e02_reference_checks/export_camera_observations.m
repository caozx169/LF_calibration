function export_camera_observations(outputDir)
% Export saved observations; one authorized 1222 identity check re-detects
% 00028 only. No pose fitting or calibration is performed.
% Source pixel coordinates are retained in MATLAB's original convention.
    repo = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    if nargin < 1
        outputDir = fullfile(repo, 'runs', 'calibration', '20260930_reference_checks');
    end
    if ~exist(outputDir, 'dir'), mkdir(outputDir); end
    ids = {'20251031', '20251222', '20260524', '20260526', '20260526_2', '20260604'};
    report = struct();
    report.generatedAt = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
    report.operation = 'Load saved numeric observations; one 1222/00028 identity-only corner detection; no fitting or calibration';
    report.pixelConvention = 'Original MATLAB image coordinates, x then y; not converted to OpenCV zero based';
    report.arrayConvention = 'MAT arrays preserve native dimensions; per-pose JSON points are N x 2';
    report.indexConvention = 'All reported array indices and row intervals are 1 based; inclusive end';
    report.boardConvention = 'WorldPoints exact saved ordering; append z=0, never regenerate by guessed pattern shape';
    report.datasets = cell(size(ids));
    for di = 1:numel(ids)
        id = ids{di};
        root = fullfile('D:\BBNC\Dataset', id);
        if strcmp(id, '20251031'), root = fullfile(root, 'noscan3'); end
        centerPath = fullfile(root, 'center_calib_assets', 'iniCamPose.mat');
        fieldPath = fullfile(root, 'field_calib_assets', 'field_calibration.mat');
        stagePath = fullfile(root, 'center_calib_assets', 'center_stage_config.mat');
        center = load(centerPath);
        stage = load(stagePath);
        entry = struct('dataset', id, 'root', root, 'centerMat', centerPath, ...
            'fieldMat', fieldPath, 'centerFields', {fieldnames(center)}, 'fieldExists', isfile(fieldPath));
        entry.stage = stage;
        sourceRoot = char(stage.rootpath);
        files = dir(fullfile(sourceRoot, '*.tif'));
        names = {files.name};
        sidecars = endsWith(names, '_interp.tif') | endsWith(names, '_z_proj.tif') | ...
            endsWith(names, '_x.tif') | endsWith(names, '_y.tif') | endsWith(names, '_z.tif');
        files = files(~sidecars);
        entry.currentSourceEnumeration = arrayfun(@(f) fullfile(f.folder, f.name), files, 'UniformOutput', false);
        entry.currentEnumerationIsPoseMapping = false;
        entry.currentEnumerationWarning = 'Current filenames are not saved imagesUsed IDs; counts alone do not prove association';
        entry.savedK = center.K;
        entry.savedSLReferenceToLF = center.T;
        entry.slReferenceConvention = 'pcCoord = [SDK X, -SDK Y, 1500 - SDK Z], in mm';
        entry.slCorrespondenceCount = size(center.camCoord, 1);
        entry.hasCameraParametersObject = isfield(center, 'camParams');
        numeric = struct('savedK', center.K, 'savedSLReferenceToLF', center.T, ...
            'sl_image_points_matlab_xy', center.camCoord, 'sl_reference_points_mm', center.pcCoord, ...
            'sl_saved_reprojection_error_px', center.reproj_error, 'sl_inlier_indices_1based', center.inlierIdx);
        poses = {};
        flatObserved = zeros(0, 2);
        flatPattern = zeros(0, 1);
        flatCorner = zeros(0, 1);
        observed = [];
        if entry.hasCameraParametersObject
            cp = center.camParams;
            entry.camera = struct('class', class(cp), 'properties', {properties(cp)}, ...
                'K', cp.Intrinsics.K, 'radialDistortion', cp.RadialDistortion, ...
                'tangentialDistortion', cp.TangentialDistortion, 'imageSizeHW', cp.ImageSize, ...
                'worldUnits', cp.WorldUnits, 'worldPointsXY', cp.WorldPoints, ...
                'numPatterns', cp.NumPatterns, 'meanReprojectionErrorPx', cp.MeanReprojectionError);
            wp3 = [double(cp.WorldPoints), zeros(size(cp.WorldPoints, 1), 1)];
            rp = double(cp.ReprojectedPoints);
            re = double(cp.ReprojectionErrors);
            detected = logical(cp.DetectedKeypoints);
            plus = rp + re;
            minus = rp - re;
            plusFlat = flatten_points(plus);
            minusFlat = flatten_points(minus);
            [pd, ~] = nearest_rows(center.camCoord, plusFlat);
            [md, ~] = nearest_rows(center.camCoord, minusFlat);
            tol = 1e-6;
            signCheck = struct('comparison', 'Nearest saved camCoord against both candidate observation sets', ...
                'exactTolerancePx', tol, 'plus', distance_summary(pd, tol), ...
                'minus', distance_summary(md, tol), 'selected', 'unresolved');
            if sum(pd < tol) >= 20 && sum(pd < tol) > 10 * max(1, sum(md < tol))
                observed = plus;
                signCheck.selected = 'ReprojectedPoints + ReprojectionErrors';
            elseif sum(md < tol) >= 20 && sum(md < tol) > 10 * max(1, sum(pd < tol))
                observed = minus;
                signCheck.selected = 'ReprojectedPoints - ReprojectionErrors';
            end
            entry.observationRecovery = signCheck;
            numeric.reprojected_points_matlab_xy = rp;
            numeric.reprojection_errors_matlab_xy = re;
            numeric.detected_keypoints_mask = detected;
            numeric.world_points_board_xyz_mm = wp3;
            numeric.intrinsicsK = cp.Intrinsics.K;
            numeric.radialDistortion = cp.RadialDistortion;
            numeric.tangentialDistortion = cp.TangentialDistortion;
            if ~isempty(observed)
                numeric.recovered_observed_points_matlab_xy = observed;
                flatObserved = flatten_points(observed);
                nc = size(observed, 1); np = size(observed, 3);
                flatPattern = repelem((1:np)', nc);
                flatCorner = repmat((1:nc)', np, 1);
                [sd, si, sm] = nearest_rows(center.camCoord, flatObserved);
                numeric.sl_to_pose_index_1based = flatPattern(si);
                numeric.sl_to_board_corner_index_1based = flatCorner(si);
                unmatched = ~isfinite(sd) | sd >= tol | sm ~= 1;
                numeric.sl_to_pose_index_1based(unmatched) = 0;
                numeric.sl_to_board_corner_index_1based(unmatched) = 0;
                numeric.sl_to_observation_distance_px = sd;
                numeric.sl_to_observation_exact_match_multiplicity = sm;
                entry.slMatchedToRecoveredObservation = distance_summary(sd, tol);
                poses = cell(np, 1);
                numeric.board_to_lf_A = zeros(4, 4, np);
                numeric.board_points_in_lf_xyz_mm = zeros(nc, 3, np);
                for pi = 1:np
                    pe = cp.PatternExtrinsics(pi);
                    xyzForward = transformPointsForward(pe, wp3);
                    xyzA = (pe.A(1:3, 1:3) * wp3' + pe.A(1:3, 4))';
                    assert(max(abs(xyzForward - xyzA), [], 'all') < 1e-9, 'Pose A convention mismatch');
                    numeric.board_to_lf_A(:, :, pi) = pe.A;
                    numeric.board_points_in_lf_xyz_mm(:, :, pi) = xyzForward;
                    pose = struct('poseIndex1Based', pi, 'sourceFile', '', 'sourceMappingStatus', 'unresolved', ...
                        'worldCornerIndices1Based', (1:nc)', 'imagePointsMatlabXY', observed(:, :, pi), ...
                        'detectedKeypoints', detected(:, pi), 'boardToLFColumnVectorA', pe.A, ...
                        'boardPointsInLFmm', xyzForward, 'SLRows1Based', find(numeric.sl_to_pose_index_1based == pi));
                    poses{pi} = pose;
                end
            end
        else
            entry.observationRecovery = struct('selected', 'unavailable: no cameraParameters object in current MAT');
        end
        if entry.fieldExists
            field = load(fieldPath);
            entry.fieldFields = fieldnames(field);
            entry.field = struct();
            metaNames = {'files_path', 'valid_files', 'valid_files_path', 'invalid_reasons', ...
                'uvs', 'uv_offsets', 'viewidxs', 'uv_index_base', 'uv_order', 'image_size', 'block_size'};
            for k = 1:numel(metaNames)
                name = metaNames{k};
                if isfield(field, name), entry.field.(name) = field.(name); end
            end
            entry.field.originalPerFrameCornerCellSaved = isfield(field, 'impts2d') && iscell(field.impts2d);
            entry.field.originalPerFrameDepthCellSaved = isfield(field, 'depths') && iscell(field.depths);
            entry.field.concatenatedPointCount = size(field.impts2d_valid, 1);
            entry.field.validFileCount = numel(field.valid_files_path);
            ci = find(all(double(field.uv_offsets) == 0, 2));
            assert(isscalar(ci), 'Expected one field center view');
            entry.field.centerViewLocalIndex1Based = ci;
            entry.field.centerViewIDStored = double(field.viewidxs(ci));
            entry.field.perFrameBoundaryWarning = 'Production saves cat(1, per-frame corners) but omits each frame count; do not divide by a guessed 88';
            numeric.field_impts2d_valid_Nx2xV_matlab_xy = field.impts2d_valid;
            numeric.field_depths_valid_mm = field.depths_valid;
            numeric.field_center_points_matlab_xy = field.impts2d_valid(:, :, ci);
            numeric.field_files_path = field.files_path;
            numeric.field_valid_files = field.valid_files;
            numeric.field_valid_files_path = field.valid_files_path;
            numeric.field_uv_offsets_vu = field.uv_offsets;
            numeric.field_viewidxs_saved = field.viewidxs;
            numeric.field_uv_index_base = field.uv_index_base;
            if ~isempty(flatObserved)
                [fd, fi, fm] = nearest_rows(numeric.field_center_points_matlab_xy, flatObserved);
                poseIDs = flatPattern(fi); cornerIDs = flatCorner(fi);
                unmatched = ~isfinite(fd) | fd >= tol | fm ~= 1;
                poseIDs(unmatched) = 0; cornerIDs(unmatched) = 0;
                numeric.field_to_pose_index_1based = poseIDs;
                numeric.field_to_board_corner_index_1based = cornerIDs;
                numeric.field_to_observation_distance_px = fd;
                numeric.field_to_observation_exact_match_multiplicity = fm;
                entry.field.exactMatchesToRecoveredObservations = distance_summary(fd, tol);
                runs = full_board_runs(poseIDs, cornerIDs, size(observed, 1));
                entry.field.fullBoardNumericRuns = runs;
                validPaths = normalize_paths(field.valid_files_path);
                isCenterRoot = cellfun(@(p) strcmpi(fileparts(p), sourceRoot), validPaths);
                nCenterFiles = sum(isCenterRoot);
                prefixGood = nCenterFiles > 0 && all(isCenterRoot(1:nCenterFiles)) && ~any(isCenterRoot(nCenterFiles+1:end));
                row = 1; mapping = {};
                if prefixGood
                    for filePos = 1:nCenterFiles
                        ri = find(arrayfun(@(r) r.startRow1Based == row, runs));
                        if numel(ri) ~= 1, break; end
                        r = runs(ri);
                        mapping{end+1, 1} = struct('validFileIndex1Based', filePos, 'sourceFile', validPaths{filePos}, ...
                            'poseIndex1Based', r.poseIndex1Based, 'fieldRowStart1Based', r.startRow1Based, ...
                            'fieldRowEnd1Based', r.endRow1Based, 'pointCount', r.pointCount, ...
                            'fieldRowToBoardCornerIndices1Based', cornerIDs(r.startRow1Based:r.endRow1Based)); %#ok<AGROW>
                        row = r.endRow1Based + 1;
                    end
                end
                % Whole source prefix must have complete independent point matches.
                % Partial success is not published as a confirmed filename mapping.
                if numel(mapping) == nCenterFiles && prefixGood
                    entry.field.centerSourceFilenameMappingStatus = 'verified_complete_source_prefix_by_exact_saved_point_matching';
                    entry.field.verifiedFrameMapping = mapping;
                    entry.field.unresolvedRows1Based = [];
                    if row <= numel(poseIDs)
                        entry.field.unresolvedRows1Based = [row, size(poseIDs, 1)];
                    end
                    for k = 1:numel(mapping)
                        mi = mapping{k}; pi = mi.poseIndex1Based;
                        poses{pi}.sourceFile = mi.sourceFile;
                        poses{pi}.sourceMappingStatus = entry.field.centerSourceFilenameMappingStatus;
                    end
                else
                    entry.field.centerSourceFilenameMappingStatus = 'unresolved: missing whole-source-prefix numerical proof';
                    entry.field.verifiedFrameMapping = {};
                    entry.field.unresolvedRows1Based = [1, size(poseIDs, 1)];
                end
                entry.field.sourcePrefixAttempt = struct('centerSourceValidFiles', nCenterFiles, ...
                    'centerSourceIsFirstContiguousFileGroup', prefixGood, 'completeMatchedRunsFoundFromStart', numel(mapping));
            else
                entry.field.centerSourceFilenameMappingStatus = 'unresolved: no independently recovered observations';
            end
        end
        % Candidate directory ordering is retained separately, never promoted
        % to verified filenames without observation evidence.
        entry.currentEnumerationOrderCandidate = struct('available', false);
        if ~isempty(poses) && numel(poses) == numel(entry.currentSourceEnumeration)
            agrees = true;
            for pi = 1:numel(poses)
                if ~isempty(poses{pi}.sourceFile) && ~strcmpi(poses{pi}.sourceFile, entry.currentSourceEnumeration{pi})
                    agrees = false;
                end
            end
            entry.currentEnumerationOrderCandidate = struct('available', true, ...
                'matchesEveryVerifiedAssociation', agrees, ...
                'status', 'conditional_only: assumes generation input filenames unchanged and no intrinsic detections dropped', ...
                'poseOrderCandidateFiles', {entry.currentSourceEnumeration});
            if agrees
                for pi = 1:numel(poses)
                    poses{pi}.candidateSourceFileByCurrentEnumeration = entry.currentSourceEnumeration{pi};
                end
            end
        end
        if strcmp(id, '20251222') && numel(poses) >= 26 && isempty(poses{26}.sourceFile)
            % One explicitly authorized image check resolves the remaining ID.
            candidate = fullfile(sourceRoot, '00028.tif');
            page = double(stage.centerViewStackIndex);
            img = im2double(imread(candidate, page));
            img = min(max(img, 0), 1).^(1 / 2.2);
            [checkPoints, checkBoardSize, checkFound] = detectCheckerboardPoints(img, 'MinCornerMetric', 0.1);
            recovered = observed(:, :, 26);
            check = struct('sourceFile', candidate, 'poseIndex1Based', 26, 'tiffPage1Based', page, ...
                'method', 'im2double; clip[0,1]; gamma1/2.2; detectCheckerboardPoints MinCornerMetric=0.1', ...
                'found', checkFound, 'boardSize', checkBoardSize, 'detectedArraySize', size(checkPoints), ...
                'recoveredArraySize', size(recovered), 'confirmed', false);
            numeric.single_image_identity_points_matlab_xy = checkPoints;
            if isequal(size(checkPoints), size(recovered))
                check.sameFiniteMask = isequal(isfinite(checkPoints), isfinite(recovered));
                finite = isfinite(recovered) & isfinite(checkPoints);
                if any(finite, 'all')
                    check.maxAbsDifferencePx = max(abs(double(checkPoints(finite)) - recovered(finite)));
                    check.confirmed = check.sameFiniteMask && check.maxAbsDifferencePx < 1e-3;
                end
            end
            if check.confirmed
                poses{26}.sourceFile = candidate;
                poses{26}.sourceMappingStatus = 'verified_single_image_redetection_matches_recovered_points';
            end
            entry.singleImageIdentityVerification = check;
        end
        entry.poses = poses;
        entry.verifiedPoseFileCount = sum(cellfun(@(p) ~isempty(p.sourceFile), poses));
        entry.numericMat = fullfile(outputDir, ['camera_observations_' id '.mat']);
        save(entry.numericMat, '-struct', 'numeric', '-v7');
        report.datasets{di} = entry;
        fprintf('%s: poses=%d fileMapped=%d SL=%d field=%d\n', id, numel(poses), entry.verifiedPoseFileCount, entry.slCorrespondenceCount, entry.fieldExists);
    end
    outputPath = fullfile(outputDir, 'camera_observations.json');
    fid = fopen(outputPath, 'w', 'n', 'UTF-8');
    assert(fid >= 0, 'Cannot write observation JSON');
    cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
    fprintf(fid, '%s\n', jsonencode(report, 'PrettyPrint', true));
    fprintf('Saved %s\n', outputPath);
end

function xy = flatten_points(points)
    xy = reshape(permute(points, [1, 3, 2]), [], 2);
end

function [distance, idx, multiplicity] = nearest_rows(query, reference)
    % Chunked brute-force numeric comparison; no feature matching or fitting.
    distance = inf(size(query, 1), 1); idx = ones(size(query, 1), 1);
    multiplicity = zeros(size(query, 1), 1);
    validReference = all(isfinite(reference), 2);
    refIndices = find(validReference); reference = double(reference(validReference, :));
    for start = 1:256:size(query, 1)
        finish = min(start + 255, size(query, 1));
        q = double(query(start:finish, :));
        d2 = (q(:, 1) - reference(:, 1)').^2 + (q(:, 2) - reference(:, 2)').^2;
        [v, ix] = min(d2, [], 2);
        distance(start:finish) = sqrt(v); idx(start:finish) = refIndices(ix);
        multiplicity(start:finish) = sum(d2 < 1e-12, 2);
    end
end

function out = distance_summary(distance, tolerance)
    finite = distance(isfinite(distance));
    out = struct('count', numel(distance), 'finiteCount', numel(finite), ...
        'exactMatchCount', sum(distance < tolerance), 'tolerancePx', tolerance);
    if isempty(finite), return; end
    out.medianPx = median(finite); out.maxPx = max(finite);
    out.p95Px = prctile(finite, 95);
end

function paths = normalize_paths(value)
    paths = cell(numel(value), 1);
    for k = 1:numel(value), paths{k} = char(value{k}); end
end

function runs = full_board_runs(poseIDs, cornerIDs, expectedCorners)
    runs = struct('poseIndex1Based', {}, 'startRow1Based', {}, 'endRow1Based', {}, 'pointCount', {});
    starts = [1; find(diff(poseIDs) ~= 0) + 1];
    ends = [starts(2:end) - 1; numel(poseIDs)];
    for k = 1:numel(starts)
        lo = starts(k); hi = ends(k); pi = poseIDs(lo);
        if pi == 0 || hi - lo + 1 ~= expectedCorners, continue; end
        if ~isequal(sort(cornerIDs(lo:hi)), (1:expectedCorners)'), continue; end
        runs(end+1) = struct('poseIndex1Based', pi, 'startRow1Based', lo, 'endRow1Based', hi, 'pointCount', expectedCorners); %#ok<AGROW>
    end
end
