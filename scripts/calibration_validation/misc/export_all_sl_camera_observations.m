function export_all_sl_camera_observations(outputDir)
% Recover file-bound LF checkerboard observations only. Never fit K/D/T.
% Existing exact saved-point identities are reused; all other public-stack
% files are detected independently and retain their filename and finite mask.
    repo = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    if nargin < 1
        outputDir = fullfile(repo, 'runs', 'calibration', '20260930_all_sl');
    end
    if ~isfolder(outputDir), mkdir(outputDir); end
    original = fullfile(repo, 'runs', 'calibration', '20260930_reference_checks', 'camera_observations.json');
    report = jsondecode(fileread(original));
    originalDatasets = to_cells(report.datasets);
    ids = {'20251031','20251222','20260319','20260524','20260526','20260526_2','20260604'};
    squares = [20,25,20,20,25,25,25];
    setFolders = {{'checkboard_remap','checkboard2_remap'}, {'checkboard_remap','checkboard2_remap'}, ...
        {'checker_remap','checker2_remap'}, {'checker_remap','checker2_remap'}, ...
        {'checker_remap'}, {'checker_remap'}, {'checker_remap'}};
    report.operation = 'Reuse verified saved LF observations and re-detect remaining paired public-stack files; no K/D/T fitting';
    report.generatedAt = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
    report.sourceObservationExport = original;
    report.pixelConvention = 'MATLAB 1-based x,y image coordinates; no pixel shift or image flip is applied here';
    report.detector = 'im2double; clip[0,1]; gamma 1/2.2; detectCheckerboardPoints MinCornerMetric=0.1';
    report.physicalScaleBoundary = 'Square size is nominal config/saved WorldPoints, not a new physical metrology measurement';
    report.datasets = cell(numel(ids),1);
    for di = 1:numel(ids)
        id = ids{di};
        oi = find(cellfun(@(x) strcmp(x.dataset,id),originalDatasets));
        root = fullfile('D:\BBNC\Dataset',id);
        if strcmp(id,'20251031'), root = fullfile(root,'noscan3'); end
        if isempty(oi)
            d = struct('dataset',id,'root',root,'hasCameraParametersObject',false, ...
                'stage',struct('squareSize',squares(di),'centerViewStackIndex',41));
            originalPoses = {};
        else
            d = originalDatasets{oi};
            originalPoses = to_cells(d.poses);
        end
        d.hasVerifiedStoredIntrinsics = isfield(d,'camera') && isfield(d.camera,'radialDistortion');
        if ~isfield(d,'camera')
            d.camera = struct('K',[],'radialDistortion',[],'tangentialDistortion',[], ...
                'worldUnits','mm','worldPointsXY',generateCheckerboardPoints([9,12],squares(di)));
        end
        d.worldPointSource = 'Exact saved cameraParameters.WorldPoints';
        if ~d.hasVerifiedStoredIntrinsics
            d.worldPointSource = ['generateCheckerboardPoints([9,12],nominal squareSize from configs/dataset_' id '.py); detector must return this board shape'];
        end
        expectedWorld = double(d.camera.worldPointsXY);
        expectedSize = [numel(unique(expectedWorld(:,2)))+1,numel(unique(expectedWorld(:,1)))+1];
        assert(isequal(expectedWorld,generateCheckerboardPoints(expectedSize,squares(di))));
        d.nominalSquareSizeMm = squares(di);
        d.nominalSquareSource = fullfile(repo,'configs',['dataset_' id '.py']);
        d.expectedBoardSizeSquares = expectedSize;
        d.originalSavedPatternCount = numel(originalPoses);
        d.sourceSets = {};
        d.sourceAudit = {};
        d.poses = {};
        d.secondaryObservations = {};
        d.observationExclusions = {};
        observedHW = [];
        for si = 1:numel(setFolders{di})
            sourceRoot = fullfile(root,setFolders{di}{si});
            setName = 'checkerboard';
            if si == 2, setName = 'checkerboard2'; end
            cacheRoot = fullfile(root,'depth_cache',setName);
            cacheLayout = 'separate_depth_cache';
            slSetName = setName;
            if ~isfolder(cacheRoot)
                cacheRoot = sourceRoot;
                cacheLayout = 'legacy_cache_embedded_in_public_stack_directory';
                slSetName = setFolders{di}{si};
            end
            files = dir(fullfile(sourceRoot,'*.tif'));
            names = {files.name};
            files = files(~endsWith(names,{'_interp.tif','_z_proj.tif','_x.tif','_y.tif','_z.tif'}));
            ss = struct('name',setName,'sourceRoot',sourceRoot,'cacheRoot',cacheRoot, ...
                'cacheLayout',cacheLayout,'publicStackCount',numel(files),'pairedCacheCount',0);
            for fi = 1:numel(files)
                sourceFile = fullfile(files(fi).folder,files(fi).name);
                [~,stem] = fileparts(sourceFile);
                slKey = [slSetName '/' stem];
                cachePaths = {fullfile(cacheRoot,[stem '.png']),fullfile(cacheRoot,[stem '_x.tif']), ...
                    fullfile(cacheRoot,[stem '_y.tif']),fullfile(cacheRoot,[stem '_z.tif'])};
                completeCache = all(cellfun(@isfile,cachePaths));
                ss.pairedCacheCount = ss.pairedCacheCount + completeCache;
                info = imfinfo(sourceFile);
                hw = [info(1).Height,info(1).Width];
                if isempty(observedHW), observedHW = hw; end
                assert(isequal(hw,observedHW),'Mixed image domains within one dataset');
                assert(numel(info)==81,'Expected all-view 9 x 9 public stack');
                audit = struct('sourceFile',sourceFile,'slKey',slKey,'sourceSet',setName, ...
                    'actualStackShapeVHW',[numel(info),hw],'centerPage1Based',41, ...
                    'cachePaths',{cachePaths},'cacheComplete',completeCache,'status','pending');
                pi = find(cellfun(@(p) isfield(p,'sourceFile') && strcmpi(p.sourceFile,sourceFile) && ...
                    startsWith(p.sourceMappingStatus,'verified_'),originalPoses));
                if numel(pi)==1
                    pose = originalPoses{pi};
                    audit.status = 'reused_verified_saved_observations';
                    audit.savedPoseIndex1Based = pose.poseIndex1Based;
                    audit.savedIdentityMethod = pose.sourceMappingStatus;
                    points = double(pose.imagePointsMatlabXY);
                    mask = logical(pose.detectedKeypoints(:));
                    points(~mask,:) = NaN;
                else
                    img = im2double(imread(sourceFile,41));
                    img = min(max(img,0),1).^(1/2.2);
                    [points,boardSize,found] = detectCheckerboardPoints(img,'MinCornerMetric',0.1);
                    points = double(points);
                    mask = all(isfinite(points),2);
                    audit.detectedBoardSizeSquares = boardSize;
                    audit.detectorFound = found;
                    audit.detectorPointCount = size(points,1);
                    audit.finitePointCount = sum(mask);
                    audit.imagePointsMatlabXY = points;
                    audit.detectedKeypoints = mask;
                    if ~isequal(boardSize,expectedSize) || size(points,1)~=size(expectedWorld,1)
                        audit.status = 'excluded_grid_shape_does_not_match_dataset_world_points';
                        d.sourceAudit{end+1,1} = audit;
                        d.observationExclusions{end+1,1} = audit;
                        fprintf('%s %s: excluded boardSize=%s n=%d\n',id,slKey,mat2str(boardSize),size(points,1));
                        continue;
                    end
                    pose = struct('sourceFile',sourceFile,'sourceMappingStatus','verified_direct_public_stack_corner_detection', ...
                        'imagePointsMatlabXY',points,'detectedKeypoints',mask, ...
                        'worldCornerIndices1Based',(1:size(expectedWorld,1))');
                    audit.status = 'new_file_bound_detection';
                    % Compare to all unlabelled old poses. No directory-order assumption.
                    matches = []; errors = [];
                    for qi = 1:numel(originalPoses)
                        q = originalPoses{qi};
                        if ~isequal(size(q.imagePointsMatlabXY),size(points)), continue; end
                        qm = logical(q.detectedKeypoints(:));
                        qp = double(q.imagePointsMatlabXY);
                        if ~isequal(qm,mask), continue; end
                        err = max(abs(qp(mask,:)-points(mask,:)),[],'all');
                        if ~isempty(err) && err < 1e-3
                            matches(end+1) = qi; errors(end+1) = err; %#ok<AGROW>
                        end
                    end
                    audit.exactMatchedSavedPoseIndices1Based = matches;
                    audit.exactMatchMaxAbsDifferencePx = errors;
                    if isscalar(matches)
                        pose.savedPoseIndex1Based = matches;
                        pose.sourceMappingStatus = 'verified_redetection_matches_saved_pose';
                    end
                end
                pose.poseIndex1Based = numel(d.poses)+1;
                pose.sourceFile = sourceFile;
                pose.slKey = slKey;
                pose.sourceSet = setName;
                pose.centerPage1Based = 41;
                pose.actualImageSizeHW = hw;
                pose.cachePaths = cachePaths;
                pose.cacheComplete = completeCache;
                pose.imagePointsMatlabXY = points;
                pose.detectedKeypoints = mask;
                pose.worldCornerIndices1Based = (1:size(expectedWorld,1))';
                pose.worldPointSource = d.worldPointSource;
                pose.nominalSquareSizeMm = squares(di);
                pose.hasIndependentNominalSquare = true;
                pose.finitePointCount = sum(mask);
                if si == 1
                    pose.geometryUsageStatus = 'primary_set_nominal_from_saved_world_points_or_config';
                    d.poses{end+1,1} = pose;
                else
                    % Equal corner grid dimensions do not establish the same
                    % physical board size. In particular 0319/0524 checker2
                    % SL distances differ from the primary nominal board.
                    pose.nominalSquareSizeMm = [];
                    pose.hasIndependentNominalSquare = false;
                    pose.worldPointSource = 'Unknown physical spacing; worldCornerIndices retain topology only';
                    pose.geometryUsageStatus = 'excluded_pending_independent_board_size_evidence';
                    pose.poseIndex1Based = numel(d.secondaryObservations)+1;
                    d.secondaryObservations{end+1,1} = pose;
                    audit.nominalSquareStatus = 'unknown: never inherit primary spacing from matching grid dimensions';
                end
                d.sourceAudit{end+1,1} = audit;
                fprintf('%s %s: %s finite=%d paired=%d\n',id,slKey,audit.status,sum(mask),completeCache);
            end
            d.sourceSets{end+1,1} = ss;
        end
        d.camera.imageSizeHW = observedHW;
        d.camera.numPatterns = numel(d.poses);
        d.camera.imageSizeSource = 'Actual TIFF headers for every included and excluded source file';
        d.verifiedPoseFileCount = numel(d.poses);
        d.pairedVerifiedPoseCount = sum(cellfun(@(p) p.cacheComplete,d.poses));
        d.currentEnumerationIsPoseMapping = false;
        d.mappingBoundary = 'Filenames come from exact saved observations or direct detection of that named file; original camParams pose IDs retained only when numerically proven';
        d.numericMat = fullfile(outputDir,['camera_observations_' id '.mat']);
        world_points_board_xyz_mm = [expectedWorld,zeros(size(expectedWorld,1),1)]; %#ok<NASGU>
        file_bound_poses = d.poses; %#ok<NASGU>
        secondary_observations_without_physical_scale = d.secondaryObservations; %#ok<NASGU>
        source_audit = d.sourceAudit; %#ok<NASGU>
        save(d.numericMat,'file_bound_poses','secondary_observations_without_physical_scale','source_audit','world_points_board_xyz_mm','-v7');
        report.datasets{di} = d;
        partialReport = report;
        partialReport.datasets = report.datasets(1:di);
        partialReport.exportComplete = di == numel(ids);
        write_json(fullfile(outputDir,'camera_observations.json'),partialReport);
        fprintf('COMPLETE %s: %d verified poses, %d paired, %d exclusions\n',id,numel(d.poses),d.pairedVerifiedPoseCount,numel(d.observationExclusions));
    end
    fprintf('Export complete: %s\n',fullfile(outputDir,'camera_observations.json'));
end

function c = to_cells(value)
    if isempty(value), c = {}; elseif iscell(value), c = value; else, c = num2cell(value); end
end

function write_json(path,value)
    tmp = [path '.partial'];
    fid = fopen(tmp,'w','n','UTF-8');
    assert(fid>=0,'Cannot open output');
    cleaner = onCleanup(@() fclose(fid));
    fprintf(fid,'%s\n',jsonencode(value,'PrettyPrint',true));
    clear cleaner;
    movefile(tmp,path,'f');
end
