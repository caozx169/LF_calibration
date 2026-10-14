function export_legacy_sl_camera_observations(outputDir, group)
% Export legacy file-bound LF corners without fitting or changing assets.
% Bare chosenviews is the historical intensity-normalized public stack;
% *_interp and depth sidecars are excluded. Center page 5 corresponds to
% raw 81-view page 41 per legacy main.m and script/extractview.m.
    repo = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    if nargin < 1, outputDir = fullfile(repo,'runs','calibration','20260930_all_sl'); end
    if nargin < 2, group='recent'; end
    if ~isfolder(outputDir), mkdir(outputDir); end
    ids = {'20250802','20250813','20250820','20250901','20250903'};
    primarySets = {'checkboard_pose3','checkboard','checkboard','board','checkboard'};
    sets = {{'checkboard_pose3','checkboard_pose1','checkboard_pose2','checkboard_pose6','checkboard_pose7'}, ...
        {'checkboard','board'},{'checkboard','board','board2'},{'board'},{'checkboard'}};
    if strcmp(group,'historical')
        ids={'20241013','20241025','20241111','20241125','20241126','20241202','20241224', ...
            '20250317','20250414','20250514','20250515_1','20250515_2','20251223','20260318','20260418'};
        primarySets=repmat({'checkboard'},size(ids)); primarySets(end-1:end)={'checker','checker'};
        sets=cellfun(@(x){x},primarySets,'UniformOutput',false);
    end
    if strcmp(group,'0820_refine')
        ids={'20250820'};primarySets={'checkboard'};sets={{'checkboard'}};
    end
    if strcmp(group,'0514_refine')
        ids={'20250514'};primarySets={'checkboard'};sets={{'checkboard'}};
    end
    if strcmp(group,'legacy_tmp')
        ids={'tmp'};primarySets={'checkboard'};sets={{'checkboard'}};
    end
    exportName=['camera_observations_legacy_' group '.json'];
    report = struct('operation','Load saved WorldPoints/K/D and detect original named LF center images; no fitting', ...
        'pixelConvention','MATLAB 1-based x then y; no geometric crop, resize or flip', ...
        'physicalScaleBoundary','Saved WorldPoints nominal units, not metrologically verified physical spacing', ...
        'datasets',{{}});
    for di=1:numel(ids)
        id=ids{di}; root=fullfile('D:\BBNC\Dataset',id);
        centerPath=fullfile(root,'lf','calibration','iniCamPose.mat');
        if ~isfile(centerPath),centerPath=fullfile(root,'iniCamPose.mat');end
        if ~isfile(centerPath),centerPath=fullfile(root,primarySets{di},'iniCamPose.mat');end
        saved=load(centerPath); cp=saved.camParams;
        wp=double(cp.WorldPoints);
        square=unique([diff(unique(wp(:,1)));diff(unique(wp(:,2)))]);
        assert(isscalar(square));
        boardSize=[numel(unique(wp(:,2)))+1,numel(unique(wp(:,1)))+1];
        assert(isequal(wp,generateCheckerboardPoints(boardSize,square)));
        d=struct('dataset',id,'root',root,'centerMat',centerPath, ...
            'hasCameraParametersObject',true,'hasVerifiedStoredIntrinsics',true, ...
            'nominalSquareSizeMm',square,'nominalSquareSource',[centerPath '::camParams.WorldPoints'], ...
            'worldPointSource','Exact saved cameraParameters.WorldPoints in original order', ...
            'expectedBoardSizeSquares',boardSize,'primarySourceSet',primarySets{di}, ...
            'stage',struct('rootpath',fullfile(root,'lf',primarySets{di},'chosenviews'), ...
                'depthCacheRoot',fullfile(root,'raw','depth',primarySets{di}),'centerViewStackIndex',5), ...
            'camera',struct('K',cp.Intrinsics.K,'radialDistortion',cp.RadialDistortion, ...
                'tangentialDistortion',cp.TangentialDistortion,'imageSizeHW',cp.ImageSize, ...
                'worldUnits',cp.WorldUnits,'worldPointsXY',wp,'numPatterns',cp.NumPatterns, ...
                'meanReprojectionErrorPx',cp.MeanReprojectionError), ...
            'poses',{{}},'auxiliaryObservations',{{}},'sourceAudit',{{}},'observationExclusions',{{}});
        d.centerPageProvenance={'D:\BBNC\LF_calibration\main.m::idxs from 9x9 uv list', ...
            'D:\BBNC\LF_calibration\script\extractview.m::raw pages idxs -> chosenviews, center is fifth; white and scalar intensity normalization only'};
        if strcmp(id,'tmp')
            d.dataset='legacy_tmp';
            d.centerPageProvenance={'tmp/01.tif pages 1..5 independently detected; only page3 matches one saved camParams observation with max coordinate difference 0', ...
                'All 20 page3 observations are independently detected and matched below; not inferred from odd page count'};
            d.captureRelation=struct('relatedDataset','20241111', ...
                'independentCapture',false,'rawCenter41All20PixelArraysEqual',true, ...
                'SLMeasuredCornerArraysAll20Equal',true,'derivedCenterImagesAllEqual',false, ...
                'historicalNominalTmpMm',40,'historicalNominal1111Mm',10, ...
                'evidence',fullfile(outputDir,'legacy_tmp_pixel_cache_equivalence.json'), ...
                'interpretation','Same original center captures and sampled SL correspondences, different derived intensities and saved calibration; keep as a parameter branch, not new independent capture');
        end
        rp=double(cp.ReprojectedPoints); re=double(cp.ReprojectionErrors);
        oldMask=logical(cp.DetectedKeypoints);
        minus=rp-re; plus=rp+re;
        allMatches=[];
        for si=1:numel(sets{di})
            setName=sets{di}{si};
            sourceRoot=fullfile(root,'lf',setName,'chosenviews');
            sourcePage=5;
            if ~isfolder(sourceRoot),sourceRoot=fullfile(root,'lf','calibration',setName,'chosenviews');end
            if strcmp(id,'tmp'),sourcePage=3;end
            if ~isfolder(sourceRoot),sourceRoot=fullfile(root,setName);sourcePage=1;end
            if ~isfolder(sourceRoot)
                sourceRoot=fullfile(root,'raw','lf',setName); sourcePage=41;
            end
            files=dir(fullfile(sourceRoot,'*.tif'));
            names={files.name};
            files=files(~endsWith(names,{'_interp.tif','_z.tif','_z_proj.tif','_x.tif','_y.tif','_warp.tif'}));
            for fi=1:numel(files)
                sourceFile=fullfile(files(fi).folder,files(fi).name);
                [~,stem]=fileparts(sourceFile);
                info=imfinfo(sourceFile);
                if (numel(info)==13 || numel(info)==5) && ~strcmp(id,'tmp')
                    % Historical cross selections have unknown saved page
                    % metadata. Use the known raw 81-page center instead;
                    % do not infer a central page from odd stack length.
                    sourceFile=fullfile(root,'raw','lf',setName,files(fi).name);
                    info=imfinfo(sourceFile);sourcePage=41;
                end
                expectedPages=9; if sourcePage==41,expectedPages=81;elseif sourcePage==1,expectedPages=1;elseif sourcePage==3,expectedPages=5;end
                assert(numel(info)==expectedPages);
                raw=imread(sourceFile,sourcePage);
                hw=[size(raw,1),size(raw,2)];
                assert(isequal(hw,double(cp.ImageSize)),'Saved camera and actual image domains differ');
                % Chosenviews is already floating intensity in [0,1]. Raw
                % fallback can exceed one and must never be clipped at one.
                img=double(raw); lo=min(img(:)); hi=max(img(:));
                if sourcePage==41, img=(img-lo)/max(hi-lo,eps); end
                metric=0.1;
                if ismember(id,{'20250820','20250514'}),metric=0.45;end
                [points,bs,found]=detectCheckerboardPoints(img,'MinCornerMetric',metric);
                points=double(points); mask=all(isfinite(points),2);
                cacheRoot=fullfile(root,'raw','depth',setName);
                if ~isfolder(cacheRoot),cacheRoot=fullfile(root,'depth',setName);end
                if ~isfolder(cacheRoot),cacheRoot=fullfile(root,setName);end
                cachePaths={fullfile(cacheRoot,[stem '.png']),fullfile(cacheRoot,[stem '_x.tif']), ...
                    fullfile(cacheRoot,[stem '_y.tif']),fullfile(cacheRoot,[stem '_z.tif'])};
                p=struct('poseIndex1Based',numel(d.poses)+1,'sourceFile',sourceFile, ...
                    'sourceMappingStatus','verified_direct_legacy_public_stack_corner_detection', ...
                    'sourceSet',setName,'slKey',[setName '/' stem], ...
                    'raw81SourceFile',fullfile(root,'raw','lf',setName,[stem '.tif']), ...
                    'centerPage1Based',sourcePage,'actualImageSizeHW',hw, ...
                    'sourceStackPages',numel(info),'sourceIntensityRange',[lo,hi], ...
                    'imagePointsMatlabXY',points,'detectedKeypoints',mask, ...
                    'detectedBoardSizeSquares',bs,'detectorFound',found,'finitePointCount',sum(mask), ...
                    'cachePaths',{cachePaths},'cacheComplete',all(cellfun(@isfile,cachePaths)), ...
                    'nominalSquareSizeMm',[],'hasIndependentNominalSquare',false, ...
                    'worldCornerIndices1Based',(1:size(points,1))');
                p.intensityTransform='Saved floating chosenviews intensities, no gamma or clipping';
                p.detectorMinCornerMetric=metric;
                if sourcePage==41, p.intensityTransform='Raw float global min-max normalization to [0,1], no gamma'; end
                sameGrid=isequal(bs,boardSize)&&size(points,1)==size(wp,1);
                p.matchesSavedWorldGridShape=sameGrid;
                p.savedObservationMatch=struct('minusPoseIndices1Based',[],'minusMaxAbsErrorPx',[], ...
                    'plusPoseIndices1Based',[],'plusMaxAbsErrorPx',[]);
                if sameGrid
                    for qi=1:cp.NumPatterns
                        if ~isequal(oldMask(:,qi),mask), continue; end
                        em=max(abs(minus(mask,:,qi)-points(mask,:)),[],'all');
                        ep=max(abs(plus(mask,:,qi)-points(mask,:)),[],'all');
                        if em<1e-3
                            p.savedObservationMatch.minusPoseIndices1Based(end+1)=qi;
                            p.savedObservationMatch.minusMaxAbsErrorPx(end+1)=em;
                        end
                        if ep<1e-3
                            p.savedObservationMatch.plusPoseIndices1Based(end+1)=qi;
                            p.savedObservationMatch.plusMaxAbsErrorPx(end+1)=ep;
                        end
                    end
                    if si==1
                        p.hasIndependentNominalSquare=true;
                        p.nominalSquareSizeMm=square;
                        p.worldPointSource=d.worldPointSource;
                        p.geometryUsageStatus='primary_set_nominal_from_saved_world_points; inspect saved-pose anchoring count';
                        d.poses{end+1,1}=p;
                        allMatches=[allMatches,p.savedObservationMatch.minusPoseIndices1Based]; %#ok<AGROW>
                    else
                        p.geometryUsageStatus='excluded_pending_independent_board_size_and_rig_state_evidence';
                        d.auxiliaryObservations{end+1,1}=p;
                    end
                else
                    p.geometryUsageStatus='excluded_detected_grid_differs_from_saved_world_points';
                    d.observationExclusions{end+1,1}=p;
                end
                d.sourceAudit{end+1,1}=p;
                fprintf('%s %s: grid=%s finite=%d common=%d match=%d cache=%d\n', ...
                    id,p.slKey,mat2str(bs),sum(mask),sameGrid,numel(p.savedObservationMatch.minusPoseIndices1Based),p.cacheComplete);
            end
        end
        d.nominalAssociationEvidence=struct('savedPoseCount',cp.NumPatterns, ...
            'uniqueSavedPosesExactlyMatchedInPrimarySet',numel(unique(allMatches)), ...
            'primarySourceSet',primarySets{di},'physicalScaleIsIndependentOfSL',true, ...
            'boundary','Nominal spacing comes from historical LF cameraParams; no SL distance was used to choose it');
        d.verifiedPoseFileCount=numel(d.poses);
        d.pairedVerifiedPoseCount=sum(cellfun(@(p)p.cacheComplete,d.poses));
        if ~isempty(d.poses)
            d.stage.rootpath=fileparts(d.poses{1}.sourceFile);
            d.stage.centerViewStackIndex=d.poses{1}.centerPage1Based;
            d.stage.depthCacheRoot=fileparts(d.poses{1}.cachePaths{1});
        end
        d.numericMat=fullfile(outputDir,['camera_observations_' id '.mat']);
        camera_observations=d; %#ok<NASGU>
        save(d.numericMat,'camera_observations','-v7');
        report.datasets{end+1,1}=d;
        write_json(fullfile(outputDir,exportName),report);
        fprintf('COMPLETE %s: %d primary poses, %d saved identities matched\n',id,numel(d.poses),numel(unique(allMatches)));
    end
    mergedPath=fullfile(outputDir,'camera_observations.json');
    merged=jsondecode(fileread(mergedPath));
    merged.datasets=to_cells(merged.datasets);
    exportedIDs=cellfun(@(x)x.dataset,report.datasets,'UniformOutput',false);
    keep=~cellfun(@(x)ismember(x.dataset,exportedIDs),merged.datasets);
    merged.datasets=[merged.datasets(keep);report.datasets];
    merged.(['legacyObservationExport_' group])=fullfile(outputDir,exportName);
    write_json(mergedPath,merged);
end

function c=to_cells(value)
    if isempty(value),c={};elseif iscell(value),c=value;else,c=num2cell(value);end
    c=c(:);
end

function write_json(path,value)
    tmp=[path '.partial']; fid=fopen(tmp,'w','n','UTF-8'); assert(fid>=0);
    closer=onCleanup(@()fclose(fid)); fprintf(fid,'%s\n',jsonencode(value,'PrettyPrint',true));
    clear closer; movefile(tmp,path,'f');
end
