function export_unbound_early_observations(outputDir, group)
% Recover image observations even when physical spacing/center identity is
% absent. These records are not admitted to the calibrated paired protocol.
    repo=fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    if nargin<1,outputDir=fullfile(repo,'runs','calibration','20260930_all_sl');end
    if nargin<2,group='early';end
    specs={ '20240925','D:\BBNC\Dataset\20240925','*.jpg',0,''; ...
        '20240925_gray','D:\BBNC\Dataset\20240925\gray','*.jpg',0,''; ...
        '20241120','D:\BBNC\Dataset\20241120\checkboard','*.tif',0,''};
    if strcmp(group,'real')
        specs={'20241013_real','D:\BBNC\Dataset\20241013\raw\lf\real','*.tif',41,'D:\BBNC\Dataset\20241013\raw\depth\real'; ...
            '20241202_real','D:\BBNC\Dataset\20241202\real','*.tif',1,'D:\BBNC\Dataset\20241202\depth\real'};
    end
    report=struct('operation','Per-file/image-page corner detection only; physical scale and center-page identity unresolved', ...
        'pixelConvention','MATLAB 1-based x,y, no image flip/resize/crop', ...
        'eligibleForIndependentPhysicalComparison',false,'datasets',{{}});
    for si=1:size(specs,1)
        files=dir(fullfile(specs{si,2},specs{si,3}));
        files=files(~endsWith({files.name},{'_x.tif','_y.tif','_z.tif','_interp.tif','_warp.tif','_z_proj.tif'}));
        d=struct('dataset',specs{si,1},'sourceRoot',specs{si,2}, ...
            'nominalSquareSizeMm',[],'physicalScaleStatus','unknown', ...
            'centerDomainStatus','unverified optical/processing domain; each page kept separately', ...
            'observations',{{}});
        for fi=1:numel(files)
            file=fullfile(files(fi).folder,files(fi).name);info=imfinfo(file);
            [~,stem]=fileparts(file);
            if ~isempty(specs{si,5}) && ~isfile(fullfile(specs{si,5},[stem '.png'])),continue;end
            pages=1:numel(info);if specs{si,4}>0,pages=specs{si,4};end
            for page=pages
                if numel(info)==1,img=imread(file);else,img=imread(file,page);end
                if ndims(img)==3,img=rgb2gray(img);end
                f=double(img);lo=min(f(:));hi=max(f(:));
                [points,boardSize,found]=detectCheckerboardPoints(f,'MinCornerMetric',0.1);
                d.observations{end+1,1}=struct('sourceFile',file,'page1Based',page,'cacheRoot',specs{si,5}, ...
                    'actualImageSizeHW',[size(img,1),size(img,2)],'intensityRange',[lo,hi], ...
                    'detectedBoardSizeSquares',boardSize,'detectorFound',found, ...
                    'imagePointsMatlabXY',double(points),'detectedKeypoints',all(isfinite(points),2), ...
                    'nominalSquareSizeMm',[],'hasIndependentNominalSquare',false);
                fprintf('%s %s page=%d board=%s finite=%d\n',specs{si,1},files(fi).name,page,mat2str(boardSize),sum(all(isfinite(points),2)));
            end
        end
        report.datasets{end+1,1}=d;
    end
    path=fullfile(outputDir,['camera_observations_unbound_' group '.json']);
    fid=fopen(path,'w','n','UTF-8');assert(fid>=0);cleaner=onCleanup(@()fclose(fid));
    fprintf(fid,'%s\n',jsonencode(report,'PrettyPrint',true));
end
