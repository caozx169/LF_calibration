% clc;clear;close all;
% rootpath = 'D:\BBNC\Dataset\20251222\checkboard_remap';
% rootpath2 = 'D:\BBNC\Dataset\20251222\checkboard2_remap';
% squareSize = 20;
% files = dir(fullfile(rootpath, '*.png'));
% files = files(~endsWith({files.name}, '_wigner.png'));
% for i = 1:length(files)
%     files(i).name = replace(files(i).name, '.png', '.tif');
% end

% files2 = dir(fullfile(rootpath2, '*.png'));
% files2 = files2(~endsWith({files2.name}, '_wigner.png'));
% for i = 1:length(files2)
%     files2(i).name = replace(files2(i).name, '.png', '.tif');
% end
% files_path = cell(length(files) + length(files2), 1);
% for i = 1:length(files)
%     files_path{i} = fullfile(rootpath, files(i).name);
% end
% for i = 1:length(files2)
%     files_path{i + length(files)} = fullfile(rootpath2, files2(i).name);
% end


% centeruv = [5, 5];
% gridSize = 9;
% viewGridSize = 5;
% viewRadius = floor(viewGridSize / 2);
% [gu, gv] = meshgrid(-viewRadius:viewRadius, -viewRadius:viewRadius);
% uv_offsets = [gv(:), gu(:)];
% uvs = centeruv + uv_offsets;
% centerviewidx = sub2ind([gridSize, gridSize], centeruv(1), centeruv(2));
% viewsidx = sub2ind([gridSize, gridSize], uvs(:,2), uvs(:,1));
% numViews = length(viewsidx);
% centerViewLocalIdx = find(all(uv_offsets == 0, 2));
% impts2d = cell(length(files_path), 1);
% valid_files = zeros(length(files_path), 1);

% for i = 1:length(files_path)
%     viewsimgs = cell(1, numViews);
%     for idx = 1:numViews
%         viewsimgs{idx} = imread(files_path{i}, viewsidx(idx)).^(1/2.2);
%     end
    
   
%     [imagePoints2D, boardSize] = detectCheckerboardPoints(cat(4, viewsimgs{:}), "MinCornerMetric", 0.1);
%     % [imagePoints2D, boardSize] = detectCheckerboardPoints(cat(4, viewsimgs{:}), "MinCornerMetric", 0.15);
%     if sum(isnan(imagePoints2D(:))) > 10
%         fprintf('file %d is invalid. num of nan points %d\n', i, sum(isnan(imagePoints2D(:))))
%         continue;
%     end
%     if size(imagePoints2D, 3) == length(viewsidx)
%         valid_files(i) = 1;
%     else
%         continue;
%     end
%     fprintf('file %d is valid. num of points %d. num of nan points %d\n', i, size(imagePoints2D, 1), sum(isnan(imagePoints2D(:))));
%     for idx = 1:numViews
%         if max(abs(imagePoints2D(:,:,idx) - imagePoints2D(:,:,centerViewLocalIdx)), [], 'all') > 50
%             imagePoints2D(:,:,idx) = imagePoints2D(end:-1:1,:,idx);
%         end
%         if max(abs(imagePoints2D(:,:,idx) - imagePoints2D(:,:,centerViewLocalIdx)), [], 'all') > 50
%             valid_files(i) = 0;
%             fprintf('file %d is invalid. max abs difference %f\n', i, max(abs(imagePoints2D(:,:,idx) - imagePoints2D(:,:,centerViewLocalIdx)), [], 'all'))
%             break;
%         end
%     end
%     impts2d{i} = imagePoints2D;
% end

for i = 1:length(files_path)
    if valid_files(i) == 0
        continue
    end
    fprintf('file %d is valid. max abs difference %f\n', i, max(abs(impts2d{i}(:,:,:) - impts2d{i}(:,:,centerViewLocalIdx)), [], 'all'))
end
depths = cell(length(files_path), 1);
for i = 1:length(files_path)
    depth_img = imread(replace(files_path{i}, '.tif', '_z_proj.tif'));
    if valid_files(i) == 0
        continue
    end
    subs = impts2d{i}(:,:,centerViewLocalIdx);
    subs(isnan(subs)) = 1;
    tmpind = sub2ind(size(depth_img), round(subs(:,2)), round(subs(:,1)));
    depths{i} = depth_img(tmpind);
end
impts2d_valid = impts2d(valid_files>0);
depths_valid = depths(valid_files>0);

colors = lines;
impts2d_valid = cat(1, impts2d_valid{:});
depths_valid = cat(1, depths_valid{:});
figure;scatter(impts2d_valid(:,1,centerViewLocalIdx), impts2d_valid(:,2,centerViewLocalIdx));
disparitys = zeros(numViews, size(impts2d_valid, 1), 2);
disparitys_valid = zeros(numViews, size(impts2d_valid, 1), 2);
norm_disparitys = zeros(numViews, size(impts2d_valid, 1), 1);
norm_disparitys_valid = zeros(numViews, size(impts2d_valid, 1), 1);
nonCenterIdx = find(any(uv_offsets ~= 0, 2));
numNonCenter = length(nonCenterIdx);
for idx = 1:numViews
    disparitys(idx,:,:) = impts2d_valid(:,:,idx) - impts2d_valid(:,:,centerViewLocalIdx);
    disparitys_valid(idx,:,:) = isfinite(impts2d_valid(:,:,idx)) & isfinite(impts2d_valid(:,:,centerViewLocalIdx));
    uv = uv_offsets(idx,:);
    if any(uv ~= 0)
        uv_norm = norm(uv);
        uv_dir = uv / uv_norm;
        disp_xy = squeeze(disparitys(idx,:,:));
        norm_disparitys(idx,:,:) = (disp_xy(:,1) * uv_dir(2) + disp_xy(:,2) * uv_dir(1)) / uv_norm;
        norm_disparitys_valid(idx,:,:) = all(squeeze(disparitys_valid(idx,:,:)), 2);
    end
end
% figure;scatter(impts2d{5}(:,1,4), impts2d{5}(:,2,4));hold on;scatter(impts2d{9}(:,1,4), impts2d{9}(:,2,4));
x = repmat(reshape(depths_valid, [1, size(depths_valid)]), [numViews, 1, 1, 1]);
x = x(nonCenterIdx,:,:);
y = norm_disparitys(nonCenterIdx,:,:);
y = y(norm_disparitys_valid(nonCenterIdx,:,:)>0);
x = x(norm_disparitys_valid(nonCenterIdx,:,:)>0);
figure;scatter(x, y);


% 将视场分块并选择对应的角点
blockSize = [256, 256] * 1; % 每个块的大小（像素）
imageSize = size(viewsimgs{1}); % 获取图像大小

% 计算块的数量
numBlocksX = ceil(imageSize(2)/blockSize(2));
numBlocksY = ceil(imageSize(1)/blockSize(1));

% 为每个视图创建块内角点的cell数组
blockPoints = cell(numBlocksY, numBlocksX);

% 遍历每个视图
% 遍历每个图像中的角点
refpoints = impts2d_valid(:,:,centerViewLocalIdx);
for i = 1:size(refpoints,1)
    if ~isnan(refpoints(i,1)) && ~isnan(refpoints(i,2))
        % 计算该点所在的块
        blockX = ceil(refpoints(i,1)/blockSize(2));
        blockY = ceil(refpoints(i,2)/blockSize(1));
        
        % 确保块索引在有效范围内
        blockX = min(max(blockX,1), numBlocksX);
        blockY = min(max(blockY,1), numBlocksY);
        
        % 将点添加到对应的块中
        if isempty(blockPoints{blockY,blockX})
            blockPoints{blockY,blockX} = [];
        end
        blockPoints{blockY,blockX} = [blockPoints{blockY,blockX}; [i]];
    end
end


% 显示分块结果
figure;
imshow(viewsimgs{1});
hold on;
% scatter(points(:,1), points(:,2), [], 'r', 'filled');
% 绘制块的边界


for i = 1:numBlocksX
    for j = 1:numBlocksY
        x = (i-1)*blockSize(2);
        y = (j-1)*blockSize(1);
        rectangle('Position',[x,y,blockSize(2),blockSize(1)],'EdgeColor','r');
        points = blockPoints{j,i};
        points = [refpoints(points,:)];
        scatter(points(:,1), points(:,2), [], colors(i*numBlocksX+j,:), 'filled');
    end
end
title('视场分块示意图');
fielda = zeros(numBlocksX, numBlocksY);
fieldb = zeros(numBlocksX, numBlocksY);
fieldc = zeros(numBlocksX, numBlocksY);
fieldoffset = zeros(numBlocksX, numBlocksY, numViews, 2);
centerx = round(numBlocksX / 2);
centery = round(numBlocksY / 2);
points = blockPoints{centery, centerx};
x = repmat(depths_valid(points), [1, numViews]);
y = permute(disparitys(:,points,:), [2,1,3]);
vmask = norm_disparitys_valid(:,points)';
vmask = (sum(isnan(y), [2, 3])==0) & (sum(vmask, [2]) == numNonCenter) & (x(:,1)>1000) & (x(:,1)<2600);
x = x(vmask, :);
y = y(vmask, :, :);
[center_a, center_b, center_c, center_offset] = obj_aberration(double(x), double(y), uv_offsets);
y_offset = y + reshape(center_offset, 1, [], 2);
norm_disp = compute_norm_disp(y_offset, uv_offsets, nonCenterIdx);
ori_norm_disp = compute_norm_disp(y, uv_offsets, nonCenterIdx);
figure;scatter(reshape(repmat(x(:,1), [1, numNonCenter]), [], 1), norm_disp(:), [], 'r');hold on;scatter(reshape(repmat(x(:,1), [1, numNonCenter]), [], 1), ori_norm_disp(:), [], 'b');
for i = 1:numBlocksX
    for j = 1:numBlocksY
        points = blockPoints{j,i};
        x = repmat(depths_valid(points), [1, numViews]);
        y = permute(disparitys(:,points,:), [2,1,3]);
        vmask = norm_disparitys_valid(:,points)';
        vmask = (sum(isnan(y), [2, 3])==0) & (sum(vmask, [2]) == numNonCenter) & (x(:,1)>1000) & (x(:,1)<2600);
        x = double(x(vmask, :));
        y = double(y(vmask, :, :));
        [a, b, c, offset] = obj_aberration(x, y, uv_offsets, center_a, center_b, center_c);
        
        y_offset = y + reshape(offset, 1, [], 2);
        norm_disp = compute_norm_disp(y_offset, uv_offsets, nonCenterIdx);
        
        [xData, yData] = prepareCurveData( reshape(repmat(x(:,1), [1, numNonCenter]), [], 1), norm_disp(:) );
        ft = fittype( 'a*(x+b)^(-1)+c', 'independent', 'x', 'dependent', 'y' );
        opts = fitoptions( 'Method', 'NonlinearLeastSquares' );
        opts.Display = 'Off';
        opts.Lower = [center_a 0, -Inf];
        opts.Upper = [center_a 0, Inf];
        opts.StartPoint = [center_a, center_b, center_c];
        [fitresult, gof] = fit( xData, yData, ft, opts );
        fielda(i, j) = fitresult.a;
        fieldb(i, j) = fitresult.b;
        fieldc(i, j) = fitresult.c;
        if ~(i == centerx && j == centery)
            fieldoffset(i, j, :, :) = offset;
        else
            fieldoffset(i, j, :, :) = center_offset;
        end
    end
end

figure;
hold on;
colors = lines;
for i = 1:numBlocksX
    for j = 1:numBlocksY
        points = blockPoints{j,i};
        x = repmat(depths_valid(points), [1, numViews]);
        y = permute(disparitys(:,points,:), [2,1,3]);
        vmask = norm_disparitys_valid(:,points)';
        vmask = (sum(isnan(y), [2, 3])==0) & (sum(vmask, [2]) == numNonCenter) & (x(:,1)>1000) & (x(:,1)<2600);
        x = double(x(vmask, :));
        y = double(y(vmask, :, :));
        y_offset = y + reshape(fieldoffset(i, j, :, :), 1, [], 2);
        norm_disp = compute_norm_disp(y_offset, uv_offsets, nonCenterIdx);
        scatter(reshape(repmat(x(:,1), [1, numNonCenter]), [], 1), norm_disp(:), [], colors(i*numBlocksX+j,:));hold on;
    end
end
fit_x = linspace(min(depths_valid(depths_valid>0)), max(depths_valid(:)), 100);
fit_y = center_a*(fit_x+center_b).^(-1) + center_c;
plot(fit_x, fit_y);

save(fullfile(fileparts(rootpath), 'data_depthfromother_scan_dense.mat'), 'fielda', 'fieldb', 'fieldc', 'fieldoffset', 'disparitys', 'norm_disparitys', 'norm_disparitys_valid', 'depths_valid', 'impts2d_valid', 'blockPoints')

a = -center_a;
b = center_b;
c = -center_c;
save(fullfile(fileparts(rootpath), 'coef.mat'), 'a', 'b', 'c')

