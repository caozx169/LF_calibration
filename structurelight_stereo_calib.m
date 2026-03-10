

% 有严重bug
clc;clear;close all;
rootpath = 'D:\\BBNC\\Dataset\\20251222\\checkboard_remap';
% rootpath = 'D:\\BBNC\\Dataset\\20251031\\noscan\\checkboard_remap';
focal = 105e-3 / 3.2e-6 / 9;
Nnum = 9;
squareSize = 20;
savepath = fileparts(rootpath);
% 始终默认中间那个是中心视角
savename = 'iniCamPose.mat';
savename = fullfile(savepath, savename);
imgpath = rootpath;

imageFiles = dir(fullfile(imgpath, '*.png'));
imageFiles = imageFiles(~endsWith({imageFiles.name}, '_wigner.png'));
filenum = length(imageFiles);
images_centerview = cell(1, filenum);
info = imfinfo(fullfile(imgpath, replace(imageFiles(1).name, '.png', '.tif')));
centeridx = length(info) / 2 + 0.5;
for i = 1:filenum
    tmp = imread(fullfile(imgpath, replace(imageFiles(i).name, '.png', '.tif')), centeridx);
    tmp(tmp > 1) = 1;
    images_centerview{i} = tmp.^(1/2.2);
end
images_centerview = cat(4, images_centerview{:});

[imagePoints, boardSize] = detectCheckerboardPoints(images_centerview, "MinCornerMetric", 0.1);
% for i = 1:filenum
%     figure(1)
%     tmp = images_centerview(:,:,:,i);
%     [imagePoints, boardSize] = detectCheckerboardPoints(tmp.^(1/2.2), "MinCornerMetric", 0.1);
%     imshow(tmp);
%     hold on;
%     scatter(imagePoints(:,1), imagePoints(:,2), 'filled');
%     waitforbuttonpress
% end
% sb
worldPoints = generateCheckerboardPoints(boardSize, squareSize);
[camParams, imagesUsed, estimationErrors] = estimateCameraParameters(imagePoints, worldPoints, ...
    'InitialK', [focal 0 0; 0 focal 0; size(images_centerview, 2) / 2 size(images_centerview, 1) / 2 1]', ...
    'ImageSize', size(images_centerview, 1, 2), ...
    'NumRadialDistortionCoefficients', 2, ...
    'EstimateTangentialDistortion', false);

% 显示重投影误差
figure;
showReprojectionErrors(camParams);
figure;
showExtrinsics(camParams);
fprintf('相机标定完成。\n');
fprintf('内参矩阵：\n');
disp(camParams.IntrinsicMatrix);
fprintf('径向畸变系数（二阶）：\n');
disp(camParams.RadialDistortion);
fprintf('切向畸变系数：\n');
disp(camParams.TangentialDistortion);

% 可视化畸变网格
% imageSize = camParams.ImageSize;  % [height, width]
% [height, width] = deal(imageSize(1), imageSize(2));

% % 创建规则网格点（每20像素一个点）
% grid_spacing = 20;
% [u_grid, v_grid] = meshgrid(20:grid_spacing:width-20, 20:grid_spacing:height-20);
% grid_points_undist = [u_grid(:), v_grid(:)];  % 无畸变坐标

% % 将无畸变像素坐标转换为归一化坐标
% K = camParams.Intrinsics.K;
% fx = K(1,1); fy = K(2,2);
% cx = K(1,3); cy = K(2,3);

% % 归一化坐标
% x_norm = (grid_points_undist(:,1) - cx) / fx;
% y_norm = (grid_points_undist(:,2) - cy) / fy;

% % 应用径向畸变（从无畸变到有畸变）
% k1 = camParams.RadialDistortion(1);
% k2 = camParams.RadialDistortion(2);
% r2 = x_norm.^2 + y_norm.^2;
% r4 = r2.^2;
% distortion_factor = 1 + k1*r2 + k2*r4;
% x_dist = x_norm .* distortion_factor;
% y_dist = y_norm .* distortion_factor;

% % 转换回像素坐标（有畸变）
% grid_points_dist = [x_dist * fx + cx, y_dist * fy + cy];

% % 可视化
% figure('Name', '畸变网格可视化');
% % 绘制无畸变网格
% u_undist = reshape(grid_points_undist(:,1), size(u_grid));
% v_undist = reshape(grid_points_undist(:,2), size(v_grid));
% plot(u_undist, v_undist, 'b-', 'LineWidth', 1);
% hold on;
% plot(u_undist', v_undist', 'b-', 'LineWidth', 1);
% axis equal;
% axis([0 width 0 height]);
% set(gca, 'YDir', 'reverse');
% title('无畸变网格');
% xlabel('u (像素)');
% ylabel('v (像素)');
% grid on;
% hold on;
% % 绘制有畸变网格
% u_dist = reshape(grid_points_dist(:,1), size(u_grid));
% v_dist = reshape(grid_points_dist(:,2), size(v_grid));
% plot(u_dist, v_dist, 'r-', 'LineWidth', 1);
% hold on;
% plot(u_dist', v_dist', 'r-', 'LineWidth', 1);
% axis equal;
% axis([0 width 0 height]);
% set(gca, 'YDir', 'reverse');
% title('有畸变网格');
% xlabel('u (像素)');
% ylabel('v (像素)');
% grid on;
% sgtitle('畸变效果可视化');

% fprintf('\n=== 验证畸变校正效果 ===\n');

% % 对图像进行去畸变
% images_undistorted = cell(1, filenum);
% for i = 1:filenum
%     images_undistorted{i} = undistortImage(images_centerview(:,:,:,i), camParams);
% end
% images_undistorted = cat(4, images_undistorted{:});

% % 在去畸变后的图像上重新检测棋盘格角点
% [imagePoints_undist, boardSize_undist] = detectCheckerboardPoints(images_undistorted, "MinCornerMetric", 0.1);

% % 重新估计相机参数（去畸变后的图像应该没有畸变）
% [camParams_undist, imagesUsed_undist, estimationErrors_undist] = estimateCameraParameters(...
%     imagePoints_undist, worldPoints, ...
%     'InitialK', [focal 0 0; 0 focal 0; size(images_undistorted, 2) / 2 size(images_undistorted, 1) / 2 1]', ...
%     'ImageSize', size(images_undistorted, 1, 2), ...
%     'NumRadialDistortionCoefficients', 2, ...
%     'EstimateTangentialDistortion', false);

% fprintf('去畸变后重新估计的径向畸变系数：\n');
% disp(camParams_undist.RadialDistortion);
% fprintf('原始估计的径向畸变系数：\n');
% disp(camParams.RadialDistortion);
% fprintf('畸变系数变化量：\n');
% disp(camParams_undist.RadialDistortion - camParams.RadialDistortion);

% % 如果去畸变正确，新的畸变系数应该接近0
% if all(abs(camParams_undist.RadialDistortion) < 0.001)
%     fprintf('✓ 验证通过：去畸变后重新估计的畸变系数接近0，说明畸变校正有效\n');
% else
%     fprintf('⚠ 警告：去畸变后重新估计的畸变系数仍较大，可能需要检查\n');
% end

% % 对比重投影误差
% fprintf('\n原始图像重投影误差（均值）：%f 像素\n', mean(estimationErrors.ReprojectionErrors(:)));
% fprintf('去畸变后重投影误差（均值）：%f 像素\n', mean(estimationErrors_undist.ReprojectionErrors(:)));

images_depthview = cell(1, filenum);
Xs = cell(1, filenum);
Ys = cell(1, filenum);
Zs = cell(1, filenum);
for i = 1:filenum
    img = imread(fullfile(rootpath, imageFiles(i).name));
    images_depthview{i} = single(img);
    Xs{i} = imread(fullfile(rootpath, replace(imageFiles(i).name, '.png', '_x.tif')));
    Ys{i} = imread(fullfile(rootpath, replace(imageFiles(i).name, '.png', '_y.tif')));
    Zs{i} = imread(fullfile(rootpath, replace(imageFiles(i).name, '.png', '_z.tif')));
end
images_depthview = single(cat(4, images_depthview{:}));
Xs = cat(3, Xs{:});
Ys = cat(3, Ys{:});
Zs = cat(3, Zs{:});
[images_points_centerview, ~, valid_centerview] = detectCheckerboardPoints(images_centerview, "MinCornerMetric", 0.1);
[images_points_depthview, ~, valid_depthview] = detectCheckerboardPoints(images_depthview);
images_points_depthview = images_points_depthview(:,:,valid_centerview);
valid_files = sum(isnan(images_points_depthview), [1,2]) == 0 & sum(isnan(images_points_centerview), [1,2]) == 0;
filenum = sum(valid_files);
images_centerview = images_centerview(:,:,valid_files);
images_points_centerview = images_points_centerview(:,:,valid_files);
images_depthview = images_depthview(:,:,valid_files);
images_points_depthview = images_points_depthview(:,:,valid_files);
Xs = Xs(:,:,valid_files);
Ys = Ys(:,:,valid_files);
Zs = Zs(:,:,valid_files);
% x-axis is horizontal and y-axis is vertical
for x = 1:filenum
figure(1)
I = rescale(images_centerview(:,:,x));
tmp = images_points_centerview(:,:,x);
tmp = tmp(tmp(:,1)<=size(I,2) & tmp(:,2)<=size(I,1) & isfinite(tmp(:,1)) & isfinite(tmp(:,2)), :);
J = insertText(I,tmp,1:size(tmp,1));
J = insertMarker(J,tmp,'o','Color','red','Size',15);
subplot(1, 2, 1)
imshow(J);
I = uint8(images_depthview(:,:,x));
tmp = images_points_depthview(:,:,x);
tmp = tmp(tmp(:,1)<=size(I,2) & tmp(:,2)<=size(I,1) & isfinite(tmp(:,1)) & isfinite(tmp(:,2)), :);
J = insertText(I,tmp,1:size(tmp,1));
J = insertMarker(J,tmp,'o','Color','red','Size',15);
subplot(1, 2, 2)
imshow(J);
% input('按回车继续...');
waitforbuttonpress
% 或者：pause; 也可以达到等待用户操作的效果
end

%% TODO 
pcCoord = zeros(1, 3);
camCoord = zeros(1, 2);
pnumt = 0;
for i = 1:filenum
    X = Xs(:,:,i);
    Y = Ys(:,:,i);
    Z = Zs(:,:,i);
    %% TODO
    for j = 1:size(images_points_depthview, 1)
        x = round(images_points_depthview(j,2,i));
        y = round(images_points_depthview(j,1,i));
        if isnan(x)
            continue;
        end
        px = images_points_depthview(j,1,i);
        py = images_points_depthview(j,2,i);
        x_3d = interp2(X, px, py, 'linear', 0);
        y_3d = interp2(Y, px, py, 'linear', 0);
        z_3d = interp2(Z, px, py, 'linear', 0);
        if Z(x,y)>0
            pnumt = pnumt + 1;
            pcCoord(pnumt, 1) = x_3d;
            pcCoord(pnumt, 2) = -y_3d;
            pcCoord(pnumt, 3) = z_3d;
            camCoord(pnumt, 1) = images_points_centerview(j,1,i);
            camCoord(pnumt, 2) = images_points_centerview(j,2,i);
        end
    end
end

fprintf('Estimating R and T: \n')
%% TODO
focalLength = camParams.Intrinsics.FocalLength;
principalPt = camParams.Intrinsics.PrincipalPoint;
imgSize     = camParams.Intrinsics.ImageSize;

% 重新构建一个干干净净、畸变全为 0 的新内参对象
% 默认创建的 cameraIntrinsics 对象，RadialDistortion 和 TangentialDistortion 都是 [0 0]
cleanIntrinsics = cameraIntrinsics(focalLength, principalPt, imgSize);

valid_mask = isfinite(camCoord(:,1)) & isfinite(camCoord(:,2)) & isfinite(pcCoord(:,1)) & isfinite(pcCoord(:,2)) & isfinite(pcCoord(:,3));
camCoord = camCoord(valid_mask, :);
pcCoord = pcCoord(valid_mask, :);
[estimated_rotation, estimated_translation, inlierIdx] = estimateWorldCameraPose(camCoord, double(pcCoord), cleanIntrinsics, "MaxReprojectionError", 10, "MaxNumTrials", 1000);
imagePoints = worldToImage(camParams, inv(estimated_rotation), -estimated_rotation*estimated_translation', pcCoord, 'ApplyDistortion', true);
fprintf('max error: %f\n', max(abs(imagePoints-camCoord), [], 'all'))
fprintf('mean error: %f\n', mean(abs(imagePoints-camCoord), 'all'))
fprintf('inlier rate: %f\n', sum(inlierIdx)/pnumt)
figure;
hold on;
scatter(camCoord(:,1), imagePoints(:,1), 'filled');
scatter(camCoord(:,2), imagePoints(:,2), 'filled');
figure;
imshow(zeros(camParams.ImageSize))
hold on;
scatter(imagePoints(:,1), imagePoints(:,2), 'filled');
scatter(camCoord(:,1), camCoord(:,2), 'filled');

R_w2c = estimated_rotation;
t_w2c = -estimated_rotation * estimated_translation';  % 这里的 t_est' 是 3x1 列向量

% 4x4 齐次变换矩阵 (World → Camera)
T = eye(4);
T(1:3, 1:3) = R_w2c;     
T(1:3, 4)   = t_w2c;

% 内参矩阵
if isprop(camParams, 'Intrinsics')
    K = camParams.Intrinsics.K;
else
    K = camParams.IntrinsicMatrix';
end

% 3x4 投影矩阵: pixel = P * [X; Y; Z; 1]
P = K * T(1:3, :);

fprintf('变换矩阵 T (4x4):\n');
disp(T);
fprintf('投影矩阵 P (3x4):\n');
disp(P);

% 保存
save(savename, 'T', 'K', 'P', 'camParams', 'R_w2c', 't_w2c', ...
     'pcCoord', 'camCoord', 'inlierIdx');
fprintf('已保存到: %s\n', savename);

