function [a, b, c, offset] = obj_aberration(x, y, uv_offsets, fa, fb, fc)
    numViews = size(uv_offsets, 1);
    centerViewLocalIdx = find(all(uv_offsets == 0, 2));
    nonCenterIdx = find(any(uv_offsets ~= 0, 2));
    numNonCenter = length(nonCenterIdx);

    function nd = local_norm_disp(y_2d)
        nd = zeros(size(y_2d, 1), numNonCenter);
        for kk = 1:numNonCenter
            vidx = nonCenterIdx(kk);
            uv = uv_offsets(vidx,:);
            uv_len = norm(uv);
            uv_dir = uv / uv_len;
            dxy = reshape(y_2d(:, vidx, :), [], 2);
            nd(:, kk) = (dxy(:,1) * uv_dir(2) + dxy(:,2) * uv_dir(1)) / uv_len;
        end
    end

    function error = objective(offset_val)
        offset_val = reshape(offset_val, 1, [], 2);
        y_offset = y + offset_val;
        nd = local_norm_disp(y_offset);
        xr = reshape(repmat(x(:,1), [1, numNonCenter]), [], 1);
        [fitresult_l, ~] = createFit(xr, nd(:));
        residuals = nd(:) - fitresult_l(xr);
        % Huber loss: quadratic for |r| < delta, linear otherwise
        huber_delta = 0.3;
        abs_r = abs(residuals);
        huber_loss = zeros(size(residuals));
        small = abs_r <= huber_delta;
        huber_loss(small) = 0.5 * residuals(small).^2;
        huber_loss(~small) = huber_delta * (abs_r(~small) - 0.5 * huber_delta);
        error = sum(huber_loss);
    end

    function error = objective2(offset_val)
        y_offset = y + reshape(offset_val, 1, [], 2);
        nd = local_norm_disp(y_offset);
        xr = reshape(repmat(x(:,1), [1, numNonCenter]), [], 1);
        [xData, yData] = prepareCurveData(xr, nd(:));
        ft = fittype('a*(x+b)^(-1)+c', 'independent', 'x', 'dependent', 'y');
        opts = fitoptions('Method', 'NonlinearLeastSquares');
        opts.Display = 'Off';
        opts.Lower = [fa 0, -Inf];
        opts.Upper = [fa 0, Inf];
        opts.StartPoint = [fa, fb, fc];
        [~, gof_l] = fit(xData, yData, ft, opts);
        error = gof_l.sse;
    end

    options = optimset('Display', 'iter', 'TolX', 1e-2, 'MaxIter', 1000, 'MaxFunEvals', 1000);
    offset_init = zeros(numViews, 2);

    if nargin == 3
        options_ga = optimoptions('ga', 'Display', 'iter', 'PopulationSize', 50, ...
            'FunctionTolerance', 1e-2, ...
            'InitialPopulationMatrix', [reshape(offset_init, [], 1), randn(numel(offset_init), 49)]');
        [offset_ga, ~] = ga(@objective, numel(offset_init), [], [], [], [], ...
            -ones(numel(offset_init),1)*4, ones(numel(offset_init),1)*4, [], options_ga);
        offset_init = offset_ga;
        [offset, ~] = fminsearch(@objective, offset_init, options);
        offset = reshape(offset, 1, [], 2);
        offset(:, centerViewLocalIdx, :) = 0;
        y_offset = y + offset;
        nd = local_norm_disp(y_offset);
        xr = reshape(repmat(x(:,1), [1, numNonCenter]), [], 1);
        [fitresult, ~] = createFit(xr, nd(:));
        a = fitresult.a;
        b = fitresult.b;
        c = fitresult.c;
    else
        offset = offset_init;
        nd = local_norm_disp(y);
        for i = 1:numNonCenter
            vidx = nonCenterIdx(i);
            [xData, yData] = prepareCurveData(reshape(x(:,1), [], 1), nd(:, i));
            ft = fittype('a*(x+b)^(-1)+c', 'independent', 'x', 'dependent', 'y');
            opts = fitoptions('Method', 'NonlinearLeastSquares');
            opts.Robust = 'Bisquare';
            opts.Display = 'Off';
            opts.Lower = [fa 0, -Inf];
            opts.Upper = [fa 0, Inf];
            opts.StartPoint = [fa, fb, fc];
            [fitresult, ~] = fit(xData, yData, ft, opts);
            uv = uv_offsets(vidx,:);
            uv_len = norm(uv);
            uv_dir = uv / uv_len;
            delta_c = fitresult.c - fc;
            offset(vidx, 1) = -uv_dir(2) * uv_len * delta_c;
            offset(vidx, 2) = -uv_dir(1) * uv_len * delta_c;
        end
        offset = reshape(offset, 1, [], 2);
        y_offset = y + offset;
        nd = local_norm_disp(y_offset);
        xr = reshape(repmat(x(:,1), [1, numNonCenter]), [], 1);
        [xData, yData] = prepareCurveData(xr, nd(:));
        ft = fittype('a*(x+b)^(-1)+c', 'independent', 'x', 'dependent', 'y');
        opts = fitoptions('Method', 'NonlinearLeastSquares');
        opts.Robust = 'Bisquare';
        opts.Display = 'Off';
        opts.Lower = [fa 0, -Inf];
        opts.Upper = [fa 0, Inf];
        opts.StartPoint = [fa, fb, fc];
        [fitresult, ~] = fit(xData, yData, ft, opts);
        for i = 1:numNonCenter
            vidx = nonCenterIdx(i);
            uv = uv_offsets(vidx,:);
            uv_len = norm(uv);
            uv_dir = uv / uv_len;
            delta_c = fitresult.c - fc;
            offset(1, vidx, 1) = offset(1, vidx, 1) - uv_dir(2) * uv_len * delta_c;
            offset(1, vidx, 2) = offset(1, vidx, 2) - uv_dir(1) * uv_len * delta_c;
        end
        a = fa;
        b = fb;
        c = fc;
    end
end

% function [a, b, c, offset] = obj_aberration(x, y, mask, fa, fb, fc)
%     % 定义目标函数
%     function error = objective(offset_val)
%         offset_val = reshape(offset_val, [], 1);
%         y_offset = y + offset_val;
%         [fitresult, gof] = createFit(x(mask>0), y_offset(mask>0));
%         error = gof.sse;
%     end
%     function error = objective2(offset_val)
        
%         y_offset = y + reshape(offset_val, [], 1);
%         [xData, yData] = prepareCurveData( x(mask>0), y_offset(mask>0) );

%         % 设置 fittype 和选项。
%         ft = fittype( 'a*(x+b)^(-1)+c', 'independent', 'x', 'dependent', 'y' );
%         opts = fitoptions( 'Method', 'NonlinearLeastSquares' );
%         opts.Display = 'Off';
%         opts.Lower = [fa 0, -Inf];
%         opts.Upper = [fa 0, Inf];
%         opts.StartPoint = [fa, fb, fc];
%         % 对数据进行模型拟合。
%         [fitresult, gof] = fit( xData, yData, ft, opts );
%         error = gof.sse;
%     end
%     % 使用fminsearch找到最优offset
%     options = optimset('Display', 'iter', 'TolX', 1e-2);
%     offset_init = zeros(size(x, 1), 1);
%     if nargin == 3
%         options_ga = optimoptions('ga', 'Display', 'iter', 'PopulationSize', 50,  'FunctionTolerance', 1e-2);
%         [offset_ga, error_ga] = ga(@objective, length(offset_init), [], [], [], [], ...
%             -ones(size(offset_init))*2, ones(size(offset_init))*2, [], options_ga);
%         offset_init = offset_ga;
%         [offset, error] = fminsearch(@objective, offset_init, options);
%         offset = reshape(offset, [], 1);
%         y_offset = y + offset;
%         [fitresult, ~] = createFit(x(mask>0), y_offset(mask>0));
%         a = fitresult.a;
%         b = fitresult.b;
%         c = fitresult.c;
%     else
%         % 使用遗传算法进行初步优化
%         options_ga = optimoptions('ga', 'Display', 'iter', 'PopulationSize', 50, 'FunctionTolerance', 1e-2);
%         [offset_ga, error_ga] = ga(@objective2, length(offset_init), [], [], [], [], ...
%             -ones(size(offset_init))*2, ones(size(offset_init))*2, [], options_ga);
        
%         % 使用遗传算法的结果作为fminsearch的初始值
%         offset_init = offset_ga;
%         [offset, error] = fminsearch(@objective2, offset_init, options);
%         offset = reshape(offset, [], 1);
%         y_offset = y + offset;
%         [xData, yData] = prepareCurveData( x(mask>0), y_offset(mask>0) );

%         % 设置 fittype 和选项。
%         ft = fittype( 'a*(x+b)^(-1)+c', 'independent', 'x', 'dependent', 'y' );
%         % ft = fittype( 'a*x^(-1)+c', 'independent', 'x', 'dependent', 'y' );
%         opts = fitoptions( 'Method', 'NonlinearLeastSquares' );
%         opts.Display = 'Off';
%         opts.Lower = [fa 0, -Inf];
%         opts.Upper = [fa 0, Inf];
%         opts.StartPoint = [fa, fb, fc];
%         % 对数据进行模型拟合。
%         [fitresult, gof] = fit( xData, yData, ft, opts );
%         offset = offset - (fitresult.c - fc);
%         a = fa;
%         b = fb;
%         c = fc;
%     end
%     % 使用最优offset计算最终的拟合结果
    
%     % figure;
%     % scatter(x(mask>0), y_offset(mask>0));
%     % hold on;
%     % scatter(x(mask>0), y(mask>0));
%     % plot(min(x(mask>0)):max(x(mask>0)), fitresult(min(x(mask>0)):max(x(mask>0))));
%     % hold off;
% end
% function [a, b, c, offset] = obj_aberration(depths, norm_disparitys, norm_disparitys_valid, blockPoints)
%     numBlocksX = size(blockPoints, 2);
%     numBlocksY = size(blockPoints, 1);
    
%     % 定义目标函数
%     function err = objective(offset_vals)
%         % 将一维offset_vals重塑为三维offset
%         offset_reshaped = reshape(offset_vals, [numBlocksX, numBlocksY, size(norm_disparitys,1)]);
%         all_x = [];
%         all_y = [];
%         for i = 1:numBlocksX
%             for j = 1:numBlocksY
%                 points = blockPoints{j,i};
%                 x = zeros(size(norm_disparitys,1), size(points, 1));
%                 y = zeros(size(norm_disparitys,1), size(points, 1));
%                 mask = zeros(size(norm_disparitys,1), size(points, 1));
%                 for idx = 1:size(points, 1)
%                     x(:, idx) = repmat(depths(points(idx, 1), 1, points(idx, 2)), [size(norm_disparitys,1), 1]);
%                     y(:, idx) = norm_disparitys(:, points(idx, 1), 1, points(idx, 2));
%                     mask(:, idx) = norm_disparitys_valid(:, points(idx, 1), 1, points(idx, 2));
%                 end
%                 y_offset = y + squeeze(offset_reshaped(i, j, :));
%                 all_x = [all_x; x(mask>0)];
%                 all_y = [all_y; y_offset(mask>0)];
%             end
%         end
%         [~, gof] = createFit(all_x, all_y);
%         err = gof.sse;
%         % disp(err)
%     end

%     % 使用fminsearch优化offset
%     % options = optimset('Display', 'iter');
%     offset_init = zeros(numBlocksX * numBlocksY * size(norm_disparitys,1), 1);
%     % [offset_opt, error] = fminsearch(@objective, offset_init, options);
%     % offset_opt = zeros(numBlocksX * numBlocksY * size(norm_disparitys,1), 1);
%     % 使用MATLAB内置遗传算法
%     options = optimoptions('ga', ...
%         'Display', 'iter', ...
%         'PopulationSize', 50, ...
%         'MaxGenerations', 8, ...
%         'FunctionTolerance', 1e-6, ...
%         'PlotFcn', @gaplotbestf);
    
%     % 设置变量数量和约束
%     nvars = length(offset_init);
%     lb = -ones(nvars,1) * 10; % 下界
%     ub = ones(nvars,1) * 10;  % 上界
    
%     % 运行遗传算法
%     [offset_opt, fval] = ga(@objective, nvars, [], [], [], [], lb, ub, [], options);
%     fprintf('最优适应度值: %f\n', fval);
    
%     % 将优化后的offset重塑为所需的三维形式
%     offset = reshape(offset_opt, [numBlocksX, numBlocksY, size(norm_disparitys,1)]);
    
%     % 使用最优offset计算最终的拟合结果
%     all_x = [];
%     all_y = [];
%     for i = 1:numBlocksX
%         for j = 1:numBlocksY
%             points = blockPoints{j,i};
%             x = zeros(size(norm_disparitys,1), size(points, 1));
%             y = zeros(size(norm_disparitys,1), size(points, 1));
%             mask = zeros(size(norm_disparitys,1), size(points, 1));
%             for idx = 1:size(points, 1)
%                 x(:, idx) = repmat(depths(points(idx, 1), 1, points(idx, 2)), [size(norm_disparitys,1), 1]);
%                 y(:, idx) = norm_disparitys(:, points(idx, 1), 1, points(idx, 2));
%                 mask(:, idx) = norm_disparitys_valid(:, points(idx, 1), 1, points(idx, 2));
%             end
%             y_offset = y + squeeze(offset(i, j, :));
%             all_x = [all_x; x(mask>0)];
%             all_y = [all_y; y_offset(mask>0)];
%         end
%     end
%     [fitresult, gof] = createFit(all_x, all_y);
%     a = fitresult.a;
%     b = fitresult.b;
%     c = fitresult.c;
%     disp(gof.sse)
%     figure;
%     scatter(all_x, all_y);
%     hold on;
%     plot(all_x, fitresult(all_x));
%     hold off;
% end

% function [a, b, c, offset] = obj_aberration(x, y, mask)
%     % 定义目标函数
%     function error = objective(offset_val)
%         y_offset = y + offset_val;
%         [fitresult, gof] = createFit(x(mask>0), y_offset(mask>0));
%         error = gof.sse;
%     end

%     % 使用fminsearch找到最优offset
%     options = optimset('Display', 'iter');
%     offset_init = zeros(size(x, 1), 1);
%     [offset, error] = fminsearch(@objective, offset_init, options);
    
%     % 使用最优offset计算最终的拟合结果
%     y_offset = y + offset;
%     [fitresult, ~] = createFit(x(mask>0), y_offset(mask>0));
%     a = fitresult.a;
%     b = fitresult.b;
%     c = fitresult.c;
% end
