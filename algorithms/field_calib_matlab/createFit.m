function [fitresult, gof] = createFit(depth, disp)
%CREATEFIT(DEPTH,DISP)
%  创建一个拟合。
%
%  要进行 'disp vs depth' 拟合的数据:
%      X 输入: depth
%      Y 输出: disp
%  输出:
%      fitresult: 表示拟合的拟合对象。
%      gof: 带有拟合优度信息的结构体。
%
%  另请参阅 FIT, CFIT, SFIT.

%  由 MATLAB 于 30-Oct-2023 14:38:43 自动生成


% 拟合: 'disp vs depth'。
[xData, yData] = prepareCurveData( depth, disp );

% 设置 fittype 和选项。
ft = fittype( 'a*(x+b)^(-1)+c', 'independent', 'x', 'dependent', 'y' );
% ft = fittype( 'a*x^(-1)+c', 'independent', 'x', 'dependent', 'y' );
opts = fitoptions( 'Method', 'NonlinearLeastSquares' );
opts.Robust = 'Bisquare';
opts.Display = 'Off';
opts.Lower = [-Inf -0, -Inf];
opts.Upper = [Inf 0, Inf];
opts.StartPoint = [-75, 0, -0];
% opts.StartPoint = [0.0344460805029088 0.381558457093008];
% 对数据进行模型拟合。
[fitresult, gof] = fit( xData, yData, ft, opts );

% % 绘制数据拟合图。
% figure( 'Name', 'disp vs depth' );
% h = plot( fitresult, xData, yData );
% legend( h, 'disp vs. depth', 'disp vs depth', 'Location', 'best', 'Interpreter', 'none' );
% % 为坐标区加标签
% xlabel( 'depth', 'Interpreter', 'none' );
% ylabel( 'disp', 'Interpreter', 'none' );
% title(sprintf('a: %f, b: %f, c: %f', fitresult.a, fitresult.b, fitresult.c));
% grid on
end