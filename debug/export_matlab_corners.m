try
    mat_path = 'D:\BBNC\Dataset\20251222\center_calib_assets\iniCamPose.mat';
    disp(['Loading: ', mat_path]);
    data = load(mat_path);
    
    if isfield(data, 'camParams')
        cp = data.camParams;
        disp('Successfully loaded camParams!');
        
        export_data = struct();
        export_data.ReprojectedPoints = cp.ReprojectedPoints;
        export_data.ReprojectionErrors = cp.ReprojectionErrors;
        export_data.NumPatterns = cp.NumPatterns;
        
        save('D:\BBNC\LF_calibration_v2\debug\exported_camParams.mat', '-struct', 'export_data');
        disp('Saved exported_camParams.mat!');
    else
        disp('camParams NOT found in iniCamPose.mat!');
    end
catch ME
    disp(['ERROR: ', ME.message]);
end
