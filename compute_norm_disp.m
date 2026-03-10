function norm_disp = compute_norm_disp(y_2d, uv_offsets, nonCenterIdx)
    nPts = size(y_2d, 1);
    nNonCenter = length(nonCenterIdx);
    norm_disp = zeros(nPts, nNonCenter);
    for k = 1:nNonCenter
        vidx = nonCenterIdx(k);
        uv = uv_offsets(vidx,:);
        uv_len = norm(uv);
        uv_dir = uv / uv_len;
        disp_xy = squeeze(y_2d(:, vidx, :));
        norm_disp(:, k) = (disp_xy(:,1) * uv_dir(2) + disp_xy(:,2) * uv_dir(1)) / uv_len;
    end
end