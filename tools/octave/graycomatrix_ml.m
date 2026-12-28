function g = graycomatrix_ml(I)
% MATLAB default for double input: 8 levels, GrayLimits [0 1], Offset [0 1]
q = min(max(floor(8*I+1),1),8);
g = accumarray([q(:,1:end-1)(:), q(:,2:end)(:)],1,[8 8]);
end
