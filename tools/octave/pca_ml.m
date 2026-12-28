function c=pca_ml(X)
% MATLAB pca defaults on top of Octave's: drop columns beyond n-1, fix signs
c=pca(X); d=min(size(X,1)-1,size(X,2)); c=c(:,1:d);
[~,i]=max(abs(c),[],1); s=sign(c(i+(0:d-1)*size(c,1))); c=c.*s;
end
