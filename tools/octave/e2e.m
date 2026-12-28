pkg load image; pkg load statistics; load cases.mat; F=[]; 
for c=0:4
 I=eval(sprintf('img%d',c)); M=logical(eval(sprintf('mask%d',c)));
 b=bwboundaries(M); [~,k]=max(cellfun(@rows,b)); B=b{k}; s=regionprops(M,'Centroid','BoundingBox','Area'); [~,k]=max([s.Area]);
 C=s(k).Centroid; bb=floor(s(k).BoundingBox);
 A=I(bb(2):bb(2)+bb(4),bb(1):bb(1)+bb(3)); K=M(bb(2):bb(2)+bb(4),bb(1):bb(1)+bb(3)); A(K==0)=0;
 a1=dwt2_doc(A); a2=dwt2_doc(a1); [a3,h,v,d]=dwt2_doc(a2);
 if c==0, bands={a3,h,v,d}; end
 t=DWT_ml([a3,h,v,d]); ts=sqrt(sum((B-[C(2),C(1)]).^2,2)); [~,e]=lyapunov(ts); x=I(M)';
 F(end+1,:)=[t,e(1:4)',Higuchi_Fractal(x,4),Katz_Fractal(x),Box_Counting_Fractal(x),Petrosian_Fractal(x,10),Aproxiamte_Entropy(x,1,.2),Permutation_Entropy(x,2),Sample_Entropy(x,1,.2)];
end
save('-v7','e2e.mat','F','bands');
