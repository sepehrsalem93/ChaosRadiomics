function [cA,cH,cV,cD] = dwt2_doc(x)
% Independent implementation of the algorithm documented for dwt2 with
% dwtmode 'sym': half-point symmetric extension by L-1, filtering, keep valid,
% take even-indexed samples. db4 filter derived here, not copied from PyWavelets.
[Lo,Hi]=db4f(); L=8;
rows=@(M,f) down(conv2(ext(M,L-1),f,'valid'));
lo=rows(x,Lo); hi=rows(x,Hi);
cA=rows(lo.',Lo).'; cH=rows(lo.',Hi).'; cV=rows(hi.',Lo).'; cD=rows(hi.',Hi).';
end
function y=down(z), y=z(:,2:2:end); end
function y=ext(M,k)
n=size(M,2); i=(1-k):(n+k); i=mod(i-1,2*n); i(i>=n)=2*n-1-i(i>=n); y=M(:,i+1);
end
function [Lo_D,Hi_D]=db4f()
N=4; P=0; % Daubechies spectral factorisation
for k=0:N-1, P=[zeros(1,numel(P)<0) P]; end
c=arrayfun(@(k) nchoosek(N-1+k,k),0:N-1);        % P(y)=sum c_k y^k
r=roots(fliplr(c)); z=[];                         % y=(2-z-1/z)/4
for y=r.', q=roots([1, 4*y-2, 1]); z(end+1)=q(abs(q)<1); end
h=1; for k=1:N, h=conv(h,[1 1]); end
h=real(conv(h,poly(z))); h=h/sum(h)*sqrt(2);      % scaling filter, minimum phase
Lo_R=h; Lo_D=fliplr(Lo_R); Hi_R=Lo_D.*(-1).^(0:2*N-1); Hi_D=fliplr(Hi_R);
end
