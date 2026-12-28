function s = graycoprops(g)
p=g/sum(g(:)); [j,i]=meshgrid(1:8,1:8); mi=sum((i.*p)(:)); mj=sum((j.*p)(:));
s.Contrast=sum(((i-j).^2.*p)(:)); s.Energy=sum((p.^2)(:)); s.Homogeneity=sum((p./(1+abs(i-j)))(:));
s.Correlation=sum(((i-mi).*(j-mj).*p)(:))/sqrt(sum(((i-mi).^2.*p)(:))*sum(((j-mj).^2.*p)(:)));
end
