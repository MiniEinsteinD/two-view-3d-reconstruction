function test_ivl_matlab()
% Run in base MATLAB with: addpath('tests'); test_ivl_matlab
base=fileparts(fileparts(mfilename('fullpath')));addpath(fullfile(base,'matlab'));
rng(19,'twister');
K=[2100,0,960;0,2100,540;0,0,1];
theta=.12;R=[cos(theta) 0 sin(theta);0 1 0;-sin(theta) 0 cos(theta)];
t=[-.75;.03;.015];X=[rand(2,60)-.5;3+2*rand(1,60)];
p=K*X;q=K*(R*X+t);
xy=[(p(1:2,:)./p(3,:))',(q(1:2,:)./q(3,:))'];
d=struct('xy',xy,'K1',K,'K2',K,'Rref',R,'tref',t,'trials',100,'threshold',.1,'seed',42);
o=ivl_geometry(d);
assert(strcmp(o.status,'ok') && nnz(o.inliers)==60);
assert(norm(o.R-R,'fro')<1e-7 && dot(o.t,t/norm(t))>1-1e-8);
assert(max(abs(reshape(o.X_est'*norm(t)-X,[],1)))<1e-7);
assert(max(abs(o.X_est(:)-o.X_exact(:)))<1e-7);
s=svd(o.E);assert(s(3)<1e-8 && abs(s(1)-s(2))<1e-8);
d.xy=zeros(0,4);o=ivl_geometry(d);assert(strcmp(o.status,'few_matches'));
d.xy=ones(15,4);o=ivl_geometry(d);assert(strcmp(o.status,'fundamental_failure'));
fprintf('MATLAB geometry checks passed.\n');
end
