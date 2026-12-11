function out=ivl_geometry(d)
% Adapted from DTU_TwoView/matlab/run_geometry.m. Reference pose is used
% only after the consensus, primary motion and primary 3-D points are fixed.
a=d.xy(:,1:2); b=d.xy(:,3:4); n=size(a,1);
out=struct('status','few_matches','detail','','F',nan(3),'E',nan(3),'R',nan(3),'t',nan(3,1), ...
    'inliers',false(n,1),'X_est',zeros(0,3),'X_exact',zeros(0,3),'ransac_s',0,'pose_s',0,'tri_s',0,'exact_s',0,'degenerate_draws',0,'condition8',NaN);
if n<8, return; end
timer=tic; rng(double(d.seed),'twister'); best=false(n,1);
for k=1:double(d.trials)
    sample=randperm(n,8);
    F=eightPoint(a(sample,:),b(sample,:));
    if isempty(F), out.degenerate_draws=out.degenerate_draws+1; continue; end
    keep=sampson(F,a,b)<=d.threshold;
    if nnz(keep)>nnz(best), best=keep; end
end
out.status='few_inliers';
if nnz(best)>=8
    F=eightPoint(a(best,:),b(best,:));
    if isempty(F), out.status='fundamental_failure';
    else
        out.F=F; out.inliers=sampson(F,a,b)<=d.threshold;
    end
elseif out.degenerate_draws==double(d.trials)
    out.status='fundamental_failure';
end
out.ransac_s=toc(timer);
if nnz(out.inliers)<8, return; end
timer=tic;
a=a(out.inliers,:); b=b(out.inliers,:);
[xn,~]=normalizePoints(a); [yn,~]=normalizePoints(b);
u=xn(:,1); v=xn(:,2); p=yn(:,1); q=yn(:,2);
ss=svd([p.*u,p.*v,p,q.*u,q.*v,q,u,v,ones(size(u))],0);
out.condition8=ss(1)/max(ss(8),eps);
x=d.K1\[a,ones(size(a,1),1)]'; y=d.K2\[b,ones(size(b,1),1)]';
[U,S,V]=svd(d.K2'*out.F*d.K1);
U(:,3)=sign(det(U))*U(:,3); V(:,3)=sign(det(V))*V(:,3);
s=(S(1,1)+S(2,2))/2;
if ~isfinite(s) || s<=eps, out.status='essential_failure';return;end
out.E=U*diag([s s 0])*V';
W=[0 -1 0;1 0 0;0 0 1]; rots=cat(3,U*W*V',U*W'*V'); best=0;
for j=1:2
    R=rots(:,:,j);
    for direction=[-1,1]
        t=direction*U(:,3);
        X=triangulateDLT(x,y,[R,t]); Y=R*X+t;
        count=nnz(all(isfinite(X),1)&X(3,:)>0&Y(3,:)>0);
        if count>best, best=count;out.R=R;out.t=t;end
    end
end
out.pose_s=toc(timer);
if best>0
    timer=tic;out.X_est=triangulateDLT(x,y,[out.R,out.t])';out.tri_s=toc(timer);out.status='ok';
else
    out.status='invalid_pose';
end
timer=tic;out.X_exact=triangulateDLT(x,y,[d.Rref,d.tref/norm(d.tref)])';out.exact_s=toc(timer);
end

function F = eightPoint(a,b)
[x,T1]=normalizePoints(a);
[y,T2]=normalizePoints(b);
u=x(:,1); v=x(:,2); p=y(:,1); q=y(:,2);
A=[p.*u,p.*v,p,q.*u,q.*v,q,u,v,ones(size(u))];
F=[];
if rank(A)<8, return; end
if size(A,1)==8
    [~,~,V]=svd(A);
else
    [~,~,V]=svd(A,'econ');
end
[U,S,V]=svd(reshape(V(:,end),3,3)');
S(3,3)=0;
F=T2'*(U*S*V')*T1;
F=F/norm(F,'fro');
end

function [x,T]=normalizePoints(points)
c=mean(points,1);
x=points-c;
s=sqrt(2)/max(mean(sqrt(sum(x.^2,2))),eps);
x=s*x;
T=[s 0 -s*c(1);0 s -s*c(2);0 0 1];
end

function d=sampson(F,a,b)
x=[a,ones(size(a,1),1)]'; y=[b,ones(size(b,1),1)]';
l2=F*x; l1=F'*y;
d=(abs(sum(y.*l2,1))./sqrt(sum(l1(1:2,:).^2+l2(1:2,:).^2,1)))';
d(~isfinite(d))=Inf;
end

function X=triangulateDLT(x,y,Q)
P=eye(3,4); X=nan(3,size(x,2));
for i=1:size(x,2)
    A=[x(1,i)*P(3,:)-P(1,:); x(2,i)*P(3,:)-P(2,:); ...
       y(1,i)*Q(3,:)-Q(1,:); y(2,i)*Q(3,:)-Q(2,:)];
    [~,~,V]=svd(A);
    point=V(:,end);
    if abs(point(4))>eps, X(:,i)=point(1:3)/point(4); end
end
end

