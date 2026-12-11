function run_geometry(workFolder)
% Run the same estimator on every method. Completed jobs survive interruption.
list = fileread(fullfile(workFolder,'jobs.txt'));
jobs = regexp(strtrim(list),'\r?\n','split');
for index = 1:numel(jobs)
    id = jobs{index};
    finalPath = fullfile(workFolder,'geometry',[id '.mat']);
    if isfile(finalPath)
        continue
    end
    input = load(fullfile(workFolder,'matches',[id '.mat']));
    result = reconstruct(input);
    tempPath = fullfile(workFolder,'geometry',[id '.partial.mat']);
    save(tempPath,'-struct','result','-v7');
    movefile(tempPath,finalPath,'f');
    if mod(index,25)==0 || index==numel(jobs)
        fprintf('Geometry %d / %d\n',index,numel(jobs));
    end
end
end

function out = reconstruct(d)
ticID = tic;
a = d.xy(:,1:2);
b = d.xy(:,3:4);
n = size(a,1);
out = struct('status','few_matches','F',nan(3),'R',nan(3),'t',nan(3,1), ...
    'inliers',false(n,1),'valid',false(n,1),'points3D',zeros(0,3), ...
    'positive',0,'median_sampson',NaN,'rmse',NaN,'geometry_s',0);
if n >= 8
    rng(42,'twister');
    best = false(n,1);
    for k = 1:1500
        sample = randperm(n,8);
        F = eightPoint(a(sample,:),b(sample,:));
        if isempty(F), continue; end
        keep = sampson(F,a,b) <= 1.5;
        if nnz(keep)>nnz(best), best=keep; end
    end
    out.status = 'few_inliers';
    if nnz(best)>=8
        F = eightPoint(a(best,:),b(best,:));
        if ~isempty(F)
            out.F = F;
            distance = sampson(F,a,b);
            out.inliers = distance<=1.5;
            if nnz(out.inliers)>=8
                out.median_sampson = median(distance(out.inliers));
                out = recover(d.K1,d.K2,a,b,out);
            end
        end
    end
end
out.geometry_s = toc(ticID);
end

% Estimate the fundamental matrix using the
% normalized eight-point algorithm.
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

% Translate points to zero mean and scale them
% to an average distance of sqrt(2).
function [x,T]=normalizePoints(points)
c=mean(points,1);
x=points-c;
s=sqrt(2)/max(mean(sqrt(sum(x.^2,2))),eps);
x=s*x;
T=[s 0 -s*c(1);0 s -s*c(2);0 0 1];
end

% Compute the Sampson approximation of the
% geometric correspondence error.
function d=sampson(F,a,b)
x=[a,ones(size(a,1),1)]'; y=[b,ones(size(b,1),1)]';
l2=F*x; l1=F'*y;
d=(abs(sum(y.*l2,1))./sqrt(sum(l1(1:2,:).^2+l2(1:2,:).^2,1)))';
d(~isfinite(d))=Inf;
end

% Select the relative camera pose using
% the positive-depth constraint.
function out=recover(K1,K2,a,b,out)
a=a(out.inliers,:); b=b(out.inliers,:);
x=K1\[a,ones(size(a,1),1)]'; y=K2\[b,ones(size(b,1),1)]';
[U,~,V]=svd(K2'*out.F*K1);
U(:,3)=sign(det(U))*U(:,3); V(:,3)=sign(det(V))*V(:,3);
W=[0 -1 0;1 0 0;0 0 1];
rotations=cat(3,U*W*V',U*W'*V');
best=-1;
for j=1:2
    R=rotations(:,:,j);
    for direction=[-1,1]
        t=direction*U(:,3);
        X=triangulateDLT(x,y,[R,t]);
        Y=R*X+t;
        front=all(isfinite(X),1) & X(3,:)>0 & Y(3,:)>0;
        if nnz(front)>best
            best=nnz(front);
            out.R=R; out.t=t; out.positive=best;
            e1=pixelError(K1,X,a); e2=pixelError(K2,Y,b);
            keep=front & e1<=3 & e2<=3;
            out.valid(out.inliers)=keep(:);
            out.points3D=X(:,keep)';
            if any(keep)
                out.rmse=sqrt(mean([e1(keep),e2(keep)].^2));
            else
                out.rmse=NaN;
            end
        end
    end
end
if nnz(out.valid)>=8
    out.status='ok';
else
    out.status='few_valid';
end
end

% Reconstruct 3D points using the direct
% linear transformation (DLT).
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

% Compare projected 3D points with the
% original image observations.
function e=pixelError(K,X,xy)
p=K*X;
delta=(p(1:2,:)./p(3,:))'-xy;
e=sqrt(sum(delta.^2,2))';
end
