function run_geometry(workFolder)
% One MATLAB process for the complete job list, with atomic per-job checkpoints.
list = strtrim(fileread(fullfile(workFolder,'jobs.txt')));
if isempty(list), return; end
jobs = regexp(list,'\r?\n','split');
for index=1:numel(jobs)
    id=jobs{index};
    dest=fullfile(workFolder,'geometry',[id '.mat']);
    if isfile(dest), continue; end
    input=load(fullfile(workFolder,'matches',[id '.mat']));
    try
        out=ivl_geometry(input);
    catch err
        out=struct('status','geometry_exception','detail',err.message);
    end
    tmp=[dest '.partial.mat'];
    save(tmp,'-struct','out','-v7');
    movefile(tmp,dest,'f');
    if mod(index,25)==0 || index==numel(jobs)
        fprintf('Geometry %d / %d\n',index,numel(jobs));
    end
end
end
