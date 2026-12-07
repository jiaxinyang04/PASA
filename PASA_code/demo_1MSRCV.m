clear;
folder_now = pwd;
addpath([folder_now, '\funs']);
addpath([folder_now, '\dataset']);

%% ==================== Load Datatset and Normalization ===================
load("MSRCv1_5v.mat");
gt=Y;
cls_num=length(unique(gt));
nV = length(X);
for v=1:nV
    [X{v}]=NormalizeData(X{v}');
end    
    
%% ========================== Parameters Setting ==========================
N=size(X{1},2); % the number of samples
i = -3;j = -6;d= 2;k =5;
alpha = 10^(i);
beta = 10^(j);
delta = 10^(d);
anchor = k*cls_num;
       
[y] = PASA_main(X, cls_num, anchor,alpha,beta,delta);
result=  ClusteringMeasure(gt, y);% [ACC NMI Purity F-score PRE Recall AR];
fprintf('%4s\t%4s\t%4s\t%4s\t%4s\t%4s\t%4s\t%4s\t%4s\t%4s\n',...\
       ' ACC','NMI','PUR','F-score','PRE','Recall','AR');
fprintf('\n%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\n',...\
         result(1),result(2),result(3),result(4), result(5),result(6),result(7));   
                 
                   

                    


