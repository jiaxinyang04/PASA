function[labels]=PASA_main(X,cls_num,anchor,alpha,beta,delta)
    warning off
    nV=length(X);    %the number of views
    N=size(X{1},2);  %the number of samples
    m=anchor;        %the number of anchors
    nC=cls_num;      %the number of clusters

    for k=1:nV
        X{k}=X{k}';
        Z{k}=zeros(N,m);  %anchor graph
        W{k}=zeros(N,m);  
        J{k}=eye(N,m);   
        A{k}=zeros(m,size(X{k},2));
        B{k}=eye(m,size(X{k},2));
        C{k}=zeros(m,size(X{k},2));
        Ld{k}=zeros(m,m);
    end

    w=zeros(N*m*nV,1);
    j=zeros(N*m*nV,1);
    sX=[N,m,nV];

    Isconverg=0;epson=1e-7;
    iter=1;
    rho=0.0001;max_rho=10e12;pho_rho=2;

    while(Isconverg==0)

        clear i l
 
        %update Zv 
        for k=1:nV
            tmp=2*alpha*X{k}*A{k}'+rho*J{k}-W{k};
            Z{k}=tmp*inv(rho+2*alpha);
        end
        clear k
        
        %update Dv LD
        for i=1:nV
            D{i} = L2_distance_1(Z{i}, Z{i});
            D{i}(D{i} == 0) = eps; 
            D{i} = 1 ./ D{i};
            tempD{i} = (D{i}+D{i}')*0.5;
            Sum{i} = sum(D{i});%degree matrix
            LD{i} = diag(Sum{i})-D{i};
        end
        %update G 
        Z_tensor=cat(3,Z{:,:});
        W_tensor=cat(3,W{:,:});
        z=Z_tensor(:);
        w=W_tensor(:);
        [J_tensor,~] = solve_G_fun(Z_tensor + 1/rho*W_tensor,rho,sX,delta,2); j=J_tensor(:);
        w=w+rho*(z-j);
        W_tensor=reshape(w,sX);
        J_tensor=reshape(j,sX);
        for k=1:nV
            W{k}=W_tensor(:,:,k); % from tensor to matrix
            J{k}=J_tensor(:,:,k);
        end
       
        %update Av 
        G={};
        for i=1:nV
            G{i}=alpha*Z{i}'*X{i}+0.5*rho*(B{i}-C{i}/rho);
            [Au,ss,Av]=svd(G{i},'econ');
            A{i}=Au*Av';
        end
        
        %update Bv
        for i=1:nV
            B{i}=inv(2*beta*LD{i}+rho*eye(m,m))*(rho*A{i}+C{i});
        end
        
        %convergence 
        Isconverg=1;
        for k=1:nV
            if(norm(X{k}-Z{k}*A{k},inf)>epson)
                history.norm_Z=norm(X{k}-Z{k}*A{k},inf);
                Isconverg=0;
            end

            if(norm(Z{k}-J{k},inf)>epson)
                history.norm_Z_G=norm(Z{k}-J{k},inf);
                Isconverg=0;
            end

            if(norm(A{k}-B{k},inf)>epson)
                history.norm_A_B=norm(A{k}-B{k},inf);
                Isconverg=0;
            end
        end

        if(iter>50)
            Isconverg=1;
        end
        iter=iter+1;

        % update multipliers
        rho=min(rho*pho_rho,max_rho);
        for i=1:nV
            C{i}=C{i}+rho*(A{i}-B{i});
        end
    end
    
    % clustering via Zv
    Sbar=[];
    for i=1:nV
        Sbar=cat(1,Sbar,1/sqrt(nV)*Z{i}');
    end
    [U,Sig,V]=mySVD(Sbar',nC);
    rand('twister',5489)
    labels=litekmeans(U,nC,'MaxIter',100,'Replicates',10);


