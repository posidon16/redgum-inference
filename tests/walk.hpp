#pragma once
void compare_walk(spark::Engine& head,Runner& run,int anchor){
    using namespace spark;
    auto& c=*run.c[0];c.select();
    auto& g=head.gpu[0];auto peer=head.gpu[1].a;
    struct Result{
        int id[width];
        float gap[width];
        std::vector<float> scores=std::vector<float>(width*vocab);
    } expected,actual;
    auto compute=[&](int mode){
        spark_gpu::test_walk(g,peer,anchor,c.stream,mode,2.5f);
    };
    auto fetch=[&](Result& host,int mode){
        HIP_OK(hipMemsetAsync(g.scores,0xff,width*vocab*sizeof(float),c.stream));
        HIP_OK(hipMemsetAsync(g.path,0xff,width*sizeof(int),c.stream));
        HIP_OK(hipMemsetAsync(g.margin,0xff,width*sizeof(float),c.stream));
        compute(mode);
        c.get(host.id,g.path,width);
        c.get(host.gap,g.margin,width);
        c.get(host.scores.data(),g.scores,host.scores.size());
        c.sync();
    };
    float keep[width][2];
    for(int t=0;t<width;t++)c.get(keep[t],g.a[t].logits,2);
    c.sync();
    long scores=0;
    for(int cutoff:{-1,0,1,2,3,4,5}){
        if(cutoff>=0){
            float logits[width][2];
            for(int t=0;t<width;t++){
                logits[t][0]=1e10f;logits[t][1]=t==cutoff?1e10f:0.f;
                c.put(g.a[t].logits,logits[t],2);
            }
            c.sync();
        }
        fetch(expected,0);
        int confident=0;
        while(confident<width && expected.gap[confident]>=2.5f)confident++;
        require(cutoff<0 || confident==cutoff,"forced margin case");
        if(cutoff>=0 && cutoff<width)
            require(expected.id[cutoff]==0 && expected.gap[cutoff]==0,"reference tie break");
        for(int mode:{1,2,3,5,7}){
            fetch(actual,mode);
            int rows=(mode&4)?std::min(width,confident+1):width;
            require(!memcmp(expected.id,actual.id,rows*sizeof(int)),"walk token mismatch");
            require(!memcmp(expected.gap,actual.gap,rows*sizeof(float)),"walk margin mismatch");
            require(!memcmp(expected.scores.data(),actual.scores.data(),rows*vocab*sizeof(float)),"walk score mismatch");
            for(int j=rows;j<width;j++){
                require(actual.id[j]==0 && actual.gap[j]==0,"walk tail reset");
                for(int k=0;k<vocab;k++)require(std::isnan(actual.scores[j*vocab+k]),"walk evaluated suffix");
            }
            scores+=rows*vocab;
        }
        hipEvent_t begin{},end{};
        HIP_OK(hipEventCreate(&begin));HIP_OK(hipEventCreate(&end));
        std::vector<int> modes{0,1,2,3,5,7};
        for(int order=0;order<2;order++){
            if(order)std::reverse(modes.begin(),modes.end());
            for(int mode:modes){
                constexpr int count=32;
                for(int j=0;j<3;j++)compute(mode);
                HIP_OK(hipEventRecord(begin,c.stream));
                for(int j=0;j<count;j++)compute(mode);
                HIP_OK(hipEventRecord(end,c.stream));
                c.sync();
                float ms=0;
                HIP_OK(hipEventElapsedTime(&ms,begin,end));
                printf("walk cut=%d confident=%d order=%d mode=%d ms=%.6f\n",cutoff,confident,order,mode,ms/count);
            }
        }
        HIP_OK(hipEventDestroy(begin));HIP_OK(hipEventDestroy(end));
    }
    for(int t=0;t<width;t++)c.put(g.a[t].logits,keep[t],2);
    c.sync();
    printf("walk checked=%ld PASS\n",scores);
}
