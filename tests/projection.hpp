#pragma once
// Compare one fixed context on the live draft, with exactly the same
// Markov work per mode. Vary how many positions were newly committed.
void compare_projections(spark::Engine& head,Runner& run,int anchor){
    using namespace spark;
    int pos=int(run.tokens.size());
    require(pos>=6,"six position projection probe");
#ifdef FLASH_DRAFT_GROUP
    constexpr int modes=4;
    auto select=[&](int mode){spark_gpu::projection(1);head.grouped=mode;};
#else
    constexpr int modes=5;
    auto select=[](int mode){spark_gpu::projection(mode);};
#endif
    head.walk_mode=1;
    struct Result{
        std::array<int,width> path;
        std::array<float,width> gap;
        std::vector<float> logits=std::vector<float>(width*vocab);
        std::vector<u16> enc=std::vector<u16>(2*6*hidden);
    };
    auto trial=[&](int n){
        head.seed(pos-n,n);
        return head.propose(anchor);
    };
    auto fetch=[&](int n){
        Result z;
        z.path=trial(n);
        std::copy_n(head.margins,width,z.gap.begin());
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            auto& g=head.gpu[r];
            for(int t=0;t<width;t++)
                c.get(z.logits.data()+(t*2+r)*(vocab/2),g.a[t].logits,vocab/2);
            c.get(z.enc.data()+r*6*hidden,g.context,n*hidden);
        });
        return z;
    };
    std::array<Result,6> expected;
    for(int mode=0;mode<modes;mode++){
        select(mode);
        head.seed(0,pos);
        double sq=0,base=0,worst=0;
        int equal=0,agree=0,enc=0;
        for(int n=1;n<=6;n++){
            auto z=fetch(n);
            auto& ref=expected[n-1];
            if(!mode)ref=z;
#ifndef FLASH_DRAFT_GROUP
            if(mode<=1)
#endif
            require(ref.path==z.path && ref.gap==z.gap &&
                       ref.logits==z.logits && ref.enc==z.enc,"changed scalar projection");
            for(size_t k=0;k<z.logits.size();k++){
                double a=ref.logits[k],b=z.logits[k];
                require(std::isfinite(a) && std::isfinite(b),"invalid draft logits");
                sq+=(a-b)*(a-b);base+=a*a;
                equal+=a==b;
                worst=std::max(worst,std::abs(a-b));
            }
            for(int t=0;t<width;t++)agree+=ref.path[t]==z.path[t];
            for(int r=0;r<2;r++)for(int j=0;j<n*hidden;j++){
                int k=r*6*hidden+j;enc+=z.enc[k]==ref.enc[k];
            }
        }
        printf("projection mode=%d equal=%d enc=%d agree=%d rel_rms=%.7f worst=%.5f\n",
               mode,equal,enc,agree,sqrt(sq/base),worst);
    }
#ifdef FLASH_DRAFT_GROUP
    head.walk_mode=5;
    head.walk_threshold=1.5f;
    std::array<std::array<int,width>,6> baseline;
    select(0);
    head.seed(0,pos);
    for(int i=1;i<=6;i++)baseline[i-1]=trial(i);
#endif
    constexpr int count=24;
    for(int order=0;order<4;order++){
        for(int j=0;j<modes;j++){
            int mode=((order&1)?modes-1-j:j);
            select(mode);
            head.seed(0,pos);
            for(int n:{1,2,3,4,5,6}){
                auto ids=trial(n);
#ifdef FLASH_DRAFT_GROUP
                require(ids==baseline[n-1],"grouping changed early-stopping path");
#endif
                for(int r=0;r<2;r++)require(ids==trial(n),"unstable projection warmup");
                auto begin=Clock::now();
                for(int r=0;r<count;r++)require(ids==trial(n),"unstable timed projection");
                double ms=std::chrono::duration<double,std::milli>(Clock::now()-begin).count()/count;
                printf("project order=%d mode=%d n=%d ms=%.6f\n",order,mode,n,ms);
            }
        }
    }
    spark_gpu::projection(0);
    head.grouped=0;
    head.walk_mode=0;
    printf("projection PASS\n");
}
