#pragma once
#include "prompt.hpp"
#include <random>
using namespace flash;
void causal(Chunk& d,int l){
    constexpr int n=1152,cut=1024;
    std::vector<Vector> x(n),a(n),b(n);
    std::mt19937 random(142);
    for(auto& row:x)for(auto& z:row)z=bf((int(random()%255)-127)/128.f);
    auto process=[&](int start,int count,Vector* out){
        d.begin(start,count,x.data()+start);
        d.attention(l,nullptr);d.c.sync();
        memcpy(out+start,d.partial,count*sizeof(Vector));
        if(l>=2){
            int ratio=l<20?2:1;
            std::vector<int> ids(count*512);
            d.c.get(ids.data(),d.p.selected,ids.size());d.c.sync();
            for(int t=0;t<count;t++)if((start+t+1)/ratio>512){
                int last=-1;
                for(int j=0;j<512;j++){
                    int k=ids[t*512+j];
                    require(k>last && k<(start+t+1)/ratio,"noncausal selection");last=k;
                }
            }
        }
    };
    auto check=[&](int mode,Vector* dst){
        d.p.mode=mode;
        auto start=std::chrono::steady_clock::now();
        process(0,n,dst);
        auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        printf("layer=%d mode=%d attention_ms=%.3f\n",l,mode,ms);
    };
    check(0,a.data());
    for(int mode:{1,3}){
        check(mode,b.data());
        double aa=0,ab=0,bb=0,diff=0;
        size_t changed=0;
        for(int i=0;i<n;i++)for(int j=0;j<hidden;j++){
            double va=expand(a[i][j]),vb=expand(b[i][j]);
            aa+=va*va;ab+=va*vb;bb+=vb*vb;diff+=(va-vb)*(va-vb);
            changed+=va!=vb;
        }
        printf("layer=%d mode=%d rel_rms=%.7f similarity=%.8f changed=%zu\n",
            l,mode,sqrt(diff/aa),ab/sqrt(aa*bb),changed);
        require(aa>0 && bb>0 && ab/sqrt(aa*bb)>.99,"attention divergence");
    }
    a.swap(b);
    process(0,cut,b.data());
    process(cut,n-cut,b.data());
    int different=0;
    for(int i=0;i<n;i++)different+=a[i]!=b[i];
    printf("layer=%d chunk changes=%d\n",l,different);
    require(!different,"chunk crossing");
    for(int i=cut;i<n;i++)for(auto& z:x[i])z=bf(-expand(z));
    process(0,n,b.data());
    require(std::equal(a.begin(),a.begin()+cut,b.begin()) && a.back()!=b.back(),"future leak");
    printf("causal layer=%d prefix=%d PASS\n",l,cut);
}
