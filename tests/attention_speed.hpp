#pragma once
#include "runner.hpp"
#include <random>
namespace flash {
struct AttentionTest {
    Card& c;
    ds::State* a;
    std::mt19937 rng;
    hipEvent_t start{},end{};
    explicit AttentionTest(Card& d):c(d),a(c.a),rng(7019+d.card){
        c.select();
        HIP_OK(hipEventCreate(&start));HIP_OK(hipEventCreate(&end));
        HIP_OK(hipMemset(a,0,sizeof(ds::State)));
        HIP_OK(hipMemset(c.idx,0,sizeof(ds::Index)));
        // Nonzero activations and cache values. All modes use the same
        // inputs and exact weights on this card. This is a kernel test.
        auto input=random(32768*512);
        for(auto& l:c.layer){
            c.put(l.ring,input.data(),128*512);
            if(l.compressor){
                int n=l.index<20?16384:32768;
                c.put(l.compressed,input.data(),n*512);
                c.put(l.keys,input.data(),n*128);
                HIP_OK(hipMemsetAsync(l.pair,0,1024*sizeof(float),c.stream));
            }
        }
        c.put(a->h[0],input.data(),4*hidden);
        float pre[4]={1,0,0,0};
        c.put(a->pre,pre,4);
        c.put(a->ngram,input.data(),6144);
        c.sync();
    }
    ~AttentionTest(){
        (void)hipSetDevice(c.card);
        (void)hipEventDestroy(start);(void)hipEventDestroy(end);
    }
    std::vector<u16> random(int n){
        std::vector<u16> v(n);
        for(auto& x:v)x=bf((int(rng()%4096)-2048)/1024.f);
        return v;
    }
    template<class F>double time(int count,F f){
        for(int i=0;i<5;i++)f(i);
        c.sync();
        HIP_OK(hipEventRecord(start,c.stream));
        for(int i=0;i<count;i++)f(i);
        HIP_OK(hipEventRecord(end,c.stream));c.sync();
        float ms=0;HIP_OK(hipEventElapsedTime(&ms,start,end));
        return ms*1000./count;
    }
    void compare(){
        auto q=random(16384);
        std::vector<u16> ref(q.size()),dst(q.size());
        long checked=0;
        const std::vector<int> candidates{128,3072,15360,31744,48128,80896};
        for(int l:{0,2,20})for(int pos:{0,1,7,16,63,127,128,129,240,255,383,511,512,768,1023,1024,1503,16385,31743,32767}){
            int n=(pos+1)/(l==2?2:1);
            int select[512]{};
            if(n>512)for(int j=0;j<512;j++)select[j]=(j*n)/512;
            c.put(c.idx->selected,select,512);
            auto compute=[&](int mode){ds::decode_attention(a,c.layer[l],pos,c.stream,mode);};
            for(int mode:candidates){
                c.put(a->qb,q.data(),q.size());compute(mode);
                c.get(dst.data(),a->qb,dst.size());c.sync();
                if(mode==128){
                    ref=dst;
                    for(auto v:ref)require(std::isfinite(expand(v)),"nonfinite control");
                }else{
                    if(dst!=ref){
                        auto first=std::mismatch(ref.begin(),ref.end(),dst.begin()).first-ref.begin();
                        printf("mismatch rank=%d layer=%d pos=%d mode=%d coordinate=%ld ref=%u got=%u\n",
                               c.card,l,pos,mode,long(first),ref[first],dst[first]);
                        throw std::runtime_error("attention value mismatch");
                    }
                    checked+=dst.size();
                }
            }
            if(!(pos==63 || pos==383 || pos==768 || pos==31743))continue;
            if(l==0 && pos>383)continue;
            auto modes=candidates;
            for(int round=0;round<2;round++){
                if(round)std::reverse(modes.begin(),modes.end());
                for(int mode:modes){
                    double us=time(128,[&](int){compute(mode);});
                    printf("attention rank=%d layer=%d pos=%d mode=%d round=%d us=%.3f\n",c.card,l,pos,mode,round,us);
                }
            }
        }
        printf("attention rank=%d checked=%ld PASS\n",c.card,checked);
    }
    void projections(){
        const auto input=random(6144);
        c.put(a->ngram,input.data(),input.size());
        auto q=[&](int op,int l){
            const auto& w=c.layer[l];
            switch(op){
                case 0:return w.qa;
                case 1:return w.qb;
                case 2:return w.kv;
                case 3:return w.oa[0];
                case 4:return w.ob;
                case 5:return w.gu;
                default:return w.down;
            }
        };
        std::vector<u16> control(16384),result(16384);
        long tested=0;
        for(int op=0;op<7;op++){
            int b5=0,b6=0;
            for(int l=0;l<layers;l++){
                ds::Quant w=q(op,l);
                require(w.rows<=16384 && w.width<=6144,"projection bound");
                b5+=w.bits==5;b6+=w.bits==6;
                for(int kind=0;kind<=2;kind++){
                    ds::test_linear(w,a->ngram,a->qb,c.stream,kind);
                    c.get(result.data(),a->qb,w.rows);
                    c.sync();
                    if(!kind)control=result;
                    else{
                        require(std::equal(result.begin(),result.begin()+w.rows,control.begin()),"projection disagreement");
                        tested+=w.rows;
                    }
                }
            }
            std::vector<int> kinds{0,1,2};
            for(int round=0;round<2;round++){
                if(round)std::reverse(kinds.begin(),kinds.end());
                for(int kind:kinds){
                    double us=time(320,[&](int i){
                        ds::test_linear(q(op,i%layers),a->ngram,a->qb,c.stream,kind);
                    });
                    printf("projection rank=%d op=%d q5=%d q6=%d mode=%d round=%d us=%.3f\n",
                           c.card,op,b5,b6,kind,round,us);
                }
            }
        }
        printf("projection rank=%d checked=%ld PASS\n",c.card,tested);
    }
    void sweep(){
        // Stream through all forty sets of real attention weights. The
        // attention-only loop has no expert or CPU rendezvous overhead.
        for(int pos:{383,511,767,1023,31743}){
            std::vector<int> modes{3479,15767,32151,48535,81303};
            for(int round=0;round<2;round++){
                if(round)std::reverse(modes.begin(),modes.end());
                for(int mode:modes){
                    double us=time(25,[&](int){
                        for(auto& layer:c.layer)ds::pre_attention(a,layer,pos,c.stream,mode,221);
                    });
                    printf("sweep rank=%d pos=%d mode=%d round=%d ms=%.4f\n",c.card,pos,mode,round,us*.001);
                }
            }
        }
    }
};
inline void attention_speed(Runner& run){
    run.helper=std::make_unique<Partner>();
    run.both([&](int r){
        AttentionTest test(*run.c[r]);
        test.compare();
        run.c[r]->stripe_weights(2);
        test.sweep();
    });
    printf("attention PASS\n");
}
}
