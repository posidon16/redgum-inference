#pragma once
#include <optional>
#include "reference.hpp"
#include "engram_reads.hpp"
#include "top.hpp"
#include "card.hpp"
#ifdef FLASH_SPLIT_DOWN
#include "split_down.hpp"
#endif
#include "partner.hpp"
#include "rank_barrier.hpp"
#ifdef FLASH_PACKET
#include "queue.hpp"
#endif
#include "stage_timing.hpp"
#include "progress_watch.hpp"
#include <future>
#include <chrono>

namespace flash {
struct Plan{
    int count=0,local=0,mask=0;
    int ids[chosen]{};
    const u8* ptr[2][chosen]{};
    void gpu(int k,int slot){ids[local]=slot;mask|=(8+local++)<<(4*k);}
    void host(int k,const u8* a,const u8* b){
        ptr[0][count]=a;ptr[1][count]=b;mask|=count++<<(4*k);
    }
};
struct Runner {
    const Model& model;
    Engram eng;
    std::unique_ptr<EngramReads> reader;
    struct Vocabulary {
        const u16* tokens=nullptr;
        std::optional<Matrix> legacy;
        explicit Vocabulary(const Model& m){
            if(m.original.enabled())tokens=m.original.embedding();
            else{
                legacy.emplace(m,"token_embd.weight");
                require(legacy->width==hidden && legacy->rows==129280,"embedding geometry");
            }
        }
        void copy(int id,u16* dst)const{
            if(unsigned(id)>=129280)throw std::out_of_range("token ID");
            const auto base=id*size_t(hidden);
            if(tokens)memcpy(dst,tokens+base,hidden*sizeof(u16));
            else for(int i=0;i<hidden;i++)dst[i]=bf(legacy->value(base+i));
        }
    } embed;
    std::unique_ptr<Card> c[2];
    std::unique_ptr<Team> cpu[2];
    std::vector<int> tokens;
    std::unique_ptr<Partner> helper;
    bool disarm_on_hit=false;
#ifdef FLASH_SPLIT_DOWN
    std::unique_ptr<SplitDown> tail[2];
    int gpu_rows=0,minimum=2;
#endif
    bool pipeline=false,async_rows=false,parallel_submit=false;
    int dispatch=0,exchange=0,wake_stage=0;
    bool wake_ahead=false,share_ahead=false;
    StepWatch watch;
    template<class F>void both(F fun,bool wait=true,std::source_location loc=std::source_location::current()){
        watch.line.store(loc.line(),std::memory_order_relaxed);
        if(helper)helper->both([&](int r){
            watch.ranks[r].identify();watch.ranks[r].set("submit");
            fun(r);
            if(wait){watch.ranks[r].set("sync");c[r]->sync();}
            watch.ranks[r].set("done");
        });
        else{fun(0);fun(1);if(wait)sync();}
    }
    double times[6]{};
    int hist[7]{};
    StageTiming* timing=nullptr;
    Runner(const Model& m):model(m),eng(m),embed(m){
        for(int r=0;r<2;r++)c[r]=std::make_unique<Card>(model,r);
        for(int l=0;l<layers;l++)for(auto& rank:c)rank->load(l);
    }
    void reserve(int n,int threads=16,int layout=0){
        for(auto& rank:c)rank->allocate_cache(n);
        require(!memcmp(c[0]->lut.data(),c[1]->lut.data(),65536*4),"SiLU mismatch");
        for(int r=0;r<2;r++)cpu[r]=std::make_unique<Team>(r,threads,c[r]->lut.data(),layout);
    }
    void sync(){for(auto& rank:c)rank->sync();}
    void trace(int l){
        Streams h;
        c[0]->select();c[0]->get(h[0].data(),c[0]->a->h[0],4*hidden);c[0]->sync();
        double sum=0;
        for(auto& z:h)for(auto v:z)sum+=expand(v)*expand(v);
        require(std::isfinite(sum)&&sum>0,"activation");
        printf("layer=%d rms=%.6f\n",l,sqrt(sum/(4*hidden)));
    }
    static void check(const ds::Selection& route){
        float sum=0;
        for(int i=0;i<chosen;i++){
            require(route.id[i]>=0 && route.id[i]<experts && route.weights[i]>=0,"invalid route");
            for(int j=0;j<i;j++)require(route.id[i]!=route.id[j],"duplicate route");
            sum+=route.weights[i];
        }
        require(std::abs(sum-1.5f)<1e-5f,"routing gain");
    }
    #include "rank_step.inc"
    #include "submit_layers.inc"
#ifdef FLASH_PACKET
    #include "packet_step.inc"
#endif
    template<class Source>int step(int token,Source& source,bool logits,bool debug=false){
        auto last=std::chrono::steady_clock::now();
        auto tick=[&](int group){
            auto now=std::chrono::steady_clock::now();
            times[group]+=std::chrono::duration<double,std::milli>(now-last).count();last=now;
        };
        int pos=int(tokens.size());
        require(pos<flash256::capacity && token>=0 && token<129280,"context or token bounds");
        StepWatch::Token guard(watch,pos);
        tokens.push_back(token);
        Engram::Embedding rows[2];
        std::shared_future<void> reads[2];
        // Queue ownership stays with the single producer. Alternative
        // multi-producer schedules retain their shared futures.
        bool pooled=reader && async_rows && !continuous && !(c[0]->mode&32);
#ifdef FLASH_PACKET
        if(packet_mode)pooled=false;
#endif
        if(pooled)reader->begin(tokens,1);
        else if(async_rows)for(int i=0;i<2;i++)reads[i]=std::async(std::launch::async,[&,i]{
            eng.read(eng.address(i?14:1,tokens),rows[i]);
        });
        Vector x;
        embed.copy(token,x.data());
        for(auto& rank:c)rank->start(x);
        tick(5);
        bool distributed=false;
#ifdef FLASH_PACKET
        if(packet_mode && !debug){
            try{packet_layers(source,pos,rows,reads);}
            catch(const std::exception& e){fprintf(stderr,"FAIL packets %s\n",e.what());_exit(79);}
            distributed=true;
            tick(0);
        }
#endif
        if constexpr(requires{source.rank_prepare(*this,0,c[0]->work->route,0);}){
            if(!distributed && (c[0]->mode&32) && !debug){
                rank_layers(source,pos,rows,reads);
                distributed=true;
                last=std::chrono::steady_clock::now();
            }
        }
        if(!distributed && continuous && !debug){
            submit_layers(source,pos,rows,reads);
            distributed=true;
            last=std::chrono::steady_clock::now();
        }
        bool delayed_finish=(dispatch&4) && pipeline && !debug;
        bool async_attention=exchange&1,async_gather=exchange&2;
        auto finish=[&](int r){
            if(async_gather)c[r]->await_peer(*c[1-r],1);
            c[r]->finish(c[1-r]->ffn_result);
        };
        if(!distributed)for(int l=0;l<layers;l++){
            watch.layer.store(l,std::memory_order_relaxed);
            watch.main.set("engram");
            auto& z=rows[l==14];
            bool has=l==1||l==14;
            if(has){
                auto before=timing?StageTiming::Clock::now():StageTiming::Clock::time_point{};
                if(pooled)z=*reader->take(l==14);
                else if(async_rows)reads[l==14].get();else eng.read(eng.address(l,tokens),z);
                if(timing)timing->input(pos,l,before);
            }
            watch.main.set("attention");
            both([&](int r){
                watch.ranks[r].set("finish");
                if(l && delayed_finish)finish(r);
                watch.ranks[r].set("attention");
                c[r]->attention(l,pos,has?&z:nullptr,wake_stage);
                if(async_attention)c[r]->announce(0);
            },!async_attention);tick(0);
            watch.main.set("route");
            // Early submission uses only rank zero's published activation.
            // If the gather runs asynchronously, wait for rank one's
            // publication before comparing the two input buffers.
            bool deferred=(exchange&4) && async_gather && share_ahead;
            bool early=(dispatch&1) && (!async_gather || deferred);
            // Publish x before the independent shared expert runs.
            // Rank 1 uses the same ordered stream through the gather,
            // which also protects the later comparison of both posts.
            bool lead=share_ahead && early;
            both([&](int r){
                watch.ranks[r].set("attention_wait");
                if(async_attention)c[r]->await_peer(*c[1-r],0);
                watch.ranks[r].set("route");
                c[r]->route(l,c[1-r]->partial);
                if(lead){
                    if(!r || deferred){
                        require(c[r]->completed,"missing routing event");
                        HIP_OK(hipEventRecord(c[r]->completed,c[r]->stream));
                    }
                    c[r]->shared(l);
                }
                if(wake_ahead){
                    // The attention event is already in the stream. A late
                    // wake reduces idle spinning through the longer kernels.
                    if(wake_stage && async_attention){
                        if(wake_stage!=2 || r==1){
                            HIP_OK(hipEventSynchronize(c[r]->announced[wake_stage>=3?2:0]));
                            if(wake_stage==2)cpu[0]->arm();
                            cpu[r]->arm();
                        }
                    }else cpu[r]->arm();
                }
                if(early && !r){
                    watch.ranks[r].set("route_sync");
                    if(lead)HIP_OK(hipEventSynchronize(c[r]->completed));
                    else c[r]->sync();
                }
            },!early);
            auto verify=[&]{
                require(!memcmp(c[0]->work,c[1]->work,sizeof(ds::Post)),"ranks diverged at layer "+std::to_string(l));
            };
            if(!early)verify();
            auto& route=c[0]->work->route;
            check(route);
            tick(1);
            watch.main.set("prepare");
            auto plan=source.prepare(*this,l,route);
            require(plan.count+plan.local==chosen,"incomplete routing");
            hist[plan.local]++;
            if(!plan.count && wake_ahead && disarm_on_hit){
                for(auto& team:cpu)team->disarm();
            }
            if(timing){
                int transfers=0;
                if constexpr(requires{source.transfers->pending;})
                    if(source.transfers)transfers=source.transfers->pending;
                timing->begin(l,transfers,pos);
            }
#ifdef FLASH_SPLIT_DOWN
            bool assist=gpu_rows && plan.count>=minimum;
            int host_rows=assist?hidden-gpu_rows:hidden;
#endif
            auto submit=[&](int r){
#ifdef FLASH_SPLIT_DOWN
                cpu[r]->submit(plan.count,plan.ptr[r],c[early?0:r]->work->x,nullptr,host_rows);
#else
                cpu[r]->submit(plan.count,plan.ptr[r],c[early?0:r]->work->x);
#endif
            };
            bool split=parallel_submit && (dispatch&2);
            if(plan.count && !split)for(int r=0;r<2;r++)submit(r);
            if(timing)timing->dispatch();
            watch.main.set("issue");
            if(!(dispatch&2))both([&](int r){c[r]->issue(l,plan.ids,plan.local,lead);},false);
            if(timing)timing->issued();
            auto gather=[&](int r){
                if(plan.count && split)submit(r);
#ifdef FLASH_SPLIT_DOWN
                if(assist)tail[r]->start(plan.ptr[r],plan.count,host_rows);
#endif
                if(dispatch&2)c[r]->issue(l,plan.ids,plan.local,lead);
                if(plan.count){
#ifdef FLASH_SPLIT_DOWN
                    if(assist)tail[r]->submit(*c[r],*cpu[r],plan.count,host_rows);
#endif
                    watch.ranks[r].set("host_drain");
                    cpu[r]->drain();
                    if(timing)timing->drained(r);
#ifdef FLASH_SPLIT_DOWN
                    if(assist)tail[r]->finish(*c[r],*cpu[r],plan.mask,plan.count,host_rows);
                    else
#endif
                    for(int j=0;j<plan.count;j++)std::copy_n(cpu[r]->y(j),hidden,c[r]->cold+j*hidden);
                }
                if(timing && plan.count)timing->moved(r);
#ifdef FLASH_SPLIT_DOWN
                if(!assist)
#endif
                watch.ranks[r].set("gather");
                c[r]->gather(plan.count,plan.mask);
                if(async_gather)c[r]->announce(1);
                watch.ranks[r].set("second_sync");
                if(lead && deferred && r==1)HIP_OK(hipEventSynchronize(c[r]->completed));
            };
            watch.main.set("gather");
            both(gather,!async_gather);
            // Both queues now include routing, projection and reduction.
            // Check the second copy before either producer advances.
            if(early)verify();
            if(timing)timing->end(plan.count);
            tick(2);
            watch.main.set("finish");
            if(!delayed_finish || l==layers-1)
                both(finish,!pipeline || debug || l==layers-1);
            tick(3);
            if(debug)trace(l);
        }
        watch.main.set("placement");
        if constexpr(requires{source.after();})source.after();
        if(!logits)return -1;
        watch.main.set("head");
        both([&](int r){c[r]->output();});
        int best=top_id(c[0]->logits,c[1]->logits);
        tick(4);return best;
    }
};
}

