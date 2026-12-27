#pragma once
#include "movement.hpp"
#include "suffix.hpp"
#include "prefix_cache.hpp"
#include "block_trial.hpp"
#include "sampled_draft.hpp"
#include "draft_guide.hpp"
#ifdef FLASH_SPARK
#include "spark.hpp"
#include "draft_policy.hpp"
#endif

namespace flash {
// Old slots remain valid until after() commits the previous transfer.
// Do not teach the placement policy about rejected routes. Replay accepted
// positions in token order, then schedule one set of transfers per block.
class ServiceBlock {
    BlockTrial<6> block;
    struct Placement {
        Dynamic& source;
        int start;
        ds::Selection routes[6][layers]{};
        int hits[6][layers]{},ready[layers]{};
        Plan at(int pos,Runner& run,int l,const ds::Selection& route){
            int t=pos-start;
            // All positions in a layer share the same snapshot, even
            // when a copy finishes inside the layer or before commit.
            if(!t)ready[l]=source.available();
            auto p=source.plan_for(run,l,route,ready[l]);
            routes[t][l]=route;
            hits[t][l]=p.local;
            return p;
        }
        void plan_reads(ExpertReads& reads,const AssistStore& cache,int layer,int rows,const float* scores)const{
            reads.select(source,cache,layer,rows,scores);
        }
        void publish(Runner& run,int keep,unsigned mask=~0u){
            for(int t=0;t<keep;t++)if(mask&(1u<<t))for(int l=0;l<layers;l++){
                auto plan=source.prepare(run,l,routes[t][l],ready[l]);
                require(plan.local==hits[t][l],"slot changed during block");
                run.hist[plan.local]++;
            }
            source.after();
        }
    };
public:
    bool profile=std::getenv("REDGUM_PROFILE_PACK")!=nullptr;
    PrefixCache* chat_cache=nullptr;
    explicit ServiceBlock(Runner& r,int version):block(r){block.version=version;}
    void tune_batch(bool pipeline,int first,int second,int limit){
        require(first>=0 && first<=36 && second>=0 && second<=36 && limit>=0 && limit<=2,
                "packed assist policy");
        block.pipeline=pipeline;block.assist_min=first;block.second_min=second;block.assist_max=limit;
    }
    void bind_history(int r){block.bind_history(r);}
    void wide_wait(int count){
        require(count>=0 && count<=65536,"wide verification hint");
        block.wide_wait=count;
    }
    void balance_workers(){block.stage_weights();block.balance=true;}
    void use_store(AssistStore* cache,const Heat* heat){
        require(!cache || (block.balance && block.version==13),"assist cache verifier");
        block.assist_store=cache;block.heat=heat;
    }
    void report_splits(){
        if(block.gram_blocks){
            printf("early Engram blocks=%ld first=%ld second=%ld\n",
                   block.gram_blocks,block.gram_early[0],block.gram_early[1]);
            block.gram_blocks=block.gram_early[0]=block.gram_early[1]=0;
        }
        if(block.partial){
            printf("partial down groups two=%ld three=%ld\n",block.split_groups[0],block.split_groups[1]);
            block.split_groups[0]=block.split_groups[1]=0;
        }
    }
    auto& staging(){return block.buffers;}
    void mapped_results(){
        require(block.version>=7,"grouped result buffers require the grouped gather");
        block.direct_rows=true;
    }
    void grouped_hint(int mode){
        require(mode>=0 && mode<=2,"grouped wakeup mode");
        block.hint_mode=mode;
    }
    struct Request {
        int ready[6]{},head=0,tail=0;
        SampledDraft sampling;
#ifdef FLASH_SPARK
        spark::Shortlist shortlist;
#endif
        int calls=0,offered=0,accepted=0,skipped=0;
        double elapsed=0,drafting=0;
        int seeded=0,early=0,late=0,swapped=0;
        bool queued()const{return head<tail;}
        int pop(){require(queued(),"empty ready list");return ready[head++];}
    };
#ifdef FLASH_SPARK
    spark::Engine* head=nullptr;
    bool trace=false,early_moves=false,short_tail=false;
    float threshold=0;
    DraftPolicy policy,sampled_policy;
    enum class DraftMode { ordinary, paired_greedy, paired_sampled };
    DraftGuide::Width draft(Request& q,Runner& run,Dynamic& source,int token,int* ids,int cap,
              const DraftGuide* guide=nullptr,DraftMode mode=DraftMode::ordinary){
        auto begin=std::chrono::steady_clock::now();
        int pos=run.tokens.size();
        StepWatch::Token token_watch(run.watch,pos);
        run.watch.main.set("draft_seed");
        int start=std::max(q.seeded,pos-spark::window);
        require(pos>0 && pos>=start,"stale draft state");
        if(pos>start)head->seed(start,pos-start);
        bool read_peaks=guide && guide->applicable() && head->walk_mode==spark_gpu::peak_walk;
        int peak_count=read_peaks?(sampled_policy.price?cap:1):0;
        auto path=head->propose(token,peak_count,[&]()->spark::Shortlist*{
            if(read_peaks && (head->grouped&2) && run.c[0]->lmhead.bits==ds::bf16_head &&
               run.c[1]->lmhead.bits==ds::bf16_head && q.shortlist.prepare(block))return &q.shortlist;
            return nullptr;
        });
        std::copy_n(path.begin(),cap,ids+1);
        q.seeded=pos;
        // The draft uses its own expert slots. At this boundary
        // no target code has consulted the next block's slot map.
        if(early_moves && source.transfers && source.transfers->pending){
            int pending=source.transfers->pending;
            if(source.transfers->commit_ready()){
                q.early++;q.swapped+=pending;
                source.note(65535);
            }else q.late++;
        }
        static_assert(spark::width==5);
        int count=mode==DraftMode::ordinary?policy.choose(head->margins,threshold,cap):
                  DraftPolicy::paired(head->margins,threshold,cap,mode==DraftMode::paired_sampled);
        DraftGuide::Width width{count,false};
        if(read_peaks && sampled_policy.price){
            width=guide->width(sampled_policy,count,head->margins,threshold,
                               std::span<const int>(ids+1,cap),head->peak_rows(cap),
                               spark::Engine::peak_size,spark::vocab);
            count=width.count;
        }
        // Longer paths condition later guesses on this first token.
        // Leave them intact. Packed clients also keep the original path.
        if(read_peaks && count==1)ids[1]=guide->guess(ids[1],head->peak_rows(),spark::vocab);
        double draft_time=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        q.drafting+=draft_time;
        if(!count){
            q.skipped++;
            if(trace){
                auto v=head->margins;
                printf("draft_skip pos=%d cap=%d draft_ms=%.4f gap=%.9g gaps=%.9g,%.9g,%.9g,%.9g,%.9g\n",
                    pos,cap,1000*draft_time,v[0],v[0],v[1],v[2],v[3],v[4]);
            }
        }
        return width;
    }
#endif
    using Segment=BlockTrial<6>::Segment;
    Segment capture(int offset,int n){return block.capture(offset,n);}
    const float* row_logits(int rank,int row){return block.logits(rank,row);}
    template<class Draw>
    void verify_pack(Runner& run,Dynamic& source,std::span<Segment> pack,
                     std::span<const int> ids,std::span<Request*> pending,bool full_scores,
                     bool paired,Draw draw){
        Placement view{source,0};
        block.trace_cost=profile;
        require(!paired || pack.size()==2,"invalid pair");
        block.propose(ids,view,!full_scores || paired,pack,paired && full_scores,nullptr,paired);
        if(full_scores){
            // Consume one target draw per sampled token. In a pair, each
            // rank handles one job's rows and generator. Stop before the
            // unused suffix on a mismatch or EOS.
            auto decide=[&](int i){
                const auto& p=pack[i];
                SampledDraft::verify(ids.subspan(p.offset+1,p.n-1),[&](int k){
                    int row=p.offset+k;
                    return block.top[row]=draw(i,row,block.top[row]);
                });
            };
            if(paired)run.both(decide,false);
            else for(size_t i=0;i<pack.size();i++)decide(i);
        }
        unsigned committed=block.accept(pack);
        view.publish(run,ids.size(),committed);
        for(size_t i=0;i<pack.size();i++){
            auto& row=pack[i];
            auto& q=*pending[i];
            q.head=0;q.tail=row.keep;
            std::copy_n(block.top+row.offset,row.keep,q.ready);
            q.calls++;q.offered+=row.n-1;q.accepted+=row.keep-1;
        }
        if(profile){
            auto& z=block.cost;
            printf("pack clients=%zu rows=%zu kept=%d input=%.4f route=%.4f experts=%.4f head=%.4f cold=%d distinct=%d\n",
                   pack.size(),ids.size(),__builtin_popcount(committed),z.input,z.route,z.experts,z.head,z.cold,z.distinct);
        }
    }
    // Evaluate known input rows with the full target at decode widths.
    // Publish every input, including the final one. No speculative tokens.
    int append(Runner& run,Dynamic& source,std::span<const int> rows){
        int best=-1;
        block.trace_cost=false;
        while(!rows.empty()){
            int n=std::min<int>(6,rows.size());
            Placement view{source,int(run.tokens.size())};
            block.propose(rows.first(n),view);
            best=block.keep(n);
            view.publish(run,n);
            rows=rows.subspan(n);
            if(rows.empty())for(int r=0;r<2;r++)
                std::copy_n(block.logits(r,n-1),64640,run.c[r]->logits);
        }
        return best;
    }
    // DSpark proposes deterministic tokens. Draw once from each target
    // distribution reached by the accepted prefix. A mismatch is the next
    // output itself. Never consume RNG on uncommitted suffix rows.
    template<class Draw>
    bool attempt(Request& q,Runner& run,Dynamic& source,int token,int remaining,const DraftGuide& guide,Draw draw){
        bool sampled=guide.temperature>0;
        require(!q.queued() && remaining>0,"unexpected verifier step");
#ifdef FLASH_SPARK
        int cap=5;
        if(head){
            cap=DraftPolicy::budget(int(run.tokens.size()),remaining,short_tail);
            if(!cap || (sampled && !q.sampling.ready()))return false;
        }else
#endif
        if(remaining<3)return false;
        int ids[6]={token};
        int count=0;
        auto begin=std::chrono::steady_clock::now();
#ifdef FLASH_SPARK
        double draft_time=q.drafting;
        DraftGuide::Width offered{0,false};
        if(head){
            offered=draft(q,run,source,token,ids,cap,&guide);
            count=offered.count;
            draft_time=q.drafting-draft_time;
        }else
#endif
        count=suffix(run.tokens,token,std::span<int>(ids+1,std::min(5,remaining-1)));
        if(!count)return false;
#ifdef FLASH_SPARK
        block.trace_cost=head && trace;
#endif
        const bool markers=!sampled && chat_cache && chat_cache->may_preview();
        if(markers)count=TurnMarkers::shape(std::span<int>(ids+1,count));
        Placement view{source,int(run.tokens.size())};
#ifdef FLASH_SPARK
        const bool stage=head && guide.applicable() && head->can_stage();
#endif
        block.propose(std::span<const int>(ids,count+1),view,true,{},sampled,[&]{
#ifdef FLASH_SPARK
            if(stage)head->stage_keys(view.start,count+1);
#endif
        });
        if(markers){
            int extra=TurnMarkers::extra(std::span<const int>(ids+1,count),
                                         std::span<const int>(block.top,count));
            if(extra){
                block.preview_pair();
                chat_cache->preview(view.start,extra);
            }
        }
        auto d=[&]{
            if(!sampled)return block.greedy();
            auto result=SampledDraft::verify(std::span<const int>(ids+1,count),[&](int k){
                return draw(block.logits(0,k),block.logits(1,k),block.top[k]);
            });
#ifdef FLASH_SPARK
            if(stage){
                head->commit_keys(view.start,result.accepted+1);
                q.seeded=view.start+result.accepted+1;
            }
#endif
            block.keep(result.accepted+1);
#ifdef FLASH_SPARK
            if(head){
                // Only charge the sampled curve when it actually chose this
                // width. Top-p and invalid peak data use the ordinary path.
                const auto& prices=offered.costs(policy,sampled_policy).cost;
                q.sampling.observe(prices[count],prices[0],result.accepted);
                if(guide.applicable())q.shortlist.record(block.score_epoch,result.accepted+1);
            }
#endif
            return decltype(block.greedy()){result.accepted,result.next};
        }();
        view.publish(run,1+d.accepted);
        q.head=0;q.tail=d.accepted+1;
        std::copy_n(ids+1,d.accepted,q.ready);
        q.ready[d.accepted]=d.next;
        q.calls++;q.offered+=count;q.accepted+=d.accepted;
        double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        q.elapsed+=elapsed;
#ifdef FLASH_SPARK
        if(head && trace){
            const auto& z=block.cost;
            printf("check_cost pos=%d n=%d input=%.4f route=%.4f experts=%.4f head=%.4f cold=%d distinct=%d nonempty=%d\n",
                   view.start,count+1,z.input,z.route,z.experts,z.head,z.cold,z.distinct,z.nonempty);
            auto v=head->margins;
            printf("proposal pos=%d kept=%d offered=%d cap=%d draft_ms=%.4f check_ms=%.4f gaps=%.9g,%.9g,%.9g,%.9g,%.9g\n",
                view.start,d.accepted,count,cap,1000*draft_time,1000*(elapsed-draft_time),v[0],v[1],v[2],v[3],v[4]);
        }
#endif
        return true;
    }
};
}
