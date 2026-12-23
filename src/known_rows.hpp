#pragma once
#include "service_block.hpp"
namespace flash {
// Two causal groups on a longer append. Neither group can roll back.
// Use independent ring backups and publish any dangling compressor row
// before the next group's attention reads the matching half.
class KnownRows {
    static constexpr int Max=12;
    struct Lane {
        ds::State* state;
        ds::Index* index;
        verify::Undo* undo[2];
        verify::Ends ends{};
        ds::Post* post;
        ds::Post* published;
        u16 *input,*grams,*result,*mapped;
    } side[2];
    template<class T>static T* map(T* p){
        void* q=nullptr;
        HIP_OK(hipHostGetDevicePointer(&q,p,0));
        return static_cast<T*>(q);
    }
    Runner& run;
    int start=0;
    std::unique_ptr<Assist::Lane> *buffers=nullptr;
public:
    void bind_history(int r){
        auto& ends=side[r].ends;
        auto& layer=run.c[r]->layer;
        for(int l=0;l<layers;l++)ends.rings[l]=layer[l].ring;
        for(int i=0;i<3;i++)ends.pairs[i]=layer[2+6*i].pair;
    }
    // Valid only across slices and groups of one short prompt.
    // The coordinator owns the index, rank producers get immutable plans.
    AssistStore* borrowed=nullptr;
    void enable_staging(ServiceBlock& verifier){buffers=verifier.staging();}
    explicit KnownRows(Runner& engine):run(engine){
        for(int r=0;r<2;r++){
            auto& c=*run.c[r];c.select();
            auto& a=side[r];
            a.state=c.allocate<ds::State>(Max);
            // The two slices alternate within a layer. A later slice must
            // never overwrite the earlier slice's selected history indices.
            a.index=c.allocate<ds::Index>(Max);
            for(auto& b:a.undo)b=c.allocate<verify::Undo>(1);
            bind_history(r);
            a.post=c.pinned<ds::Post>(Max);
            a.published=map(a.post);
            a.input=c.pinned<u16>(Max*hidden);
            a.grams=c.pinned<u16>(Max*2*6144);
            a.result=c.pinned<u16>(Max*chosen*hidden);
            a.mapped=map(a.result);
            size_t free,total;
            HIP_OK(hipMemGetInfo(&free,&total));
            printf("known rows rank=%d free=%zu MiB\n",r,free>>20);
            require(free>(256ull<<20),"known rows VRAM");
        }
    }
    int append(Dynamic& source,std::span<const int> rows,bool final){
        int n=rows.size();
        require(n>=7 && n<=12 && run.reader,"known row width");
        start=run.tokens.size();
        StepWatch::Token guard(run.watch,start);
        run.tokens.insert(run.tokens.end(),rows.begin(),rows.end());
        const int split=n/2;
        run.reader->begin(std::span(run.tokens).first(start+split),split);
        for(int t=0;t<n;t++){
            auto* x=side[0].input+t*hidden;
            run.embed.copy(rows[t],x);
            std::copy_n(x,hidden,side[1].input+t*hidden);
        }
        run.both([&](int r){
            auto& d=*run.c[r];d.select();auto& a=side[r];
            verify::save(a.undo[0],a.ends,start,split,d.stream);
            verify::save(a.undo[1],a.ends,start+split,n-split,d.stream);
            for(int t=0;t<n;t++){
                d.put(a.state[t].x,a.input+t*hidden,hidden);
                ds::begin(a.state+t,d.stream);
            }
        },false);
        for(int i=0;i<2;i++){
            int base=i?split:0,count=i?n-split:split;
            for(int l=0;l<2;l++){
                auto data=run.reader->take(l);
                for(int t=0;t<count;t++)for(auto& a:side)
                    std::copy_n(data[t].data(),6144,a.grams+(2*(base+t)+l)*6144);
            }
            if(!i)run.reader->begin(run.tokens,n-split);
        }
        layers_forward(n,source);
        run.both([&](int r){
            auto& d=*run.c[r];d.select();auto& a=side[r];
            if(final){
                d.await_peer(*run.c[1-r],1);
                auto state=a.state+n-1;
                verify::join(state,side[1-r].state+n-1,1,d.stream);
                verify::parallel_head(state,1,d.outnorm,d.lmhead,d.stream);
                d.get(d.logits,state->logits,64640);
            }
        });
        source.after();
        return final?top_id(run.c[0]->logits,run.c[1]->logits):-1;
    }
private:
    void layers_forward(int n,Dynamic& source){
        struct Slice{int first,size;};
        Slice part[2]={{0,n/2},{n/2,n-n/2}};
        Plan plans[Max];
        auto gather=[&](int r,Slice prev){
            auto& d=*run.c[r];auto& a=side[r];verify::Masks m{};
            for(int j=0;j<prev.size;j++)m.row[j]=plans[prev.first+j].mask;
            verify::gather(a.state+prev.first,prev.size,m,a.mapped+prev.first*chosen*hidden,d.stream);
            d.announce(1);
        };
        for(int pass=0;pass<layers*2;pass++){
            int l=pass/2;
            auto [base,width]=part[pass%2];
            auto prev=part[1-pass%2];
            run.watch.layer.store(l,std::memory_order_relaxed);
            run.both([&](int r){
                Card& d=*run.c[r];d.select();auto& a=side[r];
                auto* state=a.state+base;
                if(l){
                    d.await_peer(*run.c[1-r],1);
                    verify::join(state,side[1-r].state+base,width,d.stream);
                }
                run.watch.ranks[r].set("stagger_attention");
                if(d.layer[l].gate)for(int t=base;t<base+width;t++)
                    d.put(a.state[t].ngram,a.grams+(2*t+(l==14))*6144,6144);
                if(d.taps && l>=37)ds::capture_mean(d.taps,state,l-37,start+base,width,d.stream);
                verify::first(state,width,d.layer[l],d.stream);
                auto undo=a.undo[pass%2];
                verify::cache_sequence(state,a.index+base,undo,start+base,width,d.layer[l],d.stream);
                if(l<20 && d.layer[l].compressor && ((start+base+width)&1)){
                    int row=(((start+base)&1)+width-1)/2;
                    HIP_OK(hipMemcpyAsync(d.layer[l].pair,undo->pair[(l-2)/6][row],1024*sizeof(float),hipMemcpyDeviceToDevice,d.stream));
                }
                verify::parallel_outputs(state,width,d.layer[l],d.stream);
                d.announce(0);
            },false);
            run.both([&](int r){
                Card& d=*run.c[r];d.select();auto& a=side[r];
                d.await_peer(*run.c[1-r],0);
                verify::route(a.state+base,side[1-r].state+base,width,d.layer[l],a.published+base,d.route_opt,d.stream);
                HIP_OK(hipEventRecord(d.completed,d.stream));
                verify::shared(a.state+base,width,d.layer[l],device_lut(d.hot.get()),d.stream);
                if(!pass)run.cpu[r]->arm();
                run.watch.ranks[r].set("route_sync");
                HIP_OK(hipEventSynchronize(d.completed));
            },false);
            require(!memcmp(side[0].post+base,side[1].post+base,width*sizeof(ds::Post)),
                    "staggered route disagreement");
            for(int t=base;t<base+width;t++){
                auto& route=side[0].post[t].route;
                run.check(route);
                plans[t]=source.prepare(run,l,route);run.hist[plans[t].local]++;
                require(plans[t].local+plans[t].count==chosen,"staggered missing assignment");
            }
            Assist extra(buffers);
            if(borrowed){
                // Preserve the permanent map and all original route choices.
                extra.redirect(borrowed,l,plans+base,side[0].post+base,width);
                extra.select(plans+base,width,7,2,1,&source.heat,10);
            }else if(buffers)extra.select(plans+base,width,8,2,1);
            run.both([&](int r){
                Card& d=*run.c[r];d.select();
                auto& host=*run.cpu[r];auto& a=side[r];
                const u8* w[Max*chosen];const u16* x[Max*chosen];u16* out[Max*chosen];int rows=0;
                for(int t=base;t<base+width;t++)for(int i=0;i<plans[t].count;i++){
                    out[rows]=a.result+(t*chosen+i)*hidden;
                    w[rows]=plans[t].ptr[r][i];x[rows++]=side[0].post[t].x;
                }
                auto publish=[&]{
                    if(rows)host.submit_rows(rows,w,x,out);
                    else host.disarm();
                };
                if(!pass)publish();
                extra.begin(r);
                verify::Group g{};g.state=a.state+base;
                for(int t=base;t<base+width;t++)for(int i=0;i<plans[t].local;i++){
                    g.loc[g.count]=(t-base)*chosen+i;
                    g.weights[g.count++]=extra.resolve(r,d,plans[t].ids[i]);
                }
                verify::repeated(g,device_lut(d.hot.get()),3,d.stream);
                // As in stagger(), slices own disjoint input and result
                // rows. Enqueue resident GPU work before waiting for the
                // other slice, then fence before its gather and host reuse.
                if(pass){
                    run.watch.ranks[r].set("stagger_drain");
                    host.drain();
                    publish();
                }
                extra.compute(r,d,a.state+base);
                if(pass)gather(r,prev);
                if(pass==2*layers-1){
                    host.drain();
                    gather(r,part[1]);
                }
            },false);
        }
    }
};
}
