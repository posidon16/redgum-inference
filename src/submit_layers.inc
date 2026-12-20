// Submit a whole position per producer. CPU fences protect event
// publication and plan lifetime. HIP waits protect cross-device reads.
// Modes 1 and 3 release the second CPU job on the first publication.
// Modes 2 and 3 let workers write their own rows to the mapped buffer.
// Mode 4 waits locally on both devices and copies results after drain.
int continuous=0;
template<class Source>
void submit_layers(Source& source,int pos,Engram::Embedding* rows,std::shared_future<void>* reads){
    require(helper && async_rows && pipeline && exchange==7 && wake_ahead && share_ahead &&
            dispatch==7 && (c[0]->mode&7)==7 && (c[1]->mode&7)==7,"continuous schedule");
    const bool first=(continuous&1),direct=(continuous&2);
    RankBarrier fence;
    alignas(64) std::atomic<int> published{0};
    Plan plan;
    watch.main.set("continuous");
    helper->both([&](int r){
        auto& d=*c[r];auto& other=*c[1-r];auto& team=*cpu[r];
        auto& status=watch.ranks[r];
        auto last=std::chrono::steady_clock::now();
        auto mark=[&](int phase){
            if(r)return;
            auto t=std::chrono::steady_clock::now();
            times[phase]+=std::chrono::duration<double,std::milli>(t-last).count();
            last=t;
        };
        try{
            d.select();
            for(int l=0;l<layers;l++){
                if(!r)watch.layer.store(l,std::memory_order_relaxed);
                status.set("attention");
                bool use=l==1 || l==14;
                if(use)reads[l==14].get();
                d.attention(l,pos,use?rows+(l==14):nullptr);
                d.announce(0);
                fence.arrive(r,2*l+1);
                d.await_peer(other,0);
                mark(0);
                status.set("publish");
                d.route(l,other.partial);
                HIP_OK(hipEventRecord(d.completed,d.stream));
                d.shared(l);
                team.arm();
                if(!r || !first)HIP_OK(hipEventSynchronize(d.completed));
                if(!r){
                    auto& route=d.work->route;
                    check(route);
                    plan=source.prepare(*this,l,route);
                    require(plan.local+plan.count==chosen,"continuous assignments");
                    hist[plan.local]++;
                    if(timing){
                        int swaps=0;
                        if constexpr(requires{source.transfers->pending;})
                            if(source.transfers)swaps=source.transfers->pending;
                        timing->begin(l,swaps);
                        timing->dispatch();timing->issued();
                    }
                    published.store(l+1,std::memory_order_release);
                }else{
                    while(published.load(std::memory_order_acquire)!=l+1){
                        if(fence.failed.load(std::memory_order_acquire))throw std::runtime_error("plan interrupted");
                        _mm_pause();
                    }
                }
                mark(1);
                status.set("experts");
                if(plan.count)
                    team.submit(plan.count,plan.ptr[r],c[0]->work->x,direct?d.cold:nullptr);
                else if(disarm_on_hit)team.disarm();
                d.issue(l,plan.ids,plan.local,true);
                if(plan.count){
                    team.drain();
                    if(timing)timing->drained(r);
                    if(!direct)for(int j=0;j<plan.count;j++)
                        std::copy_n(team.y(j),hidden,d.cold+j*hidden);
                    if(timing)timing->moved(r);
                }
                status.set("gather");
                d.gather(plan.count,plan.mask);
                d.announce(1);
                if(r && first)HIP_OK(hipEventSynchronize(d.completed));
                fence.arrive(r,2*l+2);
                // Both posts have completed and both CPU jobs have
                // drained. No producer can publish its next route until
                // both threads announce the next attention projection.
                if(!r){
                    require(!memcmp(d.work,other.work,sizeof(ds::Post)),"continuous post mismatch");
                    if(timing)timing->end(plan.count);
                }
                mark(2);
                d.await_peer(other,1);
                d.finish(other.ffn_result);
                if(l==layers-1)d.sync();
                mark(3);
            }
            status.set("done");
        }catch(...){
            fence.failed.store(true,std::memory_order_release);throw;
        }
    });
}
