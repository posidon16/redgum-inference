// Each rank drives its own HIP stream continuously until all layers
// finish. The only barriers within a layer are the two residual sums.
template<class Source>
void rank_layers(Source& source,int pos,Engram::Embedding* rows,std::shared_future<void>* reads){
    require(helper && async_rows,"rank mode requires two producers and async Engram");
    RankBarrier fence;
    helper->both([&](int r){
        auto& local=*c[r];
        auto& peer=*c[1-r];
        auto& team=*cpu[r];
        auto last=std::chrono::steady_clock::now();
        auto mark=[&](int stage){
            if(r)return;
            auto now=std::chrono::steady_clock::now();
            times[stage]+=std::chrono::duration<double,std::milli>(now-last).count();last=now;
        };
        try{
            local.select();
            for(int l=0;l<layers;l++){
                bool use=l==1||l==14;
                if(use)reads[l==14].get();
                local.attention(l,pos,use?rows+(l==14):nullptr);
                local.sync();
                fence.arrive(r,2*l+1);
                mark(0);
                local.route(l,peer.partial);
                local.sync();
                auto& route=local.work->route;
                check(route);
                auto job=source.rank_prepare(*this,l,route,r);
                if(!r)hist[job.local]++;
                require(job.local+job.count==chosen,"partial expert coverage");
                mark(1);
                if(job.count)team.submit(job.count,job.ptr[r],local.work->x);
                local.issue(l,job.ids,job.local);
                if(job.count){
                    team.drain();
                    for(int i=0;i<job.count;i++)std::copy_n(team.y(i),hidden,local.cold+i*hidden);
                }
                local.gather(job.count,job.mask);
                local.sync();
                fence.arrive(r,2*l+2);
                // The next producer cannot update this buffer until both
                // ranks have reached the following attention barrier.
                if(!r)require(!memcmp(local.work,peer.work,sizeof(ds::Post)),"rank mismatch");
                mark(2);
                local.finish(peer.ffn_result);
                if(l==layers-1)local.sync();
                mark(3);
            }
        }catch(...){
            fence.failed.store(true,std::memory_order_release);
            throw;
        }
    });
}

