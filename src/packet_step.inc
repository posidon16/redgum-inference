// Each rank owns an independent hardware queue. Only enter after
// draining HIP work. Nothing returns to HIP until the last system fence.
std::unique_ptr<DispatchQueue> packets[2];
int packet_mode=0;
void enable_packets(const std::string& path){
    for(int r=0;r<2;r++)packets[r]=std::make_unique<DispatchQueue>(*c[r],path);
}
template<class Source>
void packet_layers(Source& source,int pos,Engram::Embedding* rows,std::shared_future<void>* reads){
    require(helper && async_rows && pipeline && packets[0] && packets[1],"queue setup");
    sync();
    bool linked=packet_mode&8;
    if(linked)for(auto& q:packets)q->prepare_token();
    for(auto& card:c)require((card->mode&15)==7,"direct, mapped buffers required");
    for(int l=0;l<layers;l++){
        watch.layer.store(l,std::memory_order_relaxed);
        bool use_line=l==1 || l==14;
        auto& line=rows[l==14];
        if(use_line)reads[l==14].get();
        watch.main.set("packet attention");
        auto attention_work=[&](int r){
            Card& d=*c[r];
            d.select();
            if(use_line){
                std::copy(line.begin(),line.end(),d.ngram);
                d.put(d.a->ngram,d.ngram,6144);
                d.sync();
            }
            auto& q=*packets[r];
            Submission scope(q);
            q.system=packet_mode&2;
            q.defer_notify=packet_mode&16;
            // Two argument banks. The previous routing signal certifies
            // that the gather two layers back is no longer in flight.
            q.bank=linked?unsigned(l%2):0;
            q.rewind();
            if(l)d.finish(c[1-r]->ffn_result);
            d.attention(l,pos,nullptr);
            if(linked)q.peer_step(*packets[1-r],l*2);
            else{q.publish(q.count);q.await();}
        };
        auto route_work=[&](int r){
            auto& q=*packets[r];
            Submission scope(q);
            c[r]->route(l,c[1-r]->partial);
            unsigned marker=q.count;
            c[r]->shared(l);
            q.publish(marker);
            if(wake_ahead)cpu[r]->arm();
            if(!r || !(packet_mode&4))q.await();
        };
        if(linked && (packet_mode&32)){
            both([&](int r){attention_work(r);route_work(r);},false);
        }else{
            both(attention_work,false);
            watch.main.set("packet route");
            both(route_work,false);
        }
        auto verify=[&]{
            require(!memcmp(c[0]->work,c[1]->work,sizeof(ds::Post)),"queue route disagreement");
        };
        if(!(packet_mode&4))verify();
        auto& route=c[0]->work->route;
        check(route);
        auto plan=source.prepare(*this,l,route);
        require(plan.local+plan.count==chosen,"queue plan");
        hist[plan.local]++;
        watch.main.set("packet experts");
        both([&](int r){
            auto& q=*packets[r];
            Card& d=*c[r];
            if(plan.count)cpu[r]->submit(plan.count,plan.ptr[r],c[0]->work->x);
            Submission scope(q);
            d.issue(l,plan.ids,plan.local,true);
            if(plan.count){
                if(plan.local)q.publish(0);
                cpu[r]->drain();
                for(int j=0;j<plan.count;j++)
                    std::copy_n(cpu[r]->y(j),hidden,d.cold+j*hidden);
            }
            if(r && (packet_mode&4))q.await();
            d.gather(plan.count,plan.mask);
            if(linked)q.peer_step(*packets[1-r],l*2+1);
            else{q.publish(q.count);q.await();}
        },false);
        if(packet_mode&4)verify();
    }
    both([&](int r){
        auto& q=*packets[r];
        Submission scope(q);
        c[r]->finish(c[1-r]->ffn_result);
        q.publish(q.count);
        q.await();
    },false);
}
