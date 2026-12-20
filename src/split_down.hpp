#pragma once
namespace ds {
void tail_project(State*,Stream,const B*,const U*,int,int);
void tail_combine(State*,Stream,int,const U*,int);
}
namespace flash {
struct SplitDown : Arena {
    hipEvent_t copied{};
    u8* weights;
    long assisted_layers=0,assisted_experts=0;
    size_t transfer_bytes=0;
    u16 *host,*input;
    explicit SplitDown(int r):Arena(r){
        weights=allocate<u8>(size_t(chosen)*hidden*mx::Active::down);
        host=pinned<u16>(chosen*mid);
        input=allocate<u16>(chosen*mid);
        HIP_OK(hipEventCreateWithFlags(&copied,hipEventDisableTiming));
    }
    ~SplitDown(){
        (void)hipSetDevice(card);
        if(copied)(void)hipEventDestroy(copied);
    }
    void start(const u8* const* ptr,int count,int rows){
        select();
        size_t bytes=(hidden-rows)*mx::Active::down;
        assisted_layers++;assisted_experts+=count;
        transfer_bytes+=count*bytes;
        for(int i=0;i<count;i++){
            auto tail=ptr[i]+2*mx::Active::matrix+rows*mx::Active::down;
            put(weights+i*bytes,tail,bytes);
        }
    }
    void submit(Card& c,Team& t,int count,int rows){
        t.wait_gates();
        for(int i=0;i<count;i++)std::copy_n(t.act(i),mid,host+i*mid);
        put(input,host,count*mid);
        HIP_OK(hipEventRecord(copied,stream));
        HIP_OK(hipStreamWaitEvent(c.stream,copied,0));
        ds::tail_project(c.a,c.stream,weights,input,rows,count);
    }
    void finish(Card& c,Team& t,int mask,int count,int rows){
        for(int i=0;i<count;i++)std::copy_n(t.y(i),rows,c.cold+i*hidden);
        ds::tail_combine(c.a,c.stream,mask,c.mapped_cold,rows);
    }
};
}
