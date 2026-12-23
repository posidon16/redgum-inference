#pragma once
#include "resident.hpp"
#include "assist_store.hpp"
#include "heat.hpp"
#include "verify_device.hpp"
namespace flash {
// Each rank stages at most two distinct CPU experts per group. The
// private slots remain available if no prompt slot can be overwritten.
// Wait for the preceding reader before reusing either type of storage.
// None of these choices edits the resident map or the route history.
struct Assist {
    static constexpr int cap=2;
    struct Lane {
        Arena tx;
        u8* buf;
        u16 *gate_host,*gate_device;
        hipEvent_t ready{},used{},prediction{};
        hipEvent_t inputs[cap]{},outputs[cap]{};
        bool reuse=false;
        explicit Lane(Card& d):tx(d.card){
            buf=d.allocate<u8>(cap*Resident::stride);
            gate_host=tx.pinned<u16>(3*mid);
            gate_device=tx.allocate<u16>(3*mid);
            HIP_OK(hipEventCreateWithFlags(&ready,hipEventDisableTiming));
            for(int j=0;j<cap;j++){
                HIP_OK(hipEventCreateWithFlags(&inputs[j],hipEventDisableTiming));
                HIP_OK(hipEventCreateWithFlags(&outputs[j],hipEventDisableTiming));
            }
            HIP_OK(hipEventCreateWithFlags(&prediction,hipEventDisableTiming));
            HIP_OK(hipEventCreateWithFlags(&used,hipEventDisableTiming));
        }
        ~Lane(){
            (void)hipSetDevice(tx.card);
            (void)hipStreamSynchronize(tx.stream);
            (void)hipEventDestroy(prediction);
            for(int j=0;j<cap;j++){
                (void)hipEventDestroy(inputs[j]);
                (void)hipEventDestroy(outputs[j]);
            }
            (void)hipEventDestroy(ready);(void)hipEventDestroy(used);
        }
    };
    std::unique_ptr<Lane> *lanes;
    bool phased;
    explicit Assist(std::unique_ptr<Lane>* buffers,bool split=false):lanes(buffers),phased(split){}
    const u8* list[2][cap]{};
    int slot[6*cap]{},where[6*cap]{};
    int count=0,jobs=0;
    AssistStore* cache=nullptr;
    int dest[cap]{-1,-1};
    bool reused=false;
    int id[6][chosen]{};
    void redirect(AssistStore* store,int layer,Plan* plans,const ds::Post* post,int n){
        if(!store)return;
        cache=store;
        cache->layer();
        for(int t=0;t<n;t++){
            Plan p{};
            auto& row=plans[t];
            for(int k=0;k<chosen;k++){
                int v=(row.mask>>(4*k))&15;
                if(v>=8){p.gpu(k,row.ids[v-8]);continue;}
                int logical=layer*experts+post[t].route.id[k];
                int slot=cache->lookup(logical);
                if(slot>=0){reused=true;p.gpu(k,~slot);}
                else{
                    id[t][p.count]=logical;
                    p.host(k,row.ptr[0][v],row.ptr[1][v]);
                }
            }
            row=p;
        }
    }
    const u8* resolve(int r,Card& d,int slot)const{
        return slot<0?cache->address(r,~slot):resident_slot(d.hot.get(),slot);
    }
    u8* address(int r,int j)const{
        return dest[j]<0?lanes[r]->buf+j*Resident::stride:cache->address(r,dest[j]);
    }

    void select(Plan* plans,int n,int minimum,int maxcount,int repeats,const Heat* heat=nullptr,int second=0){
        require(n>=1 && n<=6,"assist group width");
        if(!minimum)return;
        for(int j=0;j<std::min(cap,maxcount);j++){
            int total=0,most=0,selected=-1;float score=0;
            const u8* key=nullptr;
            for(int t=0;t<n;t++){
                total+=plans[t].count;
                for(int i=0;i<plans[t].count;i++){
                    auto w=plans[t].ptr[0][i];
                    int rep=1;
                    for(int u=t+1;u<n;u++)for(int k=0;k<plans[u].count;k++)rep+=plans[u].ptr[0][k]==w;
                    float h=cache && heat ? heat->priority(id[t][i]):0.f;
                    if(rep>most || (rep==most && h>score)){
                        key=w;most=rep;score=h;selected=id[t][i];
                    }
                }
            }
            if(!key || most<repeats || total<minimum || (j && total<(second?second:minimum+3)))break;
            if(cache)dest[j]=cache->place(selected);
            ++count;
            for(int t=0;t<n;t++){
                auto& p=plans[t];
                for(int i=0;i<p.count;i++)if(p.ptr[0][i]==key){
                    int index=p.local;
                    for(int m=0;m<jobs;m++)if(where[m]/chosen==t)index++;
                    require(index<chosen,"assist index");
                    for(int r=0;r<2;r++){
                        list[r][j]=p.ptr[r][i];
                        p.ptr[r][i]=p.ptr[r][p.count-1];
                    }
                    if(cache)id[t][i]=id[t][p.count-1];
                    int next=0;
                    for(int k=0;k<chosen;k++){
                        int id=(p.mask>>(k*4))&15;
                        int to=id==i?8+index:id==p.count-1?i:id;
                        next|=to<<(4*k);
                    }
                    p.mask=next;--p.count;
                    slot[jobs]=j;where[jobs++]=t*chosen+index;
                    break;
                }
            }
        }
    }
    // Transfer at most three tails in the original private slots.
    // Repeated expert weights use a single upload. The input activations
    // are distinct for each position, even when the weights are shared.
    verify::Partial start_partial(int r,int first,int n,const u8* const* w,const int* loc){
        static_assert(3*hidden*mx::Active::down<=cap*Resident::stride);
        require(!jobs && PartialDown::valid(n,first),"partial stage");
        auto& a=*lanes[r];
        if(a.reuse)HIP_OK(hipStreamWaitEvent(a.tx.stream,a.used,0));
        verify::Partial p{};
        p.first=first;p.rows=n;
        size_t span=(hidden-first)*mx::Active::down;
        int unique=0;
        for(int j=0;j<n;j++){
            p.location[j]=loc[j];
            int i=0;
            while(i<j && w[i]!=w[j])i++;
            if(i<j){p.slot[j]=p.slot[i];continue;}
            p.slot[j]=unique;
            a.tx.put(a.buf+unique*span,w[j]+2*mx::Active::matrix+first*mx::Active::down,span);
            unique++;
        }
        return p;
    }
    void finish_partial(int r,Card& d,ds::State* state,Team& host,verify::Partial p){
        auto& a=*lanes[r];
        host.gate_done();
        for(int i=0;i<p.rows;i++)std::copy_n(host.act(i),mid,a.gate_host+i*mid);
        a.tx.put(a.gate_device,a.gate_host,p.rows*mid);
        HIP_OK(hipEventRecord(a.ready,a.tx.stream));
        HIP_OK(hipStreamWaitEvent(d.stream,a.ready,0));
        verify::finish_partial(state,p,a.buf,a.gate_device,d.stream);
        HIP_OK(hipEventRecord(a.used,d.stream));
        a.reuse=true;
    }
    void begin(int r){
        if(!jobs)return;
        auto& a=*lanes[r];
        if(a.reuse)HIP_OK(hipStreamWaitEvent(a.tx.stream,a.used,0));
        if(phased){
            // The two input matrices precede the output matrix in every
            // slot. Each dependency belongs to this rank and slot only.
            constexpr size_t bytes=2*mx::Active::matrix;
            for(int j=0;j<count;j++){
                u8* dst=address(r,j);
                a.tx.put(dst,list[r][j],bytes);
                HIP_OK(hipEventRecord(a.inputs[j],a.tx.stream));
                a.tx.put(dst+bytes,list[r][j]+bytes,Resident::stride-bytes);
                HIP_OK(hipEventRecord(a.outputs[j],a.tx.stream));
            }
        }else{
            for(int j=0;j<count;j++)a.tx.put(address(r,j),list[r][j],Resident::stride);
            HIP_OK(hipEventRecord(a.ready,a.tx.stream));
        }
    }
    void compute(int r,Card& d,ds::State* state){
        if(!jobs){
            if(reused){
                HIP_OK(hipEventRecord(lanes[r]->used,d.stream));
                lanes[r]->reuse=true;
            }
            return;
        }
        auto& a=*lanes[r];
        for(int j=0;j<(phased?count:1);j++){
            verify::Group g{};
            g.state=state;
            for(int i=0;i<jobs;i++)if(!phased || slot[i]==j){
                g.loc[g.count]=where[i];g.weights[g.count++]=address(r,slot[i]);
            }
            HIP_OK(hipStreamWaitEvent(d.stream,phased?a.inputs[j]:a.ready,0));
            verify::repeated(g,device_lut(d.hot.get()),3,d.stream,phased?a.outputs[j]:nullptr);
        }
        // Do not lend either slot to the next upload until every down
        // projection and all earlier resident readers have finished.
        HIP_OK(hipEventRecord(a.used,d.stream));
        a.reuse=true;
    }
};
}