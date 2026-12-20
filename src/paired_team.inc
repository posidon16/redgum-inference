    // A packet holds one or two positions selecting the same physical expert.
    // The producer builds this table before publishing the regular team job.
    struct Packet {int a,b,base,units;};
    Packet packets[maximum];
    int pair_units=0,units=0,packet_count=0;
    void pair_inputs(){
        units=packet_count=0;
        if(!pair_units || count<2)return;
        bool used[maximum]{};
        for(int a=0;a<count;a++)if(!used[a]){
            int b=a+1;
            while(b<count && (used[b] || weights[b]!=weights[a]))b++;
            if(b<count)used[b]=true;
            int size=b<count?pair_units:4;
            packets[packet_count++]={a,b,units,size};
            units+=size;
        }
        if(packet_count==count)packet_count=0;
    }
    void paired(int id,u32 s){
        int groups=1+(layout&1),per=workers/groups,local=id%per,node=id/per;
        bool skew=weighted && per==7 && groups==2;
        auto split=[&](Packet q,int rows,int t){
            if(skew){
                int part=std::clamp(units*boundary[t]-q.base*700,0,q.units*700);
                return rows*part/(q.units*700);
            }
            int part=std::clamp(units*t-q.base*per,0,q.units*per);
            return rows*part/(q.units*per);
        };
        int m=mid/groups,h=hidden/groups;
        for(int i=0;i<packet_count;i++){
            auto q=packets[i];int a=q.a,b=q.b;
            int first=split(q,m,local)+node*m,end=split(q,m,local+1)+node*m;
            if(first>=end)continue;
            Input<hidden> x,y;x.set(input[a]);
            if(b==count){gates(a,x,first,end);continue;}
            y.set(input[b]);
            constexpr int stride=mx::Active::gate;
            for(int r=first;r<end;r++){
                auto z=twins::project(weights[a]+stride*r,x,y);
                inner[a].v[r]=z.a;inner[b].v[r]=z.b;
            }
            for(int r=first;r<end;r++){
                auto u=twins::project(weights[a]+mx::Active::matrix+stride*r,x,y);
                inner[a].v[r]=activate(inner[a].v[r],u.a,lut);
                inner[b].v[r]=activate(inner[b].v[r],u.b,lut);
            }
        }
        ready[id].value.store(s,std::memory_order_release);
        for(int i=0;i<packet_count;i++){
            auto q=packets[i];int a=q.a,b=q.b;
            int first=split(q,h,local)+node*h,end=split(q,h,local+1)+node*h;
            if(first>=end)continue;
            auto w=weights[a]+2*mx::Active::matrix;
            int bytes=std::min(down_kib*1024,(end-first)*mx::Active::down);
            for(int t=0;t<bytes;t+=64)_mm_prefetch((const char*)w+first*mx::Active::down+t,_MM_HINT_T1);
            int lo=q.base*per/units,hi=((q.base+q.units)*per+units-1)/units;
            if(skew){
                lo=0;hi=7;
                while(split(q,m,lo+1)==0)++lo;
                while(split(q,m,hi-1)==m)--hi;
            }
            for(int g=0;g<groups;g++)
                for(int t=lo;t<hi;t++)wait_for(ready[g*per+t],s);
            Input<mid> x,y;x.set(inner[a].v);
            auto* ya=result_at(a);
            if(b==count){down(w,x,ya,first,end);continue;}
            auto* yb=result_at(b);
            y.set(inner[b].v);
            for(int r=first;r<end;r++){
                auto v=twins::project(w+r*mx::Active::down,x,y);
                ya[r]=v.a;yb[r]=v.b;
            }
        }
        finished[id].value.store(s,std::memory_order_release);
    }
