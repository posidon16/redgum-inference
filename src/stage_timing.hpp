#pragma once
#include <array>
#include <chrono>
#include <cstdio>
#include <algorithm>

namespace flash {
// Durations are host intervals in microseconds. The GPU runs in
// parallel with CPU compute, so a drain interval cannot be added to
// a GPU event duration to estimate the total.
struct StageTiming {
    using Clock=std::chrono::steady_clock;
    struct Cell {
        long count=0;
        double wall=0,submit=0,issue=0,drain=0,copy=0,sync=0;
    };
    Cell bins[7]{};
    Clock::time_point start,submitted,queued,ready[2],copied[2];
    // From one host route publication to the next. Skip the first
    // layer of each position so head and request I/O are excluded.
    struct Gap{long n=0;double elapsed=0,host=0;};
    Gap gap[3][7]{};
    // Attribute a gap to its preceding expert step and following attention
    // layer. Stratify by position to distinguish growing attention cost.
    Gap by_layer[3][39][7]{};
    Gap row_wait[3][2]{};
    static int band(int position){return position<1024 ? 0 : position<8192 ? 1 : 2;}
    void input(int pos,int layer,Clock::time_point before){
        auto& x=row_wait[band(pos)][layer==14];
        x.n++;
        x.elapsed+=us(Clock::now())-us(before);
    }
    int last_count=0,level=0;
    double last_elapsed=0;
    void begin(int layer=0,int swaps=0,int pos=0){
        auto now=Clock::now();
        if(layer){
            auto& cell=gap[level][last_count];
            cell.n++;
            cell.elapsed+=us(now)-us(start);
            cell.host+=last_elapsed;
            auto& s=by_layer[band(pos)][layer-1][last_count];
            s.n++;s.elapsed+=us(now)-us(start);s.host+=last_elapsed;
        }
        start=now;
        level=swaps==0?0:swaps<=8?1:2;
    }
    void summary()const{
        for(int b=0;b<3;b++){
            for(int l=0;l<2;l++){
                auto& x=row_wait[b][l];
                if(x.n)printf("row_wait band=%d layer=%d n=%ld total_us=%.3f\n",
                              b,l?14:1,x.n,x.elapsed);
            }
            for(int l=0;l<39;l++)for(int i=0;i<7;i++){
                auto& x=by_layer[b][l][i];
                if(x.n)printf("layer_gap band=%d previous=%d cold=%d n=%ld host_us=%.3f total_us=%.3f\n",
                              b,l,i,x.n,x.host,x.elapsed);
            }
        }
        for(int b=0;b<3;b++)for(int i=0;i<7;i++){
            const auto& x=gap[b][i];
            if(x.n)printf("interval traffic=%d cold=%d n=%ld host_us=%.3f total_us=%.3f\n",
                b,i,x.n,x.host/x.n,x.elapsed/x.n);
        }
    }
    void dispatch(){submitted=Clock::now();}
    void issued(){queued=Clock::now();}
    void drained(int r){ready[r]=Clock::now();}
    void moved(int r){copied[r]=Clock::now();}
    static double us(Clock::time_point t){return std::chrono::duration<double,std::micro>(t.time_since_epoch()).count();}
    void end(int n){
        const auto done=Clock::now();
        Cell& x=bins[n];x.count++;
        last_count=n;
        last_elapsed=us(done)-us(start);
        x.wall+=last_elapsed;
        x.submit+=us(submitted)-us(start);
        x.issue+=us(queued)-us(submitted);
        auto drained=n?std::max(ready[0],ready[1]):queued;
        auto moved=n?std::max(copied[0],copied[1]):queued;
        x.drain+=us(drained)-us(queued);
        x.copy+=us(moved)-us(drained);
        x.sync+=us(done)-us(moved);
    }
    void dump(){
        for(int i=0;i<=6;i++){
            auto& x=bins[i];
            if(!x.count)continue;
            auto n=x.count;
            printf("timing cold=%d layers=%ld us=%.1f submit=%.1f issue=%.1f drain=%.1f copy=%.1f sync=%.1f\n",
                   i,n,x.wall/n,x.submit/n,x.issue/n,x.drain/n,x.copy/n,x.sync/n);
            x=Cell{};
        }
    }
};
}
