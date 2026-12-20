#pragma once
#include <span>
namespace flash {
struct TurnMarkers {
    static constexpr int end=1,user=128803;
    // After a predicted EOS, no further output can be accepted from
    // this proposal. Use at most one already-budgeted row for the role.
    static int shape(std::span<int> offered){
        int n=int(offered.size());
        for(int i=0;i<n;i++)if(offered[i]==end){
            if(i+1==n)return n;
            offered[i+1]=user;
            return i+2;
        }
        return n;
    }
    // Return a cache-only suffix length. Require greedy agreement at
    // every prior step, including the prediction of the stop token.
    static int extra(std::span<const int> offered,std::span<const int> top){
        int n=int(offered.size());
        if(int(top.size())!=n)return 0;
        for(int i=0;i<n;i++){
            if(offered[i]!=top[i])return 0;
            if(top[i]==end){
                if(i+1==n)return 1;
                return i+2==n && offered[i+1]==user?2:0;
            }
        }
        return 0;
    }
};
}

