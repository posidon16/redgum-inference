#pragma once
#include <algorithm>
#include <span>
namespace flash {
// Propose only from this request. Compare the suffix ending in the newly
// emitted token against prior occurrences, newest first for equal lengths.
// No ring access, prompt files, tokenizer or cross-request state.
inline int suffix(std::span<const int> history,int current,std::span<int> out,int minimum=7){
    int n=int(history.size()),longest=minimum-1,at=-1;
    if(minimum<1 || minimum>15 || n<minimum || out.size()<2)return 0;
    for(int j=n-1;j>=longest && j>=0;--j){
        if(history[j]!=current)continue;
        int len=1;
        while(len<15 && len<=j && history[j-len]==history[n-len])++len;
        if(len>longest){
            longest=len;at=j+1;
            if(len==15)break;
        }
    }
    if(at<0)return 0;
    // If the historic occurrence overlaps the current suffix, the newly
    // emitted token is the last available source. Never read beyond it.
    int avail=std::min(int(out.size()),n+1-at);
    int take=avail>=5 ? 5 : avail>=4 ? 4 : avail>=2 ? 2 : 0;
    for(int i=0;i<take;i++){
        int v=at+i==n ? current : history[at+i];
        if(v==1)return i>=4?4:i>=2?2:0;
        out[i]=v;
    }
    return take;
}
}
