#pragma once
#include "prompt.hpp"
#include "repeat_position.hpp"
namespace flash {
inline void verify_context(PromptRunner& batch,ResidentPrompt& source,int limit=32768){
    std::ifstream file(limit==32768?"build/fixtures/recall32k":"build/fixtures/recall256k");
    std::vector<int> prompt(limit-8);
    auto begin=std::chrono::steady_clock::now();
    for(int& id:prompt)require(bool(file>>id),"context fixture");
    auto& run=batch.run;
    int token=batch.forward(prompt,source);
    double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    printf("retrieval timing n=%zu sec=%.6f pp=%.3f\n",prompt.size(),elapsed,prompt.size()/elapsed);
    bool recall=token==13749;
    if(std::getenv("DS_ATTENTION"))repeat_position(run,source.data,token);
    printf("retrieval first=%d expected=13749\n",token);
    // Continue a fixed eight steps for the boundary check, even past EOS.
    // These steps are excluded from throughput and normal HTTP requests.
    for(int i=0;i<8;i++){
        token=run.step(token,source.data,true);
        printf("position=%zu next=%d\n",run.tokens.size(),token);
    }
    require(int(run.tokens.size())==limit,"context length");
    if(limit!=flash256::capacity){
        printf("context=%d continuation=PASS recall=%s\n",limit,recall?"PASS":"CHECK");
        run.tokens.clear();
        return;
    }
    bool rejected=false;
    try{run.step(1,source.data,false);}catch(const std::runtime_error&){rejected=true;}
    require(rejected && run.tokens.size()==flash256::capacity,"context guard");
    printf("context=%d boundary=PASS recall=%s\n",limit,recall?"PASS":"CHECK");
    run.tokens.clear();
}
}

