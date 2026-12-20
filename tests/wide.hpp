#pragma once
#include "prompt.hpp"
namespace flash {
// Compare a real benchmark request from a frozen placement. The second
// call must recalculate all input rows, including the Engram lookups.
inline void compare_wide(PromptRunner& batch,ResidentPrompt& prompt){
    auto& source=prompt.data;
    auto& run=batch.run;
    source.transfers->commit();
    bool prior=source.active;
    source.active=false;
    std::ifstream fixture("build/fixtures/input8192");
    std::vector<int> tokens(8192);
    for(int& token:tokens)require(bool(fixture>>token),"8192 fixture");
    std::vector<float> expected(129280);
    int first=-1;
    require(batch.capacity==16384 && batch.part[0]->arena,"wide test setup");
    for(int n:{6144,16384,16384,6144}){
        batch.capacity=n;
        printf("wide capacity=%d\n",n);
        int top=batch.forward(tokens,prompt);
        if(first<0){
            first=top;
            for(int r=0;r<2;r++)std::copy_n(run.c[r]->logits,64640,expected.data()+r*64640);
        }
        require(first==top,"wide batch changed token");
        for(int r=0;r<2;r++)require(!memcmp(run.c[r]->logits,expected.data()+r*64640,64640*sizeof(float)),
            "wide batch changed logits");
    }
    batch.capacity=16384;
    source.active=prior;
    printf("wide PASS\n");
}
}
