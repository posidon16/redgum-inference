#pragma once
#include "prompt.hpp"
namespace flash {
inline void test_transfers(PromptRunner& batch,ResidentPrompt& prompt){
    auto& source=prompt.data;
    auto& run=batch.run;
    source.transfers->commit();
    bool prior=source.active;
    source.active=false;
    std::ifstream fixture("build/fixtures/input4096");
    std::vector<int> tokens(4096);
    for(int& token:tokens)require(bool(fixture>>token),"4096 fixture");
    std::vector<float> expected(129280);
    int first=-1;
    for(int size:{0,4,4,0}){
        for(int r=0;r<2;r++){
            auto& upload=batch.part[r]->upload;
            if(size && !upload)upload=std::make_unique<Upload>(r,size);
            if(!size)upload.reset();
        }
        printf("transfer workers=%d\n",size);
        int top=batch.forward(tokens,prompt);
        if(first<0){
            first=top;
            for(int r=0;r<2;r++)std::copy_n(run.c[r]->logits,64640,expected.data()+r*64640);
        }
        require(first==top,"upload changed token");
        for(int r=0;r<2;r++)require(!memcmp(run.c[r]->logits,expected.data()+r*64640,64640*sizeof(float)),
            "upload changed score");
    }
    source.active=prior;
    printf("transfer PASS\n");
}
}
