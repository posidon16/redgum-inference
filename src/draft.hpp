#pragma once
#include "model.hpp"
#include <span>
#include <type_traits>

namespace flash::spark {
constexpr int stages=3, width=5, noise=128799, markov=256;
constexpr int count=128, picks=3, vocab=129280, window=128;
constexpr u64 routed_bytes=u64(stages)*count*6*matrix_bytes;

// Published draft file uses a separate encoding table. Never interpret the
// draft's BF16 id as Q6 or the draft's MXFP4 id as a target FP32 vector.
struct Layout {
    const Model& model;
    u64 f32=0,bf16=0;
    int tensors=0;
    const Weight& dense(const std::string& key,bool bf,int m,int n=0)const{
        auto& w=model.weight(key);
        require(w.encoding==unsigned(bf) && w.rank==(n?2u:1u) && w.count==1 &&
                w.expert==-1 && w.shape[0]==m && (!n || w.shape[1]==n) &&
                w.size==u64(m)*(n?n:1)*(bf?2:4) && model.bytes(w,0)==w.size,"invalid draft weight "+key);
        return w;
    }
    explicit Layout(const Model& m):model(m){
        require(m.is_draft(),"draft model required");
        auto check=[&](std::string key,bool bf,int r,int c=0){
            auto& w=dense(key,bf,r,c);
            (bf?bf16:f32)+=w.size;
            tensors++;
        };
        check("dspark.enc.output_norm.weight",false,hidden);
        check("dspark.output_norm.weight",false,hidden);
        check("dspark.fc.weight",true,hidden,3*hidden);
        for(int j:{1,2})check("dspark.markov_w"+std::to_string(j)+".weight",true,vocab,markov);
        for(int l=40;l<43;l++){
            auto p="blk."+std::to_string(l)+".";
            check(p+"attn_kv.weight",true,512,hidden);
            check(p+"attn_q_a.weight",true,1280,hidden);
            check(p+"attn_q_b.weight",true,32768,1280);
            check(p+"attn_kv_a_norm.weight",false,512);
            check(p+"attn_q_a_norm.weight",false,1280);
            check(p+"attn_sinks.weight",false,64);
            for(int j=0;j<8;j++)check(p+"attn_output_a.g"+std::to_string(j)+".weight",true,1024,4096);
            check(p+"attn_output_b.weight",true,hidden,8192);
            check(p+"ffn_gate_up_shexp.weight",true,4*mid,hidden);
            check(p+"ffn_down_shexp.weight",true,hidden,2*mid);
            check(p+"glm_router.correction",false,count);
            check(p+"glm_router.weight",false,count,hidden);
            for(auto s:{"attn","ffn"}){
                check(p+s+"_norm.weight",false,hidden);
                check(p+"hc_"+s+"_fn.weight",false,24,4*hidden);
                check(p+"hc_"+s+"_base.weight",false,24);
                check(p+"hc_"+s+"_scale.weight",false,3);
            }
            for(int e=0;e<count;e++)(void)m.expert_offset(l,e);
        }
        require(m.tensors()==size_t(tensors+2*stages*count),"unrecognized draft tensors");
    }
    template<class T>std::vector<T> read(const std::string& key,int r,int c=0)const{
        static_assert(std::is_same_v<T,float> || std::is_same_v<T,u16>);
        auto& w=dense(key,sizeof(T)==2,r,c);
        std::vector<T> values(w.size/sizeof(T));
        model.slice(w,0,0,values.data(),w.size);
        return values;
    }
};
}
