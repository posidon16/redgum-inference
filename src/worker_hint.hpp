#pragma once
#include <cstdint>
#include <linux/sched.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace flash {
// Match Linux struct sched_attr v1 without redeclaring libc sched_param.
// Hint the caller only. Do not change policy, priority or utilization max.
struct HintAttr {
    uint32_t size,policy;
    uint64_t flags;
    int32_t nice;
    uint32_t priority;
    uint64_t runtime,deadline,period;
    uint32_t low,high;
};
static_assert(sizeof(HintAttr)==56);

inline bool worker_hint(unsigned value){
    HintAttr before{},after{};
    if(value>1024 || syscall(SYS_sched_getattr,0,&before,sizeof(before),0u)!=0)return false;
    if(before.size<56 || value>before.high)return false;
    HintAttr request{};
    request.size=sizeof(request);
    request.low=value;
    request.flags=SCHED_FLAG_KEEP_ALL | SCHED_FLAG_UTIL_CLAMP_MIN;
    if(syscall(SYS_sched_setattr,0,&request,0u)!=0)return false;
    if(syscall(SYS_sched_getattr,0,&after,sizeof(after),0u)!=0)return false;
    return after.low==value && after.high==before.high && after.policy==before.policy &&
           after.priority==before.priority && after.nice==before.nice;
}
}
