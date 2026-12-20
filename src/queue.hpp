#pragma once
// Small independent ROCr submission test for the two local wave32 GPUs.
// Device code and argument descriptions come from the same HIP object.
#include "card.hpp"
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <fstream>
#include <map>
#include <atomic>
#include <immintrin.h>
namespace flash {
inline void check_hsa(hsa_status_t rc,int line){
    if(rc==HSA_STATUS_SUCCESS)return;
    const char* reason=nullptr;
    hsa_status_string(rc,&reason);
    throw std::runtime_error("ROCr line "+std::to_string(line)+" "+(reason?reason:std::to_string(rc)));
}
#define ROC_OK(x) ::flash::check_hsa((x),__LINE__)
struct AgentLookup {
    unsigned bdf;
    hsa_agent_t gpu{};
    hsa_region_t kernarg{};
    static hsa_status_t region(hsa_region_t r,void* arg){
        hsa_region_segment_t kind{};
        auto e=hsa_region_get_info(r,HSA_REGION_INFO_SEGMENT,&kind);
        if(e!=HSA_STATUS_SUCCESS || kind!=HSA_REGION_SEGMENT_GLOBAL)return e;
        uint32_t flags=0;
        e=hsa_region_get_info(r,HSA_REGION_INFO_GLOBAL_FLAGS,&flags);
        if(e==HSA_STATUS_SUCCESS && (flags&HSA_REGION_GLOBAL_FLAG_KERNARG) && (flags&HSA_REGION_GLOBAL_FLAG_FINE_GRAINED))
            static_cast<AgentLookup*>(arg)->kernarg=r;
        return e;
    }
    static hsa_status_t agent(hsa_agent_t a,void* arg){
        auto self=static_cast<AgentLookup*>(arg);
        hsa_device_type_t type{};
        auto rc=hsa_agent_get_info(a,HSA_AGENT_INFO_DEVICE,&type);
        if(rc!=HSA_STATUS_SUCCESS)return rc;
        if(type==HSA_DEVICE_TYPE_CPU && !self->kernarg.handle)return hsa_agent_iterate_regions(a,region,arg);
        if(type==HSA_DEVICE_TYPE_GPU){
            uint32_t id=0;
            rc=hsa_agent_get_info(a,static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID),&id);
            if(rc==HSA_STATUS_SUCCESS && id==self->bdf)self->gpu=a;
        }
        return rc;
    }
    explicit AgentLookup(int rank){
        hipDeviceProp_t device{};
        HIP_OK(hipGetDeviceProperties(&device,rank));
        require(device.pciDomainID==0 && device.warpSize==32 && std::string(device.gcnArchName).starts_with("gfx1201"),"queue test device");
        bdf=(device.pciBusID<<8)|(device.pciDeviceID<<3);
        ROC_OK(hsa_iterate_agents(agent,this));
        require(gpu.handle && kernarg.handle,"ROCr GPU or argument region missing");
    }
};
struct QueueKernel {
    enum Field {buffer,blocks,threads,dimensions,zero};
    struct Arg {unsigned offset,size,axis; Field type;};
    std::vector<Arg> args;
    unsigned bytes=0,lds=0;
    uint64_t object=0;
    void fill(u8* dst,void** values,dim3 grid,dim3 block,unsigned dims)const{
        unsigned i=0;
        const unsigned shape[2][3]={{grid.x,grid.y,grid.z},{block.x,block.y,block.z}};
        for(auto a:args){
            if(a.type==buffer)std::memcpy(dst+a.offset,values[i++],a.size);
            else{
                uint64_t v=a.type==dimensions?dims:a.type==zero?0:shape[a.type==threads][a.axis];
                std::memcpy(dst+a.offset,&v,a.size);
            }
        }
    }
};
struct DispatchQueue {
    using Packet=hsa_kernel_dispatch_packet_t;
    static constexpr unsigned limit=128,stride=1024;
    static_assert(sizeof(Packet)==64);
    AgentLookup agent;
    hsa_executable_t program{};
    hsa_code_object_reader_t reader{};
    hsa_queue_t* queue=nullptr;
    hsa_signal_t done{};
    hsa_signal_t ready[2*layers]{};
    unsigned bank=0;
    int fd=-1;
    void* storage=nullptr;
    std::map<std::string,QueueKernel> kernels;
    std::unordered_map<const void*,QueueKernel*> by_entry;
    Packet packets[limit]{};
    unsigned count=0;
    bool system=false,defer_notify=false;
    hipStream_t stream;
    explicit DispatchQueue(Card& card,const std::string& base):agent(card.card),stream(card.stream){
        card.sync();
        fd=open((base+".hsaco").c_str(),O_RDONLY|O_CLOEXEC);
        require(fd>=0,"device object");
        ROC_OK(hsa_code_object_reader_create_from_file(fd,&reader));
        hsa_profile_t profile{};
        ROC_OK(hsa_agent_get_info(agent.gpu,HSA_AGENT_INFO_PROFILE,&profile));
        ROC_OK(hsa_executable_create_alt(profile,HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,nullptr,&program));
        ROC_OK(hsa_executable_load_agent_code_object(program,agent.gpu,reader,nullptr,nullptr));
        ROC_OK(hsa_executable_freeze(program,nullptr));
        std::ifstream in(base+".args");
        std::string name,symbol;
        unsigned size,lds,n;
        while(in>>name>>symbol>>size>>lds>>n){
            auto& k=kernels[name];
            require(size<=stride && n<64 && !k.object,"kernel shape");
            k.bytes=size;k.lds=lds;
            for(unsigned j=0;j<n;j++){
                unsigned pos,width;
                std::string kind;
                require(bool(in>>pos>>width>>kind) && width && pos+width<=size,"launch argument");
                using K=QueueKernel;
                K::Field type=K::buffer;
                unsigned axis=0;
                if(kind.starts_with("hidden_")){
                    require(width<=8,"hidden width");
                    if(kind=="hidden_grid_dims")type=K::dimensions;
                    else{
                        axis=kind.back()-'x';require(axis<3,"axis");
                        if(kind.starts_with("hidden_block_count_"))type=K::blocks;
                        else if(kind.starts_with("hidden_group_size_"))type=K::threads;
                        else if(kind.starts_with("hidden_remainder_") || kind.starts_with("hidden_global_offset_"))type=K::zero;
                        else throw std::runtime_error("unsupported hidden argument "+kind);
                    }
                }else require(kind=="by_value" || kind=="global_buffer","unsupported argument");
                k.args.push_back({pos,width,axis,type});
            }
            hsa_executable_symbol_t entry{};
            ROC_OK(hsa_executable_get_symbol_by_name(program,symbol.c_str(),&agent.gpu,&entry));
            ROC_OK(hsa_executable_symbol_get_info(entry,HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,&k.object));
            unsigned size2=0,private_size=0;
            ROC_OK(hsa_executable_symbol_get_info(entry,HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,&size2));
            ROC_OK(hsa_executable_symbol_get_info(entry,HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,&private_size));
            require(size2>=size && size2<=stride && !private_size && k.object,"kernel ABI");
        }
        require(in.eof() && !kernels.empty(),"argument table");
        ROC_OK(hsa_memory_allocate(agent.kernarg,2*limit*stride,&storage));
        std::memset(storage,0,2*limit*stride);
        for(auto& signal:ready)ROC_OK(hsa_amd_signal_create(0,0,nullptr,HSA_AMD_SIGNAL_IPC,&signal));
        ROC_OK(hsa_amd_signal_create(0,0,nullptr,HSA_AMD_SIGNAL_IPC,&done));
        ROC_OK(hsa_queue_create(agent.gpu,256,HSA_QUEUE_TYPE_SINGLE,
            [](hsa_status_t rc,hsa_queue_t*,void*){
                fprintf(stderr,"FAIL asynchronous queue status %u\n",unsigned(rc));_exit(76);
            },nullptr,0,0,&queue));
        printf("queue rank=%d bdf=%x kernels=%zu\n",card.card,agent.bdf,kernels.size());
    }
    DispatchQueue(const DispatchQueue&)=delete;
    ~DispatchQueue(){
        if(queue)hsa_queue_destroy(queue);
        for(auto signal:ready)if(signal.handle)hsa_signal_destroy(signal);
        if(done.handle)hsa_signal_destroy(done);
        if(storage)hsa_memory_free(storage);
        if(program.handle)hsa_executable_destroy(program);
        if(reader.handle)hsa_code_object_reader_destroy(reader);
        if(fd>=0)close(fd);
    }
    void record(const void* fn,dim3 grid,dim3 block,void** args,size_t extra,hipStream_t s){
        if(s!=stream || count>=limit || extra)throw std::runtime_error("unexpected dispatch");
        auto& k=by_entry[fn];
        if(!k){
            auto name=hipKernelNameRefByPtr(fn,s);
            require(name,"missing kernel name");
            auto found=kernels.find(name);
            if(found==kernels.end())throw std::runtime_error("unknown kernel "+std::string(name));
            k=&found->second;
        }
        auto& p=packets[count];
        unsigned dims=grid.z*block.z>1?3:grid.y*block.y>1?2:1;
        p.setup=dims<<HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
        p.workgroup_size_x=block.x;p.workgroup_size_y=block.y;p.workgroup_size_z=block.z;
        p.grid_size_x=grid.x*block.x;p.grid_size_y=grid.y*block.y;p.grid_size_z=grid.z*block.z;
        p.group_segment_size=k->lds;
        p.kernel_object=k->object;
        p.kernarg_address=static_cast<u8*>(storage)+stride*(count+bank*limit);
        k->fill(static_cast<u8*>(p.kernarg_address),args,grid,block,dims);
        count++;
    }
    struct Prepared{
        std::vector<Packet> list;
        void* memory=nullptr;
        Prepared()=default;
        Prepared(const Prepared&)=delete;
        ~Prepared(){if(memory)hsa_memory_free(memory);}
    };
    void freeze(Prepared& prepared){
        require(!prepared.memory && count,"no new queue work to freeze");
        ROC_OK(hsa_memory_allocate(agent.kernarg,stride*count,&prepared.memory));
        std::memcpy(prepared.memory,storage,stride*count);
        prepared.list.assign(packets,packets+count);
        for(unsigned i=0;i<count;i++)
            prepared.list[i].kernarg_address=static_cast<u8*>(prepared.memory)+i*stride;
        count=0;
    }
    void flush(){
        if(!count)return;
        send(packets,count);
        count=0;
    }
    void replay(Prepared& prepared){
        if(prepared.list.empty())throw std::runtime_error("empty recording");
        send(prepared.list.data(),prepared.list.size());
    }
    // Publish consecutive subranges without reusing their arguments.
    // A nonzero marker designates the dispatch whose completion can
    // be observed by the CPU. Later kernels may continue independently.
    unsigned sent=0;
    bool armed=false;
    void rewind(){
        require(sent==count && !armed,"pending packet work");
        count=sent=0;
    }
    void publish(unsigned marker){
        require(count>sent && (!marker || (marker>sent && marker<=count && !armed)),"packet marker");
        push(packets+sent,count-sent,marker?marker-sent:0);
        sent=count;
    }
    void send(Packet* commands,unsigned count){
        push(commands,count,count);
        await();
    }
    void prepare_token(){
        require(!armed && sent==count,"unfinished previous token");
        for(auto signal:ready){
            require(hsa_signal_load_scacquire(signal)==0,"unfinished peer signal");
            hsa_signal_store_screlease(signal,1);
        }
        bank=0;
    }
    // Each queue decrements only its own signal. Both dependent
    // packets must see zero before either rank may read the other.
    // The slots are not reset until both final residuals have retired.
    void peer_step(DispatchQueue& peer,int step){
        require(count>sent && !armed && step>=0 && step<2*layers,"peer step");
        push(packets+sent,count-sent,count-sent,ready[step]);
        sent=count;
        hsa_barrier_and_packet_t packet{};
        static_assert(sizeof(packet)==sizeof(Packet));
        packet.dep_signal[0]=ready[step];
        packet.dep_signal[1]=peer.ready[step];
        uint32_t header=(HSA_PACKET_TYPE_BARRIER_AND<<HSA_PACKET_HEADER_TYPE)|
            (1u<<HSA_PACKET_HEADER_BARRIER)|
            (HSA_FENCE_SCOPE_SYSTEM<<HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)|
            (HSA_FENCE_SCOPE_SYSTEM<<HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
        auto index=hsa_queue_load_write_index_relaxed(queue);
        require(index-hsa_queue_load_read_index_scacquire(queue)<queue->size,"peer queue space");
        hsa_queue_store_write_index_relaxed(queue,index+1);
        auto* dst=(u8*)queue->base_address+(index%queue->size)*sizeof(Packet);
        std::memcpy(dst+4,(u8*)&packet+4,sizeof(packet)-4);
        __atomic_store_n(reinterpret_cast<uint32_t*>(dst),header,__ATOMIC_RELEASE);
        if(!defer_notify)hsa_signal_store_screlease(queue->doorbell_signal,index);
    }
    void push(Packet* commands,unsigned count,unsigned marker,hsa_signal_t peer_signal={}){
        auto index=hsa_queue_load_write_index_relaxed(queue);
        if(index+count-hsa_queue_load_read_index_scacquire(queue)>queue->size)throw std::runtime_error("packet capacity");
        if(marker && !peer_signal.handle){hsa_signal_store_screlease(done,1);armed=true;}
        auto slots=static_cast<Packet*>(queue->base_address);
        hsa_queue_store_write_index_relaxed(queue,index+count);
        for(unsigned i=0;i<count;i++){
            bool last=i+1==marker;
            auto& p=commands[i];
            p.completion_signal=last?(peer_signal.handle?peer_signal:done):hsa_signal_t{};
            auto& target=slots[(index+i)%queue->size];
            constexpr unsigned header=4;
            std::memcpy((u8*)&target+header,(u8*)&p+header,sizeof(p)-header);
            auto acq=system || !i?HSA_FENCE_SCOPE_SYSTEM:HSA_FENCE_SCOPE_AGENT;
            auto rel=system || last?HSA_FENCE_SCOPE_SYSTEM:HSA_FENCE_SCOPE_AGENT;
            uint16_t value=(HSA_PACKET_TYPE_KERNEL_DISPATCH<<HSA_PACKET_HEADER_TYPE)|
                (1u<<HSA_PACKET_HEADER_BARRIER)|(acq<<HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)|
                (rel<<HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
            __atomic_store_n(reinterpret_cast<uint32_t*>(&target),uint32_t(value)|(uint32_t(p.setup)<<16),__ATOMIC_RELEASE);
        }
        if(!defer_notify || !peer_signal.handle)
            hsa_signal_store_screlease(queue->doorbell_signal,index+count-1);
    }
    void await(){
        require(armed,"no active queue signal");
        auto t=std::chrono::steady_clock::now();
        for(;;){
            if(hsa_signal_load_scacquire(done)==0){armed=false;break;}
            for(int i=0;i<8;i++)_mm_pause();
            if(std::chrono::steady_clock::now()-t>std::chrono::seconds(3)){
                fprintf(stderr,"FAIL queue timeout count=%u\n",count);_exit(77);
            }
        }
    }
};
inline thread_local DispatchQueue* recording=nullptr;
struct Submission{
    DispatchQueue& q;
    explicit Submission(DispatchQueue& s):q(s){recording=&q;}
    ~Submission(){recording=nullptr;}
};
}
