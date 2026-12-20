// Compare all sample rows to the BF16 input and time random reads with the
// same row IDs. Only evict pages belonging to the sample and the two slices.
#include "engram_storage.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <thread>
#include <time.h>

using namespace flash;
namespace {
using Clock=std::chrono::steady_clock;
using Row=std::array<u16,256>;
constexpr u64 base=547713024;
u64 physical(){
    std::ifstream f("/proc/self/io");
    std::string name;
    u64 value;
    while(f>>name>>value)if(name=="read_bytes:")return value;
    throw std::runtime_error("read_bytes unavailable");
}
double cpu(){
    timespec t{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);
    return t.tv_sec+1e-9*t.tv_nsec;
}
}
int main(int argc,char**argv){
    require(argc==5,"Usage: engram_io FILE.rad SAMPLE.rge ROWS_PER_LAYER THREADS");
    int fd=open(argv[1],O_RDONLY|O_CLOEXEC);
    require(fd>=0 && !posix_fadvise(fd,0,0,POSIX_FADV_RANDOM),"open original");
    u64 n=std::stoull(argv[3]);
    int readers=std::stoi(argv[4]);
    require(n && n<=EngramStorage::layer1 && readers>0 && readers<=64,"dimensions");
    EngramStorage store;
    store.open_path(argv[2],n,n);
    auto offset=[n](u64 id){
        return base+512*(id<n?id:id-n+EngramStorage::layer1);
    };
    auto original=[&](u64 id,Row& row){
        if(pread(fd,row.data(),512,offset(id))!=512)throw std::runtime_error("BF16 read");
    };
    constexpr size_t chunk=2048;
    std::vector<Row> rows(chunk);
    for(u64 i=0;i<2*n;){
        size_t take=std::min<u64>(chunk,(i<n?n:2*n)-i);
        require(pread(fd,rows.data(),take*512,offset(i))==ssize_t(take*512),"reference");
        for(size_t j=0;j<take;j++){
            Row row;
            store.read_row(i+j,row.data());
            if(row!=rows[j])throw std::runtime_error("mismatch at "+std::to_string(i+j));
        }
        i+=take;
    }
    std::printf("Exact BF16 match for %llu rows in %s\n",(unsigned long long)(2*n),argv[2]);
    // 4096 tokens x 48 heads. Split requests statically to avoid a shared counter.
    const size_t count=4096*48;
    std::vector<u32> ids(count);
    std::mt19937 rng(1214);
    for(auto& id:ids)id=rng()%(2*n);
    u64 expected=0;
    for(bool native:{false,true}){
        if(native)store.release_cache();
        else for(auto id:{u64(0),n})require(!posix_fadvise(fd,offset(id),n*512,POSIX_FADV_DONTNEED),"eviction");
        for(bool warm:{false,true}){
            std::vector<u64> sums(readers);
            std::vector<double> latency(count);
            std::vector<std::thread> threads;
            u64 before=physical();
            auto c=cpu();
            auto start=Clock::now();
            for(int j=0;j<readers;j++)threads.emplace_back([&,j]{
                Row row;
                u64 sum=0;
                for(size_t i=count*j/readers;i<count*(j+1)/readers;i++){
                    auto t=Clock::now();
                    if(native)store.read_row(ids[i],row.data());
                    else original(ids[i],row);
                    latency[i]=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
                    sum+=row[i%256];
                }
                sums[j]=sum;
            });
            for(auto& t:threads)t.join();
            double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
            c=cpu()-c;
            auto bytes=physical()-before;
            u64 sum=0;
            for(auto s:sums)sum+=s;
            if(!native && !warm)expected=sum;
            require(sum==expected,"random read mismatch");
            std::sort(latency.begin(),latency.end());
            std::printf("%s %s threads=%d rows/s=%.0f median_us=%.3f p95_us=%.3f cpu_us/row=%.3f read_MiB=%.2f\n",
                native?"MXFP8":"BF16",warm?"warm":"cold",readers,count/elapsed,latency[count/2],
                latency[95*count/100],c*1e6/count,double(bytes)/(1<<20));
            std::fflush(stdout);
        }
    }
    close(fd);
}
