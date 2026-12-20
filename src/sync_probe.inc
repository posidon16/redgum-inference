// Test stream completion mechanisms with a full synchronization
// between experiments. No busy loop is used while the server is idle.
int sync_opt=0;
hipEvent_t completed{};
void init_completion(){
    select();Arena::sync();
    HIP_OK(hipEventCreateWithFlags(&completed,hipEventDisableTiming));
}
void sync()const{
    if(!sync_opt){Arena::sync();return;}
    select();HIP_OK(hipGetLastError());
    if(sync_opt==1 || sync_opt==2){
        HIP_OK(hipEventRecord(completed,stream));
        if(sync_opt==1){HIP_OK(hipEventSynchronize(completed));return;}
    }
    for(int i=0;i<8192;i++){
        auto status=sync_opt==2?hipEventQuery(completed):hipStreamQuery(stream);
        if(status==hipSuccess){(void)hipGetLastError();return;}
        if(status!=hipErrorNotReady)HIP_OK(status);
        _mm_pause();
    }
    (void)hipGetLastError();
    HIP_OK(hipStreamSynchronize(stream));
}
