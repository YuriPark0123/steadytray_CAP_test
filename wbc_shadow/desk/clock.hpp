#include <ctime>
#include <cstdint>
// ctypes releases the GIL here so the policy thread can run during the wait.
// Python time.monotonic_ns() uses CLOCK_MONOTONIC on the Linux target.
extern "C" int desk_wait_until(int64_t deadline){
    for(;;){
        timespec now{};
        if(clock_gettime(CLOCK_MONOTONIC,&now)) return -1;
        const int64_t ns=now.tv_sec*1000000000LL+now.tv_nsec;
        if(deadline<=ns) return 0;
        if(deadline-ns>50000000LL) return -1;
    }
}
