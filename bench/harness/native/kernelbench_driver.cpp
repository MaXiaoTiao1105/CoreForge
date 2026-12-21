// Generic native full-forward timing: identical allocation/release/reset boundaries.
#include "kernelbench_abi.h"
#include "kernelbench_reference.h"
#include "perf_region.h"
#include <ATen/Parallel.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

using Kernel = decltype(&coreforge_kernel);
static double now() { timespec t{}; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static at::ScalarType dtype(int code) {
    if (code==0) return at::kFloat;
    if (code==1) return at::kLong;
    if (code==2) return at::kBool;
    throw std::runtime_error("invalid dtype");
}
struct Mapping {
    void* pointer = MAP_FAILED;
    size_t bytes;
    Mapping(const std::string& path, size_t size, bool writable) : bytes(size) {
        const int fd=open(path.c_str(),O_RDONLY);
        if (fd<0) throw std::runtime_error("cannot open tensor file");
        struct stat st{};
        if (fstat(fd,&st) || size_t(st.st_size)!=size) { close(fd); throw std::runtime_error("tensor file size mismatch"); }
        pointer=mmap(nullptr,size,PROT_READ|(writable?PROT_WRITE:0),MAP_PRIVATE,fd,0);
        close(fd);
        if (pointer==MAP_FAILED) throw std::runtime_error("cannot map tensor");
    }
    ~Mapping() { if(pointer!=MAP_FAILED) munmap(pointer,bytes); }
};
struct TensorSpec {
    std::string name,file;
    int code,flags;
    std::vector<int64_t> shape;
    size_t bytes;
};
static TensorSpec spec(std::istream& f) {
    TensorSpec s; int rank;
    if (!(f>>s.name>>s.code>>rank>>s.flags>>s.file) || rank<0 || rank>CF_KB_MAX_RANK) throw std::runtime_error("invalid tensor specification");
    s.bytes=(s.code==1?8:(s.code==0?4:1)); dtype(s.code);
    for(int i=0;i<rank;++i) {
        int64_t n; f>>n;
        if(!f || n<=0 || size_t(n)>std::numeric_limits<size_t>::max()/s.bytes) throw std::runtime_error("invalid tensor dimension");
        s.shape.push_back(n);s.bytes*=size_t(n);
    }
    return s;
}
static CFTensor descriptor(const TensorSpec& s, void* data) {
    CFTensor out{};out.name=s.name.c_str();out.data=data;out.dtype=s.code;out.ndim=s.shape.size();out.nbytes=s.bytes;out.flags=s.flags;
    int64_t stride=1;
    for(int i=int(s.shape.size())-1;i>=0;--i) { out.shape[i]=s.shape[i];out.strides[i]=stride;stride*=s.shape[i]; }
    return out;
}
static void save(const std::string& path,const at::Tensor& t) {
    if(!t.is_contiguous()) throw std::runtime_error("unexpected noncontiguous output");
    std::ofstream f(path,std::ios::binary);
    if(!f.write(static_cast<const char*>(t.const_data_ptr()),t.nbytes())) throw std::runtime_error("cannot write result");
}
int main(int argc,char** argv) {
    try {
        if(argc!=7&&argc!=8) throw std::runtime_error("expected side mode case output library target_seconds [threads]");
        const std::string side=argv[1],mode=argv[2],root=argv[3],outdir=argv[4];
        const double target=std::stod(argv[6]);
        const int threads=argc==8?std::stoi(argv[7]):1;
        if(threads<1) throw std::runtime_error("threads must be positive");
        if((side!="reference"&&side!="candidate")||(mode!="correct"&&mode!="probe"&&mode!="sample"&&mode!="profile")||!std::isfinite(target)||target<=0)
            throw std::runtime_error("invalid side/mode/target");
        at::set_num_threads(threads);at::set_num_interop_threads(1);c10::InferenceMode guard(true);
        std::ifstream manifest(root+"/native.txt"); std::string magic;manifest>>magic;
        size_t ni,ns,nv,na;manifest>>ni>>ns>>nv>>na;
        if(!manifest||magic!="CFKB1"||ni>16||ns>64||nv>256||na>32) throw std::runtime_error("invalid manifest header");
        std::vector<TensorSpec> in_specs,state_specs;
        for(size_t i=0;i<ni;++i) in_specs.push_back(spec(manifest));
        for(size_t i=0;i<ns;++i) state_specs.push_back(spec(manifest));
        const auto output_spec=spec(manifest);
        std::vector<std::string> names(nv),texts(nv);std::vector<CFScalar> scalars(nv);
        for(size_t i=0;i<nv;++i) {
            auto& v=scalars[i];manifest>>names[i]>>v.type>>v.i64>>v.f64>>texts[i];v.name=names[i].c_str();v.text=texts[i].c_str();
        }
        std::vector<kb::Argument> args(na);
        for(auto& a:args) manifest>>a.kind>>a.index>>a.value;
        if(!manifest) throw std::runtime_error("truncated manifest");
        std::vector<std::unique_ptr<Mapping>> mappings,initial;
        std::vector<at::Tensor> inputs,state;
        std::vector<CFTensor> in_desc,state_desc;
        auto options=at::TensorOptions().device(at::kCPU);
        for(const auto& s:in_specs) {
            mappings.push_back(std::make_unique<Mapping>(root+"/"+s.file,s.bytes,false));
            inputs.push_back(at::from_blob(mappings.back()->pointer,s.shape,options.dtype(dtype(s.code))));
            in_desc.push_back(descriptor(s,mappings.back()->pointer));
        }
        for(const auto& s:state_specs) {
            mappings.push_back(std::make_unique<Mapping>(root+"/"+s.file,s.bytes,s.flags==2));
            state.push_back(at::from_blob(mappings.back()->pointer,s.shape,options.dtype(dtype(s.code))));
            state_desc.push_back(descriptor(s,mappings.back()->pointer));
            initial.push_back(s.flags==2?std::make_unique<Mapping>(root+"/"+s.file,s.bytes,false):nullptr);
        }
        std::unique_ptr<kb::Reference> reference;
        void* library=nullptr; Kernel entry=nullptr;
        if(side=="reference") {
            reference=kb::load_reference(root+"/model.pt");
            for(size_t i=0;i<ns;++i) reference->bind(state_specs[i].name,state[i]);
        } else {
            library=dlopen(argv[5],RTLD_NOW|RTLD_LOCAL);
            if(!library) throw std::runtime_error(dlerror());
            entry=reinterpret_cast<Kernel>(dlsym(library,"coreforge_kernel"));
            if(!entry) throw std::runtime_error("missing coreforge_kernel symbol");
        }
        auto reset=[&] {for(size_t i=0;i<ns;++i) if(initial[i]) std::memcpy(state[i].mutable_data_ptr(),initial[i]->pointer,state_specs[i].bytes);};
        bool poison=false;
        auto call=[&]() -> at::Tensor {
            if(reference) return reference->forward(inputs,args);
            auto output=at::empty(output_spec.shape,options.dtype(dtype(output_spec.code)));
            if(poison) std::memset(output.mutable_data_ptr(),0xff,output.nbytes());
            const auto desc=descriptor(output_spec,output.mutable_data_ptr());
            const int rc=entry(in_desc.data(),ni,state_desc.data(),ns,&desc,1,scalars.data(),nv);
            if(rc) throw std::runtime_error("candidate return code="+std::to_string(rc));
            return output;
        };
        auto timed=[&] {reset();const double start=now();{auto value=call();}return now()-start;};
        auto profiled=[&] {reset();{auto value=call();}};
        if(mode!="correct") {
            if(mode=="profile") {
                profile_region(profiled);
            } else {
                timed(); // Warm the same full call on both sides before calibration.
                const double first=std::max(timed(),1e-12);
                int iterations=1;
                if(mode=="sample") {
                    iterations=static_cast<int>(std::clamp(std::ceil(target/first),1.,1000000.));
                    timed();timed();
                }
                double elapsed=0;
                for(int i=0;i<iterations;++i) elapsed+=timed();
                const double ns_per_iter=elapsed*1e9/iterations;
                if(!std::isfinite(ns_per_iter)||ns_per_iter<=0) throw std::runtime_error("invalid native timing");
                std::cout<<std::setprecision(17)<<"KB_SAMPLE ns="<<ns_per_iter<<" iters="<<iterations<<"\n";
            }
        }
        reset();poison=true;auto output=call();
        if(output.scalar_type()!=dtype(output_spec.code)||output.sizes().vec()!=output_spec.shape) throw std::runtime_error("reference output type/shape mismatch");
        save(outdir+"/output.bin",output);
        for(size_t i=0;i<ns;++i) save(outdir+"/state_"+std::to_string(i)+".bin",state[i]);
        int blas=-1;
        for(const char* name:{"openblas_get_num_threads","openblas_get_num_threads64_"}) {
            auto query=reinterpret_cast<int(*)()>(dlsym(RTLD_DEFAULT,name));if(query){blas=query();break;}
        }
        if(at::get_num_threads()!=threads||at::get_num_interop_threads()!=1||(blas!=-1&&blas!=threads)) throw std::runtime_error("runtime thread mismatch");
        std::cout<<"KB_RUNTIME threads="<<threads<<" interop=1 blas="<<blas<<" readonly=mmap_protected state_reset=outside_timing\n";
        if(library) dlclose(library);
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
    return 0;
}
