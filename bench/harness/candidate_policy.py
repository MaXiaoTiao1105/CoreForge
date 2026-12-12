"""Handwritten candidate boundary; applies to candidate code, never the reference driver."""
import re

POLICY = {
    "required": "Implement all operator algorithms, packing, microkernels, reductions and vector math by hand.",
    "allowed": "Only the enumerated standard headers and external symbols, plus direct NEON/SVE intrinsics or handwritten assembly. Scalar math (including expf), memory allocation/copy and compiler optimization remain enabled within these limits.",
    "forbidden": "No BLAS/CBLAS, Eigen, oneDNN, Arm Compute Library, PyTorch/ATen, SLEEF/SVML or other external optimized operator/vector-math implementations. No dynamic loading, subprocesses or external source/header inclusion. PyTorch is Harness reference only.",
}

# Explicit standard headers and compiler intrinsic headers; no third-party or local files.
HEADERS = set("assert.h signal.h csignal ctype.h errno.h fenv.h float.h inttypes.h limits.h math.h stdalign.h stdbool.h stddef.h stdint.h stdlib.h string.h time.h algorithm array bitset cassert cctype cerrno cfenv cfloat cinttypes climits cmath complex cstddef cstdint cstdlib cstring exception initializer_list iterator limits memory new numeric stdexcept tuple type_traits utility vector arm_neon.h arm_sve.h arm_acle.h".split())
SYMBOLS = set("_ITM_deregisterTMCloneTable _ITM_registerTMCloneTable __gmon_start__ __cxa_finalize __cxa_atexit __stack_chk_fail __stack_chk_guard __dso_handle __errno_location __assert_fail __tls_get_addr _Unwind_Resume malloc calloc realloc free aligned_alloc posix_memalign memcpy memmove memset memcmp abort raise".split())
MATH = set("exp exp2 expm1 log log2 log10 log1p pow sqrt cbrt fabs fmax fmin fma floor ceil trunc round nearbyint rint ldexp scalbn frexp modf copysign nextafter hypot erf erfc sin cos tan asin acos atan atan2 sinh cosh tanh fmod remainder remquo".split())
SYMBOLS.update(name+suffix for name in MATH for suffix in ('','f','l'))
FORBIDDEN_CALLS = ('dlopen', 'dlmopen', 'dlsym', 'system', 'popen', 'execve', 'syscall')
CPP_RUNTIME_PREFIXES = ('_ZSt','_ZNSt','_ZNKSt','_ZNS','_ZNKS','__cxa_','_Znw','_Zna','_Zdl','_Zda')

# Look for explicit dependencies in role proposals. Library names in comparisons,
# exclusions, or names such as BLAS-style blocking do not establish a dependency.
_LIBRARY = (r"(?:cblas|openblas|blas|blis|onednn|dnnl|armpl|arm\s+compute\s+library|"
            r"eigen|sleef|svml|mkl|pytorch|aten)")
_LIBRARY_API = re.compile(r"\b(?:cblas_\w+|armpl_\w+|dnnl_\w+|sleef_\w+|(?:Eigen|dnnl|at|torch)::\w+)", re.I)
_LIBRARY_ACTION = re.compile(
    r"\b(?:call|us(?:e|ing)|invoke|link|depend|rely|delegate|offload|dispatch|wrap|integrate|"
    r"reuse|import|require)\w*\s+(?:(?:to|with|against|on|via|the|an?|external|optimized|"
    r"vendor|library)\s+)*[\x60\"']?(" + _LIBRARY + r")(?:\b|(?=_))(?![-_ ](?:style|like|inspired)\b)",
    re.I,
)
_LIBRARY_DELEGATION = re.compile(
    r"\b(?:delegate|offload|dispatch)\w*\s+[^.;,\n]{0,96}?\s+(?:to|via)\s+(" + _LIBRARY + r")\b",
    re.I,
)
_EXCLUDES_LIBRARY = re.compile(r"\b(?:no|not|never|without|avoid|avoidance|rather than|instead of)\b", re.I)


class ExternalLibraryPlanError(ValueError):
    """A role explicitly proposed an external implementation for the candidate."""


def check_plan_dependencies(route_id, *descriptions):
    route_name = route_id.replace("-", "_")
    dependency = re.match(
        r"(?:external_|call_|use_)?(" + _LIBRARY + r")(?=$|_(?!(?:style|like|inspired|free|compatible)(?:_|$)))",
        route_name, re.I,
    )
    if dependency:
        raise ExternalLibraryPlanError(f"Route depends on {dependency[1]}. Propose a handwritten implementation.")
    for description in descriptions:
        for clause in re.split(r"[.;,\n]+|\b(?:but|then)\b", description):
            action = _LIBRARY_ACTION.search(clause) or _LIBRARY_DELEGATION.search(clause)
            api = _LIBRARY_API.search(clause)
            match = action or api
            if not match or _EXCLUDES_LIBRARY.search(clause[:match.start()]):
                continue
            if re.search(r"\bas (?:the |a )?(?:reference|baseline)\b", clause[match.end():], re.I):
                continue
            if api and not action:
                before = clause[:api.start()].rstrip(" \x60")
                if re.search(r"\b(?:vs\.?|versus|compare(?:d)? (?:to|with|against)|against|from|over|"
                             r"faster than|than|beat|reference|baseline|replace|replacing|replacement for)\s*$", before, re.I):
                    continue
            name = action[1] if action else api[0]
            raise ExternalLibraryPlanError(f"Candidate plan depends on {name}. Use handwritten code and allowed intrinsics.")


def model_contract():
    """Publish the actual source/symbol gates to source-producing roles."""
    return {
        "implementation": dict(POLICY),
        "allowed_system_headers": sorted(HEADERS),
        "include_rule": "Only literal #include <header> from allowed_system_headers; no quoted/macro includes, include_next or import.",
        "forbidden_source_calls": list(FORBIDDEN_CALLS),
        "allowed_undefined_symbols": sorted(SYMBOLS),
        "allowed_cpp_runtime_symbol_prefixes": list(CPP_RUNTIME_PREFIXES),
        "symbol_rule": "After compilation every undefined symbol must match the list or a C++ runtime prefix. ELF @version suffixes are ignored. An allowed header does not allow every function it declares. This also applies to compiler-emitted calls.",
        "guidance": "strcmp, strncmp, strlen and strstr are not allowed external symbols. Use handwritten comparisons or allowed memcmp where appropriate. Do not call an external optimized operator/vector-math implementation through a permitted C++ runtime symbol.",
    }

def check_source(source):
    # Remove comments before inspecting directives. This is a source boundary check,
    # not a semantic proof that an implementation was authored independently.
    clean=re.sub(r'/\*.*?\*/|//[^\n]*','',source,flags=re.S)
    for directive,item in re.findall(r'^\s*#\s*(include|include_next|import)\s+([^\n]+)',clean,re.M):
        match=re.fullmatch(r'<([^>]+)>\s*',item)
        if directive != 'include' or not match or match[1] not in HEADERS:
            raise ValueError('handwritten candidate policy: external/unsupported include '+item[:160])
    if re.search(r'\b(?:' + '|'.join(map(re.escape, FORBIDDEN_CALLS)) + r')\s*\(',clean):
        raise ValueError('handwritten candidate policy: dynamic loading or external execution forbidden')

def check_symbols(stdout):
    for line in stdout.splitlines():
        if not line.strip():continue
        symbol=line.split()[-1].split('@',1)[0]
        # C++ standard-library runtime, allocator and exception support only.
        standard=symbol.startswith(CPP_RUNTIME_PREFIXES)
        if symbol not in SYMBOLS and not standard:
            raise ValueError('handwritten candidate policy: external symbol not allowed: '+symbol)
