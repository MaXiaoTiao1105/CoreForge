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
CPP_RUNTIME_PREFIXES = ('_ZSt','_ZNSt','_ZNKSt','_ZNS','_ZNKS','__cxa_','__gxx_personality_','_Znw','_Zna','_Zdl','_Zda')

# Look for explicit dependencies in role proposals. Library names in comparisons,
# exclusions, or names such as BLAS-style blocking do not establish a dependency.
_LIBRARY = (r"(?:cblas|openblas|blas|blis|onednn|dnnl|armpl|arm\s+compute\s+library|"
            r"arm[- ]performance[- ]library|eigen|sleef|svml|mkl|pytorch|aten)")
_LIBRARY_QUALIFIER = r"(?:style|like|inspired|free|compatible)"
_LIBRARY_NAME = _LIBRARY + r"(?=\b|_)(?![-_ ]" + _LIBRARY_QUALIFIER + r"(?:\b|_))"
_LIBRARY_IDENTIFIER = re.compile(
    r"(?:^|_)(arm_compute_library|arm_performance_library|" + _LIBRARY + r")(?=$|_)", re.I)
_LIBRARY_API = re.compile(r"\b(?:cblas_\w+|armpl_\w+|dnnl_\w+|sleef_\w+|(?:Eigen|dnnl|at|torch)::\w+)", re.I)
_ACTION = (r"(?:call|us(?:e|ing)|invok|link|depend|rely|reli|delegat|offload|dispatch|wrap|integrat|"
           r"re-?us|import|requir)\w*")
_LIBRARY_ACTION = re.compile(
    r"(?<![\w-])" + _ACTION + r"\s+(?:(?:[\w'-]+)\s+)*?[\x60\"']?(" + _LIBRARY_NAME + r")",
    re.I,
)
_BACKEND = re.compile(
    r"\b(?:" + _LIBRARY_NAME + r"(?:\s*/\s*" + _LIBRARY_NAME + r")*\s+"
    r"(?:\w*gemm\s+)?(?:call|backend|implementation)|"
    r"vendor(?:\s+[\w-]+)*?\s+\w*gemm\s+(?:backend|implementation))\b",
    re.I,
)
_REFERENCE_SUBJECT = r"\b(?:PyTorch(?:\s+(?:CPU|reference|baseline))*|(?:reference|baseline)(?:\s+backend)?)"
_REFERENCE_ACTION = re.compile(
    _REFERENCE_SUBJECT + r"\s+(?:(?:may|might|can|could|does|do|will|would|already|also|often|\w+ly)\s+)*"
    + _ACTION + r"\b", re.I,
)
_EXCLUDES_LIBRARY = re.compile(r"\b(?:no|not|never|without|avoid|avoidance|rather than|instead of)\b", re.I)
_COMPARISON = re.compile(
    r"\b(?:vs|versus|compar(?:e|ed|ing)|outperform|beat|exceed\w*|surpass\w*|match\w*|faster than|"
    r"like|similar to|same style as)\b", re.I,
)
_REFERENCE_OBJECT = re.compile(
    r"\b(against|from|over|than|reference|baseline|replace|replacing|replacement for)"
    r"\s*[\x60\"']?$", re.I)
_CLAUSE_BREAK = re.compile(
    r"[.;,\n]+|(?<!:):(?!:)|\b(?:but|then|while|whereas)\b|\band\s+(?=" + _ACTION + r"\b)", re.I)


class ExternalLibraryPlanError(ValueError):
    """A role explicitly proposed an external implementation for the candidate."""


def check_plan_dependencies(route_id, *descriptions, family=None):
    for identifier in (route_id, family):
        if not identifier:
            continue
        name = identifier.replace("-", "_")
        for dependency in _LIBRARY_IDENTIFIER.finditer(name):
            suffix = name[dependency.end():]
            if not re.match(r"_" + _LIBRARY_QUALIFIER + r"(?:_|$)", suffix, re.I):
                raise ExternalLibraryPlanError(
                    f"Route depends on {dependency[1]}. Propose a handwritten implementation.")
    for description in descriptions:
        for clause in _CLAUSE_BREAK.split(description):
            reference = _REFERENCE_ACTION.search(clause)
            for action in _LIBRARY_ACTION.finditer(clause):
                before = clause[:action.start(1)]
                if reference and reference.start() <= action.start() < reference.end():
                    continue
                if _EXCLUDES_LIBRARY.search(before) or _COMPARISON.search(before):
                    continue
                reference_object = _REFERENCE_OBJECT.search(before)
                # Dependency verbs can also import an implementation "from" a library.
                if reference_object and reference_object[1].lower() in {"against", "over", "than"}:
                    continue
                if re.match(r"[^\s]*\s+as (?:the |a )?(?:reference|baseline)\b",
                            clause[action.end():], re.I):
                    continue
                raise ExternalLibraryPlanError(
                    f"Candidate plan depends on {action[1]}. Use handwritten code and allowed intrinsics.")

            for pattern in (_LIBRARY_API, _BACKEND):
                for match in pattern.finditer(clause):
                    before = clause[:match.start()]
                    if reference and reference.end() <= match.start():
                        continue
                    if _EXCLUDES_LIBRARY.search(before) or _COMPARISON.search(before):
                        continue
                    if _REFERENCE_OBJECT.search(before):
                        continue
                    if re.match(r"\s+as (?:the |a )?(?:reference|baseline)\b", clause[match.end():], re.I):
                        continue
                    raise ExternalLibraryPlanError(
                        f"Candidate plan depends on {match[0]}. Use handwritten code and allowed intrinsics.")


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
        "aarch64_compiler_quirks": [
            "Keep sizeless SVE types (e.g. svfloat32_t, svbool_t) in standalone variables, never in arrays, structs or std::vector.",
            "On AArch64 GCC 10.3.1, materialize svcntb/h/w/d() via a volatile size_t before integer division or overflow checks (e.g. volatile size_t vl_raw = svcntw(); size_t vl = vl_raw;) and avoid __builtin_mul_overflow on SVE-derived sizes to prevent an ICE.",
        ],
    }

def check_source(source, *, allow_openmp=False):
    # Remove comments before inspecting directives. This is a source boundary check,
    # not a semantic proof that an implementation was authored independently.
    clean=re.sub(r'/\*.*?\*/|//[^\n]*','',source,flags=re.S)
    for directive,item in re.findall(r'^\s*#\s*(include|include_next|import)\s+([^\n]+)',clean,re.M):
        match=re.fullmatch(r'<([^>]+)>\s*',item)
        allowed_header = match and (match[1] in HEADERS or (allow_openmp and match[1] == 'omp.h'))
        if directive != 'include' or not allowed_header:
            raise ValueError('handwritten candidate policy: external/unsupported include '+item[:160])
    if re.search(r'\b(?:' + '|'.join(map(re.escape, FORBIDDEN_CALLS)) + r')\s*\(',clean):
        raise ValueError('handwritten candidate policy: dynamic loading or external execution forbidden')

def check_symbols(stdout, *, allow_openmp=False):
    """Reject unexpected undefined symbols, optionally allowing GCC OpenMP runtime."""
    for line in stdout.splitlines():
        if not line.strip():continue
        symbol=line.split()[-1].split('@',1)[0]
        # C++ standard-library runtime, allocator and exception support only.
        standard=symbol.startswith(CPP_RUNTIME_PREFIXES)
        openmp = allow_openmp and (symbol.startswith('GOMP_') or symbol.startswith('omp_'))
        if symbol not in SYMBOLS and not standard and not openmp:
            raise ValueError('handwritten candidate policy: external symbol not allowed: '+symbol)
