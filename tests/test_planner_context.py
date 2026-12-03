"""Entry-local context and external task contract regression tests."""
import sys
from pathlib import Path
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.workflow import role_context as roles

class PlannerContextTests(unittest.TestCase):
    def test_naive_computation_and_store(self):
        source = (ROOT/'tests/fixtures/candidates/gemm_naive.c').read_text()
        for role in ('P1', 'P2'):
            view = roles.code_view(source, role)
            local = roles.dumps(view['local_context'])
            self.assertEqual(view['status'], 'parsed')
            for fragment in ('float acc = 0.0f', 'acc +=', '] = acc;'):
                self.assertIn(fragment, local)
            self.assertNotIn(source, roles.dumps(view))

    def test_helpers_macros_globals_pointers_workspace(self):
        source = """#include <arm_sve.h>
#define WIDTH 4
#define UPDATE(a,b,c) svmla_f32_x(a,b,c,c)
static const int alignment = 64;
static void unused(void) { int irrelevant = 123; }
static void micro(float *p) { svbool_t pg=svptrue_b32();
  svfloat32_t v=svld1(pg,p); v=UPDATE(pg,v,v); svst1(pg,p,v); }
void gemm_f32(const float*A,const float*B,float*C,int M,int N,int K) {
 float *workspace=aligned_alloc(alignment, WIDTH*sizeof(float));
 for(int i=0;i<WIDTH;i++) workspace[i]=A[i];
 micro(workspace); C[0]=workspace[0]; free(workspace); }
"""
        for role in ('P1','P2'):
            view=roles.code_view(source,role); local=roles.dumps(view['local_context'])
            for fragment in ('svld1', 'svst1', '#define WIDTH', '#define UPDATE', 'alignment = 64', 'free(workspace)', 'workspace[i]=A[i]'):
                self.assertIn(fragment,local)
            self.assertNotIn('irrelevant',local)
            self.assertEqual(view['internal_layout'].split(';')[0], 'unknown')
            self.assertIn('aligned_alloc',view['calls_without_local_definition'])

    def test_conditional_macro_definitions_remain_traceable(self):
        source = '#if MODE\n#define WIDTH 4\n#else\n#define WIDTH 8\n#endif\nvoid gemm_f32(float*C){C[0]=WIDTH;}'
        view = roles.code_view(source, 'P1')
        local = roles.dumps(view['local_context'])
        self.assertIn('#define WIDTH 4', local)
        self.assertIn('#define WIDTH 8', local)
        self.assertTrue(view['conditional_context'])

    def test_parse_degradation_preserves_recovered_functions(self):
        source='#define STEP(x) x += 1\nvoid gemm_f32(float*C) { STEP(C[0]); @@@ C[1]=2; }'
        view=roles.code_view(source,'P1')
        self.assertEqual(view['status'],'partial')
        self.assertTrue(view['missing'])
        self.assertIn('C[1]=2',roles.dumps(view['local_context']))
        self.assertEqual(roles.code_view('this is not C','P1')['status'],'unknown')

    def test_tensor_shapes_strides_all_tasks(self):
        for path in sorted((ROOT/'tasks').glob('*.py')):
            if not (path.stem.startswith('GEMM_') or path.stem.startswith('SOFTMAX_')): continue
            task=roles.round_loop.accept.harness.load_task(path)
            buffers=roles.task_view(task)['buffers']
            for variant in task.VARIANTS:
                if path.stem.startswith('GEMM_'):
                    dims={'A':[variant['M'],variant['K']], 'B':[variant['K'],variant['N']], 'C':[variant['M'],variant['N']]}
                else: dims={n:[variant['rows'],variant['cols']] for n in ('X','Y')}
                for name,shape in dims.items():
                    row=buffers[name]; actual=row['workloads'][variant['label']]
                    self.assertEqual(actual, {'shape':shape,'stride':[shape[1],1]})
                    self.assertEqual(row['stride_unit'],'elements')
                    self.assertFalse(row['broadcast']); self.assertFalse(row['transpose'])
                    self.assertEqual(row['access'],'write' if name in ('C','Y') else 'read')

if __name__ == '__main__': unittest.main()
