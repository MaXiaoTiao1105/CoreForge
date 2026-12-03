import json
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(__file__).rsplit("/tests/", 1)[0])
from bench.workflow import role_context


class FakeResponses:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, responses):
        self.responses = responses


def request():
    return {
        "role": "Supervisor",
        "system": "role prompt",
        "output_schema": {"type": "object", "properties": {"ok": {"type": "boolean"}},
                          "required": ["ok"], "additionalProperties": False},
        "input": {"task": "GEMM_01"},
    }


class OpenAIProviderTests(unittest.TestCase):
    def test_permanent_http_errors_are_not_retried(self):
        for status, expected in ((400, False), (401, False), (404, False),
                                 (408, True), (429, True), (500, True)):
            error = RuntimeError('upstream rejected request')
            error.status_code = status
            provider = role_context.OpenAIResponses(client=FakeClient(FakeResponses(error=error)))
            with self.assertRaises(role_context.ProviderCallError) as raised:
                provider(request())
            self.assertEqual(raised.exception.retryable, expected)

    def test_responses_request_and_usage_are_normalized(self):
        response = SimpleNamespace(output_text='{"ok":true}', usage=SimpleNamespace(
            input_tokens=11, output_tokens=7, total_tokens=18), model="gpt5.6-sol", id="resp_1")
        fake = FakeResponses(response=response)
        provider = role_context.OpenAIResponses(client=FakeClient(fake),
                                                 model="gpt5.6-sol", reasoning_effort="high")
        result = provider(request())
        self.assertIsInstance(result, role_context.ProviderResult)
        self.assertEqual(result.output, '{"ok":true}')
        self.assertEqual(result.metadata["usage"], {"input_tokens": 11, "output_tokens": 7,
                                                      "total_tokens": 18})
        self.assertEqual(fake.kwargs["model"], "gpt5.6-sol")
        self.assertEqual(fake.kwargs["reasoning"], {"effort": "high"})
        self.assertEqual(fake.kwargs["instructions"], "role prompt")
        self.assertEqual(json.loads(fake.kwargs["input"]), {"task": "GEMM_01"})
        self.assertEqual(fake.kwargs["text"]["format"]["schema"], request()["output_schema"])

    def test_p3_selection_schema_has_no_micro_parameter_adapter(self):
        response=SimpleNamespace(output_text='{}',usage=None,model='fixture',id='test')
        fake=FakeResponses(response=response)
        provider=role_context.OpenAIResponses(client=FakeClient(fake))
        value=request()
        value.update(role='P3',output_schema=role_context.algorithm_routes.Selection.model_json_schema())
        provider(value)
        self.assertNotIn('parameters',fake.kwargs['text']['format']['schema']['properties'])
        self.assertEqual(fake.kwargs['instructions'],'role prompt')

    def test_provider_failure_is_explicit_and_does_not_expose_credentials(self):
        fake = FakeResponses(error=RuntimeError("upstream unavailable"))
        provider = role_context.OpenAIResponses(client=FakeClient(fake), api_key="secret")
        with self.assertRaisesRegex(role_context.ProviderCallError, "RuntimeError: upstream unavailable"):
            provider(request())

    def test_missing_output_text_is_rejected(self):
        response = SimpleNamespace(output_text="", output=[], usage=None)
        provider = role_context.OpenAIResponses(client=FakeClient(FakeResponses(response=response)))
        with self.assertRaises(role_context.ProviderCallError):
            provider(request())


if __name__ == "__main__":
    unittest.main()

class NestedPlanSchemaTests(unittest.TestCase):
    def test_planner_root_union_keeps_nested_basis_definitions(self):
        schema=role_context._responses_schema(role_context.PLANNER.json_schema())
        def visit(node):
            if isinstance(node,dict):
                if '$ref' in node:
                    name=node['$ref'].split('/')[-1]
                    self.assertIn(name,schema['$defs'])
                for value in node.values():visit(value)
            elif isinstance(node,list):
                for value in node:visit(value)
        visit(schema)
        self.assertIn('DecisionBasis',schema['$defs'])
