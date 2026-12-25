import os
import unittest
from unittest.mock import patch

import httpx

from phoenix.llm import generate_response
from phoenix.safety.rate_limits import RateLimits


def gemini(reason="STOP"):
    return httpx.Response(200, json={
        "candidates": [{
            "finishReason": reason,
            "content": {"parts": [{"thought": True, "text": "private"}, {"text": "Draft"}]},
        }],
        "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 3},
    })


def groq(reason="stop"):
    return httpx.Response(200, json={
        "choices": [{"finish_reason": reason, "message": {"content": "Draft"}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
    })


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "PHOENIX_MODE": "development", "GEMINI_API_KEY": "test-google",
            "GROQ_API_KEY": "test-groq",
        }, clear=True))
        self.post = self.enterContext(patch("phoenix.llm.httpx.post"))

    def run_request(self, *responses, **options):
        self.post.reset_mock()
        self.post.side_effect = responses
        with patch("phoenix.llm.LIMITS", RateLimits()):
            result = generate_response("Instructions", "Question", **options)
        self.assertNotIn("test-google", str(result))
        self.assertNotIn("test-groq", str(result))
        if result["status"] != "success":
            self.assertIsNone(result["content"])
            self.assertTrue(result["error"])
        return result

    def test_gemini(self):
        result = self.run_request(gemini())
        self.assertEqual(result, {
            "status": "success", "provider": "gemini", "model": "gemini-3.5-flash-lite",
            "content": "Draft", "input_tokens": 12, "output_tokens": 3, "total_tokens": 15, "error": None,
        })
        request = self.post.call_args.kwargs
        self.assertEqual(request["headers"], {"x-goog-api-key": "test-google"})
        self.assertEqual(request["json"]["systemInstruction"]["parts"][0]["text"], "Instructions")
        self.assertFalse(request["follow_redirects"])

    def test_public_groq(self):
        os.environ["PHOENIX_MODE"] = "public"
        result = self.run_request(groq())
        self.assertEqual(result, {
            "status": "success", "provider": "groq", "model": "openai/gpt-oss-120b",
            "content": "Draft", "input_tokens": 12, "output_tokens": 3, "total_tokens": 15, "error": None,
        })
        request = self.post.call_args.kwargs
        self.assertEqual(request["headers"], {"Authorization": "Bearer test-groq"})
        self.assertFalse(request["json"]["include_reasoning"])
        self.assertEqual(request["json"]["messages"][1]["content"], "Question")

    def test_technical_fallback(self):
        for failure in (httpx.ReadTimeout("test-google"), httpx.ConnectError("test-google"),
                        httpx.Response(429), httpx.Response(500), httpx.Response(503)):
            with self.subTest(failure=failure):
                result = self.run_request(failure, groq())
                self.assertEqual(result["provider"], "groq")
                self.assertEqual(result["status"], "success")
                self.assertEqual(self.post.call_count, 2)

    def test_exhausted(self):
        result = self.run_request(httpx.Response(503), httpx.ReadTimeout("test-groq"))
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(self.post.call_count, 2)

    def test_public_never_uses_gemini(self):
        os.environ["PHOENIX_MODE"] = "public"
        result = self.run_request(httpx.Response(429))
        self.assertEqual(result["status"], "rate_limited")
        self.assertEqual(result["provider"], "groq")
        self.post.assert_called_once()

    def test_provider_restriction(self):
        result = self.run_request(httpx.Response(503), eligible=("gemini",))
        self.assertEqual(result["status"], "unavailable")
        self.post.assert_called_once()
        self.assertEqual(self.run_request(eligible=())["status"], "blocked")
        self.post.assert_not_called()

    def test_missing_key(self):
        del os.environ["GEMINI_API_KEY"]
        self.assertEqual(self.run_request()["status"], "configuration_error")
        self.post.assert_not_called()

    def test_invalid_mode(self):
        for mode in ("", "prod"):
            os.environ["PHOENIX_MODE"] = mode
            self.assertEqual(self.run_request()["status"], "configuration_error")
            self.post.assert_not_called()

    def test_blank_input(self):
        self.assertEqual(generate_response("Instructions", "  ")["status"], "invalid_request")
        self.post.assert_not_called()

    def test_rejected_request(self):
        for code in (400, 401, 403, 404):
            result = self.run_request(httpx.Response(code, text="test-google"))
            self.assertEqual(result["status"], "invalid_request" if code == 400 else "configuration_error")
            self.post.assert_called_once()

    def test_gemini_block(self):
        for response in (gemini("SAFETY"), httpx.Response(200, json={
            "promptFeedback": {"blockReason": "SAFETY"},
        })):
            self.assertEqual(self.run_request(response)["status"], "blocked")
            self.post.assert_called_once()

    def test_groq_block(self):
        result = self.run_request(groq("content_filter"), eligible=("groq",))
        self.assertEqual(result["status"], "blocked")

    def test_truncation(self):
        for provider, response in (("gemini", gemini("MAX_TOKENS")), ("groq", groq("length"))):
            result = self.run_request(response, eligible=(provider,))
            self.assertEqual(result["status"], "invalid_response")
            self.assertEqual(result["input_tokens"], 12)

    def test_malformed(self):
        for response in (httpx.Response(200, text="test-google"), httpx.Response(200, json={}),
                         httpx.Response(200, json={"candidates": []})):
            self.assertEqual(self.run_request(response)["status"], "invalid_response")
            self.post.assert_called_once()

    def test_optional_usage(self):
        data = groq().json()
        data.pop("usage")
        result = self.run_request(httpx.Response(200, json=data), eligible=("groq",))
        self.assertEqual(result["status"], "success")
        self.assertIsNone(result["output_tokens"])


if __name__ == "__main__":
    unittest.main()
