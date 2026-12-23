"""Offline checks for the demo. Run with python -m unittest discover -s tests."""

import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

import api_messages as api
import llm_config
import spatial_tools as tools


class DirectionTests(unittest.TestCase):
    def tearDown(self):
        tools.reset_state()

    def test_quadrants(self):
        # Figure 11's axes and option order, using synthetic positions.
        tools.set_egocentric_view([0, 0, 0], [0, 1, 0])
        for xy, front, side, angle in [
            ([-1, 1], "front", "left", -45),
            ([1, -1], "back", "right", 135),
            ([-1, -1], "back", "left", -135),
            ([1, 1], "front", "right", 45),
        ]:
            with self.subTest(xy=xy):
                d = tools.relative_direction({"position": xy})
                self.assertEqual((d["front_or_back"], d["left_or_right"], d["angle"]),
                                 (front, side, angle))

    def test_turns_keep_world_up(self):
        for turn, side in [("left", "right"), ("right", "left"), ("back", "center")]:
            with self.subTest(turn=turn):
                tools.set_egocentric_view([0, 0, 1], [0, 3, 2])
                tools.turn(turn)
                d = tools.relative_direction({"position": [0, 1, 2]})
                self.assertEqual(d["left_or_right"], side)
                self.assertEqual(d["up_or_down"], "up")
                if turn == "back":
                    self.assertEqual(d["front_or_back"], "back")

    def test_bev_and_world_agree_after_translation_and_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mirror.json"
            path.write_text(json.dumps({"instances": [
                {"label": "target", "instance_id": 1, "centroid": [12, 19, 3]}
            ]}))
            tools.load_spatial_mirror(str(path))
        tools.set_egocentric_view([10, 20, 1], [1, 0, 0])
        projected = tools.look_top_down()["entities"][0]
        self.assertEqual(projected["position"], [1, 2])
        self.assertEqual(tools.relative_direction(projected), tools.relative_direction("target"))
        tools.turn("right")
        self.assertEqual(tools.relative_direction(projected), tools.relative_direction("target"))


class PointTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "frame.jpg"
        self.client = Mock()

    def infer(self, response):
        create = self.client.chat.completions.create
        create.return_value.choices = [Mock(message=Mock(content=response))]
        return api.infer_point_for_missing_label(self.client, "vlm", self.path, "target")

    def test_pixel_conversion_on_bundled_frame(self):
        archive = Path(__file__).resolve().parents[1] / "raw_frames/raw_frames.zip"
        with zipfile.ZipFile(archive) as frames:
            self.path.write_bytes(frames.read("raw_frames/0000.jpg"))
        args = {"hint2d": {"type": "point", "value": [500, 500]}}
        for payload in [args, json.dumps(args)]:
            response = {"tool_calls": [{"function": {"arguments": payload}}]}
            self.assertEqual(self.infer(json.dumps(response)), [320, 240])
        self.assertEqual(self.infer("```json\n[1000, 1000]\n```"), [639, 479])
        self.assertEqual(self.infer("[0, 0]"), [0, 0])

    def test_sam3_resizes_pixels_to_the_model_resolution(self):
        from transformers import Sam3ImageProcessor, Sam3TrackerProcessor

        Image.new("RGB", (640, 480)).save(self.path)
        point = self.infer("[500, 500]")
        processor = Sam3TrackerProcessor(image_processor=Sam3ImageProcessor())
        with Image.open(self.path) as frame:
            inputs = processor(images=frame, input_points=[[[point]]],
                               input_labels=[[[1]]], return_tensors="pt")
        height, width = inputs["pixel_values"].shape[-2:]
        x, y = inputs["input_points"].flatten().tolist()
        self.assertAlmostEqual(x, width / 2, places=3)
        self.assertAlmostEqual(y, height / 2, places=3)

    def test_axes_use_the_actual_frame_dimensions(self):
        Image.new("RGB", (200, 400)).save(self.path)
        self.assertEqual(self.infer("[250, 750]"), [50, 300])

    def test_tag_identifies_candidate_independently_of_call_id(self):
        Image.new("RGB", (100, 100)).save(self.path)
        candidates = [{"instance_id": 1}, {"instance_id": 4}]
        for tag, expected in [("4", 4), (1, 1), ("7", None), (None, None)]:
            with self.subTest(tag=tag):
                args = {"instance_id": 1, "hint2d": {"type": "tag", "value": tag}}
                text = json.dumps({"tool_calls": [{"function": {"arguments": args}}]})
                self.client.chat.completions.create.return_value.choices = [Mock(message=Mock(content=text))]
                result = api.judge_best_instance(self.client, "vlm", "test", [self.path], candidates)
                self.assertEqual(result and result["keep_instance_id"], expected)

    def test_no_fabricated_points(self):
        Image.new("RGB", (100, 100)).save(self.path)
        for response in [None, "{}", '{"tool_calls":[]}', "bad", "[true,0]", "[-1,1]",
                         "[5,1001]", "[NaN,0]", "[1]", '["1",2]']:
            with self.subTest(response=response):
                self.assertIsNone(self.infer(response))


class PromptTests(unittest.TestCase):
    @patch("api_messages.get_llm_client")
    def test_guidance_is_opt_in(self, factory):
        create = factory.return_value.chat.completions.create
        create.return_value.choices = [Mock(message=Mock(content="<code>plan</code>"))]
        for hint in [None, "face the desk"]:
            api.generate_pseudocode({"question": "Where?", "options": None}, [], "", category_hint=hint)
            prompt = create.call_args.kwargs["messages"][1]["content"]
            self.assertNotIn("stove", prompt)
            self.assertNotIn("get_relative_direction", prompt)
            self.assertEqual("face the desk" in prompt, hint is not None)

    def test_printed_placeholder_is_not_a_prediction(self):
        self.assertIsNone(api._extract_pred_from_stdout("Pred: {ans}"))
        self.assertEqual(api._extract_pred_from_stdout("Pred: B"), "B")

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-only", "LLM_CHAT_MODEL": "chat-model"}, clear=True)
    @patch("llm_config.OpenAI")
    def test_cloud_endpoint_and_model_are_not_overridden(self, factory):
        with patch.object(llm_config, "_config", None):
            create = factory.return_value.chat.completions.create
            create.return_value.choices = [Mock(message=Mock(content="<code>plan</code>"))]
            api.generate_pseudocode({"question": "Where?"}, [], "")
            self.assertEqual(factory.call_args.kwargs["base_url"], "https://api.openai.com/v1")
            self.assertEqual(create.call_args.kwargs["model"], "chat-model")
            self.assertIsNone(create.call_args.kwargs["extra_body"])

    @patch.dict(os.environ, {"LLM_MODE": "local", "VLLM_SERVE_PORT": "8123"}, clear=True)
    @patch("llm_config.OpenAI")
    def test_local_mode_uses_the_launcher_port(self, factory):
        with patch.object(llm_config, "_config", None):
            factory.return_value.chat.completions.create.return_value.choices = [
                Mock(message=Mock(content="<code>plan</code>"))
            ]
            api.generate_pseudocode({"question": "Where?"}, [], "")
            self.assertEqual(factory.call_args.kwargs["base_url"], "http://127.0.0.1:8123/v1")
            self.assertEqual(factory.call_args.kwargs["api_key"], "dummy")


if __name__ == "__main__":
    unittest.main()
