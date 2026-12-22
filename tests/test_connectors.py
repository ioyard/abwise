import unittest

from abwise.connectors import build_duration_request_from_dict, build_payload_from_rows


class ConnectorTests(unittest.TestCase):
    def test_aggregated_revenue_without_squares_is_rejected(self):
        rows = [
            {"variant": "control", "visitors": "1000", "revenue": "5000.50"},
            {"variant": "v1", "visitors": "1000", "revenue": "5400.00"},
        ]
        with self.assertRaisesRegex(ValueError, "revenue_sum_squares"):
            build_payload_from_rows(rows)

    def test_aggregated_arpu_with_conversions_and_control(self):
        rows = [
            {"v": "a", "n": "1000", "orders": "50", "rev": "5000", "rev2": "90000", "ctl": "no"},
            {"v": "b", "n": "1000", "orders": "55", "rev": "5400", "rev2": "99000", "ctl": "yes"},
        ]
        payload = build_payload_from_rows(rows)
        self.assertEqual(payload["primary_metric"], "arpu")
        variants = {v["name"]: v for v in payload["variants"]}
        self.assertTrue(variants["b"]["is_control"])
        self.assertEqual(variants["a"]["conversions"], 50)

        override = build_payload_from_rows(rows, defaults={"primary_metric": "conversion_rate"})
        self.assertEqual(override["primary_metric"], "conversion_rate")

    def test_build_duration_request_from_dict_rejects_unknown_and_invalid_types(self):
        with self.assertRaisesRegex(ValueError, "JSON object"):
            build_duration_request_from_dict([{"baseline_rate": 0.04}])

        with self.assertRaisesRegex(ValueError, "bogus"):
            build_duration_request_from_dict({"baseline_rate": 0.04, "bogus": 1})

        for bad in (
            {"baseline_rate": True},
            {"daily_traffic": 100.5},
            {"baseline_rate": "not_a_number"},
            {"baseline_rate": float("nan")},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_duration_request_from_dict(bad)


if __name__ == "__main__":
    unittest.main()
