"""The training-data pins a run records: MLflow params and the model.json block."""

import dataclasses
import unittest

from segdata_spec.manifest import FeatureSetPin, Pin

from mermaid_classifier.pyspacer.options import (
    DatasetOptions,
    PinnedDataset,
    lineage_params,
    training_data_lineage,
)

CORALNET = Pin(name="coralnet-raw", version="20261124-5ab21b3", manifest_sha256="a" * 64)
MERMAID = Pin(name="mermaid", version="20261124-cfc389d", manifest_sha256="b" * 64)

OPTIONS = DatasetOptions(
    datasets=[
        PinnedDataset(
            pin=CORALNET,
            features=FeatureSetPin(
                dataset=CORALNET, family="efficientnet-v1", manifest_sha256="d" * 64
            ),
            labels="coralnet",
            groups_csv="/configs/x/groups.csv",
        ),
        PinnedDataset(
            pin=MERMAID,
            features=FeatureSetPin(
                dataset=MERMAID, family="efficientnet-v1", manifest_sha256="e" * 64
            ),
            labels="mermaid",
        ),
    ],
)


# sha256 of b"s7\ns9": the sorted, newline-joined selection, hand-computed.
S7_S9_SHA256 = "b769571b2eec930bc93173cabf88edf5102b787006b4ef5e33e805317ec525a0"
GROUPS = {"coralnet-raw": frozenset({"s9", "s7"}), "mermaid": None}


class TrainingDataLineageTest(unittest.TestCase):
    def test_model_json_block_carries_every_pin(self):
        self.assertEqual(
            training_data_lineage(OPTIONS, GROUPS),
            {
                "datasets": [
                    {
                        "name": "coralnet-raw",
                        "version": "20261124-5ab21b3",
                        "manifest_sha256": "a" * 64,
                        "labels": "coralnet",
                        "features": {"family": "efficientnet-v1", "manifest_sha256": "d" * 64},
                        "groups": {"sha256": S7_S9_SHA256, "n": 2},
                    },
                    {
                        "name": "mermaid",
                        "version": "20261124-cfc389d",
                        "manifest_sha256": "b" * 64,
                        "labels": "mermaid",
                        "features": {"family": "efficientnet-v1", "manifest_sha256": "e" * 64},
                        "groups": None,
                    },
                ],
            },
        )

    def test_mlflow_params_carry_every_pin(self):
        self.assertEqual(
            lineage_params(training_data_lineage(OPTIONS, GROUPS)),
            {
                "dataset/coralnet-raw/version": "20261124-5ab21b3",
                "dataset/coralnet-raw/manifest_sha256": "a" * 64,
                "dataset/coralnet-raw/labels": "coralnet",
                "dataset/coralnet-raw/features/family": "efficientnet-v1",
                "dataset/coralnet-raw/features/manifest_sha256": "d" * 64,
                "dataset/coralnet-raw/groups_sha256": S7_S9_SHA256,
                "dataset/coralnet-raw/groups_n": "2",
                "dataset/mermaid/version": "20261124-cfc389d",
                "dataset/mermaid/manifest_sha256": "b" * 64,
                "dataset/mermaid/labels": "mermaid",
                "dataset/mermaid/features/family": "efficientnet-v1",
                "dataset/mermaid/features/manifest_sha256": "e" * 64,
                "dataset/mermaid/groups_sha256": "all",
                "dataset/mermaid/groups_n": "all",
            },
        )


LOOKUP_SHA256 = "1" * 64
HOLDOUT_SHA256 = "2" * 64


class HoldoutLineageTest(unittest.TestCase):
    """The lookup and holdout hashes a run read are recorded and flattened."""

    def test_lookup_and_holdout_are_recorded_and_flattened(self):
        options = dataclasses.replace(
            OPTIONS,
            mermaid_project_lookup_uri="s3://bucket/lookup.parquet",
            holdout_groups_csv="/configs/x/holdout_groups.csv",
            holdout_fold="0",
        )

        lineage = training_data_lineage(
            options, GROUPS, lookup_sha256=LOOKUP_SHA256, holdout_sha256=HOLDOUT_SHA256, holdout_n=2
        )
        params = lineage_params(lineage)

        self.assertEqual(
            lineage["mermaid_project_lookup"],
            {"uri": "s3://bucket/lookup.parquet", "sha256": LOOKUP_SHA256},
        )
        self.assertEqual(lineage["holdout_groups"], {"sha256": HOLDOUT_SHA256, "n": 2, "fold": "0"})
        self.assertEqual(
            {k: v for k, v in params.items() if not k.startswith("dataset/")},
            {
                "mermaid_project_lookup/uri": "s3://bucket/lookup.parquet",
                "mermaid_project_lookup/sha256": LOOKUP_SHA256,
                "holdout_groups/sha256": HOLDOUT_SHA256,
                "holdout_groups/n": "2",
                "holdout_groups/fold": "0",
            },
        )


if __name__ == "__main__":
    unittest.main()
