# encoding: utf-8
"""Run FGVLA on one prepared dataset without editing pipeline.py."""

from __future__ import print_function

import argparse
import datetime
import os
import sys

from alisuretool.Tools import Tools

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pipeline


DATASET_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "..", "..", "Dataset"))


def parse_args():
    parser = argparse.ArgumentParser(description="Run FGVLA on a prepared dataset.")
    parser.add_argument("--dataset", required=True, choices=("rsicd", "rsitmd", "ucm", "nwpu"))
    parser.add_argument("--output-dir", default="", help="Output directory. Default: outputs/<dataset>_fgvla")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size-train", type=int, default=None)
    parser.add_argument("--batch-size-test", type=int, default=None)
    parser.add_argument("--train-file", default="",
                        help="Optional train json path. Default: prepared_data/finetune/<dataset>_train.json")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = args.dataset

    class DatasetConfig(pipeline.ConfigCommon):
        def __init__(self):
            super().__init__()
            self.model = "vit"
            self.lr = 0.001
            self.output_dir = Tools.new_dir(args.output_dir or os.path.join("outputs", dataset + "_fgvla"))
            self.log_filename = os.path.join(
                self.output_dir,
                datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S-log.txt"),
            )
            self.image_root = os.path.join(DATASET_ROOT, dataset, "images")
            self.train_file = [args.train_file or os.path.join("prepared_data", "finetune", dataset + "_train.json")]
            self.val_file = os.path.join("prepared_data", "finetune", dataset + "_val.json")
            self.test_file = os.path.join("prepared_data", "finetune", dataset + "_test.json")

            if args.epochs is not None:
                self.epochs = args.epochs
            if args.batch_size_train is not None:
                self.batch_size_train = args.batch_size_train
            if args.batch_size_test is not None:
                self.batch_size_test = args.batch_size_test
                self.batch_size_test_text = args.batch_size_test

    pipeline.config = DatasetConfig()
    runner = pipeline.Runner()
    result = runner.train()
    Tools.print(result, txt_path=pipeline.config.log_filename)


if __name__ == "__main__":
    main()
