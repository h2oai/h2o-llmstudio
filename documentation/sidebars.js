module.exports = {
  defaultSidebar: [
    "index",
    {
      "Get started": [
        "get-started/what-is-h2o-llm-studio",
        "get-started/set-up-llm-studio",
        "get-started/llm-studio-performance",
        "get-started/llm-studio-flow",
        "get-started/core-features",
        "get-started/videos",
      ],
    },
    {
      type: "category",
      label: "Tutorials",
      items: [
        "tutorials/tutorial-1a/tutorial-1a",
        "tutorials/tutorial-2a/tutorial-2a",
      ],
    },
    "concepts",
    {
      type: "category",
      label: "Guide",
      items: [
        {
          type: "category",
          label: "Datasets",
          items: [
            "guide/datasets/data-connectors-format",
            "guide/datasets/import-dataset",
            "guide/datasets/view-dataset",
            "guide/datasets/merge-datasets",
          ],
        },
        {
          type: "category",
          label: "Experiments",
          items: [
            "guide/experiments/supported-problem-types",
            "guide/experiments/unpaired-kto",
            "guide/experiments/experiment-settings",
            "guide/experiments/create-an-experiment",
            "guide/experiments/view-an-experiment",
            "guide/experiments/compare-experiments",
            "guide/experiments/export-trained-model",
            "guide/experiments/import-to-h2ogpt",
            "guide/experiments/evaluate-model-using-llm",
          ],
        },
      ],
    },
    "faqs",
  ],
};

