# Train a model with unpaired KTO

Use **Unpaired KTO Modeling** when reviewers rate individual answers as helpful or
unhelpful. Each row supplies a prompt, a completion and one binary judgment. A prompt
can appear once or multiple times. Positive and negative counts may differ.

For data with two ranked answers per prompt, **DPO Modeling** still supports
`KTOPairLoss`. The two problem types use different input schemas.

## Prepare the data

Save the following example as `feedback.csv`. It illustrates the schema. For a
training run, use a larger file or provide a separate validation file.

```csv
prompt,completion,label
What is the capital of Japan?,Tokyo,true
What is two plus two?,Five,false
Which planet is called the red planet?,Mars,true
How many days are in a week?,Seven,true
```

- Use `true` or `1` for a desirable answer and `false` or `0` for an undesirable
  answer. Boolean strings are case insensitive. Missing or invalid labels and empty
  answers cause a validation error.
- Choose separate columns for prompts, completions and labels. Use single-turn
  examples and keep prompt masking enabled.
- Include at least two distinct prompts in **each** split, including validation.
  This allows the mismatched-response estimator to select another question.
  If a question has several answers, keep them in the same split to avoid leakage.

## Configure a run

1. Select **Import dataset**, choose **Unpaired KTO Modeling**, and upload the data.
   Map the prompt, answer and label columns to `prompt`, `completion` and `label`.
2. Select **Create experiment**, choose the imported dataset and select a causal
   language model. Match the prompt and answer delimiters to the model's chat template.
3. Start with LoRA, a beta of 0.1 and both class weights at 1.0. Set the maximum
   sequence length high enough to retain the prompt and answer. Run the experiment.
4. Open **Charts** to compare training and validation loss. Check both reward curves
   and the signed margin. Inspect the exported validation columns `kto_margin` and
   `kto_loss` to find examples where the model disagrees with the label.

For a YAML experiment, export a configuration from the UI. These fields identify
the problem and its defaults in that configuration.

```yaml
problem_type: text_unpaired_kto_modeling
dataset:
  prompt_column: [prompt]
  answer_column: completion
  label_column: label
training:
  loss_function: UnpairedKTOLoss
  beta: 0.1
  desirable_weight: 1.0
  undesirable_weight: 1.0
prediction:
  metric: KTO Loss
```

## Read the results

The model adds up the log probabilities of the answer tokens and subtracts the
reference model's score. The reference stays frozen. When only LoRA adapters
are trainable, the same backbone with its adapters disabled serves as the reference.

For the KL estimate, each prompt receives a response from a different prompt
in the same split. The training sampler randomizes this choice. Validation uses
a repeatable mismatch. The loss takes the batch mean of these log probability
ratios across devices, clips negative means to zero and stops gradients through
this estimate. A flat zero line can occur even when the policy has changed.

Beta scales the difference between a response's log probability ratio and the
KL estimate. A desirable response benefits from a positive margin and an
undesirable response benefits from a negative one. **Signed Margin** flips the
sign for undesirable responses so that larger values favor the assigned labels.
The reward curves show the beta-scaled log probability ratios before baseline
subtraction. Batches missing one label have no reward point for that class.

Use a fixed validation set and held-out comparisons to evaluate a run. Changing
class weights or beta changes the scale of the training objective.

See [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306).
