---
title: Kedro Cloud run on the Cluster
---

# How to run an experiment using kedro

In the first onboarding section you were shown how to run the pipeline with a fabricated & sampled data. In this section we will show you how to run matrix pipeline on the kubernetes cluster using `kedro experiment run` command. To learn about the submissions to the cluster and argo please go to [infrastructure section](../../infrastructure/runbooks/03_run_pipeline_from_branch.md).

Running an experiment in the Matrix Project is done by running the `kedro experiment run` command.

!!! info
    Note that `kedro experiment` is our custom extension of kedro.

Example:

```bash
kedro experiment run --pipeline=embeddings --release-version v0.2.7 --environment=cloud --username=<your_name> --run-name=run-1
```

When you run this:

- If you have not defined a `--release-version`, you will be prompted to enter one.
- If you have not defined a `--run-name`, you will be prompted to enter one. A random suffix is appended to the name, so every submission gets a unique run name.
- Then, docker containerizes your codebase and pushes it to GCP Artifact Registry
- Next step is to create an Argo Workflow Template which is filled with kedro pipeline specifications and computational resources (this allows many nodes to run in parallel in argo).
- Argo Workflow is then submitted to the kubernetes cluster and you will receive a link where you can follow your experiment.
- Run outputs such as embeddings, models, metrics, plots and report tables are written to GCS under the release folder, in `runs/<run_name>/datasets/`. This is where you can check your results.

### Useful options

- `--dry-run` builds and lints the Argo Workflow Template without building the image or submitting anything.
- `--from-nodes` and `--nodes` restrict the run to a part of the pipeline.
- `--from-run` reads the inputs from the datasets of another run and writes the outputs to the new run.
- `--is-test` writes to the test folder instead of the release folder.
- `--headless` skips all confirmation prompts.

### How to retry a run

If a workflow failed and you fixed the cause in the code, you can rebuild the image and retry the existing workflow with the `kedro experiment retry` command.

```bash
kedro experiment retry --run-name={RUN_NAME}
```

Note that running the pipeline with real data requires a lot of time. If you want to check if your pipeline will even work (e.g. let's assume you developed a new feature which works with fabricated data but you are unsure about real data) you can test it using `sample` environment as described in [first steps section](./../first_steps/environments_overview.md)

[Jupyter Setup :material-skip-next:](./kedro_jupyter.md){ .md-button .md-button--primary }
