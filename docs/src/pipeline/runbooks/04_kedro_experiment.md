---
title: Running using kedro experiment
---

# How to run an experiment using kedro

We use kedro as our data pipeline framework. For a kedro intro please see [kedro onboarding](https://docs.dev.everycure.org/onboarding/kedro/#pipeline-framework-kedro).



### How to run an experiment

Running an experiment is done by running the `kedro experiment run` command.

Example:
```bash
kedro experiment run --pipeline=embeddings --release-version v0.2.7 --environment=cloud --username=<your_name> --run-name=run-1
```

When you run this:

* If you have not defined a `--release-version`, you will be prompted to enter one.
* If you have not defined a `--run-name`, you will be prompted to enter one. A random suffix is appended to the name, so every submission gets a unique run name.
* Then, it will build the docker image and submit the pipeline directly to the cluster using Argo Workflows. You will receive a link to the workflow in the Argo UI.
* Run outputs such as embeddings, models, metrics, plots and report tables are written to GCS under the release folder, in `runs/<run_name>/datasets/`.



### How to retry a run

If a workflow failed and you fixed the cause in the code, you can rebuild the image and retry the existing workflow using the `kedro experiment retry` command.

```bash
kedro experiment retry --run-name={RUN_NAME}
```

* It reads the workflow from the cluster (or from `--workflow-file` if provided).
* It rebuilds the docker image from your current codebase under a new tag.
* It then calls `argo retry` for the workflow with the new image. Add `--watch` to follow the workflow afterwards.
