from kedro.framework.context import KedroContext
from matrix.hooks import ReleaseInfoHooks


def test_extract_release_info(cloud_kedro_context: KedroContext):
    ReleaseInfoHooks.set_context(cloud_kedro_context)

    global_datasets = ReleaseInfoHooks.extract_all_global_datasets([])

    release_info = ReleaseInfoHooks.extract_release_info(global_datasets)

    assert set(release_info.keys()) == {
        "Release Name",
        "Datasets",
        "BigQuery",
        "Code",
        "NodeNorm Endpoint",
        "KG dashboard",
    }
