"""A ``Link.star`` whose hub and spokes run on different compute frameworks either returns the right rows or is
refused at planning with the reason, whatever the feature groups are called."""

from itertools import permutations
from typing import Any

import pytest

from mloda.provider import ComputeFramework, DataCreatorFeatureGroup, FeatureGroup, FeatureSet
from mloda.user import Feature, FeatureName, Link, Options, PluginCollector, mloda
from mloda.user.pandas import PandasDataFrame
from mloda.user.pyarrow import PyArrowTable

pytest.importorskip("polars")

from mloda.user.polars import PolarsLazyDataFrame

FRAMEWORKS: list[type[ComputeFramework]] = [PandasDataFrame, PolarsLazyDataFrame, PyArrowTable]


def _source(name: str, framework: type[ComputeFramework], values: list[int]) -> type[FeatureGroup]:
    """A feature group called `name` that serves the column `name` on `framework`."""

    def calculate_feature(cls: type[FeatureGroup], data: Any, features: FeatureSet) -> Any:
        return {"id": [1, 2], name: values}

    return type(
        name,
        (DataCreatorFeatureGroup,),
        {
            "feature_names_supported": classmethod(lambda cls: {name}),
            "compute_framework_rule": classmethod(lambda cls: {framework}),
            "calculate_feature": classmethod(calculate_feature),
        },
    )


class MixedStarSum(FeatureGroup):
    """Reads the sources named in its options and adds them up per row."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name) for name in options.get("sources")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        sources = sorted(features.get_options_key("sources"))
        data[cls.get_class_name()] = data[sources].sum(axis=1)
        return data


def _run(hub: type[FeatureGroup], *spokes: type[FeatureGroup]) -> list[int]:
    groups = [hub, *spokes]
    names = frozenset(group.get_class_name() for group in groups)
    result = mloda.run_all(
        [Feature(MixedStarSum.get_class_name(), Options({"sources": names}))],
        compute_frameworks=FRAMEWORKS,
        links=Link.star(*groups, index_column="id"),
        plugin_collector=PluginCollector.enabled_feature_groups({MixedStarSum, *groups}),
    )
    return sorted(result[0][MixedStarSum.get_class_name()].tolist())


@pytest.mark.parametrize("names", list(permutations(("MixedStarA", "MixedStarB", "MixedStarC"))))
def test_a_star_with_one_spoke_on_the_reader_framework_runs_under_any_class_names(names: tuple[str, str, str]) -> None:
    hub = _source("MixedStarHub", PolarsLazyDataFrame, [1, 2])
    on_reader = _source(names[0], PandasDataFrame, [10, 20])
    first = _source(names[1], PyArrowTable, [100, 200])
    second = _source(names[2], PyArrowTable, [1000, 2000])

    assert _run(hub, on_reader, first, second) == [1111, 2222]


@pytest.mark.parametrize("names", list(permutations(("MixedStarA", "MixedStarB", "MixedStarC"))))
def test_a_star_whose_hub_is_copied_into_two_spokes_is_refused_at_planning(names: tuple[str, str, str]) -> None:
    """The third spoke joins into the hub, which does not bring either copy back."""
    hub = _source("MixedStarHub", PolarsLazyDataFrame, [1, 2])
    first = _source(names[0], PandasDataFrame, [10, 20])
    second = _source(names[1], PandasDataFrame, [100, 200])
    third = _source(names[2], PyArrowTable, [1000, 2000])

    with pytest.raises(ValueError, match="MixedStarHub is read as the join source by two joins"):
        _run(hub, first, second, third)
