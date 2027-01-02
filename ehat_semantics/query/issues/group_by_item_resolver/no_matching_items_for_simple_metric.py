from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence, Tuple

from ehat_semantics.query.group_by_item.resolution_path import EhatQueryResolutionPath
from ehat_semantics.query.issues.candidate_path_names import candidate_path_names
from ehat_semantics.query.issues.issues_base import (
    EhatQueryIssueType,
    EhatQueryResolutionIssue,
)
from ehat_semantics.query.resolver_inputs.base_resolver_inputs import EhatQueryResolverInput
from ehat_semantics.specs.instance_spec import LinkableInstanceSpec
from ehat_semantics.toolkit.ehat_logging.pretty_print import PrettyFormatDictOption, ehat_pformat
from ehat_semantics.toolkit.string_helpers import ehat_indent
from typing_extensions import override

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NoMatchingItemsForSimpleMetric(EhatQueryResolutionIssue):
    """Describes an issue with the query where there are no matching items for a simple-metric input.

    This can happen if the user specifies a group-by-item that does not exist or is not available for the measure.
    """

    suggestions: Tuple[str, ...]
    # The items that can be used instead, if the input is a short name for them.
    candidate_specs: Tuple[LinkableInstanceSpec, ...]
    # If joining different semantic models gives the same name, all the semantic models in those joins. There is no longer
    # name to use in that case.
    ambiguous_semantic_model_names: Tuple[str, ...]

    @staticmethod
    def create(  # noqa: D102
        parent_issues: Sequence[EhatQueryResolutionIssue],
        query_resolution_path: EhatQueryResolutionPath,
        input_suggestions: Sequence[str],
        candidate_specs: Sequence[LinkableInstanceSpec],
        ambiguous_semantic_model_names: Sequence[str],
    ) -> NoMatchingItemsForSimpleMetric:
        return NoMatchingItemsForSimpleMetric(
            issue_type=EhatQueryIssueType.ERROR,
            parent_issues=tuple(parent_issues),
            query_resolution_path=query_resolution_path,
            suggestions=tuple(input_suggestions),
            candidate_specs=tuple(candidate_specs),
            ambiguous_semantic_model_names=tuple(ambiguous_semantic_model_names),
        )

    @property
    @override
    def candidate_paths(self) -> Tuple[str, ...]:
        return candidate_path_names(self.candidate_specs)

    @override
    def ui_description(self, associated_input: EhatQueryResolverInput) -> str:
        candidate_paths = self.candidate_paths
        if candidate_paths and not self.ambiguous_semantic_model_names:
            return (
                f"The given input doesn't have a default join path from {self.query_resolution_path.last_item.ui_description}. "
                f"To choose one, use a full name:\n\n{ehat_indent(ehat_pformat(list(candidate_paths)))}"
            )

        lines = [
            f"The given input does not match any of the available group-by-items for\n"
            f"{self.query_resolution_path.last_item.ui_description}. Common issues are:\n",
            ehat_indent(
                "* Incorrect names.\n"
                "* No join path from the metric's table to the group-by item.\n"
                "* There are multiple matching join paths and no declared default."
            ),
        ]

        if self.ambiguous_semantic_model_names:
            lines.append(
                f"\nThis name has multiple join paths, and some of them don't have a longer name to choose them. The semantic"
                f"\nmodels in those paths are:\n{ehat_indent(ehat_pformat(list(self.ambiguous_semantic_model_names)))}"
            )

        if candidate_paths:
            lines.append(
                f"\nTo choose a join path, use a full name:\n{ehat_indent(ehat_pformat(list(candidate_paths)))}"
            )

        if len(self.suggestions) > 0:
            lines.append(
                f"\nSuggestions:\n{ehat_indent(ehat_pformat(list(self.suggestions), format_option=PrettyFormatDictOption(max_line_length=80)))}"
            )
        return "\n".join(lines)

    @override
    def with_path_prefix(self, path_prefix: EhatQueryResolutionPath) -> NoMatchingItemsForSimpleMetric:
        return NoMatchingItemsForSimpleMetric(
            issue_type=self.issue_type,
            parent_issues=tuple(issue.with_path_prefix(path_prefix) for issue in self.parent_issues),
            query_resolution_path=self.query_resolution_path.with_path_prefix(path_prefix),
            suggestions=self.suggestions,
            candidate_specs=self.candidate_specs,
            ambiguous_semantic_model_names=self.ambiguous_semantic_model_names,
        )
