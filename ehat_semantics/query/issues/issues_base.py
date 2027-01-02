from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Sequence, Sized, Tuple

from ehat_semantics.query.group_by_item.path_prefixable import PathPrefixable
from ehat_semantics.query.group_by_item.resolution_path import EhatQueryResolutionPath
from ehat_semantics.query.resolver_inputs.base_resolver_inputs import EhatQueryResolverInput
from ehat_semantics.toolkit.merger import Mergeable
from typing_extensions import override


class EhatQueryIssueType(Enum):
    """Errors prevent the query from running. Later, we'll add warnings."""

    ERROR = "ERROR"


@dataclass(frozen=True)
class EhatQueryIssue:
    """An issue in the query that needs attention from the user."""

    issue_type: EhatQueryIssueType
    # Allows for hierarchical issues that have more detailed context and are more easily generated in a recursive call.
    parent_issues: Tuple[EhatQueryIssue, ...]


@dataclass(frozen=True)
class EhatQueryResolutionIssue(PathPrefixable, ABC):
    """Represents an issue that has come up while resolving user inputs to a query."""

    issue_type: EhatQueryIssueType
    parent_issues: Tuple[EhatQueryResolutionIssue, ...]
    query_resolution_path: EhatQueryResolutionPath

    @property
    def candidate_paths(self) -> Tuple[str, ...]:
        """The names that can be used in the query instead of the one that has the issue, e.g. `order__customer__country`.

        Sorted and without duplicates. It's empty if this isn't about choosing between names.
        """
        return ()

    @abstractmethod
    def ui_description(self, associated_input: EhatQueryResolverInput) -> str:
        """Return a string that describes this issue and is suitable for displaying to the user.

        TBD: Make the associated_input a field of this class.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class EhatQueryResolutionIssueSet(Mergeable, PathPrefixable, Sized):
    """The result of resolving query inputs to specs.

    This implements Sized so that empty issue sets don't have to be printed by ehat_pformat().
    """

    issues: Tuple[EhatQueryResolutionIssue, ...] = ()

    @override
    def merge(self, other: EhatQueryResolutionIssueSet) -> EhatQueryResolutionIssueSet:
        return EhatQueryResolutionIssueSet(issues=tuple(self.issues) + tuple(other.issues))

    @override
    @classmethod
    def empty_instance(cls) -> EhatQueryResolutionIssueSet:
        return EhatQueryResolutionIssueSet()

    @property
    def errors(self) -> Sequence[EhatQueryResolutionIssue]:  # noqa: D102
        return tuple(issue for issue in self.issues if issue.issue_type is EhatQueryIssueType.ERROR)

    @property
    def has_errors(self) -> bool:  # noqa: D102
        return len(self.errors) > 0

    def add_issue(self, issue: EhatQueryResolutionIssue) -> EhatQueryResolutionIssueSet:
        """Return a new issue set that is this issue set with the given issue added."""
        return EhatQueryResolutionIssueSet(issues=tuple(self.issues) + (issue,))

    @staticmethod
    def from_issue(issue: EhatQueryResolutionIssue) -> EhatQueryResolutionIssueSet:
        """Return an issue set containing only the given issue."""
        return EhatQueryResolutionIssueSet(issues=(issue,))

    @override
    def with_path_prefix(self, path_prefix: EhatQueryResolutionPath) -> EhatQueryResolutionIssueSet:
        return EhatQueryResolutionIssueSet(
            issues=tuple(issue.with_path_prefix(path_prefix) for issue in self.issues),
        )

    @property
    def has_issues(self) -> bool:  # noqa: D102
        return len(self.issues) > 0

    @override
    def __len__(self) -> int:
        return len(self.issues)
